"""Reconstruction of the original baseline: distill SigLIP last_hidden_state into a random ViT-S on U(-1,1) noise.

Launch (2 GPUs, original config):
  torchrun --nproc_per_node=2 -m src.training.train_baseline --config configs/baseline.yaml
Resume: same command; the latest checkpoint in out_dir is loaded automatically.

Details not recorded in the handoff and chosen here (documented in config): constant LR (no schedule/warmup),
fp32 (no AMP), no grad clipping, noise seed = f(seed, step, rank) so ranks draw different noise and resume is exact.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from src.common import load_config, resolve, save_run_metadata, seed_everything
from src.data.noise import uniform_noise
from src.models.student import build_student
from src.models.teacher import load_teacher


def setup():
    if "RANK" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend, device_id=torch.device("cuda", local_rank) if torch.cuda.is_available() else None)
        return dist.get_rank(), dist.get_world_size(), local_rank
    return 0, 1, 0


def latest_checkpoint(out_dir):
    ckpts = sorted(Path(out_dir).glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return ckpts[-1] if ckpts else None


def noise_generator(seed, step, rank, world):
    return torch.Generator().manual_seed(seed * 1_000_003 + step * world + rank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_steps", type=int, default=None, help="stop early (tests); does not change the schedule")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rank, world, local_rank = setup()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    tc = cfg["train"]
    assert tc["global_batch_size"] % world == 0
    local_bs = tc["global_batch_size"] // world
    out_dir = resolve(cfg["out_dir"])
    if rank == 0:
        save_run_metadata(out_dir, cfg, {"world_size": world, "local_batch_size": local_bs})

    seed_everything(cfg["seed"])  # identical student init on every rank
    teacher = load_teacher(resolve(cfg["teacher"]["path"]), device, random_init=cfg["teacher"].get("random_init", False))
    student = build_student(out_dim=768).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])

    start = 0
    ck = latest_checkpoint(out_dir)
    if ck is not None:
        state = torch.load(ck, map_location=device, weights_only=False)
        student.load_state_dict(state["student"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        if rank == 0:
            print(f"resumed from {ck} at step {start}", flush=True)
    model = DDP(student, device_ids=[local_rank] if device.type == "cuda" else None) if world > 1 else student
    model.train()

    log_path = out_dir / "training_log.csv"
    if rank == 0 and not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "lr", "seconds"])

    total = tc["steps"] if args.max_steps is None else min(tc["steps"], args.max_steps)
    t0 = time.time()
    for step in range(start, total):
        x = uniform_noise(local_bs, noise_generator(cfg["seed"], step, rank, world)).to(device)
        with torch.no_grad():
            target = teacher(pixel_values=x).last_hidden_state
        pred = model(x)
        assert pred.shape == target.shape == (local_bs, 256, 768), (pred.shape, target.shape)
        loss = F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        done = step + 1
        if done % tc["log_every"] == 0 or done == total:
            l = loss.detach().clone()
            if world > 1:
                dist.all_reduce(l)
                l /= world
            if rank == 0:
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([done, f"{l.item():.6f}", tc["lr"], f"{time.time() - t0:.1f}"])
                print(f"step {done} loss {l.item():.6f}", flush=True)
        if done % tc["ckpt_every"] == 0 and rank == 0:
            torch.save({"step": done, "student": student.state_dict(), "optimizer": opt.state_dict(), "config": cfg},
                       out_dir / f"checkpoint_{done}.pt")
        if world > 1 and done % tc["ckpt_every"] == 0:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
