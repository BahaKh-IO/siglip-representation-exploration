"""Baseline evaluation (handoff section 3), plus non-oracle mean baselines.

  python -m src.evaluation.evaluate --config configs/eval_baseline.yaml

Predictors: zero; mean_nat_ref (teacher mean over held-out TRAIN-split images); mean_noise_ref (teacher mean over
a separate noise set); mean_oracle (mean over the evaluation set itself, as presumably in the original);
student_init (fresh random init, NOT the training init); every checkpoint in ckpt_dir.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common import load_config, resolve, save_run_metadata, seed_everything
from src.data.imagenette import ImageList, list_split, make_transform, random_subset
from src.data.noise import uniform_noise
from src.models.student import build_student
from src.models.teacher import load_teacher


def noise_tensor(n, seed):
    return uniform_noise(n, torch.Generator().manual_seed(seed))


def natural_tensor(items, cfg):
    ds = ImageList(items, make_transform(256, cfg["interpolation"]))
    return torch.stack([ds[i][0] for i in range(len(ds))])


@torch.no_grad()
def run(model, x, bs, fn):
    return torch.cat([fn(model, x[i:i + bs]).float().cpu() for i in range(0, len(x), bs)])


def teacher_fn(m, x):
    return m(pixel_values=x.to(next(m.parameters()).device)).last_hidden_state


def student_fn(m, x):
    return m(x.to(next(m.parameters()).device))


def cached_targets(teacher, x, path, bs):
    if path.exists():
        t = torch.from_numpy(np.load(path)).float()
        if t.shape[0] == x.shape[0]:
            return t
    t = run(teacher, x, bs, teacher_fn)
    np.save(path, t.half().numpy())
    return t


def metrics(pred, target):
    p, t = pred.flatten(1), target.flatten(1)
    return {
        "mse": ((p - t) ** 2).mean().item(),
        "cosine": torch.nn.functional.cosine_similarity(p, t, dim=1).mean().item(),
        "pred_std": p.std().item(),
        "target_std": t.std().item(),
        "std_ratio": (p.std() / t.std()).item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    seed_everything(cfg["seed"])
    out = resolve(cfg["out_dir"])
    save_run_metadata(out, cfg)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bs = cfg["batch_size"]
    teacher = load_teacher(resolve(cfg["teacher"]["path"]), dev, random_init=cfg["teacher"].get("random_init", False))

    root = resolve(cfg["data_root"])
    val, _ = list_split(root, "val")
    train, _ = list_split(root, "train")
    sets = {"natural": natural_tensor(random_subset(val, cfg["n_eval"], cfg["seed"]), cfg),
            "noise": noise_tensor(cfg["n_eval"], cfg["noise_eval_seed"])}
    refs = {"natural": natural_tensor(random_subset(train, cfg["n_ref"], cfg["seed"]), cfg),
            "noise": noise_tensor(cfg["n_ref"], cfg["noise_ref_seed"])}
    targets = {k: cached_targets(teacher, v, out / f"teacher_{k}.npy", bs) for k, v in sets.items()}
    ref_means = {k: run(teacher, v, bs, teacher_fn).mean(0) for k, v in refs.items()}

    rows = []
    for k, tgt in targets.items():
        fixed = {"zero": torch.zeros_like(tgt),
                 "mean_nat_ref": ref_means["natural"].expand_as(tgt),
                 "mean_noise_ref": ref_means["noise"].expand_as(tgt),
                 "mean_oracle": tgt.mean(0).expand_as(tgt)}
        for name, pred in fixed.items():
            rows.append({"set": k, "predictor": name, "step": np.nan, **metrics(pred, tgt)})
        torch.manual_seed(cfg["seed"] + 1)
        init = build_student().to(dev).eval()
        rows.append({"set": k, "predictor": "student_init", "step": 0, **metrics(run(init, sets[k], bs, student_fn), tgt)})

    ckpts = sorted(resolve(cfg["ckpt_dir"]).glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    student = build_student().to(dev).eval()
    for ck in ckpts:
        state = torch.load(ck, map_location=dev, weights_only=False)
        student.load_state_dict(state["student"])
        for k, tgt in targets.items():
            rows.append({"set": k, "predictor": "student", "step": state["step"],
                         **metrics(run(student, sets[k], bs, student_fn), tgt)})
        print(f"evaluated {ck.name}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "evaluation.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    plot(df, out)


def plot(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for i, s in enumerate(["natural", "noise"]):
        d = df[df.set == s]
        st = d[d.predictor == "student"].sort_values("step")
        for j, m in enumerate(["mse", "cosine"]):
            ax = axes[i, j]
            ax.plot(st.step, st[m], marker="o", color="#2a6fdb", label="trained student")
            for name, ls in [("zero", ":"), ("mean_nat_ref", "--"), ("mean_noise_ref", "-."), ("student_init", (0, (1, 3)))]:
                r = d[d.predictor == name]
                if len(r) and not (m == "cosine" and name == "zero"):
                    ax.axhline(r[m].iloc[0], color="#555", ls=ls, lw=1, label=name)
            ax.set(title=f"{s}: {m}", xlabel="training step")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "evaluation.png", dpi=150)


if __name__ == "__main__":
    main()
