"""Phase 1: layer-wise diversity of SigLIP representations for natural, noisy-natural and noise inputs.

  python -m src.analysis.hidden_state_analysis --config configs/phase1_analysis.yaml

Writes to out_dir: metrics.csv (one row per condition x representation x view), cosine_samples.npz,
pooled_features.npz, preprocessing_check.json, config + run metadata; then calls the plotting script.
No training happens here: the teacher is frozen and only run forward.
"""
import argparse
import json
import resource
import time

import numpy as np
import pandas as pd
import torch

from src.analysis.representation_metrics import image_level, token_level
from src.common import load_config, resolve, save_run_metadata, seed_everything
from src.data.imagenette import ImageList, list_split, make_transform, stratified_subset
from src.data.noise import mix_with_uniform, pink_noise, uniform_noise
from src.models.teacher import extract, load_teacher, representation_names


def forward_all(teacher, x, bs):
    out = {}
    for i in range(0, len(x), bs):
        for k, v in extract(teacher, x[i:i + bs]).items():
            if k not in out:
                out[k] = torch.empty((len(x),) + tuple(v.shape[1:]), dtype=torch.float16)
            out[k][i:i + len(v)] = v.half().cpu()
    return out


def token_layernorm(R, chunk=32):
    """Standardize every token over its 768 features (LayerNorm without affine): the input the next block's LN sees.
    Removes the dominance of the few high-norm tokens at L6-L11 in raw-token geometry."""
    out = torch.empty_like(R)
    for i in range(0, len(R), chunk):
        out[i:i + chunk] = torch.nn.functional.layer_norm(R[i:i + chunk].float(), (R.shape[-1],)).half()
    return out


def high_norm_fraction(R, factor=5.0, chunk=64):
    """Fraction of tokens whose L2 norm exceeds factor x the median token norm (over this condition)."""
    norms = torch.cat([R[i:i + chunk].float().norm(dim=2).flatten() for i in range(0, len(R), chunk)])
    return (norms > factor * norms.median()).float().mean().item()


def build_conditions(cfg, x_nat):
    n, s = len(x_nat), cfg["seed"]
    conds = [("natural", "natural", 0.0, lambda: x_nat)]
    for j, t in enumerate(cfg["mix_t"]):
        conds.append((f"mix_t{t:g}", "noisy_natural", t,
                      lambda t=t, j=j: mix_with_uniform(x_nat, t, torch.Generator().manual_seed(s * 7919 + 100 + j))))
    conds.append(("uniform", "noise", 1.0, lambda: uniform_noise(n, torch.Generator().manual_seed(s * 7919 + 200))))
    pc = cfg["pink"]
    conds.append(("pink", "noise", float("nan"),
                  lambda: pink_noise(n, torch.Generator().manual_seed(s * 7919 + 300), alpha=pc["alpha"], std=pc["std"])))
    return conds


@torch.no_grad()
def preprocessing_check(teacher, items, n, bs):
    """Teacher-output change from bilinear (baseline) to bicubic (SigLIP processor default) resizing."""
    out = {}
    xs = {m: torch.stack([ImageList(items[:n], make_transform(256, m))[i][0] for i in range(n)]) for m in ["bilinear", "bicubic"]}
    r = {m: forward_all(teacher, x, bs) for m, x in xs.items()}
    for name in ["final_ln", "pooler"]:
        a, b = r["bilinear"][name].float().flatten(1), r["bicubic"][name].float().flatten(1)
        spread = (a - a.mean(0)).pow(2).sum(1).mean().sqrt()
        out[name] = {"cos_bilinear_vs_bicubic": torch.nn.functional.cosine_similarity(a, b, dim=1).mean().item(),
                     "rel_dist_to_spread": ((a - b).norm(dim=1).mean() / spread).item()}
    out["pixel_max_abs_diff"] = (xs["bilinear"] - xs["bicubic"]).abs().max().item()
    out["n_images"] = n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    seed_everything(cfg["seed"])
    out = resolve(cfg["out_dir"])
    tcfg = cfg["teacher"]
    teacher = load_teacher(resolve(tcfg["path"]), "cuda" if torch.cuda.is_available() else "cpu",
                           random_init=tcfg.get("random_init", False))
    items_all, classes = list_split(resolve(cfg["data_root"]), cfg["split"])
    items = stratified_subset(items_all, cfg["n_per_class"], cfg["seed"])
    save_run_metadata(out, cfg, {"classes": classes, "images": [p for p, _ in items],
                                 "teacher_name_or_path": getattr(teacher.config, "_name_or_path", None)})
    labels = [y for _, y in items]
    ds = ImageList(items, make_transform(256, cfg["interpolation"]))
    x_nat = torch.stack([ds[i][0] for i in range(len(ds))])
    assert x_nat.shape == (len(items), 3, 256, 256) and x_nat.min() >= -1 and x_nat.max() <= 1
    print(f"{len(items)} natural images; pixel mean {x_nat.mean():.3f} std {x_nat.std():.3f}", flush=True)

    rep_names = representation_names(teacher.config.num_hidden_layers)
    rows, nat_ref, cos_keep, pooled = [], {}, {}, {}
    for cname, family, t, make in build_conditions(cfg, x_nat):
        t0 = time.time()
        x = make()
        assert x.shape == x_nat.shape and x.min() >= -1 and x.max() <= 1, cname
        reps = forward_all(teacher, x, cfg["batch_size"])
        is_nat, is_paired = cname == "natural", family == "noisy_natural"
        lab = labels if family in ("natural", "noisy_natural") else None
        base = {"condition": cname, "family": family, "t": t, "input_std": x.std().item()}
        for name in rep_names + ["pooler"]:
            R = reps[name]
            if name == "pooler":
                views = [("pooled", R)]
            else:
                R_ln = token_layernorm(R)
                views = [("tokens", R.flatten(1)), ("tokens_ln", R_ln.flatten(1)), ("meanpool", R.mean(1, dtype=torch.float32))]
            for view, Z in views:
                key = (name, view)
                m, ref, cos = image_level(Z, lab, None if is_nat else nat_ref[key], is_paired,
                                          keep_cos=name in cfg["cosine_hist_reps"])
                if is_nat:
                    nat_ref[key] = ref
                    m.update({"pdist_rel_nat": 1.0, "centroid_offset": 0.0})
                if view == "tokens":
                    m.update(token_level(R))
                    m["frac_high_norm_tokens"] = high_norm_fraction(R)
                elif view == "tokens_ln":
                    m.update(token_level(R_ln))
                if cos is not None:
                    cos_keep[f"{cname}|{name}|{view}"] = cos.numpy()
                rows.append({**base, "rep": name, "depth": rep_names.index(name) if name in rep_names else len(rep_names),
                             "view": view, **m})
            if view != "tokens":
                pooled[f"{cname}|{name}|{views[-1][0]}"] = views[-1][1].float().half().numpy()
        del reps
        del x
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"{cname}: {time.time() - t0:.0f}s, peak RSS {peak:.1f} GB", flush=True)
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)

    np.savez_compressed(out / "cosine_samples.npz", **cos_keep)
    np.savez_compressed(out / "pooled_features.npz", labels=np.array(labels), **pooled)
    chk = preprocessing_check(teacher, items, cfg["preproc_check_n"], cfg["batch_size"])
    with open(out / "preprocessing_check.json", "w") as f:
        json.dump(chk, f, indent=2)
    print(json.dumps(chk, indent=2))

    from src.analysis.plot_phase1 import plot_all
    plot_all(out)


if __name__ == "__main__":
    main()
