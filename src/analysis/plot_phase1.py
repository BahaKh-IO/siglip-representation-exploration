"""Phase 1 figures from metrics.csv / cosine_samples.npz:  python -m src.analysis.plot_phase1 <out_dir>"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# noisy-natural family: one sequential blue ramp (dark = clean); noise conditions: categorical slots 2 and 3
COLORS = {"natural": "#0e3d7e", "mix_t0.1": "#1b64be", "mix_t0.25": "#257de0", "mix_t0.5": "#519ced",
          "mix_t0.75": "#84b9f3", "uniform": "#f47230", "pink": "#00b894"}
LABELS = {"natural": "natural", "mix_t0.1": "noisy t=0.1", "mix_t0.25": "noisy t=0.25", "mix_t0.5": "noisy t=0.5",
          "mix_t0.75": "noisy t=0.75", "uniform": "uniform noise", "pink": "pink (1/f) noise"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold"})


def _style(ax, xticks, title, ylabel=None):
    ax.set_title(title, loc="left", color=INK)
    ax.set_xticks(range(len(xticks)))
    ax.set_xticklabels(xticks, rotation=90)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)


def _lines(ax, df, metric, view, conds, pooler_view=True):
    for c in conds:
        d = df[(df.condition == c) & (df.view == view)].sort_values("depth")
        if not len(d) or d[metric].isna().all():
            continue
        ax.plot(d.depth, d[metric], color=COLORS[c], lw=2, marker="o", ms=4, label=LABELS[c])
        if pooler_view:
            p = df[(df.condition == c) & (df.rep == "pooler")]
            if len(p) and not p[metric].isna().all():
                ax.plot(p.depth, p[metric], color=COLORS[c], marker="D", ms=6, ls="none",
                        markeredgecolor="white", markeredgewidth=1.5)


def plot_all(out):
    out = Path(out)
    df = pd.read_csv(out / "metrics.csv")
    reps = df.sort_values("depth").drop_duplicates("depth").rep.tolist()
    conds = [c for c in COLORS if c in set(df.condition)]
    allc, labelled = conds, [c for c in conds if c.startswith(("natural", "mix"))]
    noisy = [c for c in conds if c.startswith("mix")]

    T = "tokens_ln"  # per-token LayerNorm view; raw-token view is shown separately in fig6
    panels = [
        ("idef", T, "A  Input-dependent energy (tokens, LN)", "E||z-μ||² / E||z||²"),
        ("idef", "meanpool", "B  Input-dependent energy (pooled)", "E||z-μ||² / E||z||²"),
        ("pdist_rel_nat", T, "C  Spread vs natural (tokens, LN)", "mean pairwise dist / natural"),
        ("pdist_rel_nat", "meanpool", "D  Spread vs natural (pooled)", "mean pairwise dist / natural"),
        ("centroid_offset", T, "E  Distance from natural centroid (tokens, LN)", "||μ−μ_nat|| / natural rms spread"),
        ("erank_tok", T, "F  Effective rank of token features (LN)", "erank (768 dims)"),
    ]
    _grid(df, reps, panels, allc, out / "fig1_diversity_vs_depth.png",
          "Where does input diversity survive? (◆ = SigLIP MAP-pooler output; pooled panels otherwise mean-pool)")

    panels = [
        ("paired_cos", T, "A  Image-specific signal kept (tokens, LN)", "cos(z_t−μ, z_0−μ)"),
        ("paired_cos", "meanpool", "B  Image-specific signal kept (pooled)", "cos(z_t−μ, z_0−μ)"),
        ("paired_retrieval", T, "C  Source retrieval among 500 (tokens, LN)", "top-1 accuracy"),
        ("paired_retrieval", "meanpool", "D  Source retrieval among 500 (pooled)", "top-1 accuracy"),
    ]
    _grid(df, reps, panels, noisy, out / "fig2_noisy_vs_clean_pairs.png",
          "Noisy natural images vs their clean source, x_t = (1−t)x + t·u")

    panels = [
        ("knn1_acc", T, "A  1-NN class accuracy (tokens, LN)", "accuracy (chance 0.1)"),
        ("knn1_acc", "meanpool", "B  1-NN class accuracy (pooled)", "accuracy (chance 0.1)"),
        ("class_gap", T, "C  Same − different class cosine (tokens, LN)", "centered cosine gap"),
        ("class_gap", "meanpool", "D  Same − different class cosine (pooled)", "centered cosine gap"),
    ]
    _grid(df, reps, panels, labelled, out / "fig3_semantic_structure.png", "Where does class structure appear?")

    panels = [
        ("frac_high_norm_tokens", "tokens", "A  High-norm tokens (norm > 5× median)", "fraction of tokens"),
        ("top1pct_var_share", "tokens", "B  Variance in top 1% of dims (raw tokens)", "share of variance"),
        ("within_img_tok_cos", T, "C  Token homogeneity within an image (LN)", "mean token-token cosine"),
        ("std_all", "tokens", "D  Feature scale (raw tokens)", "std of entries (log)"),
    ]
    _grid(df, reps, panels, allc, out / "fig4_geometry_health.png",
          "Geometry checks that affect MSE/cosine targets", logy={"std_all"})

    panels = [
        ("idef", "tokens", "A  Input-dependent energy (raw tokens)", "E||z-μ||² / E||z||²"),
        ("pdist_rel_nat", "tokens", "B  Spread vs natural (raw tokens)", "mean pairwise dist / natural"),
        ("knn1_acc", "tokens", "C  1-NN class accuracy (raw tokens)", "accuracy (chance 0.1)"),
        ("cos_raw_mean", "tokens", "D  Raw pairwise cosine (raw tokens)", "mean cosine"),
    ]
    _grid(df, reps, panels, allc, out / "fig6_raw_tokens.png",
          "Raw residual-stream tokens: L6–L11 geometry is dominated by a few high-norm tokens")
    _hist(out, conds)


def _grid(df, reps, panels, conds, path, suptitle, logy=()):
    ncol = 2
    nrow = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.3 * nrow), constrained_layout=True)
    for ax, (metric, view, title, ylabel) in zip(axes.flat, panels):
        _lines(ax, df, metric, view, conds, pooler_view=view in ("meanpool", "pooled"))
        _style(ax, reps, title, ylabel)
        if metric in logy:
            ax.set_yscale("log")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(l), frameon=False)
    fig.suptitle(suptitle, color=INK, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _hist(out, conds):
    f = out / "cosine_samples.npz"
    if not f.exists():
        return
    z = np.load(f)
    keys = list(z.keys())
    reps = list(dict.fromkeys(k.split("|")[1] for k in keys))
    show = [c for c in ["natural", "mix_t0.5", "uniform", "pink"] if c in conds]
    fig, axes = plt.subplots(1, len(reps), figsize=(2.3 * len(reps), 2.8), sharey=False, constrained_layout=True)
    for ax, r in zip(np.atleast_1d(axes), reps):
        for c in show:
            k = [k for k in keys if k.startswith(f"{c}|{r}|")]
            if k:
                ax.hist(z[k[0]], bins=60, histtype="step", lw=2, color=COLORS[c], label=LABELS[c], density=True)
        ax.set_title(r, loc="left", color=INK)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_xlabel("pairwise raw cosine")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(l), frameon=False)
    fig.suptitle("Pairwise raw cosine distributions (raw token view; pooler = SigLIP embedding)", color=INK, fontsize=11)
    fig.savefig(out / "fig5_cosine_histograms.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_all(sys.argv[1])
