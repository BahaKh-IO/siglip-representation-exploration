"""Representation diversity metrics. Definitions (N images, vector per image z_i in R^D):

image-level, computed on Z (N x D); D = 256*768 for the token view (flattened), 768 for pooled views
  cos_raw_*          off-diagonal pairwise cosine of raw vectors (the baseline's eval metric geometry)
  idef               input-dependent energy fraction E||z - mu||^2 / E||z||^2, mu = condition mean.
                     Equals MSE(mean predictor) / MSE(zero predictor) in-sample: 0 means every input gives the same output.
  mse_zero           E||z||^2 / D  (zero-predictor MSE, comparable to the baseline's per-element MSE)
  mse_mean_2fold     MSE of the mean predictor fitted on one half and scored on the other (no in-sample optimism)
  cos_mean_2fold     cosine of that mean predictor
  erank_img          Roy & Vetterli (2007) effective rank exp(H(p)), p = normalized singular values of the centered Z
  pr_img             participation ratio (sum lambda)^2 / sum lambda^2 of the centered covariance spectrum
  pdist_mean         mean pairwise Euclidean distance
  std_all            std of all entries (the baseline's scale statistic)
  top1pct_var_share  share of centered variance held by the top 1% of the 768 feature dims (outlier-dimension check)
token-level only, on T (N x 256 x 768)
  erank_tok, pr_tok  spectrum of the 768x768 covariance of tokens after subtracting the per-position mean over images
                     (removes the input-independent positional component; measures input-driven feature directions)
  within_img_tok_cos mean pairwise cosine between the 256 raw tokens of the same image (spatial homogeneity)
relative to the natural-image reference at the same representation
  pdist_rel_nat      pdist_mean / natural pdist_mean
  centroid_offset    ||mu - mu_nat|| / rms_spread_nat, rms_spread_nat = sqrt(E||z_nat - mu_nat||^2)
paired (noisy version of the SAME natural image)
  paired_cos         cos(z_t - mu_nat, z_0 - mu_nat): how much of the image-specific deviation survives
  paired_rel_dist    ||z_t - z_0|| / rms_spread_nat
  paired_retrieval   top-1 accuracy of retrieving the source image among the N natural images (centered cosine)
labelled (natural and noisy-natural)
  knn1_acc           leave-one-out 1-NN class accuracy, cosine on own-mean-centered vectors
  class_gap          mean centered cosine of same-class pairs minus different-class pairs
"""
import math

import torch


def _spectrum_stats(eig):
    lam = eig.clamp_min(0).double()
    s = lam.sqrt()
    p = s / s.sum()
    p = p[p > 0]
    erank = math.exp(-(p * p.log()).sum().item())
    pr = (lam.sum() ** 2 / (lam ** 2).sum()).item()
    return erank, pr


def _offdiag(m):
    n = m.shape[0]
    return m[~torch.eye(n, dtype=torch.bool)]


def _chunks(n, c=64):
    return [slice(i, min(i + c, n)) for i in range(0, n, c)]


def image_level(Z, labels=None, nat=None, paired=False, keep_cos=False):
    """Memory-lean: centered / difference matrices are never materialized; everything goes through Gram identities.
    float64 throughout (float32 Gram noise inflates small eigenvalues and biases erank upward)."""
    Z = Z.double()
    N, D = Z.shape
    G = Z @ Z.T
    nrm = G.diag().clamp_min(1e-12).sqrt()
    cos = _offdiag(G / nrm[:, None] / nrm[None, :])
    mu = Z.mean(0)
    r, mm = Z @ mu, mu @ mu
    Gc = G - r[:, None] - r[None, :] + mm
    within = Gc.trace().item() / N
    total = G.trace().item() / N
    erank, pr = _spectrum_stats(torch.linalg.eigvalsh(Gc))
    sq = Gc.diag()
    d2 = (sq[:, None] + sq[None, :] - 2 * Gc).clamp_min(0)
    pdist = _offdiag(d2).sqrt().mean().item()
    var_dim = sum((Z[s] - mu).pow(2).sum(0) for s in _chunks(N)) / N
    if D > 768:
        var_dim = var_dim.view(-1, 768).sum(0)
    k = math.ceil(0.01 * 768)
    mean_all = Z.mean().item()
    out = {
        "cos_raw_mean": cos.mean().item(),
        "cos_raw_p05": cos.quantile(0.05).item() if cos.numel() < 2 ** 24 else float("nan"),
        "cos_raw_p95": cos.quantile(0.95).item() if cos.numel() < 2 ** 24 else float("nan"),
        "idef": within / total,
        "mse_zero": total / D,
        "erank_img": erank,
        "pr_img": pr,
        "pdist_mean": pdist,
        "rms_spread": math.sqrt(within),
        "std_all": math.sqrt(max(total / D - mean_all ** 2, 0) * N * D / (N * D - 1)),
        "top1pct_var_share": (var_dim.sort(descending=True).values[:k].sum() / var_dim.sum()).item(),
    }
    gd = G.diag()
    mse, cs = [], []
    for fit, ev in [(slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2))]:
        m = Z[fit].mean(0)
        zm = Z[ev] @ m
        mse.append(((gd[ev] - 2 * zm + m @ m).sum() / (gd[ev].numel() * D)).item())
        cs.append((zm / (gd[ev].sqrt() * m.norm())).mean().item())
    out["mse_mean_2fold"] = sum(mse) / 2
    out["cos_mean_2fold"] = sum(cs) / 2

    if labels is not None:
        cn = Gc / sq.clamp_min(1e-12).sqrt()[:, None] / sq.clamp_min(1e-12).sqrt()[None, :]
        y = torch.as_tensor(labels)
        same = (y[:, None] == y[None, :]) & ~torch.eye(N, dtype=torch.bool)
        diff = y[:, None] != y[None, :]
        out["class_gap"] = (cn[same].mean() - cn[diff].mean()).item()
        cn.fill_diagonal_(-float("inf"))
        out["knn1_acc"] = (y[cn.argmax(1)] == y).float().mean().item()

    if nat is not None:
        mu0 = nat["mu"].double()
        out["pdist_rel_nat"] = pdist / nat["pdist_mean"]
        out["centroid_offset"] = ((mu - mu0).norm() / nat["rms_spread"]).item()
        if paired:
            Z0 = nat["Z"]
            cross = torch.empty(N, N, dtype=torch.float64)
            n0, z0m = torch.empty(N, dtype=torch.float64), torch.empty(N, dtype=torch.float64)
            for s in _chunks(N):
                z0 = Z0[s].double()
                cross[:, s] = Z @ z0.T
                n0[s] = z0.pow(2).sum(1)
                z0m[s] = z0 @ mu0
            zm0, m0m0 = Z @ mu0, mu0 @ mu0
            yy0 = cross - zm0[:, None] - z0m[None, :] + m0m0
            ny = (gd - 2 * zm0 + m0m0).clamp_min(1e-12).sqrt()
            ny0 = (n0 - 2 * z0m + m0m0).clamp_min(1e-12).sqrt()
            cn = yy0 / ny[:, None] / ny0[None, :]
            out["paired_cos"] = cn.diag().mean().item()
            out["paired_rel_dist"] = ((gd + n0 - 2 * cross.diag()).clamp_min(0).sqrt().mean() / nat["rms_spread"]).item()
            out["paired_retrieval"] = (cn.argmax(1) == torch.arange(N)).float().mean().item()
    ref = {"Z": Z.half(), "mu": mu.float(), "rms_spread": math.sqrt(within), "pdist_mean": pdist}
    return out, ref, (cos.float() if keep_cos else None)


def token_level(T):
    N, P, D = T.shape
    pm = sum(T[s].double().sum(0) for s in _chunks(N, 32)) / N
    cov = torch.zeros(D, D, dtype=torch.float64)
    within = 0.0
    for s in _chunks(N, 32):
        tc = (T[s].double() - pm).reshape(-1, D)
        cov += tc.T @ tc
        tn = torch.nn.functional.normalize(T[s].float(), dim=2)
        within += ((tn.sum(1).pow(2).sum(1) - P) / (P * (P - 1))).sum().item()
    erank, pr = _spectrum_stats(torch.linalg.eigvalsh(cov / (N * P)))
    return {"erank_tok": erank, "pr_tok": pr, "within_img_tok_cos": within / N}
