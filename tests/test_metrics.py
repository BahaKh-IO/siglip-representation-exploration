"""Toy inputs with known answers for every Phase 1 metric:  python -m tests.test_metrics"""
import torch

from src.analysis.representation_metrics import _spectrum_stats, image_level, token_level


def main():
    torch.manual_seed(0)
    N, D = 200, 768
    c = torch.randn(D)
    m, _, _ = image_level(c + 1e-3 * torch.randn(N, D))
    assert m["idef"] < 1e-5 and m["cos_raw_mean"] > 0.9999, m
    m, _, _ = image_level(torch.randn(N, D))
    assert abs(m["idef"] - 1) < 0.02 and abs(m["mse_mean_2fold"] - (1 + 2 / N)) < 0.02, m
    k = 5
    B = torch.linalg.qr(torch.randn(D, k))[0]
    m, _, _ = image_level(torch.randn(N, k) @ B.T * 3)
    assert m["erank_img"] <= k + 1e-6 and abs(m["pr_img"] - k) < 1.0, m
    e, p = _spectrum_stats(torch.ones(4))
    assert abs(e - 4) < 1e-9 and abs(p - 4) < 1e-9
    y = torch.arange(N) % 10
    Z = (torch.randn(10, D) * 5)[y] + torch.randn(N, D)
    m, ref, _ = image_level(Z, labels=y.tolist())
    assert m["knn1_acc"] == 1 and m["class_gap"] > 0.5, m
    m, _, _ = image_level(Z.clone(), labels=y.tolist(), nat=ref, paired=True)
    assert abs(m["paired_cos"] - 1) < 1e-5 and m["paired_retrieval"] == 1 and m["paired_rel_dist"] < 1e-3, m  # reference stored in fp16
    assert abs(m["pdist_rel_nat"] - 1) < 1e-6 and m["centroid_offset"] < 1e-6, m
    m, _, _ = image_level(Z[torch.randperm(N)], nat=ref, paired=True)
    assert m["paired_retrieval"] < 0.1, m
    Z = torch.randn(N, D)
    Z[:, 0] *= 100
    m, _, _ = image_level(Z)
    assert m["top1pct_var_share"] > 0.9, m
    t = token_level(torch.randn(N, 1, D).expand(N, 256, D).contiguous())
    assert abs(t["within_img_tok_cos"] - 1) < 1e-4, t
    t = token_level(torch.randn(1, 256, D) * 10 + torch.randn(N, 256, 8) @ torch.randn(8, D))
    assert t["erank_tok"] <= 8 + 1e-6, t
    print("all metric checks passed")


if __name__ == "__main__":
    main()
