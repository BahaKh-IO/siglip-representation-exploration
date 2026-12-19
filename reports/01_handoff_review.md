# 01 — Critical review of the research handoff

Status labels used below: **[verified]** = checked by running code or reading source in this environment;
**[read]** = read in a primary source; **[assumed]** / **[hypothesis]** = not checked.

## 1. Inconsistencies, missing details, likely wrong assumptions

1. **The baseline did not distill the "final semantic representation".** [verified, transformers 5.20.2 source + run]
   `last_hidden_state` = `post_layernorm(hidden_states[12])`, i.e. 256 LayerNorm-ed patch tokens. SigLIP's image
   embedding is `pooler_output`, produced by a separate attention-pooling head (learned probe → MHA → LN → MLP).
   The mentor's explanation ("different noise → similar semantic outputs") is about the pooled embedding; the
   baseline target was the token grid. Phase 1 measures both.
2. **`hidden_states[-1] != last_hidden_state`.** [verified] `hidden_states` has 13 entries (embeddings + 12 blocks),
   all pre-final-LN residual stream. Taking `hidden_states[-1]` as "the final layer" silently changes the target.
   Intermediate targets are un-normalized and their scale grows with depth, so an MSE loss on them is not comparable
   across layers without a normalization decision.
3. **Preprocessing mismatch.** [verified] The official processor (`preprocessor_config.json`, revision `b078df89`)
   resizes with **bicubic** (`resample: 3`); the baseline used torchvision's default **bilinear**. Mean/std 0.5 and
   256×256 squash-resize match. The effect on teacher outputs is measured in `preprocessing_check.json`.
4. **The reported noise numbers have no untrained reference.** "Noise MSE 1.17 → 0.88" vs "training loss 2.5 → 0.87":
   1.17 is presumably the step-500 checkpoint, not the untrained student. [assumed]
5. **Missing control: a constant predictor on noise.** If `T(noise)` is nearly input-independent, a constant (mean
   noise target) already gets low MSE and high cosine. Without that number, "the student learned to imitate SigLIP on
   noise" is not established. Phase 1 computes it (`mse_mean_2fold`, `cos_mean_2fold` for `uniform`/`final_ln`).
6. **The natural "mean baseline" may have been an oracle** (mean computed on the evaluation images). The new
   evaluation fits the mean on a separate train-split set and reports the oracle separately.
7. **The student is worse than predicting zero on natural images** (MSE ≈ 5.8–6.0 vs 5.25). It is not just
   uninformative: its outputs point in wrong directions with non-trivial scale. The std ratio was not reported.
8. **Unrecorded training details**: seed, LR schedule, AMP, gradient clipping, and **per-rank noise seeding**. If both
   DDP ranks used the same seed, each step had 32 unique images, not 64. Reconstruction choices are listed in
   `configs/baseline.yaml` as "assumed".
9. **"Effective rank" was undefined.** Now defined in `src/analysis/representation_metrics.py`: Roy & Vetterli (2007)
   entropy rank and participation ratio, on an explicitly stated matrix, at a fixed N (the image-level rank is bounded by N−1).
10. **"Pooled representations where applicable"**: SigLIP has a pooled output only at the end. Mean-pooling an
    intermediate layer is our construct, labelled `meanpool` everywhere and never called a SigLIP output.
11. **Compute.** [verified] This container has no GPU (4 CPU threads, 15 GB RAM). Phase 1 is feasible here
    (~0.12 s per teacher forward). Re-running the 5,000-step baseline is not: 320k teacher forwards ≈ 11 h for the
    teacher alone, before the student's forward and backward passes. Training scripts are device-agnostic and are meant to run on Kaggle or another GPU.
12. **Hidden confound in Phases 3–5.** Approaches 2 and 3 seed from natural images, so they are no longer data-free.
    The "natural-image control" must use **the same seed images, the same augmentation and the same teacher-call
    budget**; otherwise a gain may come from the natural seeds, not from the optimization.
13. **Finite vs infinite data.** The baseline saw 320k fresh noise images. An optimized input costs K teacher
    forward+backward passes, so the generated set will be finite and reused. Budgets should be compared in
    teacher calls, not student steps.
14. **The 6–9 day estimate** assumes GPU access. It does not cover the cost of Phase 3 optimization.

## 2. Assessment of the three directions

### Two competing explanations of the baseline failure [hypothesis]
- **H1, output collapse**: SigLIP maps white noise to nearly the same output, so there is little signal to learn.
- **H2, covariate shift**: the student learns T on the support of white noise; nothing constrains it on natural
  images, which occupy a tiny, low-frequency region of input space.

These predict different things. Under H1, layers with diverse noise responses should transfer. Under H2, even
diverse noise responses fail to transfer, and inputs closer to natural statistics (pink noise, noisy natural images)
matter more than depth. Phase 1 measures what H1 needs (diversity per layer). Only Phase 2 can test H2.

### Mentor approach 1: intermediate-layer distillation
- Sound as a diagnostic. Weak as a method on its own: it only addresses H1.
- The embedding layer is exactly affine (patch conv + position table), so it is identifiable from white noise by
  plain linear regression. "Early layers transfer" is therefore near-guaranteed and uninformative. The useful
  quantity is **the depth at which transfer breaks**.
- A 12-block student matching teacher layer *l* at its output is an architecture mismatch (12 student blocks
  emulate *l* teacher blocks). Layer-to-layer hints (FitNets-style) are an alternative. Decide after Phase 1.

### Mentor approach 2: optimized perturbations between natural images
- **Reachability is probably easy, which is the problem.** Sabour et al. (ICLR 2016) [read] showed that
  imperceptible perturbations can make an image's *internal* representation match another image's. Expect
  interpolation targets to be reachable with small, adversarial-looking perturbations. The scientific question
  then becomes "do such inputs help the student generalize?", not "are targets reachable?".
- **Training labels should be T(x′), not z_α.** The interpolation target is only a steering device. The teacher's
  actual output on the found input is always a valid label. This removes the "unreachable target" risk for
  training, though not for the reachability analysis.
- **Token-level interpolation is ill-posed.** Interpolating two token grids mixes position-specific content
  (patch 17 of image A with patch 17 of image B), so the target may correspond to no image. Pooled interpolation
  is better defined. SigLIP embeddings are compared after L2 normalization, so use slerp or cosine geometry rather
  than raw MSE.
- **Cheap baseline that must be beaten: input-space mixup** with function matching (Beyer et al., CVPR 2022) [read].
  It produces inputs "between" A and B with no optimization at all.

### Our extension: adaptive, coverage-aware exploration
Overlapping prior work [read unless noted]:
- **Zero-Shot KD / Data Impressions** (Nayak et al., ICML 2019): samples targets in the teacher's output space
  (Dirichlet) and optimizes inputs to match them. Structurally this is mentor approach 2 with a different target sampler.
- **Contrastive Model Inversion** (Fang et al., IJCAI 2021): an explicit diversity loss among synthesized samples.
  Closest to our `L_div`.
- **Adaptive DeepInversion** (Yin et al., CVPR 2020): steers synthesis toward student–teacher disagreement.
  DeepInversion's image prior uses BatchNorm statistics, which a LayerNorm ViT like SigLIP does not have.
- **TensorFuzz** (Odena et al., ICML 2019) and **DeepXplore** (Pei et al., 2017): coverage-guided input generation
  in activation space. "Coverage-aware" is their term.
- **Jacobian-based dataset augmentation** (Papernot et al., 2017): perturbs seed inputs along model gradients to
  build a substitute's training set (model extraction).
- **Core-set active learning** (Sener & Savarese, 2018) [not verified this session]: k-center coverage in representation space.
- **Learning to See by Looking at Noise** (Baradad et al., NeurIPS 2021): the structure and diversity of the noise
  determine its usefulness. Directly relevant to H2.

What might remain new: dense token-level distillation of a contrastive vision-language encoder, and allocating
optimization budget by reachability or distortion feedback. Both are weak claims until a targeted search on
data-free distillation of ViT/CLIP/SigLIP encoders, which has **not** been done yet.

Design criticisms:
- "Coverage" measured in the same teacher space we optimize in is circular. The decisive metric stays student
  generalization on held-out natural images.
- The strongest adaptive signal is probably **student–teacher disagreement** (ADI / active learning), not coverage.
  That should be the baseline the extension beats.
- Adapting only α is a 1-D search with low leverage. Choosing which seed pairs and directions to explore matters more.

## 3. Main methodological risks
- **Geometry.** Raw-token MSE can be dominated by a few outlier dimensions or high-norm tokens. Raw cosine between
  any two inputs is inflated by a shared mean component (position embeddings, constant offsets). Phase 1 reports
  centered and raw metrics plus a top-1%-dimension variance share.
- **Pooled vs token.** These are different targets. Approach 2 targets should be pooled (well-defined geometry).
  The student is still trained on tokens.
- **Input constraints.** Keep inputs in [−1, 1] by parameterization or projected gradients, not post-hoc clipping.
  Report L2 and L∞ distortion. LPIPS needs another weight download.
- **Evaluation leakage.** Imagenette has no test split. Proposal: fix now a split of `val` into `val_dev`
  (hyper-parameters, early stopping) and `val_test` (final numbers only). Take all seeds, Phase 1 statistics and
  mean-predictor fits from `train`. Phase 1 already uses `train` only. All 10 classes are shared between seeds and
  evaluation, so consider one out-of-distribution evaluation set later.

## Sources
- [Sabour et al., Adversarial Manipulation of Deep Representations, ICLR 2016](https://arxiv.org/abs/1511.05122)
- [Nayak et al., Zero-Shot Knowledge Distillation in Deep Networks, ICML 2019](https://arxiv.org/abs/1905.08114)
- [Fang et al., Contrastive Model Inversion for Data-Free KD, IJCAI 2021](https://arxiv.org/abs/2105.08584)
- [Yin et al., Dreaming to Distill (DeepInversion), CVPR 2020](https://arxiv.org/abs/1912.08795)
- [Baradad et al., Learning to See by Looking at Noise, NeurIPS 2021](https://arxiv.org/abs/2106.05963)
- [Beyer et al., Knowledge distillation: A good teacher is patient and consistent, CVPR 2022](https://arxiv.org/abs/2106.05237)
- [Odena et al., TensorFuzz, ICML 2019](https://proceedings.mlr.press/v97/odena19a.html)
- [Papernot et al., Practical Black-Box Attacks against Machine Learning](https://arxiv.org/abs/1602.02697)
