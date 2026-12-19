# 02 — Phase 1: layer-wise diversity of SigLIP representations

Run: `experiments/phase1_layer_analysis/` (config, metadata, `metrics.csv`, figures). Teacher
`google/siglip-base-patch16-256` @ `b078df89`, fp32, frozen. 500 **train-split** Imagenette images (50/class,
seed 0), bilinear preprocessing as in the baseline. Conditions: natural; noisy-natural `x_t = (1−t)x + t·u`,
t ∈ {0.1, 0.25, 0.5, 0.75}; uniform U(−1,1) noise (the baseline input); pink 1/f noise (added). Single seed, N = 500.

Views: `tokens` (raw residual stream), `tokens_ln` (each token LayerNorm-ed without affine; the main token view,
see M1), `meanpool` (our construct), `pooled` = SigLIP `pooler_output`. Metric definitions: `src/analysis/representation_metrics.py`.

## Measured

**M0. The reconstruction reproduces the original pipeline.** On natural `final_ln` tokens: zero-predictor MSE 5.269,
mean-predictor MSE 4.338, mean-predictor cosine 0.421. Handoff (graph readings): ≈5.25, ≈4.3, ≈0.42.

**M1. L6–L11 contain high-norm artifact tokens.** About 1.5–2.2 % of tokens (~4–5 per image) have norm > 5× the
median (≈180–250 vs ≈8–26), for natural images and noise alike. They are absent at L1–L5, nearly gone at L12, and
removed by the final LayerNorm (fig 4A). At L6–L9 the top 1 % of dimensions carry 65–84 % of raw-token variance (fig 4B).
Raw-token geometry at those depths mostly reflects where these tokens are. Raw-token 1-NN class accuracy at L6 is
0.24, against 0.80 for the same layer in the LN view and 0.83 mean-pooled. → Raw residual-stream MSE is not a usable target at L6–L11.

**M2. Pooled representations of noise collapse at the first block, not at the end.** Input-dependent energy
(1 = all energy input-dependent, 0 = constant output), uniform noise:

| | emb | L1 | L3 | L6 | L9 | L12 | final_ln | pooler |
|---|---|---|---|---|---|---|---|---|
| natural, pooled | 0.16 | 0.11 | 0.18 | 0.23 | 0.33 | 0.29 | 0.45 | 0.51 |
| uniform, pooled | 0.032 | 0.004 | 0.005 | 0.013 | 0.009 | 0.003 | 0.008 | 0.008 |
| natural, tokens_ln | 0.39 | 0.46 | 0.55 | 0.74 | 0.82 | 0.70 | 0.82 | – |
| uniform, tokens_ln | 0.80 | 0.36 | 0.34 | 0.41 | 0.37 | 0.20 | 0.38 | – |

The SigLIP embedding of uniform noise is 99.2 % constant: a mean predictor reaches cosine **0.996**. Noise pooled
spread is 14–29 % of the natural spread at every depth from L1 on, and the noise centroid sits 1.2–5.2 natural
spreads away from the natural one (fig 1B, 1D).

**M3. At token level, noise is NOT collapsed, and the level is flat with depth.** In the LN view, noise keeps
0.34–0.45 input-dependent energy from L1 to final_ln (except a dip at L12: 0.20). Its spread is 0.89× natural at L1,
falling to ≈0.67× at L9–L11 and 0.68× at final_ln. No intermediate layer is clearly more noise-diverse than
final_ln, except the affine `emb` layer (fig 1A, 1C). Token-feature effective rank for noise is ≈520–600 against
≈640–685 for natural from L5 on (fig 1F). The noise centroid is 0.7–1.5 natural spreads from the natural centroid at all depths (fig 1E).

**M4. The baseline's noise target was mostly a constant.** `final_ln` tokens, uniform noise: mean-predictor MSE
**1.289**, cosine **0.785** (fitted and scored on disjoint halves). The handoff's trained student reached ≈0.88 /
≈0.86 (graph readings). Derived from those approximate readings: most of the student's noise cosine is achievable
by a constant, and the student captured roughly (1.289 − 0.88) / 1.289 ≈ 32 % of the input-dependent MSE.

**M4b. Original evaluation protocol** (`experiments/baseline_noise_final_ln/evaluation/`, 1000 val images +
1000 noise, `final_ln` tokens; no checkpoints exist, so only reference predictors are scored):

| predictor | natural MSE | natural cos | noise MSE | noise cos |
|---|---|---|---|---|
| zero | 5.248 | – | 3.358 | – |
| mean of natural targets (fitted on train) | 4.321 | 0.421 | 3.022 | 0.359 |
| mean of natural targets (oracle, eval set) | 4.313 | 0.423 | – | – |
| **mean of noise targets (separate noise set)** | **6.060** | **0.192** | **1.282** | **0.786** |
| untrained student (fresh init) | 5.408 | −0.003 | 3.516 | −0.004 |
| handoff's trained student (graph readings) | ≈5.8–6.0 | ≈0.18 | ≈0.88 | ≈0.86 |

The zero and mean rows reproduce the handoff (≈5.25, ≈4.3 / 0.42). The oracle vs train-fitted mean differs by
only 0.008, so the suspected oracle leak was immaterial. The constant noise-mean predictor scores on natural images
(6.06 / 0.19) almost exactly what the trained student scored. **Hypothesis**: the noise-trained student maps
natural images to roughly its average noise response. Testable on the first retrained checkpoint:
cos(student(natural), noise-mean target).

**M5. Pink (1/f) noise behaves almost like uniform noise** in every metric (e.g. pooler idef 0.014 vs 0.008; LN-token
centroid offset 0.71 vs 0.78 at final_ln). Matching the power spectrum alone does not move noise into the natural region.

**M6. Noisy-natural images (fig 2, fig 3).** With t ≤ 0.25, the source image is still retrievable (LN tokens
≥ 0.99 at L3–final_ln; pooler 0.91) and class structure survives (final_ln 1-NN 0.93). At t = 0.5 both are partial:
retrieval 0.78 at final_ln, 0.87 at L5, 0.17 at the pooler; 1-NN 0.71. At t = 0.75 both are gone: retrieval
≤ 0.03 beyond `emb`, pooler idef 0.06. The transition lies between t = 0.5 and t = 0.75.

**M7. Class structure grows smoothly with depth** (natural, LN tokens 1-NN): L1 0.41, L3 0.59, L6 0.80, L9 0.92,
L11 0.97, final_ln 0.98, pooler 0.996.

**M8. Preprocessing matters.** Bilinear vs bicubic resizing changes `final_ln` tokens by 25 % of the natural spread
(cosine 0.977) and the pooler output by 23 % (cosine 0.990), over 100 images. Keep one choice fixed everywhere; the baseline used bilinear.

## Interpretation [hypotheses, not results]
- **H1 (output collapse) is right for the pooled embedding and only partly right for tokens.** The pooled
  collapse is present already after block 1, and partly at the affine `emb` layer. That points to averaging, not
  semantic invariance: i.i.d. noise images share identical global statistics, and what distinguishes them is local
  detail that pooling averages out over 256 patches. This is checkable: it predicts the same collapse for any
  input family that shares global statistics.
- **H2 (covariate shift) is consistent with the token-level data.** The token target had real input dependence
  (M3, M4), yet the student failed on natural images. Noise representations sit in a displaced region (M3 centroid
  offset) and carry no class structure. Phase 1 cannot separate H1 from H2 for tokens; a Phase 2 depth sweep can.
- **For approach 1:** the premise "intermediate layers preserve diversity that is lost at the end" holds at most
  weakly for tokens and not at all for pooled features. Expect small gains. The main value is diagnostic (where transfer breaks).
- **For approach 2:** the teacher still "sees" the source image for t ≤ 0.5, and M8 shows the token outputs are
  sensitive to small input changes. Expect interpolation targets to be reachable with small perturbations, which is the adversarial risk.

## Proposed decisions (for discussion; nothing below has been started)
1. **Phase 2 targets**: L3, L6 and L9 in the `tokens_ln` form, plus `final_ln` raw (the baseline target).
   - L3 is the last block before the artifact tokens, with high noise spread and weak semantics.
   - L6 is mid-depth (1-NN 0.80).
   - L9 is semantic (1-NN 0.92) while still below the final LayerNorm.
   - Optional **positive control**: `emb`. It is affine, so a noise-trained student should transfer almost
     perfectly; if it doesn't, the training pipeline is broken.
2. **Normalization**: per-token LayerNorm (no affine) on intermediate targets, because of M1. Report cosine as well as MSE.
3. **No pooled targets for noise distillation** (M2: nothing to learn). Use the SigLIP pooler, in cosine/slerp
   geometry, as the **steering space** for approach 2, and train the student on the teacher's token output T(x′) for each found input.
4. **Input regime for approach 2 seeds**: perturbation budgets calibrated against the t = 0.25–0.5 mixtures (M6).
5. **Add a cheap contrast to Phase 2**: the same targets with t = 0.5 noisy-natural inputs. This separates
   "what the target is" (H1) from "where the inputs are" (H2).

## Limitations
- One seed, N = 500, one image set. No confidence intervals yet; differences < ~0.02 should not be interpreted.
- `erank_img` on token views is saturated near N − 1 (≈486/499), so it is uninformative there; use `erank_tok`.
- One noise model for corruption (convex mixture with uniform noise); additive Gaussian noise was not tested.
- The LN view is our choice of normalization; another (e.g. per-dimension standardization) could change mid-layer numbers.
- The baseline-student numbers used in M4 are approximate graph readings from the handoff; the checkpoints are lost.
