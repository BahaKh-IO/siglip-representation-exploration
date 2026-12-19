# SigLIP representation exploration

Can a randomly initialized ViT-S learn SigLIP's representations from inputs that are not natural images?
Background, history and plan: the research handoff. Critical review: `reports/01_handoff_review.md`.

## Status
| Phase | State |
|---|---|
| 0 Baseline reconstruction | scripts rebuilt and smoke-tested (DDP + exact resume, CPU/gloo); **not retrained** (needs GPU) |
| 1 Layer-wise teacher analysis | `src/analysis/hidden_state_analysis.py`; results in `experiments/phase1_layer_analysis/`, summary in `reports/02_phase1_results.md` |
| 2–5 | not started, waiting for the Phase 1 decision |

## Setup
```bash
python -m venv .venv && . .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 transformers==5.20.2 timm==1.0.30 numpy pandas matplotlib pyyaml safetensors
python scripts/download_teacher.py            # -> teachers/siglip-base-patch16-256 (+ SOURCE.json with revision)
mkdir -p data && curl -L https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz | tar -xz -C data
```

## Run
```bash
python -m tests.test_metrics                                              # metric sanity checks
python -m src.analysis.hidden_state_analysis --config configs/phase1_analysis.yaml
python -m src.analysis.plot_phase1 experiments/phase1_layer_analysis      # re-plot only
torchrun --nproc_per_node=2 -m src.training.train_baseline --config configs/baseline.yaml   # GPU
python -m src.evaluation.evaluate --config configs/eval_baseline.yaml
```
Every run writes `config.yaml` and `run_metadata.json` (library versions, devices, argv) next to its outputs.

## Teacher representations (verified in transformers 5.20.2)
| name | definition | shape |
|---|---|---|
| `emb` | `hidden_states[0]`: patch conv + position embedding | (B, 256, 768) |
| `L1..L12` | `hidden_states[i]`: residual stream after block i, **pre** final LayerNorm | (B, 256, 768) |
| `final_ln` | `last_hidden_state` = `post_layernorm(L12)`: the **baseline target** | (B, 256, 768) |
| `pooler` | `pooler_output`: attention-pooling head on `final_ln`; SigLIP's image embedding | (B, 768) |
| `*/meanpool` | mean over tokens. Our construct, not a SigLIP output | (B, 768) |

Preprocessing: squash-resize to 256×256, `[0,1]`, Normalize(0.5, 0.5) → `[-1, 1]`. The baseline used bilinear
resizing; the SigLIP processor uses bicubic (difference measured in `preprocessing_check.json`).

## Layout
`configs/` run configs · `src/models` teacher/student · `src/data` Imagenette, noise generators ·
`src/analysis` Phase 1 metrics, driver, plots · `src/training` baseline trainer · `src/evaluation` baseline eval ·
`tests/` metric checks · `experiments/` run outputs · `reports/` write-ups.
