"""Frozen SigLIP vision teacher and named representation extraction.

Verified in transformers 5.20.2 (src/models/siglip/modeling_siglip.py):
  hidden_states[0]   = patch embedding + learned position embedding (no CLS token)
  hidden_states[i]   = residual-stream output of encoder block i (i = 1..12), BEFORE post_layernorm
  last_hidden_state  = post_layernorm(hidden_states[12])   <- the baseline distillation target
  pooler_output      = MAP head(last_hidden_state): learned probe -> MHA -> LN -> MLP residual.
                       This is SigLIP's image embedding (there is no extra projection in the vision tower).
"""
import torch
from transformers import SiglipVisionConfig, SiglipVisionModel

SIGLIP_ID = "google/siglip-base-patch16-256"


def load_teacher(path=SIGLIP_ID, device="cpu", random_init=False):
    if random_init:
        cfg = SiglipVisionConfig(image_size=256, patch_size=16, hidden_size=768, intermediate_size=3072,
                                 num_hidden_layers=12, num_attention_heads=12)
        model = SiglipVisionModel(cfg)
    else:
        model, info = SiglipVisionModel.from_pretrained(path, dtype=torch.float32, output_loading_info=True)
        assert not info["missing_keys"] and not info["mismatched_keys"], info  # text-tower keys are expected extras
    model.eval().requires_grad_(False)
    return model.to(device)


def representation_names(num_layers=12):
    return ["emb"] + [f"L{i}" for i in range(1, num_layers + 1)] + ["final_ln"]


@torch.no_grad()
def extract(model, x):
    """Return {name: tensor}. Token reps are (B, 256, 768); 'pooler' is (B, 768)."""
    out = model(pixel_values=x, output_hidden_states=True)
    hs = out.hidden_states
    assert len(hs) == model.config.num_hidden_layers + 1
    reps = {"emb": hs[0]}
    for i in range(1, len(hs)):
        reps[f"L{i}"] = hs[i]
    reps["final_ln"] = out.last_hidden_state
    reps["pooler"] = out.pooler_output
    return reps
