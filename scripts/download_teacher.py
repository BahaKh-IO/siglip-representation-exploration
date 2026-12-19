"""Download google/siglip-base-patch16-256 (vision tower is loaded from the full checkpoint) and record its revision.

  python scripts/download_teacher.py [--out teachers/siglip-base-patch16-256]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

from src.common import resolve  # noqa: E402
from src.models.teacher import SIGLIP_ID  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="teachers/siglip-base-patch16-256")
out = resolve(ap.parse_args().out)
sha = HfApi().model_info(SIGLIP_ID).sha
snapshot_download(SIGLIP_ID, revision=sha, local_dir=out,
                  allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
with open(out / "SOURCE.json", "w") as f:
    json.dump({"repo_id": SIGLIP_ID, "revision": sha}, f, indent=2)
print(json.dumps({"repo_id": SIGLIP_ID, "revision": sha}), "->", out)
print((out / "preprocessor_config.json").read_text())
