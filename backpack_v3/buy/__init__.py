"""Shop-buying AI package for Backpack Battles (v3, 1.1.10, zero-hardcoding)."""
from pathlib import Path
from backpack_v3 import OUTPUT_V3_DIR, ROOT

BUY_OUT_DIR = OUTPUT_V3_DIR / "buy"
LADDER_DIR = BUY_OUT_DIR / "ladder_opponents"
BUY_CKPT_DIR = BUY_OUT_DIR / "checkpoints"

RANK_TIERS = (
    ("bronze", 0.0, 50.0),
    ("silver", 50.0, 120.0),
    ("gold", 120.0, 200.0),
    ("platinum", 200.0, 300.0),
    ("diamond", 300.0, 400.0),
    ("master_plus", 400.0, 1e9),
)
