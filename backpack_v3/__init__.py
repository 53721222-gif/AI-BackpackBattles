"""Zero-hardcoding universal Board Arrangement AI (v3) built on v0.7.6 (1.1.10) native simulator."""
from __future__ import annotations

from pathlib import Path

ROWS = 7
COLS = 9
ROTATIONS = (0, 90, 180, 270)
STAR_COLORS = (0, 1, 2, 3, 8)
STAR_COLOR_TO_IDX = {c: i for i, c in enumerate(STAR_COLORS)}
FULL_BOARD_MASK = (1 << (ROWS * COLS)) - 1

ROOT = Path(__file__).resolve().parents[1]
NATIVE_RUNTIME_DIR = ROOT / "dist" / "native_1_1_10"
OUTPUT_V3_DIR = ROOT / "output" / "backpack_v3"
