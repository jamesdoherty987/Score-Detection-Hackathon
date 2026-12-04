#!/usr/bin/env python3
"""Technique test: goal-plane overlay / click calibration (offline or live)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hawkeye.stereo_plane_calib import main

if __name__ == "__main__":
    raise SystemExit(main())
