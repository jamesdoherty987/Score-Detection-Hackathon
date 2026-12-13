#!/usr/bin/env python3
"""Back-compat: runs samples/demo_goal (same as `python tools/run_demo.py goal`)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_RUN_DEMO = ROOT / "tools" / "run_demo.py"


def main() -> int:
    if len(sys.argv) == 1:
        sys.argv.append("demo_goal")
    sys.argv[0] = str(_RUN_DEMO)
    spec = importlib.util.spec_from_file_location("hawkeye_run_demo", _RUN_DEMO)
    if spec is None or spec.loader is None:
        print(f"ERROR: cannot load {_RUN_DEMO}", file=sys.stderr)
        return 1
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
