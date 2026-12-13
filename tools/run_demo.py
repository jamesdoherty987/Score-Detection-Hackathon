#!/usr/bin/env python3
"""
Run Hawkeye on a bundled demo under samples/demo_*/.

  python tools/run_demo.py                 # first demo (demo_goal)
  python tools/run_demo.py goal_2          # samples/demo_goal_2
  python tools/run_demo.py demo_no_cross   # full folder name
  python tools/run_demo.py --list

Or Start → Demo clip (picker when several exist).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hawkeye.demo_clip import get_demo, list_demos
from hawkeye.live import main as hawkeye_main


def _argv_without_shell_comment() -> list[str]:
    """Drop tokens after '#' — e.g. copy-paste `no_goal  # NO GOAL` without a real shell."""
    argv = list(sys.argv[1:])
    if "#" in argv:
        argv = argv[: argv.index("#")]
    return argv


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a bundled Hawkeye demo clip")
    parser.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Demo folder name or short id (goal, goal_2, no_goal)",
    )
    parser.add_argument("--list", action="store_true", help="List available demos")
    args = parser.parse_args(_argv_without_shell_comment())

    demos = list_demos()
    if args.list or (args.name is None and not demos):
        if not demos:
            print("No demos found under samples/demo_*/", file=sys.stderr)
            return 1
        print("Bundled demos:")
        for d in demos:
            print(f"  {d.label()}")
            print(f"    {d.left}")
            print(f"    {d.right}")
        if args.list:
            return 0

    demo = get_demo(args.name)
    if demo is None:
        print(f"ERROR: demo not found: {args.name!r}", file=sys.stderr)
        print("  Try: python tools/run_demo.py --list", file=sys.stderr)
        return 1

    print(f"Demo: {demo.label()}")
    print(f"  L = {demo.left}")
    print(f"  R = {demo.right}")
    sys.argv = [
        str(ROOT / "hawkeye.py"),
        "--video-left",
        str(demo.left),
        "--video-right",
        str(demo.right),
    ]
    return int(hawkeye_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
