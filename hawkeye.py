#!/usr/bin/env python3
"""
Hawkeye — main entry point.

  python hawkeye.py
  python hawkeye.py --list
  python -m hawkeye
"""

from __future__ import annotations

from hawkeye.live import main

if __name__ == "__main__":
    raise SystemExit(main())
