#!/usr/bin/env python3
"""
Minimal USB camera smoke test — no Align, YOLO, share, or LIVE stream.

  # List USB capture nodes only (won't hang on Pi ISP/codec)
  python tools/cam_smoke.py --list

  # Grab one JPEG from a device (SSH-friendly)
  python tools/cam_smoke.py --device 0 --out /tmp/cam0.jpg
  python tools/cam_smoke.py --device /dev/v4l/by-path/…-video-index0 --out /tmp/camL.jpg

  # Open a window (needs a display)
  python tools/cam_smoke.py --device 0 --show
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import cv2


def _linux_usb_capture_links() -> list[tuple[str, str]]:
    root = Path("/dev/v4l/by-path")
    if not root.is_dir():
        return []
    out: list[tuple[str, str]] = []
    for link in sorted(root.iterdir()):
        name = link.name
        if "usb-" not in name.lower():
            continue
        if "video-index0" not in name:
            continue
        try:
            dest = str(link.resolve())
        except OSError:
            continue
        out.append((str(link), dest))
    return out


def cmd_list() -> int:
    print("USB capture links (use these paths):")
    links = _linux_usb_capture_links()
    if not links:
        if platform.system() == "Linux":
            print("  (none) — cams not on the USB bus")
            print("  Check: lsusb | grep -iE 'cam|uvc|arducam'")
            print("         v4l2-ctl --list-devices")
            print("         dmesg | tail -30   # over-current?")
            return 1
        print("  (Linux-only listing; on Windows/mac try --device 0 / 1)")
        return 0
    for link, dest in links:
        print(f"  {link}")
        print(f"    → {dest}")
    print("\nAlso try even indexes: 0 and 2 (metadata is often 1 / 3).")
    return 0


def open_cap(spec: str) -> cv2.VideoCapture:
    if platform.system() == "Linux":
        if spec.isdigit():
            return cv2.VideoCapture(int(spec), cv2.CAP_V4L2)
        return cv2.VideoCapture(spec, cv2.CAP_V4L2)
    if spec.isdigit():
        return cv2.VideoCapture(int(spec))
    return cv2.VideoCapture(spec)


def grab_one(cap: cv2.VideoCapture, tries: int = 30):
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None and getattr(frame, "size", 0) > 0:
            return frame
        time.sleep(0.03)
    return None


def cmd_grab(device: str, out: str | None, show: bool) -> int:
    print(f"Opening {device!r} …")
    cap = open_cap(device)
    if not cap.isOpened():
        print("FAIL — VideoCapture did not open")
        return 1
    frame = grab_one(cap)
    cap.release()
    if frame is None:
        print("FAIL — opened but could not read a frame")
        return 1
    h, w = frame.shape[:2]
    print(f"OK — {w}x{h}")
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame)
        print(f"Wrote {path}")
    if show:
        cv2.imshow("cam_smoke", frame)
        print("Press any key in the window to close")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Isolated USB camera smoke test")
    p.add_argument("--list", action="store_true", help="List USB capture nodes")
    p.add_argument("--device", default="", help="Index or /dev/videoN or by-path link")
    p.add_argument("--out", default="", help="Write one JPEG here")
    p.add_argument("--show", action="store_true", help="Show a window (needs display)")
    args = p.parse_args()
    if args.list:
        return cmd_list()
    if not args.device:
        p.print_help()
        print("\nExamples:")
        print("  python tools/cam_smoke.py --list")
        print("  python tools/cam_smoke.py --device 0 --out /tmp/cam0.jpg")
        return 2
    return cmd_grab(args.device, args.out or None, args.show)


if __name__ == "__main__":
    sys.exit(main())
