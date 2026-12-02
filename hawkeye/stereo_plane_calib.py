"""
stereo_plane_calib.py — Draw / verify the goal plane (test only).

Does NOT change stereo_record or stereo_calibrate. Use this to check that
the goal plane (between the posts, extended upward) projects correctly
into both camera views with your current stereo_config angles.

Assumptions
───────────
  Cameras clamp at the post–crossbar corners, on the BACK of the posts.
  Goal plane = posts + crossbar (Z = 0), extended UP for high balls.
  Left post  at X = −baseline/2,  right post at X = +baseline/2.
  Cameras share that X/Y but sit CAM_BEHIND_POST_M behind the wood (Z < 0).
  Crossbar height ≈ camera height (Y = 0).

  LEFT / RIGHT are from BEHIND the goal, looking into the field
  (goalkeeper's left/right). N on each camera points into the FIELD.

Controls
────────
  Click LEFT panel  = mark a point on the LEFT camera image
  Click RIGHT panel = mark a point on the RIGHT camera image

  F = next clicks are FAR post (default). Click BOTTOM of the post, then TOP.
      The whole overlay (yellow posts + orange crossbar) slides with the yellow line.
  K = re-snap if you moved the clicks
  N = next clicks are NEAR post
  C = clear all click marks

  [ / ] = decrease / increase H_ANGLE by 1°
  - / = = decrease / increase V_ANGLE by 1°
  , / . = decrease / increase plane height extension (metres)
  R     = reset angles to stereo_config defaults
  B     = toggle ball detection (on by default)
          Motion wakes YOLO on the same frame (no delay). Near the plane /
          fast ball → every frame; deep field → every few frames; idle → off.
          BLUE flash = ball seen, still in front of the plane
          GREEN      = ball has gone THROUGH between the posts
          RED        = ball has gone THROUGH but wide of the posts
  D     = toggle landmark distance labels on the plane
  S     = save plane overlay params → exports/stereo/plane.json
  L     = load plane.json if present
  Q/ESC = quit

  Video mode only:
  SPACE = pause / play
  A / D = back / forward ~1 second (both files stay in sync)
  Videos loop when either file ends.

  Image mode is a frozen pair (jpg/png/…). Same overlay tools; no seek.

  Sideways cameras: landscape frames (w > h) are rotated so the 70° FOV is
  vertical. Already-portrait files are left as-is. The full frame is always
  shown (letterboxed); the status bar sits under the pictures, not on them.
  O = cycle rotate 90° CW / 270° CCW / off

Usage
─────
  python tools/stereo_plane_calib.py --left 0 --right 1
  python tools/stereo_plane_calib.py --video-left left.mp4 --video-right right.mp4
  python tools/stereo_plane_calib.py --image-left left.jpg --image-right right.jpg
  python tools/stereo_plane_calib.py --image-left left.jpg --image-right right.jpg --rotate 270
  python tools/stereo_plane_calib.py --list
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from hawkeye.auto_exposure import try_set
from hawkeye import stereo_config as cfg
from hawkeye.sky_motion import SkyMotionDetector
from hawkeye.stereo_calibrate import (
    make_proj_for_side,
    project_world,
    triangulate_3d,
    calib_centres_from_dets,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLANE_PATH = PROJECT_ROOT / "exports" / "stereo" / "plane.json"
CAMERAS_PATH = PROJECT_ROOT / "exports" / "stereo" / "cameras.json"
STILL_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CAMERA_PROBE_MAX = 32  # Pi USB cams often renumber well above 0–5

COCO_MODEL = "yolov8n.pt"
SPORTS_BALL_CLASS = 32
IMAGE_SIZE = 416              # live default; override with --imgsz
CONFIDENCE = 0.30
WINDOW = "Hawkeye Plane"

PLANE_CROSS_M = 0.05
POST_MARGIN_M = 0.02          # legacy soft edge (whole-ball helpers)
# Centre-based Call: post hit band around each upright (± half baseline)
POST_CENTER_EPS_M = 0.03
REPROJ_MAX_PX = 40.0          # reject 3D if it doesn't land on both detections
CALL_LATCH_S = 1.2
NEAR_PLANE_Z_M = 1.25         # |Z| below this → YOLO every NEAR_STRIDE frames
FAST_SPEED_M_S = 4.0          # 3D speed above this → treat like near-plane
IDLE_YOLO_STRIDE = 6          # deep-field / coasting: run every N frames
SEARCH_STRIDE = 3             # hunting after motion, before a 3D track exists
NEAR_STRIDE = 1               # at the posts: keep every frame for score calls
ARM_AFTER_MOTION = 12         # keep detector hot this many frames after motion
STALE_DET_FRAMES = 18         # drop held boxes if YOLO hasn't run this long
YOLO_DEVICE = "auto"          # laptop: cuda/mps; Pi/edge: falls back to cpu

# Dual UVC cams (e.g. Arducam OV9281) need MJPEG at modest res or V4L2 times out.
# Native OV9281 / B0332 mode — full lens FOV (VGA 640×480 is a center crop).
DEFAULT_CAM_W, DEFAULT_CAM_H = 1280, 800
DEFAULT_CAM_FPS = 30.0
COL_GRID = (80, 200, 80)
COL_POST = (0, 255, 255)
COL_BAR = (0, 180, 255)
COL_EXT = (180, 255, 100)
COL_CLICK_FAR = (0, 255, 0)
COL_CLICK_NEAR = (255, 128, 0)
COL_BALL = (0, 255, 255)
COL_STATUS = (220, 220, 220)
COL_DEBUG = (180, 255, 255)
COL_DIST = (255, 255, 100)
COL_CALL_BLUE = (255, 90, 20)     # BGR — in field, not yet through
COL_CALL_GREEN = (0, 255, 80)     # through + between posts
COL_CALL_RED = (0, 0, 255)        # through + wide


def dist3(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def elevation_from_horizontal(cam_pos: np.ndarray, xyz: np.ndarray) -> float:
    """Elevation angle of cam→point above the horizontal plane (degrees)."""
    d = xyz - cam_pos
    horiz = math.hypot(float(d[0]), float(d[2]))
    if horiz < 1e-9:
        return 90.0 if d[1] > 0 else (-90.0 if d[1] < 0 else 0.0)
    return math.degrees(math.atan2(float(d[1]), horiz))


def put_label(img: np.ndarray, text: str, org: tuple[int, int],
              color=COL_DIST, scale=0.42, thick=1) -> None:
    x, y = org
    cv2.putText(img, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


def label_world_point(
    img: np.ndarray,
    P: np.ndarray,
    xyz: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    name: str,
    which_cam: str,
    affine: np.ndarray | None = None,
) -> None:
    """
    Project a world point and annotate distance to BOTH cameras plus elevation
    from *this* camera (the feed we're drawing on).
    """
    uv = project_safe(P, xyz, affine)
    if uv is None:
        return
    u, v = uv
    if not (0 <= u < img.shape[1] and 0 <= v < img.shape[0]):
        return
    d_l = dist3(xyz, pos_l)
    d_r = dist3(xyz, pos_r)
    cam = pos_l if which_cam == "L" else pos_r
    elev = elevation_from_horizontal(cam, xyz)
    cv2.circle(img, (u, v), 5, COL_DIST, -1, cv2.LINE_AA)
    # Two lines so it stays readable
    put_label(img, f"{name}", (u + 8, v - 18), COL_POST, 0.45, 1)
    put_label(
        img,
        f"dL={d_l:.2f}m dR={d_r:.2f}m  elev={elev:.0f}deg",
        (u + 8, v + 4),
        COL_DIST,
        0.38,
        1,
    )


# ─── Camera helpers (same pattern as other stereo scripts) ───────────────────

def _fourcc_mjpg() -> int:
    # Must stay int — float() corrupts FOURCC values above 2^24.
    return int(cv2.VideoWriter_fourcc(*"MJPG"))


def _fourcc_to_str(code: float | int) -> str:
    n = int(code)
    if n <= 0:
        return "?"
    return "".join(chr((n >> (8 * i)) & 0xFF) for i in range(4))


def _is_capture_symlink_name(name: str) -> bool:
    """UVC capture nodes are usually *-video-index0; index1+ are often metadata."""
    lower = name.lower()
    if "index0" in lower:
        return True
    if "index" in lower:
        return False
    return True


def list_linux_camera_links() -> list[dict[str, str]]:
    """Stable udev links under /dev/v4l/by-id and by-path (Linux/Pi)."""
    rows: list[dict[str, str]] = []
    if platform.system() != "Linux":
        return rows
    for kind in ("by-id", "by-path"):
        root = Path("/dev/v4l") / kind
        if not root.is_dir():
            continue
        for link in sorted(root.iterdir()):
            try:
                target = str(link.resolve())
            except OSError:
                continue
            rows.append(
                {
                    "kind": kind,
                    "name": link.name,
                    "link": str(link),
                    "device": target,
                    "role": "capture" if _is_capture_symlink_name(link.name) else "metadata?",
                }
            )
    return rows


def resolve_camera_source(spec: str | int) -> tuple[str, object, int]:
    """
    Resolve a camera spec to (label, OpenCV source, backend).

    Accepts:
      0, "0"                         → /dev/video0 (Linux) or index
      /dev/video2                     → that node
      /dev/v4l/by-id/...              → stable serial/name link
      /dev/v4l/by-path/...            → stable USB-port link (best for identical cams)
      substring of a by-id/by-path name (must match exactly one capture link)
    """
    raw = str(spec).strip()
    system = platform.system()

    if system != "Linux":
        if raw.isdigit():
            idx = int(raw)
            if system == "Darwin":
                return (f"AVFoundation {idx}", idx, cv2.CAP_AVFOUNDATION)
            return (f"MSMF {idx}", idx, cv2.CAP_MSMF)
        raise RuntimeError(f"Camera path specs are Linux-only; got {raw!r}")

    # Explicit device node or udev link.
    if raw.startswith("/dev/"):
        path = Path(raw)
        if not path.exists():
            raise RuntimeError(f"Camera device not found: {raw}")
        return (f"V4L2 {raw}", str(path), cv2.CAP_V4L2)

    # Numeric index → prefer /dev/videoN path (capture node you asked for).
    if raw.isdigit():
        idx = int(raw)
        dev = f"/dev/video{idx}"
        if Path(dev).exists():
            return (f"V4L2 {dev}", dev, cv2.CAP_V4L2)
        return (f"V4L2 index {idx}", idx, cv2.CAP_V4L2)

    # Substring match against stable links (capture nodes only).
    links = [
        r for r in list_linux_camera_links()
        if r["role"] == "capture" and raw.lower() in r["name"].lower()
    ]
    # Prefer by-id when both match.
    links.sort(key=lambda r: (0 if r["kind"] == "by-id" else 1, r["name"]))
    if not links:
        raise RuntimeError(
            f"No capture camera matching {raw!r}. Run with --list to see by-id / by-path names."
        )
    if len(links) > 1:
        opts = ", ".join(r["link"] for r in links[:6])
        raise RuntimeError(
            f"Camera spec {raw!r} matches {len(links)} devices. Use a fuller path. Matches: {opts}"
        )
    link = links[0]["link"]
    return (f"V4L2 {link}", link, cv2.CAP_V4L2)


def configure_capture(
    cap: cv2.VideoCapture,
    width: int = DEFAULT_CAM_W,
    height: int = DEFAULT_CAM_H,
    fps: float = DEFAULT_CAM_FPS,
) -> None:
    """Set MJPG and frame size."""
    mjpg = _fourcc_mjpg()
    try_set(cap, cv2.CAP_PROP_FOURCC, mjpg)
    try_set(cap, cv2.CAP_PROP_FRAME_WIDTH, float(width))
    try_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    if fps and float(fps) > 0:
        try_set(cap, cv2.CAP_PROP_FPS, float(fps))
    try_set(cap, cv2.CAP_PROP_BUFFERSIZE, 1.0)


def _backends() -> list[tuple[str, int]]:
    s = platform.system()
    if s == "Darwin":
        return [("AVFoundation", cv2.CAP_AVFOUNDATION), ("default", cv2.CAP_ANY)]
    if s == "Linux":
        return [("V4L2", cv2.CAP_V4L2), ("default", cv2.CAP_ANY)]
    return [("MSMF", cv2.CAP_MSMF), ("DirectShow", cv2.CAP_DSHOW), ("default", cv2.CAP_ANY)]


def open_camera(
    spec: int | str,
    width: int | None = None,
    height: int | None = None,
    *,
    quiet: bool = False,
) -> cv2.VideoCapture:
    """
    Open a camera by integer index (Hawkeye style) or by path/spec (Score style).

    Integer indices use the multi-backend fallback for Mac/Windows/Linux compat.
    String paths (/dev/videoN, by-path, by-id) use resolve_camera_source (Linux).
    Both paths apply configure_capture (MJPEG + resolution) after opening.
    """
    w = DEFAULT_CAM_W if width is None else int(width)
    h_cap = DEFAULT_CAM_H if height is None else int(height)

    raw = str(spec).strip()

    # String path specs (not a bare integer) → Score-style single-backend open.
    if not raw.isdigit():
        name, source, backend = resolve_camera_source(spec)
        if not quiet:
            print(f"  Opening {name} (MJPG {w}×{h_cap})...")
        cap = cv2.VideoCapture(source, backend)
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            raise RuntimeError(
                f"Could not open {name}. "
                "Pass the real capture node (e.g. /dev/video4, /dev/video1) or a "
                "by-id/by-path *-video-index0 link. Run --list to see devices."
            )
        configure_capture(cap, width=w, height=h_cap)
        ok, frame = False, None
        for attempt in range(40):
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0 and frame.any():
                break
            if not quiet and attempt in (0, 9, 19, 39):
                print(f"    … waiting for first frame ({attempt + 1}/40)")
            time.sleep(0.025)
        if not (ok and frame is not None and getattr(frame, "size", 0) > 0 and frame.any()):
            try:
                cap.release()
            except Exception:
                pass
            raise RuntimeError(f"{name}: opened but no frames at MJPG {w}×{h_cap}.")
        if not quiet:
            fh, fw = frame.shape[:2]
            fourcc_s = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC) or 0.0)
            print(f"  OK — {fw}×{fh} fourcc={fourcc_s!r}  (single-cam read OK)")
        return cap

    # Integer index → multi-backend approach (Mac/Windows/Linux compat).
    index = int(raw)
    last_err = f"Could not open camera {index}."
    # Few attempts: each failed V4L2 read() can block seconds — 40× was a multi-minute hang.
    first_frame_tries = 6 if quiet else 12
    for name, backend in _backends():
        if not quiet:
            print(f"  Trying camera {index} via {name} (MJPG {w}×{h_cap})...")
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        configure_capture(cap, width=w, height=h_cap)
        ok, frame = False, None
        for _ in range(first_frame_tries):
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0 and frame.any():
                break
            time.sleep(0.02)
        if ok and frame is not None and getattr(frame, "size", 0) > 0 and frame.any():
            fh, fw = frame.shape[:2]
            if not quiet:
                print(f"  Camera {index} OK via {name} — {fw}×{fh}")
            return cap
        cap.release()
        last_err = f"Camera {index} via {name}: no valid frames at MJPG {w}×{h_cap}."
    raise RuntimeError(last_err)


def open_camera_pair(
    left: int | str,
    right: int | str,
    width: int | None = None,
    height: int | None = None,
    fps: float = 0.0,
) -> tuple[cv2.VideoCapture, cv2.VideoCapture]:
    """Open both cameras at MJPG DEFAULT_CAM (full FOV 1280×800 unless overridden)."""
    _ = fps  # keep signature; don't force FPS on dual USB
    w = DEFAULT_CAM_W if width is None else int(width)
    h = DEFAULT_CAM_H if height is None else int(height)
    print(f"  Opening L={left!r} R={right!r} (MJPG {w}×{h})...")
    return (
        open_one_camera(left, width=w, height=h),
        open_one_camera(right, width=w, height=h),
    )


def probe_camera(index: int) -> tuple[bool, str]:
    """Quick open/close check. Returns (ok, detail)."""
    try:
        cap = open_camera(index, quiet=True)
    except RuntimeError as e:
        return False, str(e)
    h, w = 0, 0
    ok, frame = cap.read()
    if ok and frame is not None:
        h, w = frame.shape[:2]
    cap.release()
    time.sleep(0.15)
    return True, f"{w}×{h}"


def _is_pi_platform_v4l_name(name: str) -> bool:
    """True for bcm2835 codec/ISP / mailbox nodes — not USB cams."""
    n = name.lower()
    return (
        n.startswith("platform-")
        or "mailbox" in n
        or "bcm2835" in n
        or "codec" in n
        or "hevc" in n
    )


def list_cameras(max_index: int = CAMERA_PROBE_MAX) -> list[tuple[int, str]]:
    """
    Return [(index, size_str), ...] for cameras that open.

    On Linux only probes low indexes that look like real /dev/videoN USB
    nodes — never the Pi ISP/codec devices (those hang OpenCV).
    """
    found: list[tuple[int, str]] = []
    if platform.system() == "Linux":
        # Only indexes that appear under a usb- by-path link
        usb_idxs: set[int] = set()
        for r in list_linux_camera_links():
            name = r.get("name") or ""
            if "usb-" not in name.lower():
                continue
            if r.get("role") != "capture":
                continue
            dev = r.get("device") or ""
            if dev.startswith("/dev/video"):
                try:
                    usb_idxs.add(int(dev.replace("/dev/video", "")))
                except ValueError:
                    pass
        if not usb_idxs:
            return []
        for i in sorted(usb_idxs):
            ok, detail = probe_camera(i)
            if ok:
                found.append((i, detail))
        return found

    for i in range(max_index):
        ok, detail = probe_camera(i)
        if ok:
            found.append((i, detail))
    return found


def _v4l_can_grab(spec: str, *, tries: int = 4) -> bool:
    """True if OpenCV can open this V4L node and read one frame."""
    cap = None
    try:
        cap = cv2.VideoCapture(spec, cv2.CAP_V4L2)
        if not cap.isOpened():
            return False
        for _ in range(max(1, tries)):
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                return True
            time.sleep(0.02)
        return False
    except Exception:
        return False
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def list_working_cameras(
    width: int | None = None,
    height: int | None = None,
) -> list[tuple[str, str]]:
    """
    Return [(spec, hint), ...] for USB capture nodes that grab frames.

    Linux: only /dev/v4l/by-path usb-…-video-index0 (skips Pi ISP/codec).
    macOS/Windows: probe indices with the platform backend.
    """
    _ = (width, height)
    info: dict[str, str] = {}

    def _hint(r: dict[str, str]) -> str:
        name = r.get("name") or ""
        device = r.get("device") or ""
        if r.get("kind") == "by-path" and "usb-" in name:
            part = name.split("usb-", 1)[-1]
            part = part.split("-video", 1)[0]
            return f"usb-{part} → {device}"
        if r.get("kind") == "by-id":
            return f"{name[:40]} → {device}"
        return device or (r.get("kind") or "")

    rows = list_linux_camera_links()
    # USB capture links only — never platform-fe… mailbox / codec nodes
    for kind in ("by-path", "by-id"):
        for r in rows:
            if r["kind"] != kind or r["role"] != "capture":
                continue
            name = r.get("name") or ""
            if _is_pi_platform_v4l_name(name):
                continue
            if kind == "by-path" and "usb-" not in name.lower():
                continue
            link = r.get("link") or ""
            device = r.get("device") or ""
            if not link or not Path(link).exists():
                continue
            if not device.startswith("/dev/video"):
                continue
            if link not in info:
                info[link] = _hint(r)

    # Verify USB candidates (do not fall back to probing all /dev/video*)
    if info and platform.system() == "Linux":
        verified: dict[str, str] = {}
        for spec, hint in info.items():
            if _v4l_can_grab(spec):
                verified[spec] = hint or "ok"
            else:
                device = ""
                try:
                    device = str(Path(spec).resolve())
                except OSError:
                    pass
                if (
                    device
                    and device != spec
                    and device.startswith("/dev/video")
                    and _v4l_can_grab(device)
                ):
                    verified[device] = (hint or "") + " (resolved)"
        info = verified

    # macOS / Windows: no /dev/v4l — probe indices (needed for --list).
    if not info and platform.system() != "Linux":
        for name, backend in _backends():
            found_any = False
            for i in range(6):
                cap = cv2.VideoCapture(i, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                ok, frame = False, None
                for _ in range(8):
                    ok, frame = cap.read()
                    if ok and frame is not None and getattr(frame, "size", 0) > 0:
                        break
                    time.sleep(0.02)
                cap.release()
                if ok and frame is not None and getattr(frame, "size", 0) > 0:
                    info[str(i)] = f"{name} index {i}"
                    found_any = True
            if found_any:
                break
            time.sleep(0.1)

    items = sorted(info.items(), key=lambda kv: kv[0])

    stereoish = [
        (d, h) for d, h in items
        if any(tok in (h + d).lower() for tok in ("arducam", "ov9281", "b0332", "ln013"))
    ]
    if len(stereoish) >= 2:
        return stereoish

    return items


def probe_dual_stream(
    cap_l: cv2.VideoCapture,
    cap_r: cv2.VideoCapture,
    pairs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a few frames from both cams; raise if either side stays empty."""
    last_l = last_r = None
    for _ in range(max(4, int(pairs))):
        l_ok, frame_l = read_cam(cap_l)
        r_ok, frame_r = read_cam(cap_r)
        if l_ok and frame_l is not None:
            last_l = frame_l
        if r_ok and frame_r is not None:
            last_r = frame_r
    if last_l is None or last_r is None:
        raise RuntimeError("Dual cam stream failed — try --left 0 --right 2")
    return last_l, last_r


class LatestFrameCam:
    """
    Background thread that keeps the newest frame from one camera.

    Important: after a V4L2 stall, do NOT keep reporting the last frame as a
    successful live read — that freezes one side of the LIVE pair forever.
    """

    def __init__(
        self,
        cap: cv2.VideoCapture,
        name: str = "cam",
        *,
        stale_s: float = 1.5,
    ) -> None:
        self.cap = cap
        self.name = name
        self.stale_s = max(0.4, float(stale_s))
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ok_reads = 0
        self._fail_reads = 0
        self._seq = 0  # increments only when the image content changes
        self._last_ok_t = 0.0
        self._started_t = time.time()
        self._warmup_s = 3.0  # don't treat "no frame yet" as dead during USB spin-up
        self._last_thumb: np.ndarray | None = None
        self._same_thumb_since = 0.0
        self._frozen = False
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name=f"cam-latest-{name}", daemon=True,
        )
        self._thread.start()

    @staticmethod
    def _thumb(frame: np.ndarray) -> np.ndarray:
        """Tiny grayscale thumb — exact equality means the driver reused one buffer."""
        small = cv2.resize(frame, (48, 36), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small

    def _loop(self) -> None:
        while not self._stop.is_set():
            cap = self.cap
            if cap is None:
                time.sleep(0.05)
                continue
            try:
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            now = time.time()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                thumb = self._thumb(frame)
                with self._lock:
                    prev = self._last_thumb
                    # Bit-identical thumbs = stuck buffer (sensor noise normally changes it)
                    if prev is not None and prev.shape == thumb.shape and np.array_equal(prev, thumb):
                        if self._same_thumb_since <= 0.0:
                            self._same_thumb_since = now
                        if (now - self._same_thumb_since) >= max(self.stale_s, 2.5):
                            self._frozen = True
                            self._fail_reads += 1
                        else:
                            # Still accept briefly — first duplicate can be a fluke
                            self._frame = frame
                            self._ok_reads += 1
                            self._last_ok_t = now
                    else:
                        self._frame = frame
                        self._ok_reads += 1
                        self._seq += 1
                        self._last_ok_t = now
                        self._last_thumb = thumb
                        self._same_thumb_since = 0.0
                        self._frozen = False
                # ~25 Hz max — leaves USB bandwidth for the sibling camera.
                time.sleep(0.04)
            else:
                with self._lock:
                    self._fail_reads += 1
                    if self._last_ok_t > 0 and (now - self._last_ok_t) >= self.stale_s:
                        self._frozen = True
                time.sleep(0.02)

    def read(self, retries: int = 5) -> tuple[bool, np.ndarray | None]:
        """
        Returns (True, frame) only while the camera is freshly grabbing.
        Stale / frozen: (False, last_frame_or_None) so callers can stand in black.
        """
        ok, frame, _ts = self.read_ts(retries=retries)
        return ok, frame

    def read_ts(self, retries: int = 5) -> tuple[bool, np.ndarray | None, float]:
        """
        Like read(), plus the grab timestamp (time.time when the frame arrived).

        Used to pair L/R within a small skew window for stereo.
        """
        for _ in range(max(1, int(retries))):
            with self._lock:
                frame = None if self._frame is None else self._frame.copy()
                last_ok = self._last_ok_t
                frozen = self._frozen
            now = time.time()
            if frame is not None and not frozen and last_ok > 0 and (now - last_ok) < self.stale_s:
                return True, frame, float(last_ok)
            if frame is not None and (frozen or (last_ok > 0 and (now - last_ok) >= self.stale_s)):
                return False, frame, float(last_ok)
            time.sleep(0.02)
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            last_ok = self._last_ok_t
        return False, frame, float(last_ok)

    def frame_seq(self) -> int:
        """Monotonic id — changes only when a new unique frame is grabbed."""
        with self._lock:
            return int(self._seq)

    def age_s(self) -> float:
        with self._lock:
            t = self._last_ok_t
        if t <= 0.0:
            return max(0.0, time.time() - self._started_t)
        return max(0.0, time.time() - t)

    def is_stale(self) -> bool:
        """True only after warmup, when grabs have stopped or frozen."""
        now = time.time()
        with self._lock:
            if self._frozen:
                return True
            t = self._last_ok_t
        if t <= 0.0:
            # Still spinning up — not stale yet
            return (now - self._started_t) >= self._warmup_s
        return (now - t) >= self.stale_s

    def set(self, prop: int, value: float | int) -> bool:
        """Passthrough for AE exposure/gain while the reader thread runs."""
        try:
            cap = self.cap
            if cap is None:
                return False
            return bool(cap.set(prop, value))
        except Exception:
            return False

    def get(self, prop: int) -> float:
        try:
            cap = self.cap
            if cap is None:
                return -1.0
            return float(cap.get(prop))
        except Exception:
            return -1.0

    def drop_capture(self) -> None:
        """
        Release the device without stopping the reader thread.

        Call this *before* opening a replacement — V4L2 won't open the same
        node twice, and release() often unblocks a hung cap.read().
        """
        old = self.cap
        self.cap = None
        with self._lock:
            self._frame = None
            self._last_ok_t = 0.0
            self._last_thumb = None
            self._same_thumb_since = 0.0
            self._frozen = False
            self._started_t = time.time()
        if old is not None:
            try:
                old.release()
            except Exception:
                pass

    def replace_capture(self, cap: cv2.VideoCapture) -> None:
        """Attach a newly opened VideoCapture (device already released)."""
        self.cap = cap
        with self._lock:
            self._frame = None
            self._last_ok_t = 0.0
            self._last_thumb = None
            self._same_thumb_since = 0.0
            self._frozen = False
            self._started_t = time.time()

    def stats(self) -> str:
        age = self.age_s()
        flag = " STALE" if self.is_stale() else ""
        return (
            f"{self.name}: ok={self._ok_reads} fail={self._fail_reads} "
            f"age={age:.1f}s{flag}"
        )

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.5)
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass


# Max L/R grab-time difference still treated as "same instant" (~1 frame @ 25fps)
MAX_PAIR_SKEW_S = 0.040


def read_synced_pair(
    reader_l: LatestFrameCam,
    reader_r: LatestFrameCam,
    *,
    max_skew_s: float = MAX_PAIR_SKEW_S,
    wait_s: float = 0.015,
) -> tuple[bool, np.ndarray | None, bool, np.ndarray | None, float, bool]:
    """
    Read L+R and keep them within max_skew_s of each other.

    Returns (ok_l, frame_l, ok_r, frame_r, skew_s, paired).
    paired=False means skew was still too large after one refresh of the older cam —
    callers should skip storing that pair for stereo/REC.
    """
    ok_l, fl, tl = reader_l.read_ts()
    ok_r, fr, tr = reader_r.read_ts()
    if not ok_l or not ok_r or fl is None or fr is None or tl <= 0.0 or tr <= 0.0:
        skew = abs(tl - tr) if (tl > 0.0 and tr > 0.0) else 999.0
        return ok_l, fl, ok_r, fr, float(skew), False

    skew = abs(tl - tr)
    if skew <= max_skew_s:
        return True, fl, True, fr, float(skew), True

    # Refresh the older side once so USB stagger can catch up
    time.sleep(max(0.0, float(wait_s)))
    if tl <= tr:
        ok_l, fl, tl = reader_l.read_ts()
    else:
        ok_r, fr, tr = reader_r.read_ts()
    if not ok_l or not ok_r or fl is None or fr is None or tl <= 0.0 or tr <= 0.0:
        skew = abs(tl - tr) if (tl > 0.0 and tr > 0.0) else 999.0
        return ok_l, fl, ok_r, fr, float(skew), False
    skew = abs(tl - tr)
    return True, fl, True, fr, float(skew), bool(skew <= max_skew_s)


def open_one_camera(
    spec: int | str,
    width: int | None = None,
    height: int | None = None,
) -> cv2.VideoCapture:
    """Open a single capture node the same way as open_camera_pair."""
    w = DEFAULT_CAM_W if width is None else int(width)
    h_cap = DEFAULT_CAM_H if height is None else int(height)
    raw = str(spec).strip()
    if isinstance(spec, int) or raw.isdigit():
        idx = int(spec) if isinstance(spec, int) else int(raw)
        # Prefer /dev/videoN on Linux — index open is flaky when nodes renumber
        dev = f"/dev/video{idx}"
        if Path(dev).exists():
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
    else:
        _name, source, backend = resolve_camera_source(spec)
        cap = cv2.VideoCapture(source, backend)
    if not cap.isOpened():
        try:
            cap.release()
        except Exception:
            pass
        raise RuntimeError(f"Could not open camera {spec!r}")
    configure_capture(cap, width=w, height=h_cap, fps=0.0)
    return cap


def load_saved_cameras() -> tuple[int, int] | None:
    """Last-used pair from cameras.json or plane.json."""
    for path in (CAMERAS_PATH, PLANE_PATH):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        left = data.get("left_index", data.get("camera_left"))
        right = data.get("right_index", data.get("camera_right"))
        if left is None or right is None:
            continue
        try:
            li, ri = int(left), int(right)
        except (TypeError, ValueError):
            continue
        if li != ri:
            return li, ri
    return None


def save_cameras(left: int, right: int) -> None:
    CAMERAS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"left_index": int(left), "right_index": int(right)}
    CAMERAS_PATH.write_text(json.dumps(payload, indent=2))


def resolve_camera_pair(
    left: int | str | None,
    right: int | str | None,
    *,
    max_index: int = CAMERA_PROBE_MAX,
) -> tuple[int | str, int | str]:
    """
    Pick left/right camera specs (indexes or /dev paths).

    Priority: explicit CLI → saved pair (if still present) → first two live cams.
    """
    def _norm(spec: int | str | None) -> int | str | None:
        if spec is None:
            return None
        if isinstance(spec, int):
            return spec
        s = str(spec).strip()
        if not s:
            return None
        if s.isdigit():
            return int(s)
        return s

    left = _norm(left)
    right = _norm(right)

    if left is not None and right is not None:
        if left == right:
            raise RuntimeError("--left and --right must differ")
        return left, right

    # Path specs need an explicit partner — can't auto-complete against indexes alone
    if left is not None and not isinstance(left, int):
        raise RuntimeError("Pass both --left and --right when using device paths.")
    if right is not None and not isinstance(right, int):
        raise RuntimeError("Pass both --left and --right when using device paths.")

    saved = load_saved_cameras()
    print("Discovering cameras...")
    found = list_cameras(max_index)
    if not found:
        raise RuntimeError(
            "No cameras found. Plug in both USB cams and retry, or pass --left/--right."
        )
    live = [i for i, _ in found]
    print("  Found: " + ", ".join(f"{i} ({sz})" for i, sz in found))

    if left is not None:
        others = [i for i in live if i != left]
        if not others:
            raise RuntimeError(f"Only camera {left} found — need two cameras.")
        return left, others[0]
    if right is not None:
        others = [i for i in live if i != right]
        if not others:
            raise RuntimeError(f"Only camera {right} found — need two cameras.")
        return others[0], right

    if saved is not None:
        sl, sr = saved
        if sl in live and sr in live:
            print(f"  Using saved pair L={sl} R={sr}")
            return sl, sr
        print(f"  Saved pair L={sl} R={sr} not both available — auto-picking")

    if len(live) < 2:
        raise RuntimeError(
            f"Only found {len(live)} camera(s): {live}. Need two for stereo."
        )
    print(f"  Auto pair L={live[0]} R={live[1]}")
    return live[0], live[1]


def read_cam(cap: cv2.VideoCapture) -> tuple[bool, np.ndarray | None]:
    ok, frame = cap.read()
    return (True, frame) if (ok and frame is not None) else (False, None)


def resolve_media_path(raw: str, kind: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p = p.resolve()
    if not p.is_file():
        raise RuntimeError(f"{kind} not found: {p}")
    return p


def is_still_path(path: Path) -> bool:
    return path.suffix.lower() in STILL_EXTS


def normalize_orient(rotate_deg: int, flip_ud: bool = False) -> tuple[int, bool]:
    """Canonical orient: rotate in {0, 90, 270}, flip_ud bool.

    Legacy plane.json with rotate_deg=180 becomes flip_ud=True.
    """
    rd = int(rotate_deg)
    fu = bool(flip_ud)
    if rd == 180:
        fu = True
        rd = int(cfg.SIDEWAYS_ROTATE_DEG) if cfg.CAMERAS_SIDEWAYS else 0
    elif rd not in (0, 90, 270):
        rd = int(cfg.SIDEWAYS_ROTATE_DEG) if cfg.CAMERAS_SIDEWAYS else 0
    return rd, fu


def orient_from_dict(
    data: dict,
    rotate_deg: int,
    flip_ud: bool,
    *,
    apply_rotate: bool = True,
    apply_flip: bool = True,
) -> tuple[int, bool]:
    """Merge saved plane.json orient into current values (CLI can skip either)."""
    rd, fu = rotate_deg, flip_ud
    if apply_rotate and "rotate_deg" in data:
        rd = int(data["rotate_deg"])
    if apply_flip and "flip_ud" in data:
        fu = bool(data["flip_ud"])
    elif apply_flip and apply_rotate and int(data.get("rotate_deg", rd)) == 180:
        fu = True
    return normalize_orient(rd, fu)


def orient_frame(frame: np.ndarray, rotate_deg: int, flip_ud: bool = False) -> np.ndarray:
    """
    Apply sideways rotate (0/90/270), then optional upside-down 180°.

    Default flip_ud=False keeps existing callers (from_pi_app, edge_capture,
    event_pipeline) working without change.
    Sideways rotate only when CAMERAS_SIDEWAYS (matches rotate_label).
    Already-portrait frames (height >= width) skip the sideways rotate.
    """
    rd, fu = normalize_orient(rotate_deg, flip_ud)
    out = frame
    if cfg.CAMERAS_SIDEWAYS and rd in (90, 270):
        already_portrait = out.shape[0] >= out.shape[1]
        if not already_portrait:
            if rd == 270:
                out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
            else:
                out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    if fu:
        out = cv2.rotate(out, cv2.ROTATE_180)
    return out


def rotate_label(deg: int, flip_ud: bool = False) -> str:
    rd, fu = normalize_orient(deg, flip_ud)
    if not cfg.CAMERAS_SIDEWAYS or rd == 0:
        base = "rotate=off"
    elif rd == 270:
        base = "rotate=270 CCW"
    elif rd == 90:
        base = "rotate=90 CW"
    else:
        base = f"rotate={rd}"
    return f"{base} flip={'ON' if fu else 'off'}"


def draw_camera_hud(
    img: np.ndarray,
    which_cam: str,
    rotate_deg: int = 90,
    show_north: bool = True,
    flip_ud: bool = False,
) -> None:
    """L/R badge; optional N at TOP (sky) when aligning / checking orient."""
    col = COL_POST if which_cam == "L" else COL_CLICK_NEAR
    put_label(img, "L" if which_cam == "L" else "R", (8, 26), col, 0.75, 2)
    h, w = img.shape[:2]
    if show_north:
        cx = w // 2
        cv2.arrowedLine(img, (cx, 36), (cx, 10), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)
        put_label(img, "N", (cx - 10, 58), (0, 255, 255), 0.7, 2)
        put_label(img, "up/sky", (cx - 28, 76), (180, 255, 255), 0.4, 1)
    put_label(
        img,
        f"flip={'ON' if flip_ud else 'off'}",
        (8, h - 14),
        (0, 0, 255) if h < w else (0, 200, 255),
        0.45,
        2,
    )


def load_still(path: Path) -> np.ndarray:
    """Read a still; imdecode handles Windows paths that cv2.imread can miss."""
    img: np.ndarray | None = None
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        img = None
    if img is None:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise RuntimeError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    print(f"  {path.name} — {w}×{h}  still")
    return img


def open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"Could not read frames from: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    h, w = frame.shape[:2]
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    print(f"  {path.name} — {w}×{h}  {n} frames  {fps:.1f} fps")
    return cap


def video_frame_count(cap: cv2.VideoCapture) -> int:
    return max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))


def video_fps(cap: cv2.VideoCapture) -> float:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    return fps if fps > 1.0 else 30.0


def resolve_video_play_fps(
    cap: cv2.VideoCapture,
    path: Path | None = None,
) -> float:
    """
    Wall-clock playback rate for --video-left/right.

    Prefer sidecar meta.json (fps / clip_fps) when present — MP4 headers are
    sometimes wrong after remux. Clamp to a sane capture range.
    """
    if path is not None:
        meta = Path(path).expanduser().resolve().parent / "meta.json"
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                for key in ("fps", "clip_fps"):
                    v = float(data.get(key) or 0.0)
                    if v >= 5.0:
                        return float(np.clip(v, 5.0, 60.0))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
    return float(np.clip(video_fps(cap), 5.0, 60.0))


def seek_videos(
    cap_l: cv2.VideoCapture,
    cap_r: cv2.VideoCapture,
    frame_idx: int,
    n_frames: int,
) -> int:
    """Seek both files to the same frame so they stay paired."""
    if n_frames <= 0:
        return 0
    idx = int(max(0, min(frame_idx, n_frames - 1)))
    cap_l.set(cv2.CAP_PROP_POS_FRAMES, idx)
    cap_r.set(cv2.CAP_PROP_POS_FRAMES, idx)
    return idx


# ─── Goal plane geometry ─────────────────────────────────────────────────────

def goal_corners(
    baseline_m: float,
    extend_up_m: float,
    below_m: float = 0.0,
) -> dict[str, np.ndarray]:
    """
    World points on the goal plane (Z = 0).
    Y = 0 at camera / crossbar height; positive Y is upward (above the bar).
    """
    half = baseline_m / 2.0
    return {
        "left_base": np.array([-half, -below_m, 0.0]),
        "right_base": np.array([half, -below_m, 0.0]),
        "left_top": np.array([-half, extend_up_m, 0.0]),
        "right_top": np.array([half, extend_up_m, 0.0]),
        "bar_left": np.array([-half, 0.0, 0.0]),
        "bar_right": np.array([half, 0.0, 0.0]),
    }


def apply_affine(
    uv: tuple[float, float],
    affine: np.ndarray | None,
) -> tuple[float, float]:
    if affine is None:
        return uv
    x, y = uv
    return (
        float(affine[0, 0] * x + affine[0, 1] * y + affine[0, 2]),
        float(affine[1, 0] * x + affine[1, 1] * y + affine[1, 2]),
    )


def project_safe(
    P: np.ndarray,
    xyz: np.ndarray,
    affine: np.ndarray | None = None,
) -> tuple[int, int] | None:
    uv = project_world(P, xyz)
    if uv is None:
        return None
    u, v = uv
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    # Reject points behind the camera (negative depth in camera frame ≈ hom[2] sign
    # already handled in project_world via division; still clamp absurd values)
    if abs(u) > 1e5 or abs(v) > 1e5:
        return None
    u, v = apply_affine((u, v), affine)
    if not (math.isfinite(u) and math.isfinite(v)) or abs(u) > 1e5 or abs(v) > 1e5:
        return None
    return int(round(u)), int(round(v))


def draw_line_world(
    img: np.ndarray,
    P: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
    n_seg: int = 24,
    affine: np.ndarray | None = None,
) -> None:
    """Draw a 3D segment by sampling so perspective looks correct."""
    pts: list[tuple[int, int]] = []
    for i in range(n_seg + 1):
        t = i / n_seg
        xyz = a * (1.0 - t) + b * t
        uv = project_safe(P, xyz, affine)
        if uv is not None:
            pts.append(uv)
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], color, thickness, cv2.LINE_AA)


# Infinite uprights on Z=0 (metres). Grid may still use extend_up_m.
POST_RAY_Y_LO = -2.0
POST_RAY_Y_HI = 80.0


def _clip_segment_to_image(
    p0: tuple[float, float],
    p1: tuple[float, float],
    w: int,
    h: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Cohen–Sutherland-ish clip of an infinite-ish segment to the image."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    # Parametric clip against [0,w]×[0,h]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0),
        (dx, w - 1 - x0),
        (-dy, y0),
        (dy, h - 1 - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return None
    a = (int(round(x0 + t0 * dx)), int(round(y0 + t0 * dy)))
    b = (int(round(x0 + t1 * dx)), int(round(y0 + t1 * dy)))
    return a, b


def _line_intersect(
    p0: tuple[float, float] | np.ndarray,
    p1: tuple[float, float] | np.ndarray,
    q0: tuple[float, float] | np.ndarray,
    q1: tuple[float, float] | np.ndarray,
) -> tuple[float, float] | None:
    """Intersection of lines p0→p1 and q0→q1 (homogeneous cross)."""
    a = np.array([float(p0[0]), float(p0[1]), 1.0], dtype=np.float64)
    b = np.array([float(p1[0]), float(p1[1]), 1.0], dtype=np.float64)
    c = np.array([float(q0[0]), float(q0[1]), 1.0], dtype=np.float64)
    d = np.array([float(q1[0]), float(q1[1]), 1.0], dtype=np.float64)
    l1 = np.cross(a, b)
    l2 = np.cross(c, d)
    x = np.cross(l1, l2)
    if abs(float(x[2])) < 1e-12:
        return None  # parallel / at infinity
    return float(x[0] / x[2]), float(x[1] / x[2])


def vertical_vanishing_point(P: np.ndarray) -> tuple[float, float] | None:
    """
    Image vanishing point of world-vertical posts (direction +Y).

    Project the point at infinity [0,1,0,0] with 3×4 P. This is where
    parallel uprights converge given the camera pitch/aim — even when the
    user's click segments look parallel in the image.
    """
    Pm = np.asarray(P, dtype=np.float64).reshape(3, 4)
    h = Pm @ np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    w = float(h[2])
    if abs(w) < 1e-12:
        return None
    u, v = float(h[0] / w), float(h[1] / w)
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return u, v


def _vanishing_from_posts(
    far_pts: list[tuple[int, int]],
    near_pts: list[tuple[int, int]],
    *,
    max_dist_px: float = 1.0e5,
) -> tuple[float, float] | None:
    """
    Shared vanishing point = intersection of far and near upright click-lines.

    Click order: [0]=bar/bottom, [1]=sky/top. Degenerate / absurdly far
    intersections are treated as VP-at-infinity (return None).
    Prefer vertical_vanishing_point(P) when a camera matrix is available —
    click intersection fails when both marks are nearly parallel (same X).
    """
    if len(far_pts) < 2 or len(near_pts) < 2:
        return None
    vp = _line_intersect(far_pts[0], far_pts[1], near_pts[0], near_pts[1])
    if vp is None:
        return None
    if not (math.isfinite(vp[0]) and math.isfinite(vp[1])):
        return None
    # Reject near-parallel lines whose "VP" is absurdly far from the clicks
    mid = 0.25 * (
        float(far_pts[0][0]) + float(far_pts[1][0])
        + float(near_pts[0][0]) + float(near_pts[1][0])
    ), 0.25 * (
        float(far_pts[0][1]) + float(far_pts[1][1])
        + float(near_pts[0][1]) + float(near_pts[1][1])
    )
    dist = math.hypot(vp[0] - mid[0], vp[1] - mid[1])
    if dist > max_dist_px:
        return None
    return vp


def resolve_post_vp(
    P: np.ndarray | None = None,
    far_pts: list[tuple[int, int]] | None = None,
    near_pts: list[tuple[int, int]] | None = None,
) -> tuple[float, float] | None:
    """
    Shared VP for drawing: far∩near click-lines first (passes through marks).

    Camera vertical VP is only a last resort when click lines are parallel /
    missing — it must never redefine a post away from the two clicks.
    """
    vp = _vanishing_from_posts(far_pts or [], near_pts or [])
    if vp is not None:
        return vp
    if P is not None:
        return vertical_vanishing_point(P)
    return None


# Subtle mouth fill / rungs (BGR) — muted so hard-stamp still looks light
COL_MOUTH_FILL = (45, 70, 45)
COL_MOUTH_GRID = (110, 145, 110)


def draw_mouth_sheet_2d(
    img: np.ndarray,
    pin_uv: tuple[tuple[float, float], tuple[float, float]],
    pin2_uv: tuple[tuple[float, float], tuple[float, float]],
    *,
    bar_thick: int = 2,
    rungs: int = 12,
    vp: tuple[float, float] | None = None,
    blend: float = 0.22,
) -> None:
    """
    See-through mouth net: cross-strings only (no solid fill).

    Covers the full wedge between the two yellow posts from the vanishing
    point all the way to the frame edge (ground side).
    """
    _ = (bar_thick, blend)
    h, w = img.shape[:2]
    b0 = np.array([float(pin_uv[0][0]), float(pin_uv[0][1])], dtype=np.float64)
    t0 = np.array([float(pin_uv[1][0]), float(pin_uv[1][1])], dtype=np.float64)
    b1 = np.array([float(pin2_uv[0][0]), float(pin2_uv[0][1])], dtype=np.float64)
    t1 = np.array([float(pin2_uv[1][0]), float(pin2_uv[1][1])], dtype=np.float64)
    if float(np.linalg.norm(t0 - b0)) < 1.0 or float(np.linalg.norm(t1 - b1)) < 1.0:
        return

    def _border_past(origin: np.ndarray, through: np.ndarray) -> np.ndarray:
        d = through - origin
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return through.copy()
        u = d / n
        far = through + u * (max(float(h), float(w)) * 40.0)
        clipped = _clip_segment_to_image(
            (float(through[0]), float(through[1])),
            (float(far[0]), float(far[1])),
            w, h,
        )
        if clipped is None:
            return through.copy()
        return np.array([float(clipped[1][0]), float(clipped[1][1])], dtype=np.float64)

    def _seg(p0: np.ndarray, p1: np.ndarray, color=COL_MOUTH_GRID, thick: int = 1) -> None:
        clipped = _clip_segment_to_image(
            (float(p0[0]), float(p0[1])),
            (float(p1[0]), float(p1[1])),
            w, h,
        )
        if clipped is not None:
            cv2.line(img, clipped[0], clipped[1], color, thick, cv2.LINE_AA)

    if vp is not None:
        apex = np.array([float(vp[0]), float(vp[1])], dtype=np.float64)
    else:
        hit = _line_intersect(
            (int(b0[0]), int(b0[1])), (int(t0[0]), int(t0[1])),
            (int(b1[0]), int(b1[1])), (int(t1[0]), int(t1[1])),
        )
        apex = (
            np.array([float(hit[0]), float(hit[1])], dtype=np.float64)
            if hit is not None
            else (t0 + t1) * 0.5
        )

    # Far edge of the mouth = post lines continued to the frame border
    g0 = _border_past(apex, b0)
    g1 = _border_past(apex, b1)

    # Outer post edges (light) so the net reads to the screen edge
    _seg(apex, g0, COL_MOUTH_GRID, 1)
    _seg(apex, g1, COL_MOUTH_GRID, 1)

    # Radial strings between the posts → full wedge to the border
    n_long = 7
    for i in range(1, n_long):
        t = i / float(n_long)
        through = b0 + t * (b1 - b0)
        _seg(apex, _border_past(apex, through), COL_MOUTH_GRID, 1)

    # Cross-strings (rungs) from near the VP out to the far edge
    n = max(6, int(rungs))
    for i in range(1, n + 1):
        f = i / float(n)
        _seg(apex + f * (g0 - apex), apex + f * (g1 - apex), COL_MOUTH_GRID, 1)


def draw_post_ray(
    img: np.ndarray,
    bot: tuple[float, float] | tuple[int, int],
    top: tuple[float, float] | tuple[int, int],
    color: tuple[int, int, int] = COL_POST,
    thickness: int = 3,
    vp: tuple[float, float] | None = None,
    extend: float = 50.0,
) -> None:
    """
    Draw one upright through BOTH clicks:

      frame edge  ←  bar (1st)  →  sky (2nd)  →  shared VP (if known)

    Direction always follows the marked segment so the line hits both points.
    When vp lies on the sky side of that segment (far∩near), the sky end
    stops at / aims at that VP so both posts converge — not a full-frame chord
    past the VP. Past the bar always runs back to the frame border.
    """
    b = np.array([float(bot[0]), float(bot[1])], dtype=np.float64)
    t = np.array([float(top[0]), float(top[1])], dtype=np.float64)
    d = t - b
    n = float(np.linalg.norm(d))
    # Near post can be only a few pixels (almost a dot) when looking up
    if n < 1.0:
        return
    u = d / n

    span = max(float(img.shape[0]), float(img.shape[1]), n) * max(extend, 8.0)
    # Always back past the bar to the frame edge (along the click line)
    start = b - span * u

    # Sky side: stop at shared VP when it sits on this click-line past the sky mark
    end = t + span * u
    if vp is not None:
        v = np.array([float(vp[0]), float(vp[1])], dtype=np.float64)
        # On the sky side of the bar, and not behind the bar along the segment
        along = float(np.dot(v - b, u))
        # Must lie close to the click line (same upright), else ignore
        perp = float(np.linalg.norm((v - b) - along * u))
        if along >= n * 0.5 and perp <= 12.0:
            end = v

    clipped = _clip_segment_to_image(
        (float(start[0]), float(start[1])),
        (float(end[0]), float(end[1])),
        img.shape[1],
        img.shape[0],
    )
    if clipped is None:
        return
    cv2.line(img, clipped[0], clipped[1], color, thickness, cv2.LINE_AA)


def draw_post_through_clicks(
    img: np.ndarray,
    bot: tuple[float, float] | tuple[int, int],
    top: tuple[float, float] | tuple[int, int],
    color: tuple[int, int, int] = COL_POST,
    thickness: int = 3,
    extend: float = 50.0,
    vp: tuple[float, float] | None = None,
) -> None:
    """Alias for draw_post_ray (frame edge ← bar → sky → VP)."""
    draw_post_ray(img, bot, top, color, thickness, vp=vp, extend=extend)


def draw_goal_plane(
    img: np.ndarray,
    P: np.ndarray,
    baseline_m: float,
    extend_up_m: float,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    which_cam: str,
    grid_nx: int = 6,
    grid_ny: int = 8,
    show_point_labels: bool = True,
    y_vis_min: float = 0.0,
    affine: np.ndarray | None = None,
    compact: bool = False,
    posts_only: bool = False,
    pin_uv: tuple[tuple[float, float], tuple[float, float]] | None = None,
    pin_post_x: float | None = None,
    pin_vp: tuple[float, float] | None = None,
    pin2_uv: tuple[tuple[float, float], tuple[float, float]] | None = None,
    pin2_post_x: float | None = None,
) -> None:
    """Draw posts, orange crossbar at Y=0, and grid. Optional 2D snap affine.

    posts_only: bar + two posts only (fast path for WATCH / Pi).
    compact: light grid. full: denser grid + optional labels.
    pin_uv / pin_post_x: far upright as bar→sky→VP ray through clicks.
    pin2_uv / pin2_post_x: near upright the same way (both posts when Align has both).
    pin_vp: shared vanishing point from far∩near click-lines (optional).
    Yellow posts are infinite world rays on Z=0 (true parallels → one VP).
    """
    half = baseline_m / 2.0
    y1 = max(0.4, float(extend_up_m))  # grid height only
    seg = 6 if posts_only else (8 if compact else 16)
    thick = 2 if (compact or posts_only) else 3
    post_seg = 48 if posts_only else 64

    # Orange crossbar — skip when both posts are click-pinned (world bar becomes
    # a stray orange streak when looking up the mouth).
    if pin_uv is None or pin2_uv is None:
        draw_line_world(
            img, P, np.array([-half, 0.0, 0.0]), np.array([half, 0.0, 0.0]),
            COL_BAR, thick, n_seg=seg, affine=affine,
        )

    # Replay mouth fill UNDER the yellow posts (draw fill first).
    if (
        not posts_only
        and pin_uv is not None
        and pin2_uv is not None
    ):
        draw_mouth_sheet_2d(
            img, pin_uv, pin2_uv,
            bar_thick=thick,
            rungs=10 if compact else 14,
            vp=pin_vp,
            blend=0.22,
        )

    # Yellow uprights on top of the fill
    pinned_x: list[float] = []
    if pin_uv is not None:
        draw_post_ray(
            img, pin_uv[0], pin_uv[1], COL_POST, thick, vp=pin_vp,
        )
        if pin_post_x is not None:
            pinned_x.append(float(pin_post_x))
    if pin2_uv is not None:
        draw_post_ray(
            img, pin2_uv[0], pin2_uv[1], COL_POST, thick, vp=pin_vp,
        )
        if pin2_post_x is not None:
            pinned_x.append(float(pin2_post_x))

    def _draw_post(px: float) -> None:
        for px_pin in pinned_x:
            if abs(float(px) - px_pin) < 1e-6:
                return  # already drawn through clicks
        draw_line_world(
            img, P,
            np.array([px, POST_RAY_Y_LO, 0.0]),
            np.array([px, POST_RAY_Y_HI, 0.0]),
            COL_POST, thick, n_seg=post_seg, affine=affine,
        )

    _draw_post(-half)
    _draw_post(+half)

    # LIVE: yellow only. Replay with pins: mouth already drawn — done.
    if posts_only or (pin_uv is not None and pin2_uv is not None):
        return

    if compact:
        grid_nx, grid_ny = 3, 4

    if not compact:
        draw_line_world(
            img, P, np.array([-half, y1, 0.0]), np.array([half, y1, 0.0]),
            COL_GRID, 1, n_seg=seg, affine=affine,
        )

    for i in range(grid_nx + 1):
        x = -half + (baseline_m * i / grid_nx)
        a = np.array([x, 0.0, 0.0])
        b = np.array([x, y1, 0.0])
        draw_line_world(img, P, a, b, COL_GRID, 1, n_seg=seg, affine=affine)

    for j in range(1, grid_ny + 1):
        y = y1 * j / grid_ny
        a = np.array([-half, y, 0.0])
        b = np.array([half, y, 0.0])
        draw_line_world(img, P, a, b, COL_GRID, 1, n_seg=seg, affine=affine)

    if compact:
        return

    y_note = max(0.0, float(y_vis_min))
    uv = project_safe(P, np.array([0.0, y_note, 0.0]), affine)
    if uv is not None and y_note > 0.05:
        put_label(img, f"FOV from {y_note:.2f}m above bar", (uv[0] + 6, uv[1] + 16), COL_DEBUG, 0.4, 1)

    if not show_point_labels:
        return

    far_name = "R" if which_cam == "L" else "L"
    far_x = half if far_name == "R" else -half
    landmarks: list[tuple[str, np.ndarray]] = [
        ("bar", np.array([0.0, 0.0, 0.0])),
        (f"{far_name}-bar", np.array([far_x, 0.0, 0.0])),
        (f"{far_name}-mid", np.array([far_x, y1 * 0.5, 0.0])),
        (f"{far_name}-top", np.array([far_x, y1, 0.0])),
    ]
    for name, xyz in landmarks:
        label_world_point(img, P, xyz, pos_l, pos_r, name, which_cam, affine)


def stamp_plane_overlay(
    frame: np.ndarray,
    overlay: np.ndarray,
    *,
    soft: bool = False,
) -> None:
    """
    Stamp plane overlay onto a frame.

    Default is a fast hard copy (LIVE). soft=True alpha-blends muted greens
    (replay mouth fill) so the plane reads as a light tint.
    """
    if overlay.shape[:2] != frame.shape[:2]:
        # Keep posts locked when LIVE preview size blips — scale, don't drop
        overlay = cv2.resize(
            overlay, (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    mask = overlay.any(axis=2)
    if not mask.any():
        return
    if not soft:
        frame[mask] = overlay[mask]
        return
    # Mouth greens are muted (G clearly dominant, not neon yellow-post territory)
    g = overlay[:, :, 1].astype(np.int16)
    soft_m = (
        mask
        & (g > overlay[:, :, 0].astype(np.int16) + 12)
        & (g > overlay[:, :, 2].astype(np.int16) + 12)
        & (g < 210)
        & (overlay[:, :, 0] < 160)
    )
    hard = mask & ~soft_m
    if soft_m.any():
        a = 0.20
        base = frame[soft_m].astype(np.float32)
        over = overlay[soft_m].astype(np.float32)
        frame[soft_m] = np.clip(base * (1.0 - a) + over * a, 0, 255).astype(np.uint8)
    if hard.any():
        frame[hard] = overlay[hard]


def nudge_affine(
    affine: np.ndarray | None,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Translate a 2×3 overlay snap (or create identity+offset)."""
    if affine is None:
        return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float64)
    out = np.asarray(affine, dtype=np.float64).copy()
    out[0, 2] += float(dx)
    out[1, 2] += float(dy)
    return out


def build_plane_overlay(
    shape_hw: tuple[int, int],
    P: np.ndarray,
    baseline_m: float,
    extend_up_m: float,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    which_cam: str,
    *,
    affine: np.ndarray | None = None,
    compact: bool = False,
    posts_only: bool = False,
    pin_uv: tuple[tuple[float, float], tuple[float, float]] | None = None,
    pin_post_x: float | None = None,
    pin_vp: tuple[float, float] | None = None,
    pin2_uv: tuple[tuple[float, float], tuple[float, float]] | None = None,
    pin2_post_x: float | None = None,
) -> np.ndarray:
    """Rasterize goal plane once; stamp each frame with stamp_plane_overlay."""
    h, w = shape_hw
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    draw_goal_plane(
        overlay, P, baseline_m, extend_up_m, pos_l, pos_r, which_cam,
        show_point_labels=False, affine=affine,
        compact=compact, posts_only=posts_only,
        pin_uv=pin_uv, pin_post_x=pin_post_x, pin_vp=pin_vp,
        pin2_uv=pin2_uv, pin2_post_x=pin2_post_x,
    )
    return overlay


def fit_height(img: np.ndarray, target_h: int) -> np.ndarray:
    if target_h <= 0 or img.shape[0] == target_h:
        return img
    scale = target_h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * scale)), target_h), interpolation=cv2.INTER_AREA)


def side_by_side_full(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, int]:
    """Stack both views at a common height. Uniform scale, no crop."""
    h = max(left.shape[0], right.shape[0])
    fl = fit_height(left, h)
    fr = fit_height(right, h)
    return np.hstack([fl, fr]), fl.shape[1]


def attach_status_bar(
    img: np.ndarray,
    lines: list[str],
    accent_color: tuple[int, int, int] | None = None,
    accent_line: str = "",
) -> tuple[np.ndarray, int]:
    """Append a status strip under the image so UI never covers the picture."""
    bar_h = 20 * max(len(lines), 1) + 12
    bar = np.zeros((bar_h, img.shape[1], 3), dtype=img.dtype)
    for i, line in enumerate(lines):
        col = accent_color if (accent_line and line == accent_line) else COL_STATUS
        cv2.putText(
            bar, line, (10, 18 + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA,
        )
    return np.vstack([img, bar]), bar_h


def window_client_size() -> tuple[int, int] | None:
    try:
        rect = cv2.getWindowImageRect(WINDOW)
        if rect is not None and len(rect) >= 4 and int(rect[2]) > 16 and int(rect[3]) > 16:
            return int(rect[2]), int(rect[3])
    except cv2.error:
        pass
    return None


def letterbox(
    img: np.ndarray,
    win_w: int,
    win_h: int,
    canvas: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int, int, int]:
    """
    Fit the whole image into the window with black bars. No crop, no stretch.
    Returns (canvas, x0, y0, content_w, content_h).
    Pass a reused `canvas` to avoid reallocating every frame.
    """
    ih, iw = img.shape[:2]
    if win_w <= 0 or win_h <= 0 or iw <= 0 or ih <= 0:
        return img, 0, 0, iw, ih
    scale = min(win_w / iw, win_h / ih)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    if (nw, nh) == (iw, ih):
        resized = img
    else:
        # NEAREST is much cheaper for UI preview; quality is fine at this size
        interp = cv2.INTER_NEAREST if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
    if (
        canvas is None
        or canvas.shape[0] != win_h
        or canvas.shape[1] != win_w
        or canvas.dtype != img.dtype
    ):
        canvas = np.zeros((win_h, win_w, 3), dtype=img.dtype)
    else:
        canvas[:] = 0
    x0 = (win_w - nw) // 2
    y0 = (win_h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas, x0, y0, nw, nh


# ─── Click state ─────────────────────────────────────────────────────────────

class ClickState:
    def __init__(self) -> None:
        self.mode = "far"  # "far" | "near"
        self.far_l: list[tuple[int, int]] = []
        self.far_r: list[tuple[int, int]] = []
        self.near_l: list[tuple[int, int]] = []
        self.near_r: list[tuple[int, int]] = []

    def both_posts_ready(self) -> bool:
        return (
            len(self.far_l) >= 2
            and len(self.far_r) >= 2
            and len(self.near_l) >= 2
            and len(self.near_r) >= 2
        )

    def far_near_image_sep_px(self) -> tuple[float, float] | None:
        """Horizontal gap (px) between far and near mean-X on L and on R."""
        if not self.both_posts_ready():
            return None

        def _mean_x(pts: list[tuple[int, int]]) -> float:
            return 0.5 * (float(pts[0][0]) + float(pts[1][0]))

        return (
            abs(_mean_x(self.far_l) - _mean_x(self.near_l)),
            abs(_mean_x(self.far_r) - _mean_x(self.near_r)),
        )

    def looks_like_stacked_posts(self) -> bool:
        """
        Looking up the goal: far upright lower in the frame, near upright a
        tiny mark at the top — columns can lean a bit (perspective).
        Stereo width is degenerate here; Align should still pin overlays.
        """
        if not self.both_posts_ready():
            return False

        def _mean_y(pts: list[tuple[int, int]]) -> float:
            return 0.5 * (float(pts[0][1]) + float(pts[1][1]))

        far_y = 0.5 * (_mean_y(self.far_l) + _mean_y(self.far_r))
        near_y = 0.5 * (_mean_y(self.near_l) + _mean_y(self.near_r))
        # Near higher on screen (smaller y) and clearly above far
        if near_y > far_y - 40.0:
            return False
        sep = self.far_near_image_sep_px()
        if sep is None:
            return False
        # Allow perspective lean (one cam often shows a wider gap than the other)
        return max(sep[0], sep[1]) < 100.0 and min(sep[0], sep[1]) < 60.0

    def stereo_width_unusable(self, stereo_span_m: float) -> bool:
        """
        True when triangulation collapsed but the clicks still look like two
        uprights (wide image gap, or classic stacked near-at-top view).

        Real goals are often wonky: near post enters from the side, cams not
        level — stereo X span → ~0 even with correct marks. Align should lock
        overlays and keep config mouth width instead of failing.
        """
        if stereo_span_m >= 0.15:
            return False
        if self.looks_like_stacked_posts():
            return True
        sep = self.far_near_image_sep_px()
        if sep is None:
            return False
        # Clear far↔near separation in the image ⇒ two posts were marked
        return max(float(sep[0]), float(sep[1])) >= 40.0

    def add(self, side: str, xy: tuple[int, int]) -> int:
        bucket = {
            ("far", "L"): self.far_l,
            ("far", "R"): self.far_r,
            ("near", "L"): self.near_l,
            ("near", "R"): self.near_r,
        }[(self.mode, side)]
        bucket.append(xy)
        if len(bucket) > 2:
            del bucket[:-2]
        tag = "BOTTOM" if len(bucket) == 1 else "TOP"
        print(f"  {side} {self.mode.upper()} {tag}: {xy}")
        return len(bucket)

    def clear(self) -> None:
        self.far_l.clear()
        self.far_r.clear()
        self.near_l.clear()
        self.near_r.clear()
        print("  Cleared all click marks")

    def undo_far(self) -> str | None:
        """Undo last Align click (reverse of L far→near, then R far→near)."""
        if self.near_r:
            self.near_r.pop()
            print("  Undo RIGHT near-post click")
            return "R"
        if self.far_r:
            self.far_r.pop()
            print("  Undo RIGHT far-post click")
            return "R"
        if self.near_l:
            self.near_l.pop()
            print("  Undo LEFT near-post click")
            return "L"
        if self.far_l:
            self.far_l.pop()
            print("  Undo LEFT far-post click")
            return "L"
        return None

    def draw_on(
        self,
        img_l: np.ndarray,
        img_r: np.ndarray,
        P1: np.ndarray | None = None,
        P2: np.ndarray | None = None,
        pos_l: np.ndarray | None = None,
        pos_r: np.ndarray | None = None,
    ) -> list[str]:
        """Draw clicks; if paired L/R exist, triangulate and annotate distances."""
        debug_lines: list[str] = []

        # Prefer camera vertical VP (pitch); click∩ only if P missing / parallel fail
        vp_l = resolve_post_vp(P1, self.far_l, self.near_l)
        vp_r = resolve_post_vp(P2, self.far_r, self.near_r)

        def _draw(img, pts, color, *, far: bool, vp: tuple[float, float] | None):
            # Wizard order: 1st = bar/bottom, 2nd = sky/top (ignore image Y)
            names = ("FAR BOT", "FAR TOP") if far else ("NEAR BAR", "NEAR SKY")
            for i, (x, y) in enumerate(pts):
                cv2.circle(img, (x, y), 14, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 10, color, -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 10, (255, 255, 255), 2, cv2.LINE_AA)
                put_label(
                    img,
                    names[i] if i < 2 else f"{i+1}",
                    (x + 14, y - 10),
                    color,
                    0.50,
                    2,
                )
            # Frame edge ← bar → vertical VP (same VP for both posts on this cam)
            if len(pts) >= 2:
                draw_post_ray(img, pts[0], pts[1], color, thickness=3, vp=vp)

        _draw(img_l, self.far_l, COL_CLICK_FAR, far=True, vp=vp_l)
        _draw(img_r, self.far_r, COL_CLICK_FAR, far=True, vp=vp_r)
        _draw(img_l, self.near_l, COL_CLICK_NEAR, far=False, vp=vp_l)
        _draw(img_r, self.near_r, COL_CLICK_NEAR, far=False, vp=vp_r)

        if P1 is None or P2 is None or pos_l is None or pos_r is None:
            return debug_lines

        def _pair(name: str, pts_l: list, pts_r: list, color):
            n = min(len(pts_l), len(pts_r))
            for i in range(n):
                xyz = triangulate_3d(P1, P2, pts_l[i], pts_r[i])
                if xyz is None:
                    debug_lines.append(f"{name}{i+1}: triangulate failed")
                    continue
                d_l = dist3(xyz, pos_l)
                d_r = dist3(xyz, pos_r)
                elev_l = elevation_from_horizontal(pos_l, xyz)
                elev_r = elevation_from_horizontal(pos_r, xyz)
                x, y, z = map(float, xyz)
                msg = (
                    f"{name}{i+1}: XYZ=({x:+.2f},{y:+.2f},{z:+.2f})  "
                    f"dL={d_l:.2f}m dR={d_r:.2f}m  elevL={elev_l:.0f}° elevR={elev_r:.0f}°"
                )
                debug_lines.append(msg)
                for img, P, pt in ((img_l, P1, pts_l[i]), (img_r, P2, pts_r[i])):
                    put_label(
                        img,
                        f"dL={d_l:.2f} dR={d_r:.2f} Y={y:.2f}",
                        (pt[0] + 8, pt[1] + 16),
                        color,
                        0.4,
                        1,
                    )

        _pair("Far", self.far_l, self.far_r, COL_CLICK_FAR)
        _pair("Near", self.near_l, self.near_r, COL_CLICK_NEAR)
        return debug_lines

    def to_dict(self) -> dict:
        return {
            "far_left": self.far_l,
            "far_right": self.far_r,
            "near_left": self.near_l,
            "near_right": self.near_r,
        }

    def load_dict(self, data: dict) -> None:
        self.far_l = [(int(p[0]), int(p[1])) for p in data.get("far_left", [])]
        self.far_r = [(int(p[0]), int(p[1])) for p in data.get("far_right", [])]
        self.near_l = [(int(p[0]), int(p[1])) for p in data.get("near_left", [])]
        self.near_r = [(int(p[0]), int(p[1])) for p in data.get("near_right", [])]


# ─── Ball (YOLO + triangulation vs the Z=0 plane) ────────────────────────────

def default_ball_model() -> str:
    custom = PROJECT_ROOT / "models" / "football_yolov8n.pt"
    return str(custom) if custom.exists() else COCO_MODEL


def resolve_yolo_device(preferred: str | None = None) -> str:
    """
    Pick inference device. Laptop --from-pi should land on CUDA/MPS;
    Pi edge never loads YOLO. Explicit preferred wins over auto.
    """
    want = (preferred if preferred is not None else YOLO_DEVICE) or "auto"
    want = str(want).strip().lower()
    if want not in ("", "auto"):
        return want
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def load_ball_model(
    model_str: str,
    *,
    device: str | None = None,
) -> tuple[YOLO, list[int] | None]:
    path = Path(model_str)
    if not path.is_absolute():
        full = PROJECT_ROOT / path
        if full.exists():
            path = full
    is_coco = path.name == COCO_MODEL
    dev = resolve_yolo_device(device)
    print(
        f"Loading {'COCO sports-ball' if is_coco else 'custom'} model: {path}  "
        f"(device={dev})"
    )
    model = YOLO(str(path))
    try:
        model.fuse()
    except Exception:
        pass
    # Warm the chosen device once so first clip isn't a cold CUDA start
    try:
        import torch

        torch_dev = f"cuda:{dev}" if str(dev).isdigit() else dev
        model.to(torch_dev)
        if torch.cuda.is_available() and str(dev) not in ("cpu", "mps"):
            # Dual-frame warmup matches live stereo predict shape
            import numpy as np

            blank = np.zeros((640, 640, 3), dtype=np.uint8)
            model.predict(
                [blank, blank],
                imgsz=max(416, int(IMAGE_SIZE)),
                device=dev,
                verbose=False,
            )
            torch.cuda.synchronize()
    except Exception:
        pass
    return model, ([SPORTS_BALL_CLASS] if is_coco else None)


def _plausible_ball_xyxy(
    xyxy,
    shape_hw: tuple[int, int],
    *,
    min_frac: float = 0.00015,
    max_frac: float = 0.12,
    max_aspect: float = 3.2,
) -> bool:
    """Reject tiny speckles and giant furniture / whole-frame false positives."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if h < 2 or w < 2:
        return False
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    if bw < 2.0 or bh < 2.0:
        return False
    frac = (bw * bh) / float(w * h)
    if frac < min_frac or frac > max_frac:
        return False
    aspect = max(bw, bh) / max(min(bw, bh), 1e-6)
    return aspect <= max_aspect


def detect_both(
    model: YOLO,
    frame_l,
    frame_r,
    conf: float,
    classes: list[int] | None,
    imgsz: int = IMAGE_SIZE,
    device: str | None = None,
):
    dev = resolve_yolo_device(device)
    kw: dict = dict(
        conf=conf,
        imgsz=int(imgsz),
        verbose=False,
        device=dev,
        max_det=5,
        iou=0.5,
    )
    # FP16 on small balls (NOIR / far) dropped recall hard on Quadro — stay FP32
    if classes:
        kw["classes"] = classes
    results = model.predict([frame_l, frame_r], **kw)

    def best(res, shape_hw):
        if res.boxes is None or len(res.boxes) == 0:
            return None
        boxes = res.boxes
        order = boxes.conf.argsort(descending=True)
        for idx in order:
            i = int(idx)
            xyxy = boxes.xyxy[i].cpu().numpy()
            if not _plausible_ball_xyxy(xyxy, shape_hw):
                continue
            c = float(boxes.conf[i])
            cx = 0.5 * (xyxy[0] + xyxy[2])
            cy = 0.5 * (xyxy[1] + xyxy[3])
            return cx, cy, c, xyxy
        return None

    return (
        best(results[0], frame_l.shape[:2]),
        best(results[1], frame_r.shape[:2]),
    )


class BallDetectScheduler:
    """
    Motion-gated YOLO with adaptive stride.

    - Idle (no motion, no track): skip YOLO entirely.
    - First motion frame: run YOLO immediately (no delay).
    - Near plane or moving fast: every near_stride frames (default 1 = every frame).
    - Hunting after motion, before 3D: every search_stride frames.
    - Deep in field / coasting: every idle_stride frames; reuse last boxes.
    """

    def __init__(
        self,
        idle_stride: int = IDLE_YOLO_STRIDE,
        search_stride: int = SEARCH_STRIDE,
        near_stride: int = NEAR_STRIDE,
        stale_frames: int = STALE_DET_FRAMES,
    ) -> None:
        self.idle_stride = max(1, int(idle_stride))
        self.search_stride = max(1, int(search_stride))
        self.near_stride = max(1, int(near_stride))
        self.stale_frames = max(1, int(stale_frames))
        self.frame_i = 0
        self.since_yolo = 10**9
        self.last_dets: tuple = (None, None)
        self.last_xyz: np.ndarray | None = None
        self.prev_xyz: np.ndarray | None = None
        self.last_xyz_t: float | None = None
        self.armed_until = 0
        self.last_mode = "idle"
        self.yolo_runs = 0
        self._last_speed = 0.0
        # Consecutive note_track(None) calls — since_yolo alone never goes stale
        # when near_stride=1 (every YOLO run resets it).
        self._miss_xyz = 0

    def reset(self) -> None:
        self.frame_i = 0
        self.since_yolo = 10**9
        self.last_dets = (None, None)
        self.last_xyz = None
        self.prev_xyz = None
        self.last_xyz_t = None
        self.armed_until = 0
        self.last_mode = "idle"
        self.yolo_runs = 0
        self._last_speed = 0.0
        self._miss_xyz = 0

    def should_run(self, has_motion: bool, now: float, force: bool = False) -> tuple[bool, str]:
        self.frame_i += 1
        self.since_yolo += 1
        if force:
            self.last_mode = "force"
            return True, self.last_mode

        was_idle = self.frame_i > self.armed_until
        if has_motion:
            self.armed_until = self.frame_i + ARM_AFTER_MOTION

        near = False
        fast = self._last_speed >= FAST_SPEED_M_S
        if self.last_xyz is not None:
            near = abs(float(self.last_xyz[2])) <= NEAR_PLANE_Z_M

        # Score zone — still frequent so GOAL/WIDE calls stay reliable.
        if near or fast:
            self.armed_until = max(self.armed_until, self.frame_i + ARM_AFTER_MOTION)
            self.last_mode = "near" if near else "fast"
            return self.since_yolo >= self.near_stride, self.last_mode

        # Have a track but deep / coasting — rare YOLO.
        if self.last_xyz is not None and self.frame_i <= self.armed_until:
            self.last_mode = "coast"
            return self.since_yolo >= self.idle_stride, self.last_mode

        # Motion wake or brief search with no 3D yet.
        if has_motion or self.frame_i <= self.armed_until:
            self.last_mode = "motion" if has_motion else "search"
            if was_idle and has_motion:
                return True, self.last_mode
            return self.since_yolo >= self.search_stride, self.last_mode

        self.last_mode = "idle"
        return False, self.last_mode

    def note_yolo(self, dets: tuple, now: float) -> None:
        self.last_dets = dets
        self.since_yolo = 0
        self.yolo_runs += 1

    def note_track(self, xyz: np.ndarray | None, now: float) -> None:
        if xyz is None:
            self._miss_xyz += 1
            # Clear when YOLO hasn't run recently OR when many consecutive
            # empty 3D results (near mode runs YOLO every frame, so since_yolo
            # alone never reaches stale_frames).
            if self.since_yolo >= self.stale_frames or self._miss_xyz >= self.stale_frames:
                self.last_xyz = None
                self.prev_xyz = None
                self.last_xyz_t = None
                self._last_speed = 0.0
                self._miss_xyz = 0
            return
        self._miss_xyz = 0
        if self.last_xyz is not None and self.last_xyz_t is not None:
            dt = max(now - self.last_xyz_t, 1e-3)
            self._last_speed = float(np.linalg.norm(xyz - self.last_xyz) / dt)
            self.prev_xyz = self.last_xyz.copy()
        else:
            self._last_speed = 0.0
        self.last_xyz = np.asarray(xyz, dtype=np.float64).reshape(3).copy()
        self.last_xyz_t = now
        self.armed_until = max(self.armed_until, self.frame_i + ARM_AFTER_MOTION)

    def held_dets(self) -> tuple:
        if self.since_yolo > self.stale_frames:
            return (None, None)
        return self.last_dets

    def status(self) -> str:
        return f"yolo={self.last_mode} runs={self.yolo_runs}"


def estimate_ball_xyz(
    det_l,
    det_r,
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    *,
    face_correct: bool = True,
) -> np.ndarray | None:
    if det_l is None or det_r is None:
        return None
    if face_correct:
        pt_l, pt_r, _c, _r = calib_centres_from_dets(
            det_l, det_r, pos_l, pos_r, P1, P2,
        )
    else:
        # Live / decide: YOLO box centre is the ball centre — SW/SE face
        # nudge is for bar-looking-up calib and systematically biases Z.
        pt_l = (float(det_l[0]), float(det_l[1]))
        pt_r = (float(det_r[0]), float(det_r[1]))
    xyz = triangulate_3d(P1, P2, pt_l, pt_r)
    if xyz is None:
        return None
    if reproj_err_px(P1, xyz, pt_l) > REPROJ_MAX_PX:
        return None
    if reproj_err_px(P2, xyz, pt_r) > REPROJ_MAX_PX:
        return None
    return xyz


def plane_side_label(z: float, eps: float = PLANE_CROSS_M) -> str:
    """Z > 0 entering (field), Z ≈ 0 on plane, Z < 0 past/through."""
    if z > eps:
        return "entering"
    if z < -eps:
        return "past"
    return "on plane"


def _project_post_uv(
    P: np.ndarray,
    post_x: float,
    y: float,
) -> np.ndarray | None:
    cand = project_world(P, np.array([post_x, y, 0.0], dtype=np.float64))
    if cand is None:
        return None
    if not all(math.isfinite(v) for v in cand):
        return None
    if max(abs(cand[0]), abs(cand[1])) > 1e5:
        return None
    return np.array(cand, dtype=np.float64)


def _ordered_bot_top(
    pts: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    BOT then TOP from wizard click order (not image Y).

    1st click = bar / bottom of upright, 2nd = sky / top.
    Near post often sits at the TOP of the frame: the bar-end click can be
    higher on the screen than the sky-end click after rotate/flip — image Y
    must not reorder them.
    """
    if len(pts) < 2:
        return None
    bot = np.array(pts[0], dtype=np.float64)
    top = np.array(pts[1], dtype=np.float64)
    if float(np.linalg.norm(top - bot)) < 4.0:
        return None
    return bot, top


def _pick_post_x(
    P: np.ndarray,
    bot: np.ndarray,
    top: np.ndarray,
    half: float,
    y0: float,
    y1: float,
    preferred: float | None = None,
) -> float:
    """Choose ±half whose projection is closest to the click segment."""
    mid = 0.5 * (bot + top)
    y_mid = 0.5 * (y0 + y1)
    candidates = [half, -half]
    if preferred is not None:
        candidates = [preferred] + [c for c in candidates if abs(c - preferred) > 1e-9]

    best_x = candidates[0]
    best_d = float("inf")
    for px in candidates:
        cand = _project_post_uv(P, px, y_mid)
        if cand is None:
            cand = _project_post_uv(P, px, y1)
        if cand is None:
            continue
        d = float(np.linalg.norm(cand - mid))
        if d < best_d:
            best_d = d
            best_x = px
    return float(best_x)


def estimate_posts_from_clicks(
    clicks: ClickState,
    P1: np.ndarray,
    P2: np.ndarray,
) -> tuple[tuple[float, float, float] | None, str]:
    """
    Triangulate far + near post marks.

    Returns ((baseline_m, left_post_x, right_post_x), note) on success, or
    (None, error) with a concrete reason — never a silent/config fallback.

    Pairs by wizard click order (0=bar/bottom, 1=sky/top) on L with same index on R.
    """
    if not clicks.both_posts_ready():
        return None, "Need far+near bar/sky marks on both cameras (8 clicks)"

    def _mean_x(
        pts_l: list[tuple[int, int]],
        pts_r: list[tuple[int, int]],
        label: str,
    ) -> tuple[float | None, str]:
        xs: list[float] = []
        zs: list[float] = []
        n = min(len(pts_l), len(pts_r), 2)
        fails = 0
        for i in range(n):
            xyz = triangulate_3d(P1, P2, pts_l[i], pts_r[i])
            if xyz is None:
                fails += 1
                continue
            xs.append(float(xyz[0]))
            zs.append(float(xyz[2]))
        if not xs:
            return None, (
                f"{label} post: stereo triangulation failed on all {fails} marks — "
                "L and R must click the same physical point"
            )
        tight = [x for x, z in zip(xs, zs) if abs(z) <= 3.0]
        use = tight if tight else xs
        return float(sum(use) / len(use)), (
            f"{label}: n={len(use)}/{len(xs)}  Z≈{sum(zs)/len(zs):+.2f}m"
        )

    x_far, far_note = _mean_x(clicks.far_l, clicks.far_r, "far")
    if x_far is None:
        return None, far_note
    x_near, near_note = _mean_x(clicks.near_l, clicks.near_r, "near")
    if x_near is None:
        return None, near_note

    span = abs(x_far - x_near)
    if span < 0.15:
        sep = clicks.far_near_image_sep_px()
        sep_txt = (
            f"L={sep[0]:.0f}px R={sep[1]:.0f}px"
            if sep is not None
            else "n/a"
        )
        # Looking up / side-entry near post: correct clicks still collapse in
        # stereo. Lock with config goal width (stacked_view) instead of failing.
        if clicks.stereo_width_unusable(span):
            return None, (
                f"stacked_view stereo X span {span:.3f}m (image gap {sep_txt}) "
                f"[far X={x_far:+.3f} near X={x_near:+.3f}]"
            )
        return None, (
            f"Far and near triangulate to the same place "
            f"(stereo X span {span:.3f}m < 0.15m, image gap {sep_txt}) — "
            f"check L/R marks match the same two uprights "
            f"[far X={x_far:+.3f} near X={x_near:+.3f}]"
        )

    mid = 0.5 * (x_far + x_near)
    left_x = min(x_far, x_near) - mid
    right_x = max(x_far, x_near) - mid
    baseline = right_x - left_x
    note = (
        f"posts from clicks  baseline {baseline:.3f}m  "
        f"L {left_x:+.3f}  R {right_x:+.3f}  "
        f"(raw far {x_far:+.3f} near {x_near:+.3f})  "
        f"[{far_note}; {near_note}]"
    )
    return (baseline, left_x, right_x), note


def overlay_snap_to_clicks(
    P: np.ndarray,
    pts: list[tuple[int, int]],
    post_x: float,
    y0: float,
    y1: float,
) -> tuple[np.ndarray | None, float, str, float | None]:
    """
    2D post alignment: map the theoretical upright onto your BOT→TOP clicks
    exactly (similarity = scale + rotate + translate).

    Click order is BOT then TOP (wizard order) — image Y is ignored, so the
    near-post bar end may sit higher on screen than the sky end. The closer of
    ±post is used if the preferred post_x is a poor match.

    Returns (2x3 affine, mean endpoint error px, note, pinned_post_x).
    """
    ordered = _ordered_bot_top(pts)
    if ordered is None:
        return None, -1.0, "need BOTTOM and TOP clicks", None
    bot, top = ordered
    dst = top - bot
    dst_len = float(np.linalg.norm(dst))
    if dst_len < 4.0:
        return None, -1.0, "BOT and TOP are too close", None

    half = abs(float(post_x)) if abs(float(post_x)) > 1e-6 else 0.5
    post_x = _pick_post_x(P, bot, top, half, y0, y1, preferred=float(post_x))

    # Sample the infinite upright; prefer endpoints near the click segment height.
    y_lo = min(float(y0), POST_RAY_Y_LO)
    y_hi = max(float(y1), POST_RAY_Y_HI * 0.25, 8.0)
    sb = _project_post_uv(P, post_x, y_hi)
    sa = None
    for t in np.linspace(0.0, 0.9, 24):
        y = float(y_lo + t * (y_hi - y_lo))
        cand = _project_post_uv(P, post_x, y)
        if cand is not None:
            sa = cand
            break
    if sa is None or sb is None:
        return None, -1.0, "far post did not project", None

    src = sb - sa
    src_len = float(np.linalg.norm(src))
    if src_len < 4.0:
        return None, -1.0, "far post projection is too short", None
    # Direction should agree after BOT/TOP ordering; flip if needed
    if float(np.dot(src, dst)) <= 0.0:
        bot, top = top, bot
        dst = top - bot
        if float(np.dot(src, dst)) <= 0.0:
            return None, -1.0, "clicks are not along the post", None

    # Similarity: sa → bot, sb → top (exact for both endpoints)
    scale = dst_len / src_len
    ang = math.atan2(dst[1], dst[0]) - math.atan2(src[1], src[0])
    c, s = math.cos(ang), math.sin(ang)
    rot = scale * np.array([[c, -s], [s, c]], dtype=np.float64)
    tcol = bot - rot @ sa
    affine = np.hstack([rot, tcol.reshape(2, 1)])

    def _apply(p: np.ndarray) -> np.ndarray:
        return rot @ p + tcol

    err = 0.5 * (
        float(np.linalg.norm(_apply(sa) - bot))
        + float(np.linalg.norm(_apply(sb) - top))
    )
    deg = math.degrees(ang)
    return (
        affine,
        err,
        f"pinned to clicks  scale {scale:.2f}×  rot {deg:+.1f}°  err {err:.1f}px",
        float(post_x),
    )


def reproj_err_px(P: np.ndarray, xyz: np.ndarray, uv: tuple[float, float]) -> float:
    pred = project_world(P, xyz)
    if pred is None:
        return 1e9
    return math.hypot(pred[0] - uv[0], pred[1] - uv[1])


def inside_posts(x: float, baseline: float, radius: float = 0.0) -> bool:
    """
    True if the ball is between the posts.

    radius=0 → centre strictly inside (matches live_ball_call GOAL band).
    radius>0 → whole-ball disk must clear the uprights.
    """
    half = baseline / 2.0
    if radius <= 1e-9:
        return abs(float(x)) < half - POST_CENTER_EPS_M
    return abs(float(x)) + radius <= half + POST_MARGIN_M


def outside_posts(x: float, baseline: float, radius: float = 0.0) -> bool:
    """True if clearly outside the posts (centre or whole-ball)."""
    half = baseline / 2.0
    if radius <= 1e-9:
        return abs(float(x)) > half + POST_CENTER_EPS_M
    return abs(float(x)) - radius >= half + POST_MARGIN_M


def on_post_line(x: float, baseline: float, radius: float = 0.0) -> bool:
    """Centre (or disk) lands on an upright at X=±baseline/2."""
    # Remainder band between inside/outside — avoids float holes at the edges
    return (not inside_posts(x, baseline, radius)) and (
        not outside_posts(x, baseline, radius)
    )


def live_ball_call(
    x: float,
    z: float,
    baseline: float,
    radius: float = 0.0,
) -> str:
    """
    Call from triangulated ball *centre* at the goal plane.

    At / through the plane (Z ≤ plane_cross), X vs posts decides:
      goal  — centre strictly between the posts
      post  — centre on an upright (± POST_CENTER_EPS_M)
      wide  — centre outside / behind an upright (not a goal)

    Decisive Calls should pass the interpolated Z=0 point's X here.
    `radius` is ignored for the Call (kept for API compat); use centre only.
    """
    _ = radius
    if z > PLANE_CROSS_M:
        return "approaching" if inside_posts(x, baseline, 0.0) else "wide_field"
    # On/through plane — X alone; behind the post laterally is WIDE
    if inside_posts(x, baseline, 0.0):
        return "goal"
    if outside_posts(x, baseline, 0.0):
        return "wide"
    return "post"


def update_call_latch(
    call: str,
    z: float | None,
    now: float,
    state: dict,
) -> str:
    """Latch GOAL/WIDE/POST briefly after a crossing, but never if 1-cam/gone."""
    if call in ("none", "one", "reject"):
        if call == "none":
            state["prev_z"] = None
            state["latch"] = None
        return call

    prev_z = state.get("prev_z")
    decisive = ("goal", "wide", "post")
    if (
        z is not None
        and prev_z is not None
        and prev_z > PLANE_CROSS_M
        and z <= PLANE_CROSS_M
        and call in decisive
    ):
        state["latch"] = call
        state["latch_until"] = now + CALL_LATCH_S
        print(f"  Plane crossed → {call.upper()}")
    state["prev_z"] = z

    # Priority if readings fight: WIDE > POST > GOAL (never keep a stale GOAL)
    if call == "wide":
        state["latch"] = "wide"
        return "wide"
    if call == "post":
        state["latch"] = "post"
        return "post"

    latch = state.get("latch")
    until = float(state.get("latch_until") or 0.0)
    if latch in decisive and now < until:
        return latch
    return call


def call_style(call: str) -> tuple[tuple[int, int, int], str, bool]:
    """colour, short label, pulse. Empty label = do not highlight."""
    if call == "approaching":
        return COL_CALL_BLUE, "IN FIELD", True
    if call == "wide_field":
        return COL_CALL_BLUE, "WIDE", True
    if call == "goal":
        return COL_CALL_GREEN, "GOAL", False
    if call == "post":
        return COL_CALL_BLUE, "ON POST", False
    if call == "wide":
        return COL_CALL_RED, "WIDE", False
    return (80, 80, 80), "", False


def draw_flash_border(img: np.ndarray, color: tuple[int, int, int], now: float, pulse: bool) -> None:
    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return
    if pulse:
        thick = 6 + int(6 * (0.5 + 0.5 * math.sin(now * 14.0)))
    else:
        thick = 10
    thick = max(4, min(thick, min(h, w) // 8))
    cv2.rectangle(img, (2, 2), (w - 3, h - 3), color, thick)


def paint_ball_box(img: np.ndarray, det, color: tuple[int, int, int], label: str) -> None:
    if det is None:
        return
    x1, y1, x2, y2 = map(int, det[3])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.circle(img, (int(det[0]), int(det[1])), 5, color, -1)
    if label:
        put_label(img, label, (x1, max(20, y1 - 8)), color, 0.48, 2)


def paint_ball_pair(
    disp_l: np.ndarray,
    disp_r: np.ndarray,
    det_l,
    det_r,
    P1: np.ndarray,
    P2: np.ndarray,
    pos_l: np.ndarray,
    pos_r: np.ndarray,
    baseline: float,
    now: float,
    latch_state: dict,
) -> tuple[str, str]:
    """Draw the ball AFTER the grid. No coloured frame unless 3D from BOTH cameras."""
    if det_l is None and det_r is None:
        update_call_latch("none", None, now, latch_state)
        return "", "none"

    if det_l is None or det_r is None:
        update_call_latch("one", None, now, latch_state)
        paint_ball_box(disp_l, det_l, COL_BALL, "")
        paint_ball_box(disp_r, det_r, COL_BALL, "")
        which = "L only" if det_r is None else "R only"
        half = baseline / 2.0
        return f"dbg  {which}  (need both for 3D)  posts ±{half:.2f}m", "one"

    pt_l, pt_r, _corr, _rough = calib_centres_from_dets(
        det_l, det_r, pos_l, pos_r, P1, P2,
    )
    pos3d = triangulate_3d(P1, P2, pt_l, pt_r)
    if pos3d is None:
        update_call_latch("reject", None, now, latch_state)
        paint_ball_box(disp_l, det_l, COL_BALL, "")
        paint_ball_box(disp_r, det_r, COL_BALL, "")
        return "dbg  both seen  3D failed", "reject"

    x, y, z = map(float, pos3d)
    err_l = reproj_err_px(P1, pos3d, pt_l)
    err_r = reproj_err_px(P2, pos3d, pt_r)
    if err_l > REPROJ_MAX_PX or err_r > REPROJ_MAX_PX:
        update_call_latch("reject", None, now, latch_state)
        paint_ball_box(disp_l, det_l, COL_BALL, "")
        paint_ball_box(disp_r, det_r, COL_BALL, "")
        return (
            f"dbg  3D mismatch  reproj L{err_l:.0f}px R{err_r:.0f}px  "
            f"(ignore call)"
        ), "reject"

    raw = live_ball_call(x, z, baseline, 0.0)
    call = update_call_latch(raw, z, now, latch_state)
    color, banner, pulse = call_style(call)
    if banner:
        paint_ball_box(disp_l, det_l, color, banner)
        paint_ball_box(disp_r, det_r, color, banner)
        draw_flash_border(disp_l, color, now, pulse)
        draw_flash_border(disp_r, color, now, pulse)
    else:
        paint_ball_box(disp_l, det_l, COL_BALL, "")
        paint_ball_box(disp_r, det_r, COL_BALL, "")

    half = baseline / 2.0
    in_posts = inside_posts(x, baseline, 0.0)
    line = (
        f"dbg  X={x:+.2f} centre posts±{half:.2f} "
        f"{'IN' if in_posts else 'OUT'}  "
        f"Y={y:+.2f}  Z={z:+.2f} ({plane_side_label(z)})  "
        f"reproj {err_l:.0f}/{err_r:.0f}px"
        + (f"  {banner}" if banner else "")
    )
    return line, call


def compact_ball_status(ball_line: str, ball_call: str, yolo_mode: str = "") -> str:
    """One short status line for the live HUD."""
    _, banner, _ = call_style(ball_call)
    if banner:
        core = banner
    elif "need both" in ball_line:
        core = "1-cam"
    elif "ignore" in ball_line or "mismatch" in ball_line:
        core = "reject"
    elif "3D failed" in ball_line:
        core = "no-3D"
    elif ball_line.startswith("dbg"):
        # Pull Z if present
        zbit = ""
        if "Z=" in ball_line:
            try:
                zbit = ball_line.split("Z=")[1].split()[0]
                zbit = f"Z{zbit}"
            except (IndexError, ValueError):
                zbit = "track"
        core = zbit or "track"
    else:
        core = "—"
    mode = f" · {yolo_mode}" if yolo_mode else ""
    return f"{core}{mode}"


# ─── Save / load ─────────────────────────────────────────────────────────────

def save_plane(
    baseline_m: float,
    behind_m: float,
    h_angle: float,
    v_angle: float,
    extend_up_m: float,
    focal_px: float,
    img_w: int,
    img_h: int,
    clicks: ClickState,
    rotate_deg: int,
    h_left: float | None = None,
    h_right: float | None = None,
    v_left: float | None = None,
    v_right: float | None = None,
    roll_l: float = 0.0,
    roll_r: float = 0.0,
    snap_l: np.ndarray | None = None,
    snap_r: np.ndarray | None = None,
    left_index: int | None = None,
    right_index: int | None = None,
    flip_ud: bool = False,
) -> None:
    PLANE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline_m": baseline_m,
        "cam_behind_post_m": behind_m,
        "h_angle_deg": h_angle,
        "h_left_deg": h_left if h_left is not None else h_angle,
        "h_right_deg": h_right if h_right is not None else -abs(h_angle),
        "v_angle_deg": v_angle,
        "v_left_deg": v_left if v_left is not None else v_angle,
        "v_right_deg": v_right if v_right is not None else v_angle,
        "roll_left_deg": roll_l,
        "roll_right_deg": roll_r,
        "overlay_snap_left": None if snap_l is None else snap_l.tolist(),
        "overlay_snap_right": None if snap_r is None else snap_r.tolist(),
        "extend_up_m": extend_up_m,
        "focal_px": focal_px,
        "image_width": img_w,
        "image_height": img_h,
        "cameras_sideways": cfg.CAMERAS_SIDEWAYS,
        "rotate_deg": rotate_deg,
        "flip_ud": bool(flip_ud),
        "left_index": left_index,
        "right_index": right_index,
        "plane": {
            "origin": "midpoint of crossbar on the goal plane",
            "equation": "Z = 0 (goal plane / posts / crossbar)",
            "cameras_z": -behind_m,
            "left_post_x": -baseline_m / 2.0,
            "right_post_x": baseline_m / 2.0,
            "crossbar_y": 0.0,
            "posts_infinite": True,
            "aligned_from_clicks": True,
            "note": (
                "Y > 0 is above the bar; Z > 0 is into the field; cameras at Z = −behind. "
                "baseline_m is always tape/config; Align only sets overlay snaps."
            ),
        },
        "clicks": clicks.to_dict(),
        "camera": "B0332 + LN013 NOIR",
    }
    PLANE_PATH.write_text(json.dumps(payload, indent=2))
    if left_index is not None and right_index is not None:
        save_cameras(left_index, right_index)
    print(f"Saved → {PLANE_PATH}")
    print(json.dumps(payload, indent=2))


def load_plane() -> dict | None:
    if not PLANE_PATH.exists():
        return None
    try:
        return json.loads(PLANE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None


# ─── Main ────────────────────────────────────────────────────────────────────

def _require_both(left, right, name: str) -> bool | None:
    """True if both set, False if neither, None if only one (invalid)."""
    if left and right:
        return True
    if left or right:
        print(f"ERROR: provide BOTH --{name}-left and --{name}-right.", file=sys.stderr)
        return None
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Goal-plane overlay / click calibration test")
    parser.add_argument("--left", type=int, default=0)
    parser.add_argument("--right", type=int, default=1)
    parser.add_argument(
        "--video-left", type=str, default=None,
        help="Left-camera video (use with --video-right instead of live cameras)",
    )
    parser.add_argument(
        "--video-right", type=str, default=None,
        help="Right-camera video (use with --video-left instead of live cameras)",
    )
    parser.add_argument(
        "--image-left", type=str, default=None,
        help="Left-camera still (jpg/png/…). Use with --image-right",
    )
    parser.add_argument(
        "--image-right", type=str, default=None,
        help="Right-camera still (jpg/png/…). Use with --image-left",
    )
    parser.add_argument("--baseline", type=float, default=cfg.BASELINE_M)
    parser.add_argument(
        "--behind", type=float, default=cfg.CAM_BEHIND_POST_M,
        help="Lens centre behind the field-side post face (metres)",
    )
    parser.add_argument("--h-angle", type=float, default=cfg.H_ANGLE_DEG)
    parser.add_argument("--v-angle", type=float, default=cfg.V_ANGLE_DEG)
    parser.add_argument("--extend", type=float, default=4.0,
                        help="How far above the bar to draw the plane (metres)")
    parser.add_argument("--focal", type=float, default=None)
    parser.add_argument(
        "--rotate", type=int, default=None, choices=(0, 90, 270),
        help="Rotate landscape frames: 90=CW, 270=CCW, 0=off "
             f"(default {cfg.SIDEWAYS_ROTATE_DEG} from stereo_config)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Ball detector. Default: models/football_yolov8n.pt if present, else yolov8n.pt",
    )
    parser.add_argument("--conf", type=float, default=CONFIDENCE)
    parser.add_argument(
        "--imgsz", type=int, default=IMAGE_SIZE,
        help=f"YOLO inference size (default {IMAGE_SIZE}; try 320 for more FPS)",
    )
    parser.add_argument(
        "--yolo-stride", type=int, default=IDLE_YOLO_STRIDE,
        help="When ball is deep in field, run YOLO every N frames (default 3)",
    )
    parser.add_argument("--no-ball", action="store_true", help="Start with ball detection off (B toggles)")
    parser.add_argument(
        "--no-motion-gate", action="store_true",
        help="Always consider the scene 'moving' (YOLO scheduling only by near/fast/stride)",
    )
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("Probing cameras 0–5:")
        for i in range(6):
            try:
                cap = open_camera(i)
                print(f"  → {i} OK")
                cap.release()
                time.sleep(0.3)
            except RuntimeError as e:
                print(f"  → {i} FAIL: {e}")
        return 0

    if (args.video_left or args.video_right) and (args.image_left or args.image_right):
        print("ERROR: use either --video-* or --image-*, not both.", file=sys.stderr)
        return 1
    want_video = _require_both(args.video_left, args.video_right, "video")
    want_image = _require_both(args.image_left, args.image_right, "image")
    if want_video is None or want_image is None:
        return 1
    if not want_video and not want_image and args.left == args.right:
        print("ERROR: --left and --right must differ", file=sys.stderr)
        return 1

    source = "live"
    if want_image:
        source = "still"
    elif want_video:
        source = "video"

    h_angle = float(args.h_angle)
    h_left = float(h_angle)
    h_right = -float(h_angle)
    v_angle = float(args.v_angle)
    extend_up = float(args.extend)
    baseline = float(args.baseline)
    behind = float(args.behind)
    if baseline <= 0:
        print("ERROR: --baseline must be > 0", file=sys.stderr)
        return 1
    if behind < 0:
        print("ERROR: --behind must be >= 0", file=sys.stderr)
        return 1
    rotate_deg = int(args.rotate) if args.rotate is not None else int(cfg.SIDEWAYS_ROTATE_DEG)
    if rotate_deg not in (0, 90, 270):
        rotate_deg = 90
    clicks = ClickState()
    snap_l: np.ndarray | None = None
    snap_r: np.ndarray | None = None
    ball_on = not bool(args.no_ball)
    show_labels = False
    paused = source != "live"
    model: YOLO | None = None
    ball_classes: list[int] | None = None
    ball_dets: tuple = (None, None)
    ball_sched = BallDetectScheduler(idle_stride=int(args.yolo_stride))
    motion_l = SkyMotionDetector(warmup_frames=8)
    motion_r = SkyMotionDetector(warmup_frames=8)
    yolo_imgsz = max(160, int(args.imgsz))
    motion_gate = not bool(args.no_motion_gate)
    ball_latch: dict = {"prev_z": None, "latch": None, "latch_until": 0.0}
    panel_split_x = 0
    frame_i = 0
    fps_ema = 0.0
    last_t = time.time()
    video_n = 0
    play_fps = 30.0
    src_l = f"cam {args.left}"
    src_r = f"cam {args.right}"

    mouse = {"x": 0, "y": 0, "clicked": False}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["x"] = x
            mouse["y"] = y
            mouse["clicked"] = True

    cap_l = cap_r = None
    frame_l: np.ndarray | None = None
    frame_r: np.ndarray | None = None
    try:
        if source == "still":
            path_l = resolve_media_path(args.image_left, "Image")
            path_r = resolve_media_path(args.image_right, "Image")
            print(f"\nOpening left still:  {path_l}")
            frame_l = load_still(path_l)
            print(f"Opening right still: {path_r}")
            frame_r = load_still(path_r)
            src_l, src_r = path_l.name, path_r.name
            probe_l, probe_r = frame_l, frame_r
        elif source == "video":
            path_l = resolve_media_path(args.video_left, "Video")
            path_r = resolve_media_path(args.video_right, "Video")
            if is_still_path(path_l) or is_still_path(path_r):
                if not (is_still_path(path_l) and is_still_path(path_r)):
                    print(
                        "ERROR: mix of still and video. Use two images or two videos.",
                        file=sys.stderr,
                    )
                    return 1
                source = "still"
                paused = True
                print(f"\nOpening left still:  {path_l}")
                frame_l = load_still(path_l)
                print(f"Opening right still: {path_r}")
                frame_r = load_still(path_r)
                src_l, src_r = path_l.name, path_r.name
                probe_l, probe_r = frame_l, frame_r
            else:
                print(f"\nOpening left video:  {path_l}")
                cap_l = open_video(path_l)
                print(f"Opening right video: {path_r}")
                cap_r = open_video(path_r)
                src_l, src_r = path_l.name, path_r.name
                video_n = min(video_frame_count(cap_l), video_frame_count(cap_r))
                play_fps = min(video_fps(cap_l), video_fps(cap_r))
                ok_l, probe_l = read_cam(cap_l)
                ok_r, probe_r = read_cam(cap_r)
                if not ok_l or probe_l is None or not ok_r or probe_r is None:
                    print("ERROR: could not read initial video frames.", file=sys.stderr)
                    return 1
                seek_videos(cap_l, cap_r, 0, video_n)
                paused = False
        else:
            print(f"\nOpening left camera ({args.left})...")
            cap_l = open_camera(args.left)
            time.sleep(0.5)
            print(f"Opening right camera ({args.right})...")
            cap_r = open_camera(args.right)
            ok_l, probe_l = read_cam(cap_l)
            ok_r, probe_r = read_cam(cap_r)
            if not ok_l or probe_l is None or not ok_r or probe_r is None:
                print("ERROR: could not read initial frames.", file=sys.stderr)
                return 1

        view_probe_l = orient_frame(probe_l, rotate_deg)
        view_probe_r = orient_frame(probe_r, rotate_deg)
        img_w, img_h = view_probe_l.shape[1], view_probe_l.shape[0]
        img_w_r, img_h_r = view_probe_r.shape[1], view_probe_r.shape[0]
        raw_l_wh = (probe_l.shape[1], probe_l.shape[0])
        raw_r_wh = (probe_r.shape[1], probe_r.shape[0])
        if raw_l_wh != (img_w, img_h) or raw_r_wh != (img_w_r, img_h_r):
            print(
                f"  Oriented landscape → portrait ({rotate_label(rotate_deg)}): "
                f"L {raw_l_wh[0]}×{raw_l_wh[1]}→{img_w}×{img_h}  "
                f"R {raw_r_wh[0]}×{raw_r_wh[1]}→{img_w_r}×{img_h_r}"
            )
        elif rotate_deg and cfg.CAMERAS_SIDEWAYS:
            print(
                f"  Frames already portrait — no rotate applied "
                f"(O still cycles {rotate_label(rotate_deg)})"
            )
        if (img_w, img_h) != (img_w_r, img_h_r):
            print(
                f"WARNING: left is {img_w}×{img_h}, right is {img_w_r}×{img_h_r}. "
                "Projection uses each view's own size."
            )
        if args.focal is not None:
            focal_px, focal_src = float(args.focal), "CLI"
            focal_r = focal_px * (img_w_r / img_w) if img_w else focal_px
        else:
            focal_px, focal_src = cfg.get_focal_px(img_w)
            focal_r, _ = cfg.get_focal_px(img_w_r)

        cfg.print_summary(focal_px, focal_src, behind_m=behind)
        extra = ""
        if source == "video":
            extra = (
                f"Video replay: {src_l} | {src_r}  ({video_n} frames @ {play_fps:.1f} fps)\n"
                "SPACE pause  A/D seek  (files loop and stay in sync)\n"
            )
        elif source == "still":
            extra = f"Still pair: {src_l} | {src_r}\n"
        print(
            f"Posts {baseline:.2f} m apart.  L/R = behind the goal, facing the field.\n"
            f"{extra}"
            "Blue = in field (whole ball between posts).  Green = through + between.  "
            "Red = through but wide.  Need both cameras.\n"
            "Click BOTTOM then TOP of the far post — overlay slides with the yellow line.\n"
            f"Ball YOLO: motion-wake (same frame), near-plane every frame, "
            f"else every {ball_sched.idle_stride} · imgsz={yolo_imgsz}"
            f"{'' if motion_gate else ' · motion-gate OFF'}.\n"
        )

        xyz_l, xyz_r = cfg.camera_positions(baseline, behind)
        pos_l = np.array(xyz_l)
        pos_r = np.array(xyz_r)
        post_l = np.array([-baseline / 2.0, 0.0, 0.0])
        post_r = np.array([baseline / 2.0, 0.0, 0.0])

        def build_projs():
            P1 = make_proj_for_side(
                "left", pos_l, h_left, v_angle, focal_px, img_w, img_h,
            )
            P2 = make_proj_for_side(
                "right", pos_r, h_right, v_angle, focal_r, img_w_r, img_h_r,
            )
            return P1, P2

        P1, P2 = build_projs()

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1600, 900)
        cv2.setMouseCallback(WINDOW, on_mouse)
        layout = {
            "x0": 0, "y0": 0, "nw": 1, "nh": 1,
            "src_w": 1, "src_h": 1, "split_x": 0, "bar_h": 0, "pair_h": 1,
        }

        while True:
            if source != "still" and (not paused or frame_l is None or frame_r is None):
                assert cap_l is not None and cap_r is not None
                ok_l, next_l = read_cam(cap_l)
                ok_r, next_r = read_cam(cap_r)
                if source == "video" and (not ok_l or next_l is None or not ok_r or next_r is None):
                    seek_videos(cap_l, cap_r, 0, video_n)
                    ok_l, next_l = read_cam(cap_l)
                    ok_r, next_r = read_cam(cap_r)
                    ball_dets = (None, None)
                    ball_sched.reset()
                    motion_l.reset()
                    motion_r.reset()
                if not ok_l or next_l is None or not ok_r or next_r is None:
                    time.sleep(0.02)
                    continue
                frame_l, frame_r = next_l, next_r
                if source == "live" or not paused:
                    # New frame pair — scheduler decides whether to re-run YOLO
                    pass

            if frame_l is None or frame_r is None:
                time.sleep(0.02)
                continue

            view_l = orient_frame(frame_l, rotate_deg)
            view_r = orient_frame(frame_r, rotate_deg)
            img_w, img_h = view_l.shape[1], view_l.shape[0]
            img_w_r, img_h_r = view_r.shape[1], view_r.shape[0]
            if args.focal is not None:
                focal_px = float(args.focal)
                focal_r = focal_px * (img_w_r / img_w) if img_w else focal_px
            else:
                focal_px, _ = cfg.get_focal_px(img_w)
                focal_r, _ = cfg.get_focal_px(img_w_r)

            # Rebuild projection if angles / size / rotate changed
            P1, P2 = build_projs()

            now = time.time()
            dt = max(now - last_t, 1e-6)
            last_t = now
            fps_ema = (1.0 / dt) if frame_i == 0 else (0.9 * fps_ema + 0.1 / dt)
            frame_i += 1

            disp_l = view_l.copy()
            disp_r = view_r.copy()
            _, y_vis, _ = cfg.lowest_visible_on_far_post(baseline, behind, v_angle)
            y_vis = max(0.0, float(y_vis))
            draw_goal_plane(
                disp_l, P1, baseline, extend_up, pos_l, pos_r, "L",
                show_point_labels=show_labels, y_vis_min=y_vis, affine=snap_l,
            )
            draw_goal_plane(
                disp_r, P2, baseline, extend_up, pos_l, pos_r, "R",
                show_point_labels=show_labels, y_vis_min=y_vis, affine=snap_r,
            )
            click_dbg = clicks.draw_on(disp_l, disp_r, P1, P2, pos_l, pos_r)

            ball_line = ""
            ball_call = "none"
            if ball_on:
                if model is None:
                    model, ball_classes = load_ball_model(args.model or default_ball_model())
                # Still: one YOLO. Video pause: freeze last dets. Live/play: schedule.
                do_infer = True
                if source == "still":
                    do_infer = ball_sched.yolo_runs == 0
                elif source == "video" and paused:
                    do_infer = False
                if do_infer:
                    mr_l = motion_l.process(view_l)
                    mr_r = motion_r.process(view_r)
                    has_motion = (not motion_gate) or bool(mr_l.blobs) or bool(mr_r.blobs)
                    force = source == "still"
                    run_yolo, _yolo_mode = ball_sched.should_run(has_motion, now, force=force)
                    if run_yolo:
                        ball_dets = detect_both(
                            model, view_l, view_r, args.conf, ball_classes, imgsz=yolo_imgsz,
                        )
                        ball_sched.note_yolo(ball_dets, now)
                        xyz = estimate_ball_xyz(
                            ball_dets[0], ball_dets[1], P1, P2, pos_l, pos_r,
                        )
                        ball_sched.note_track(xyz, now)
                    else:
                        ball_dets = ball_sched.held_dets()
                        if ball_sched.last_mode == "idle":
                            ball_dets = (None, None)
                ball_line, ball_call = paint_ball_pair(
                    disp_l, disp_r, ball_dets[0], ball_dets[1],
                    P1, P2, pos_l, pos_r, baseline, now, ball_latch,
                )
                if ball_line:
                    ball_line = f"{ball_line}  {ball_sched.status()}"
                else:
                    ball_line = f"dbg  {ball_sched.status()}"
            else:
                ball_dets = (None, None)

            draw_camera_hud(disp_l, "L", rotate_deg)
            draw_camera_hud(disp_r, "R", rotate_deg)

            combo, panel_split_x = side_by_side_full(disp_l, disp_r)
            color, banner, pulse = call_style(ball_call)
            if banner:
                draw_flash_border(combo, color, now, pulse)
            pair_h = combo.shape[0]

            src_note = ""
            if source == "video" and cap_l is not None:
                nxt = int(cap_l.get(cv2.CAP_PROP_POS_FRAMES) or 0)
                shown = max(1, nxt)
                src_note = f"  {shown}/{video_n}"
            lines = [
                f"L {src_l}  R {src_r}  |  posts {baseline:.2f}m  "
                f"ball Ø{cfg.BALL_DIAMETER_M*100:.0f}cm  "
                f"HL{h_left:.0f} HR{h_right:.0f} V{v_angle:.0f}  visY≥{y_vis:.2f}m  "
                f"{fps_ema:.0f}fps  {rotate_label(rotate_deg)}{src_note}",
            ]
            if ball_line:
                lines.append(ball_line)
            lines.extend(click_dbg[:1])
            packed, bar_h = attach_status_bar(
                combo, lines,
                accent_color=color if banner else None,
                accent_line=ball_line,
            )

            win = window_client_size() or (1600, 900)
            canvas, x0, y0, nw, nh = letterbox(packed, win[0], win[1])
            layout.update({
                "x0": x0, "y0": y0, "nw": nw, "nh": nh,
                "src_w": packed.shape[1], "src_h": packed.shape[0],
                "split_x": panel_split_x, "bar_h": bar_h, "pair_h": pair_h,
            })
            cv2.imshow(WINDOW, canvas)

            if mouse["clicked"]:
                mouse["clicked"] = False
                mx, my = mouse["x"], mouse["y"]
                nw, nh = layout["nw"], layout["nh"]
                if nw > 0 and nh > 0:
                    x0, y0 = layout["x0"], layout["y0"]
                    if x0 <= mx < x0 + nw and y0 <= my < y0 + nh:
                        sx = (mx - x0) * layout["src_w"] / nw
                        sy = (my - y0) * layout["src_h"] / nh
                        pair_h = layout["pair_h"]
                        split_x = layout["split_x"]
                        if 0 <= sy < pair_h:
                            if sx < split_x and split_x > 0:
                                x = max(0, min(view_l.shape[1] - 1, int(sx * view_l.shape[1] / split_x)))
                                y = max(0, min(view_l.shape[0] - 1, int(sy * view_l.shape[0] / pair_h)))
                                n = clicks.add("L", (x, y))
                                if clicks.mode == "far" and n >= 2:
                                    half = baseline / 2.0
                                    aff, _moved, note, _px = overlay_snap_to_clicks(
                                        P1, clicks.far_l, +half, 0.0, extend_up,
                                    )
                                    if aff is None:
                                        print(f"  Left snap skipped — {note}")
                                    else:
                                        snap_l = aff
                                        print(f"  Left overlay moved with yellow post  {note}")
                            elif layout["src_w"] > split_x:
                                lx = sx - split_x
                                rw = layout["src_w"] - split_x
                                x = max(0, min(view_r.shape[1] - 1, int(lx * view_r.shape[1] / rw)))
                                y = max(0, min(view_r.shape[0] - 1, int(sy * view_r.shape[0] / pair_h)))
                                n = clicks.add("R", (x, y))
                                if clicks.mode == "far" and n >= 2:
                                    half = baseline / 2.0
                                    aff, _moved, note, _px = overlay_snap_to_clicks(
                                        P2, clicks.far_r, -half, 0.0, extend_up,
                                    )
                                    if aff is None:
                                        print(f"  Right snap skipped — {note}")
                                    else:
                                        snap_r = aff
                                        print(f"  Right overlay moved with yellow post  {note}")

            if source == "video":
                delay = 30 if paused else max(1, int(round(1000.0 / play_fps)))
            elif source == "still":
                delay = 30
            else:
                delay = 1
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif source == "video" and key == 32:  # SPACE
                paused = not paused
                print(f"  Video {'PAUSED' if paused else 'PLAY'}")
            elif source == "video" and cap_l is not None and cap_r is not None and key in (
                ord("a"), ord("A"), ord("d"), ord("D"),
            ):
                step = max(1, int(round(play_fps)))
                nxt = int(cap_l.get(cv2.CAP_PROP_POS_FRAMES) or 0)
                current = max(0, nxt - 1)
                target = current - step if key in (ord("a"), ord("A")) else current + step
                seek_videos(cap_l, cap_r, target, video_n)
                frame_l = frame_r = None
                ball_dets = (None, None)
                ball_sched.reset()
                motion_l.reset()
                motion_r.reset()
                print(f"  Seek → frame {max(0, min(target, max(video_n - 1, 0)))}/{video_n}")
            elif key in (ord("f"), ord("F")):
                clicks.mode = "far"
                print("Click mode: FAR post")
            elif key in (ord("n"), ord("N")):
                clicks.mode = "near"
                print("Click mode: NEAR post")
            elif key in (ord("c"), ord("C")):
                clicks.clear()
            elif key == ord("["):
                h_left = max(1.0, h_left - 1.0)
                h_right = min(-1.0, h_right + 1.0)
                snap_l = snap_r = None
                print(f"  H → L {h_left:.1f}°  R {h_right:.1f}°  (overlay snap cleared)")
            elif key == ord("]"):
                h_left = min(120.0, h_left + 1.0)
                h_right = max(-120.0, h_right - 1.0)
                snap_l = snap_r = None
                print(f"  H → L {h_left:.1f}°  R {h_right:.1f}°  (overlay snap cleared)")
            elif key == ord("-"):
                v_angle = max(0.0, v_angle - 1.0)
                snap_l = snap_r = None
                print(f"  V_ANGLE → {v_angle:.1f}°  (overlay snap cleared)")
            elif key == ord("="):
                v_angle = min(89.0, v_angle + 1.0)
                snap_l = snap_r = None
                print(f"  V_ANGLE → {v_angle:.1f}°  (overlay snap cleared)")
            elif key == ord(","):
                extend_up = max(1.0, extend_up - 0.5)
                print(f"  extend_up → {extend_up:.1f} m")
            elif key == ord("."):
                extend_up = min(20.0, extend_up + 0.5)
                print(f"  extend_up → {extend_up:.1f} m")
            elif key in (ord("k"), ord("K")):
                half = baseline / 2.0
                did = False
                if len(clicks.far_l) >= 2:
                    aff, _moved, note, _px = overlay_snap_to_clicks(
                        P1, clicks.far_l, +half, 0.0, extend_up,
                    )
                    if aff is None:
                        print(f"  Left snap skipped — {note}")
                    else:
                        snap_l = aff
                        print(f"  Left overlay moved with yellow post  {note}")
                    did = True
                if len(clicks.far_r) >= 2:
                    aff, _moved, note, _px = overlay_snap_to_clicks(
                        P2, clicks.far_r, -half, 0.0, extend_up,
                    )
                    if aff is None:
                        print(f"  Right snap skipped — {note}")
                    else:
                        snap_r = aff
                        print(f"  Right overlay moved with yellow post  {note}")
                    did = True
                if not did:
                    print("  Click BOTTOM then TOP of the far post, then K if needed")
            elif key in (ord("r"), ord("R")):
                h_left = float(cfg.H_ANGLE_DEG)
                h_right = -float(cfg.H_ANGLE_DEG)
                v_angle = float(cfg.V_ANGLE_DEG)
                snap_l = snap_r = None
                print(f"  Reset overlay → HL={h_left:.1f} HR={h_right:.1f} V={v_angle:.1f}")
            elif key in (ord("b"), ord("B")):
                ball_on = not ball_on
                ball_dets = (None, None)
                ball_sched.reset()
                motion_l.reset()
                motion_r.reset()
                ball_latch["prev_z"] = None
                ball_latch["latch"] = None
                print(f"  Ball detection {'ON' if ball_on else 'OFF'}")
            elif key in (ord("d"), ord("D")):
                show_labels = not show_labels
                print(f"  Landmark distance labels {'ON' if show_labels else 'OFF'}")
            elif key in (ord("o"), ord("O")):
                rotate_deg = {90: 270, 270: 0, 0: 90}.get(rotate_deg, 90)
                clicks.clear()
                snap_l = snap_r = None
                ball_dets = (None, None)
                ball_sched.reset()
                motion_l.reset()
                motion_r.reset()
                print(f"  {rotate_label(rotate_deg)}  (clicks cleared)")
            elif key in (ord("s"), ord("S")):
                save_plane(
                    baseline, behind, abs(h_left), v_angle, extend_up,
                    focal_px, img_w, img_h, clicks, rotate_deg,
                    h_left=h_left, h_right=h_right,
                    v_left=v_angle, v_right=v_angle,
                    snap_l=snap_l, snap_r=snap_r,
                )
            elif key in (ord("l"), ord("L")):
                data = load_plane()
                if data is None:
                    print("  No plane.json found")
                else:
                    h_left = float(data.get("h_left_deg", data.get("h_angle_deg", h_left)))
                    h_right = float(data.get("h_right_deg", -abs(h_left)))
                    v_angle = float(data.get("v_angle_deg", v_angle))
                    extend_up = float(data.get("extend_up_m", extend_up))
                    # behind_m stays from CLI/config — load only post snaps / angles
                    rd = int(data.get("rotate_deg", rotate_deg))
                    if rd in (0, 90, 270) and rd != rotate_deg:
                        rotate_deg = rd
                        ball_dets = (None, None)
                        ball_sched.reset()
                        motion_l.reset()
                        motion_r.reset()
                    clicks.load_dict(data.get("clicks", {}))
                    sl = data.get("overlay_snap_left")
                    sr = data.get("overlay_snap_right")
                    snap_l = None if sl is None else np.array(sl, dtype=np.float64)
                    snap_r = None if sr is None else np.array(sr, dtype=np.float64)
                    print(
                        f"  Loaded {PLANE_PATH}  HL={h_left:.1f} HR={h_right:.1f} "
                        f"V={v_angle:.1f}  behind={behind:.3f} m (config)  {rotate_label(rotate_deg)}"
                    )

    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    finally:
        if cap_l is not None:
            cap_l.release()
        if cap_r is not None:
            cap_r.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
