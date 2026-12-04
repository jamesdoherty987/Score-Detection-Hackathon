"""
Pi capture — LIVE TCP preview + motion clips.

No YOLO here. Laptop runs YOLO with --from-pi.

  LIVE:   TCP stream over Ethernet (port 8765) + arm/disarm (HKCT)
  Clips:  TCP upload to laptop :8767 first; share folder is fallback
  Detect: laptop D over TCP (DETECT_ON file is fallback only)
"""

from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from hawkeye import clip_stream as cstream
from hawkeye import event_package as pkg
from hawkeye import preview_stream as pstream
from hawkeye import stereo_config as cfg
from hawkeye import stereo_plane_calib as plane
from hawkeye.cam_orient import load_cam_orient, orient_side
from hawkeye.settings import apply_settings, get_settings
from hawkeye.auto_exposure import (
    SkySoftwareGain,
    adapt_exposure_for_sky,
    balance_stereo_software_gains,
    frame_brightness,
    match_exposure_from_ref,
    prefer_short_shutter,
)
from hawkeye.sky_motion import SkyMotionDetector, is_significant_motion

WINDOW = "Hawkeye Edge (Pi)"


def _write_pair_mp4(
    path_l: Path,
    path_r: Path,
    frames_l: list[np.ndarray],
    frames_r: list[np.ndarray],
    fps: float,
) -> None:
    if not frames_l or not frames_r:
        raise RuntimeError("no frames to write")
    h, w = frames_l[0].shape[:2]
    hr, wr = frames_r[0].shape[:2]
    # MPEG-4 rejects wild timebases (fps_ema can spike on tiny dt).
    write_fps = float(np.clip(round(float(fps) or 25.0), 8, 60))

    def _open(path: Path, size: tuple[int, int]) -> cv2.VideoWriter:
        for tag in ("mp4v", "MJPG", "XVID"):
            # Keep .mp4 paths; try alternate fourcc if mp4v rejects the timebase.
            fourcc = cv2.VideoWriter_fourcc(*tag)
            vw = cv2.VideoWriter(str(path), fourcc, write_fps, size)
            if vw.isOpened():
                return vw
            vw.release()
        raise RuntimeError(
            f"VideoWriter failed for {path.name} @ {write_fps:.0f} fps "
            f"{size[0]}x{size[1]}"
        )

    wl = _open(path_l, (w, h))
    wr_w = _open(path_r, (wr, hr))
    try:
        for fl, fr in zip(frames_l, frames_r):
            if fl.shape[0] != h or fl.shape[1] != w:
                fl = cv2.resize(fl, (w, h))
            if fr.shape[0] != hr or fr.shape[1] != wr:
                fr = cv2.resize(fr, (wr, hr))
            wl.write(fl)
            wr_w.write(fr)
    finally:
        wl.release()
        wr_w.release()


def main(argv: list[str] | None = None) -> int:
    settings = get_settings(reload=True)
    parser = argparse.ArgumentParser(
        description="Hawkeye Pi capture — LIVE preview; motion clips when laptop arms D",
    )
    parser.add_argument(
        "--left", type=str, default=None,
        help="Left cam: index (4), /dev/video4, or /dev/v4l/by-path/…-video-index0",
    )
    parser.add_argument(
        "--right", type=str, default=None,
        help="Right cam: index (1), /dev/video1, or /dev/v4l/by-path/…-video-index0",
    )
    parser.add_argument(
        "--out", type=str, default=str(pkg.DEFAULT_PI_EVENTS),
        help="Clip staging / share fallback folder "
             f"(default: {pkg.DEFAULT_PI_EVENTS})",
    )
    parser.add_argument(
        "--clip-port",
        type=int,
        default=int(
            getattr(settings, "clip_port", cstream.DEFAULT_CLIP_PORT)
            or cstream.DEFAULT_CLIP_PORT
        ),
        help=f"Laptop TCP port for clip upload (default {cstream.DEFAULT_CLIP_PORT})",
    )
    parser.add_argument("--rotate", type=int, default=None, choices=(0, 90, 270))
    parser.add_argument("--pre-roll", type=float, default=settings.pre_roll_s)
    parser.add_argument("--lost-s", type=float, default=settings.lost_s)
    parser.add_argument(
        "--max-s", type=float, default=settings.max_buffer_s,
        help="Hard cap on one event length (seconds)",
    )
    parser.add_argument("--cooldown-s", type=float, default=settings.motion_cooldown_s)
    parser.add_argument(
        "--process-every", type=int, default=max(1, settings.process_every),
        help="Run motion every Nth frame (save CPU)",
    )
    parser.add_argument(
        "--force-detect",
        action="store_true",
        help="Ignore DETECT_ON file (always motion/REC) — debug only",
    )
    parser.add_argument(
        "--preview-fps",
        type=float,
        default=20.0,
        help="Target LIVE TCP stream rate (default 20). Not used for detection.",
    )
    parser.add_argument(
        "--preview-port",
        type=int,
        default=int(getattr(settings, "preview_port", pstream.DEFAULT_PORT) or pstream.DEFAULT_PORT),
        help=f"TCP port for LIVE stream (default {pstream.DEFAULT_PORT})",
    )
    parser.add_argument("--preview", action="store_true", help="Show OpenCV preview on the Pi")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    if args.config:
        settings = get_settings(Path(args.config), reload=True)
    apply_settings(settings)

    if args.list:
        # USB cams only (never Pi ISP/codec nodes — those hang OpenCV)
        links = plane.list_working_cameras()
        if links:
            print("  USB capture nodes (use these with --left / --right):")
            for spec, hint in links:
                extra = f"  ({hint})" if hint else ""
                print(f"    {spec}{extra}")
            if len(links) >= 2:
                print(
                    "\n  Example:\n"
                    f"    python -m hawkeye.edge --out /mnt/share/pi_events "
                    f"--left {links[0][0]} --right {links[1][0]}"
                )
            found = plane.list_cameras()
            if found:
                print("\n  OpenCV indexes that open:")
                for i, sz in found:
                    print(f"    --left/--right {i}   OK  {sz}")
            return 0

        print("  No USB cameras found.")
        print(
            "  Only Pi built-in video nodes are present (codec/ISP) —\n"
            "  that usually means USB over-current / power dropped the cams.\n"
            "\n"
            "  Fix hardware first (don't keep re-running --list):\n"
            "    1. Power Pi from a wall USB-C PSU (5V/≥3A), not laptop USB-C\n"
            "    2. Unplug both cams, wait 5s, plug back in (short cables)\n"
            "    3. dmesg | tail -20     # should NOT spam 'over-current'\n"
            "    4. v4l2-ctl --list-devices   # should show Arducam / USB Camera\n"
            "    5. ls /dev/v4l/by-path/ | grep usb"
        )
        return 1

    out_requested = Path(args.out)
    events_dir: Path
    share_writable = False
    try:
        events_dir = pkg.ensure_events_dir(out_requested)
        share_writable = True
    except PermissionError as exc:
        local_fallback = Path.home() / "Hawkeye" / "pi_events_local"
        print(f"  ! {exc}")
        print(f"  → Using local staging {local_fallback} (TCP clips to laptop; share optional)")
        try:
            events_dir = pkg.ensure_events_dir(local_fallback)
        except PermissionError as exc2:
            print(f"ERROR: {exc2}", file=sys.stderr)
            return 1
        share_writable = False
    # Start LIVE-only unless laptop already armed (or --force-detect)
    if not args.force_detect and share_writable:
        pkg.set_detect_armed(events_dir, False)
    clip_port = int(args.clip_port)

    rotate_deg = int(args.rotate) if args.rotate is not None else int(cfg.SIDEWAYS_ROTATE_DEG)
    if rotate_deg not in (0, 90, 270):
        rotate_deg = 90
    # Per-cam orient from share (laptop L⟳/R⟳) — falls back to rotate_deg / FLIP_UD
    cam_orient = load_cam_orient(reload=True)
    print(f"  Orient   {cam_orient.label()}  ({cam_orient.path or 'defaults'})")
    pre_roll_s = max(0.3, float(args.pre_roll))
    lost_s = max(0.3, float(args.lost_s))
    max_s = max(2.0, float(args.max_s))
    cooldown_s = max(0.2, float(args.cooldown_s))
    process_every = max(1, int(args.process_every))

    def _parse_cam(raw: str | None) -> int | str | None:
        if raw is None:
            return None
        s = str(raw).strip()
        if not s:
            return None
        if s.isdigit():
            return int(s)
        return s

    left_spec = _parse_cam(args.left)
    right_spec = _parse_cam(args.right)

    try:
        cam_l, cam_r = plane.resolve_camera_pair(left_spec, right_spec)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    cap_w = max(160, int(getattr(settings, "capture_width", plane.DEFAULT_CAM_W)))
    cap_h = max(120, int(getattr(settings, "capture_height", plane.DEFAULT_CAM_H)))
    try:
        cap_l, cap_r = plane.open_camera_pair(
            cam_l, cam_r, width=cap_w, height=cap_h,
        )
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print(
            "  Tip: python -m hawkeye.edge --list\n"
            "       sudo fuser -k /dev/video* ; then use the --list paths "
            "(prefer /dev/v4l/by-path/…-video-index0)",
            file=sys.stderr,
        )
        return 1
    if isinstance(cam_l, int) and isinstance(cam_r, int):
        plane.save_cameras(cam_l, cam_r)

    sky_gain_l = SkySoftwareGain(label="L")
    sky_gain_r = SkySoftwareGain(label="R")
    outdoor_bright = False
    try:
        print(f"  {prefer_short_shutter(cap_l, label='L')}")
        print(f"  {prefer_short_shutter(cap_r, label='R')}")
        # Mild hw nudge if one eye is still much darker (sensors differ)
        ok_l0, fr_l0 = cap_l.read()
        ok_r0, fr_r0 = cap_r.read()
        b_l = frame_brightness(fr_l0) if ok_l0 and fr_l0 is not None else -1.0
        b_r = frame_brightness(fr_r0) if ok_r0 and fr_r0 is not None else -1.0
        if b_l >= 70.0 and 0.0 <= b_r < b_l - 25.0:
            msg = match_exposure_from_ref(cap_r, cap_l, label="R")
            if msg:
                print(f"  {msg}")
            ok_r0, fr_r0 = cap_r.read()
            b_r = frame_brightness(fr_r0) if ok_r0 and fr_r0 is not None else b_r
        elif b_r >= 70.0 and 0.0 <= b_l < b_r - 25.0:
            msg = match_exposure_from_ref(cap_l, cap_r, label="L")
            if msg:
                print(f"  {msg}")
            ok_l0, fr_l0 = cap_l.read()
            b_l = frame_brightness(fr_l0) if ok_l0 and fr_l0 is not None else b_l
        # Same displayed target on both eyes (sensors/lenses won't match in hw)
        for msg_s in balance_stereo_software_gains(
            sky_gain_l, sky_gain_r, b_l, b_r,
        ):
            print(f"  {msg_s}")
        if sky_gain_l.scale < 0.95 or sky_gain_r.scale < 0.95:
            outdoor_bright = True
    except Exception:
        pass

    # Outdoor sun + USB MJPEG glitches look like "whole-frame shake" and
    # block REC forever — relax mask / diff a bit when we know it's bright.
    motion_diff = int(settings.motion_diff_threshold)
    motion_mask = float(settings.motion_max_mask_frac)
    if outdoor_bright:
        motion_diff = min(motion_diff, 22)
        motion_mask = max(motion_mask, 0.12)
        print(
            f"  Outdoor motion  diff≤{motion_diff}  "
            f"max_mask≥{motion_mask:.3f}  (sun/USB-tolerant)",
            flush=True,
        )

    motion_l = SkyMotionDetector(
        warmup_frames=settings.motion_warmup_frames,
        min_blob_area=settings.motion_min_blob_area,
        max_blob_area=settings.motion_max_blob_area,
        diff_threshold=motion_diff,
        max_mask_frac=motion_mask,
    )
    motion_r = SkyMotionDetector(
        warmup_frames=settings.motion_warmup_frames,
        min_blob_area=settings.motion_min_blob_area,
        max_blob_area=settings.motion_max_blob_area,
        diff_threshold=motion_diff,
        max_mask_frac=motion_mask,
    )
    hit_need = max(1, int(settings.motion_hit_frames))
    # One-cam: same as both-cam when hit_frames=1 — preroll covers the lead-in
    hit_need_one = max(1, hit_need)
    motion_hits = 0
    both_hits = 0
    one_hits = 0

    preroll_n = 30
    preroll_l: deque[np.ndarray] = deque(maxlen=preroll_n)
    preroll_r: deque[np.ndarray] = deque(maxlen=preroll_n)
    recording = False
    rec_l: list[np.ndarray] = []
    rec_r: list[np.ndarray] = []
    rec_started = 0.0
    last_motion_t = -1e9
    motion_hold_until = 0.0
    cooldown_until = 0.0
    frame_i = 0
    fps_ema = 25.0
    t_prev = time.time()
    published = 0
    last_preview_t = 0.0
    preview_logged = False
    detect_armed = False
    last_detect_check_t = 0.0
    last_status_reason = ""
    last_reason_log_t = 0.0
    preview_write_n = 0
    preview_hz_t0 = time.time()
    publish_lock = threading.Lock()
    publish_busy = False
    preview_lock = threading.Lock()
    preview_busy = False
    preview_fps = float(np.clip(args.preview_fps, 1.0, 30.0))
    preview_every_s = 1.0 / preview_fps
    last_endpoint_t = 0.0
    # Only store NEW camera frames in preroll/REC (loop is much faster than USB)
    last_cam_seq_l = -1
    last_cam_seq_r = -1
    cam_fps_ema = 25.0
    last_new_frame_t = time.time()
    last_sky_adapt_t = 0.0
    sky_adapt_every_s = 2.5
    # L/R timestamp sync — skip REC pairs that are too far apart in time
    max_skew_s = float(plane.MAX_PAIR_SKEW_S)
    skew_sum_ms = 0.0
    skew_max_ms = 0.0
    skew_n = 0
    skew_dropped = 0
    rec_skew_sum_ms = 0.0
    rec_skew_max_ms = 0.0
    rec_skew_n = 0

    stream = pstream.PreviewServer(port=int(args.preview_port))
    stream.start()
    if share_writable:
        pstream.write_endpoint(events_dir, host=stream.advertised_ip, port=stream.port)
    last_endpoint_t = time.time()

    print(
        f"\n  Hawkeye Pi capture\n"
        f"  Cams     L={cam_l}  R={cam_r}  rotate={rotate_deg}  "
        f"capture={cap_w}×{cap_h}\n"
        f"  LIVE     TCP {stream.advertised_ip}:{stream.port}  "
        f"target {preview_fps:.0f} fps + arm/disarm (HKCT)\n"
        f"  Clips    TCP → laptop :{clip_port} first"
        f"{'; share fallback ' + str(events_dir) if share_writable else '; staging ' + str(events_dir)}\n"
        f"  Detect   OFF until laptop presses D (TCP; "
        f"{pkg.DETECT_ON_NAME} share is fallback)\n"
        f"  Sync     L/R pairs within {plane.MAX_PAIR_SKEW_S*1000:.0f}ms "
        f"(skewed pairs skipped for clips)\n"
        f"  Motion every {process_every} frame(s)  "
        f"need both-cams×{hit_need} or one-cam×{hit_need_one}  "
        f"thr={settings.motion_diff_threshold}  "
        f"min_area={settings.motion_min_blob_area:.0f}  "
        f"pre-roll={pre_roll_s:.1f}s  lost={lost_s:.1f}s  max={max_s:.1f}s\n"
        f"  Laptop:  python hawkeye.py --from-pi\n"
        f"  Stop: Ctrl+C"
        + ("  ·  local preview: Q quit" if args.preview else "")
        + "\n"
    )

    if args.preview:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)

    def _publish_async(
        frames_l: list[np.ndarray],
        frames_r: list[np.ndarray],
        fps: float,
        elapsed: float,
        skew_stats: dict | None = None,
    ) -> None:
        nonlocal published, publish_busy
        tmp: Path | None = None
        try:
            tmp = pkg.begin_package(events_dir)
            _write_pair_mp4(
                tmp / pkg.LEFT_NAME,
                tmp / pkg.RIGHT_NAME,
                frames_l,
                frames_r,
                fps,
            )
            meta_extra = dict(skew_stats or {})
            co = load_cam_orient()
            pkg.write_meta(
                tmp,
                left_index=cam_l if not isinstance(cam_l, str) else str(cam_l),
                right_index=cam_r if not isinstance(cam_r, str) else str(cam_r),
                rotate_deg=int(co.left.rotate_deg),
                rotate_left_deg=int(co.left.rotate_deg),
                rotate_right_deg=int(co.right.rotate_deg),
                flip_left=bool(co.left.flip_ud),
                flip_right=bool(co.right.flip_ud),
                fps=round(fps, 2),
                n_frames=len(frames_l),
                duration_s=round(elapsed, 2),
                source="edge_capture",
                max_pair_skew_ms=round(plane.MAX_PAIR_SKEW_S * 1000.0, 1),
                **meta_extra,
            )
            # Prefer TCP upload to the LIVE peer; share is fallback
            peer = stream.last_client_ip
            uploaded = False
            if peer:
                uploaded = cstream.upload_package(peer, clip_port, tmp)
            if uploaded:
                published += 1
                print(
                    f"  ✓ Clip uploaded via TCP → {peer}:{clip_port}  "
                    f"({len(frames_l)} frames ≈{elapsed:.1f}s)"
                )
                shutil.rmtree(tmp, ignore_errors=True)
                tmp = None
            elif share_writable:
                final = pkg.publish_package(tmp, events_dir)
                tmp = None
                published += 1
                print(
                    f"  ✓ Clip ready on share  {final.name}  "
                    f"({len(frames_l)} frames ≈{elapsed:.1f}s)  "
                    f"(TCP upload skipped/failed)"
                )
            else:
                print(
                    "  ERROR: TCP clip upload failed and share is not writable — "
                    "clip discarded",
                    file=sys.stderr,
                )
                if tmp is not None:
                    shutil.rmtree(tmp, ignore_errors=True)
                    tmp = None
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR publishing event: {exc}", file=sys.stderr)
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
        finally:
            with publish_lock:
                publish_busy = False

    # Threaded readers — one stalled V4L2 cam must not block the other
    reader_l = plane.LatestFrameCam(cap_l, "L", stale_s=1.5)
    reader_r = plane.LatestFrameCam(cap_r, "R", stale_s=1.5)
    last_reopen_l_t = 0.0
    last_reopen_r_t = 0.0
    reopen_every_s = 3.0
    stale_logged_l = False
    stale_logged_r = False
    # Raw UVC size before sideways rotate (H, W, C)
    raw_black_shape = (cap_h, cap_w, 3)

    def _black_raw(like: np.ndarray | None = None) -> np.ndarray:
        if like is not None:
            return np.zeros_like(like)
        return np.zeros(raw_black_shape, dtype=np.uint8)

    def _try_reopen(side: str) -> bool:
        nonlocal last_reopen_l_t, last_reopen_r_t, stale_logged_l, stale_logged_r
        now_r = time.time()
        if side == "L":
            if now_r - last_reopen_l_t < reopen_every_s:
                return False
            last_reopen_l_t = now_r
            spec = cam_l
            reader = reader_l
        else:
            if now_r - last_reopen_r_t < reopen_every_s:
                return False
            last_reopen_r_t = now_r
            spec = cam_r
            reader = reader_r
        print(f"  ! {side} camera stalled — reopening {spec!r}…", flush=True)
        try:
            # Release first — V4L2 won't open the same node twice, and this
            # unblocks a hung cap.read() on the reader thread.
            reader.drop_capture()
            time.sleep(0.35)
            new_cap = plane.open_one_camera(spec, width=cap_w, height=cap_h)
            try:
                prefer_short_shutter(new_cap, label=side)
            except Exception:
                pass
            reader.replace_capture(new_cap)
            if side == "L":
                stale_logged_l = False
            else:
                stale_logged_r = False
            print(f"  ✓ {side} camera reopened", flush=True)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"  ✗ {side} reopen failed: {exc}", file=sys.stderr, flush=True)
            return False

    print("  Waiting for first frames from both cameras…", flush=True)
    warm_deadline = time.time() + 4.0
    while time.time() < warm_deadline:
        ok_l0, _ = reader_l.read(retries=1)
        ok_r0, _ = reader_r.read(retries=1)
        if ok_l0 and ok_r0:
            print("  ✓ Both cameras delivering frames", flush=True)
            break
        time.sleep(0.05)
    else:
        print(
            "  ! One camera slow to start — continuing "
            f"(L={'ok' if reader_l.read(1)[0] else 'wait'} "
            f"R={'ok' if reader_r.read(1)[0] else 'wait'})",
            flush=True,
        )

    try:
        while True:
            ok_l, raw_l, ok_r, raw_r, skew_s, paired = plane.read_synced_pair(
                reader_l, reader_r, max_skew_s=max_skew_s,
            )
            if raw_l is None and raw_r is None:
                time.sleep(0.05)
                continue
            # Dead / stalled side → black stand-in (do NOT keep painting the last live frame)
            # Warmup: missing first frames is normal — only reopen after is_stale().
            if (not ok_l or raw_l is None) and reader_l.is_stale():
                if ok_r and raw_r is not None:
                    raw_l = _black_raw(raw_r)
                elif raw_l is None:
                    raw_l = _black_raw()
                if not stale_logged_l:
                    print(
                        f"  ! LEFT feed stale ({reader_l.stats()}) — "
                        "showing black until reopen",
                        flush=True,
                    )
                    stale_logged_l = True
                _try_reopen("L")
            elif not ok_l or raw_l is None:
                # Still warming up — hold last/black without reopen spam
                if raw_l is None:
                    raw_l = _black_raw(raw_r)
            if (not ok_r or raw_r is None) and reader_r.is_stale():
                if ok_l and raw_l is not None and raw_l.mean() > 1:
                    raw_r = _black_raw(raw_l)
                elif raw_r is None:
                    raw_r = _black_raw(raw_l)
                if not stale_logged_r:
                    print(
                        f"  ! RIGHT feed stale ({reader_r.stats()}) — "
                        "showing black until reopen",
                        flush=True,
                    )
                    stale_logged_r = True
                _try_reopen("R")
            elif not ok_r or raw_r is None:
                if raw_r is None:
                    raw_r = _black_raw(raw_l)

            now = time.time()
            dt = max(1e-3, now - t_prev)
            t_prev = now
            fps_ema = float(np.clip(0.9 * fps_ema + 0.1 * (1.0 / dt), 1.0, 60.0))
            if paired and skew_s < 900.0:
                skew_ms = skew_s * 1000.0
                skew_sum_ms += skew_ms
                skew_max_ms = max(skew_max_ms, skew_ms)
                skew_n += 1
            # Loop Hz ≠ camera Hz. Store at most ~30 fps of unique frames.
            seq_l = reader_l.frame_seq()
            seq_r = reader_r.frame_seq()
            new_l = seq_l != last_cam_seq_l
            new_r = seq_r != last_cam_seq_r
            min_frame_gap = 1.0 / 30.0
            new_cam = (new_l or new_r) and (now - last_new_frame_t) >= min_frame_gap
            if new_l:
                last_cam_seq_l = seq_l
            if new_r:
                last_cam_seq_r = seq_r
            if new_cam:
                cam_dt = max(min_frame_gap, now - last_new_frame_t)
                last_new_frame_t = now
                cam_fps_ema = float(
                    np.clip(0.9 * cam_fps_ema + 0.1 * (1.0 / cam_dt), 12.0, 30.0)
                )
                # Only adapt while disarmed — scale/exp pops look like shake
                # and block motion→REC (no clips → no laptop replay).
                if (
                    (now - last_sky_adapt_t) >= sky_adapt_every_s
                    and not recording
                    and not detect_armed
                ):
                    last_sky_adapt_t = now
                    try:
                        msg_l = adapt_exposure_for_sky(
                            reader_l.cap, raw_l, label="L",
                        )
                        msg_r = adapt_exposure_for_sky(
                            reader_r.cap, raw_r, label="R",
                        )
                        bl = frame_brightness(raw_l) if raw_l is not None else -1.0
                        br = frame_brightness(raw_r) if raw_r is not None else -1.0
                        # Mild hw nudge only — software balance equalizes display
                        try:
                            if bl >= 70.0 and 0.0 <= br < bl - 25.0:
                                msg_m = match_exposure_from_ref(
                                    reader_r.cap, reader_l.cap, label="R",
                                )
                                if msg_m:
                                    print(f"  · {msg_m}", flush=True)
                            elif br >= 70.0 and 0.0 <= bl < br - 25.0:
                                msg_m = match_exposure_from_ref(
                                    reader_l.cap, reader_r.cap, label="L",
                                )
                                if msg_m:
                                    print(f"  · {msg_m}", flush=True)
                        except Exception:
                            pass
                        bal = balance_stereo_software_gains(
                            sky_gain_l, sky_gain_r, bl, br,
                        )
                        if bal:
                            motion_l.reset()
                            motion_r.reset()
                            for msg_s in bal:
                                print(f"  · {msg_s}", flush=True)
                        if msg_l:
                            print(f"  · {msg_l}", flush=True)
                        if msg_r:
                            print(f"  · {msg_r}", flush=True)
                    except Exception:
                        pass

            # Sensor at hw floor outdoors → software darken for LIVE/motion/REC
            if raw_l is not None:
                raw_l = sky_gain_l.apply(raw_l)
            if raw_r is not None:
                raw_r = sky_gain_r.apply(raw_r)

            if preroll_l.maxlen != preroll_n:
                preroll_l = deque(preroll_l, maxlen=preroll_n)
                preroll_r = deque(preroll_r, maxlen=preroll_n)

            # Only keep time-synced pairs in preroll / REC (stereo needs same instant)
            if new_cam and paired and not recording:
                preroll_l.append(raw_l)
                preroll_r.append(raw_r)
            elif new_cam and not paired:
                skew_dropped += 1

            # REC hot path: skip rotate on the capture thread (biggest hitch).
            # Orient only when we actually write a LIVE JPEG (async).
            cam_orient = load_cam_orient()  # picks up laptop L⟳/R⟳ via share mtime
            if recording:
                view_l = view_r = None
            else:
                view_l = orient_side(raw_l, "left", cam_orient)
                view_r = orient_side(raw_r, "right", cam_orient)

            # Arm: TCP HKCT preferred; DETECT_ON share file is fallback
            if args.force_detect:
                want_detect = True
            elif now - last_detect_check_t >= 0.25:
                last_detect_check_t = now
                if stream.tcp_arm_active:
                    want_detect = stream.armed
                elif share_writable:
                    want_detect = pkg.detect_is_armed(events_dir)
                else:
                    want_detect = False
            else:
                want_detect = detect_armed

            if want_detect != detect_armed:
                detect_armed = want_detect
                motion_hits = both_hits = one_hits = 0
                if detect_armed:
                    print("  -> DETECT ON (laptop armed) - motion clips enabled")
                    motion_l.reset()
                    motion_r.reset()
                    cooldown_until = now + 0.5
                else:
                    print("  -> DETECT OFF - LIVE preview only (no motion/REC)")
                    if recording:
                        print("  (dropped in-progress REC - detect disarmed)")
                    recording = False
                    rec_l, rec_r = [], []
                    motion_l.reset()
                    motion_r.reset()

            # Motion before preview so LIVE status can flash on the laptop while it happens
            motion = False
            motion_seen = False
            hit_l = hit_r = False
            status_reason = "watch"
            status_note = "Watching for motion on both cameras"
            status_need = hit_need
            if not detect_armed:
                status_reason = "detect_off"
                status_note = "Detect OFF — press D on the laptop"
            elif now < cooldown_until:
                status_reason = "cooldown"
                left = max(0.0, cooldown_until - now)
                status_note = f"Cooldowning after last clip ({left:.1f}s)"
            elif recording:
                status_reason = "recording"
                status_note = "Recording motion clip…"
            # Motion always on fixed-size RAW — switching sizes on REC start
            # crashed accumulateWeighted (idle was oriented/scaled, REC was 160×120).
            rec_motion_grace = recording and (now - rec_started) < 0.35
            motion_stride = 3 if recording else process_every
            if detect_armed and (not rec_motion_grace) and frame_i % motion_stride == 0:
                small_l = cv2.resize(raw_l, (160, 120), interpolation=cv2.INTER_AREA)
                small_r = cv2.resize(raw_r, (160, 120), interpolation=cv2.INTER_AREA)
                res_l = motion_l.process(small_l)
                res_r = motion_r.process(small_r)
                # Ignore whole-frame shake (camera nudge) and tiny speckles
                hit_l = res_l.ready and is_significant_motion(res_l)
                hit_r = res_r.ready and is_significant_motion(res_r)
                if res_l.shake or res_r.shake:
                    motion_hits = both_hits = one_hits = 0
                    motion = False
                    status_reason = "shake"
                    status_note = "Ignored — whole-frame shake / light pop"
                    if now - last_reason_log_t >= 2.0:
                        last_reason_log_t = now
                        print(
                            "  · Motion blocked (shake/USB pop) — "
                            "waiting for a clean ball streak",
                            flush=True,
                        )
                elif hit_l and hit_r:
                    one_hits = 0
                    both_hits += 1
                    motion_hits = both_hits
                    motion_seen = True
                    status_need = hit_need
                    status_reason = "both"
                    status_note = (
                        f"Motion both cams {both_hits}/{hit_need} — recording soon"
                    )
                    motion = both_hits >= hit_need
                elif hit_l or hit_r:
                    # One cam can still start REC (ball often only strong on one side)
                    both_hits = 0
                    one_hits += 1
                    motion_hits = one_hits
                    motion_seen = True
                    side = "left" if hit_l else "right"
                    status_need = hit_need_one
                    status_reason = "one_cam"
                    status_note = (
                        f"Motion on {side} only {one_hits}/{hit_need_one} "
                        f"— need longer streak or both cams"
                    )
                    motion = one_hits >= hit_need_one
                else:
                    motion_hits = both_hits = one_hits = 0
                    if detect_armed and now >= cooldown_until and not recording:
                        status_reason = "watch"
                        status_note = "Watching for motion on both cameras"
            if motion_seen or motion:
                motion_hold_until = now + 0.45
            live_motion = bool(detect_armed and (now < motion_hold_until or recording))
            if recording:
                since_motion = now - last_motion_t
                if since_motion > 0.15 and since_motion < lost_s and not motion:
                    status_reason = "hang"
                    status_note = (
                        f"Recording — hanging {lost_s - since_motion:.1f}s "
                        f"after last motion (bridging gaps)"
                    )
                else:
                    status_reason = "recording"
                    status_note = "Recording motion clip…"
            elif motion and detect_armed and now >= cooldown_until:
                status_reason = "arming"
                status_note = "Motion confirmed — starting clip"
            frame_i += 1

            if (
                status_reason != last_status_reason
                and status_reason in ("one_cam", "shake", "both", "arming")
                and (now - last_reason_log_t) >= 0.8
            ):
                print(f"  · {status_note}")
                last_status_reason = status_reason
                last_reason_log_t = now
            elif status_reason != last_status_reason:
                last_status_reason = status_reason

            # LIVE HUD (TCP) — fixed size so yellow posts don't jump when REC starts.
            # Detection still uses recorded clips, not this stream.
            preview_h, preview_q = 480, 45
            if share_writable and (now - last_endpoint_t) >= 5.0:
                last_endpoint_t = now
                pstream.write_endpoint(
                    events_dir, host=stream.advertised_ip, port=stream.port,
                )
            if not ok_l and ok_r:
                status_reason = "cam_l_stale"
                status_note = "LEFT camera stalled — reopening (right still live)"
            elif not ok_r and ok_l:
                status_reason = "cam_r_stale"
                status_note = "RIGHT camera stalled — reopening (left still live)"
            elif not ok_l and not ok_r:
                status_reason = "cams_stale"
                status_note = "Both cameras stalled — reopening"
            live_status = {
                "detect": detect_armed,
                "motion": live_motion,
                "recording": bool(recording),
                "hits": int(motion_hits),
                "need": int(status_need),
                "hit_l": bool(hit_l),
                "hit_r": bool(hit_r),
                "reason": status_reason,
                "note": status_note,
                "ok_l": bool(ok_l),
                "ok_r": bool(ok_r),
            }
            # LIVE TCP push (async encode so capture stays free)
            preview_gap = preview_every_s
            if recording:
                preview_gap = max(preview_every_s, 0.12)
            if now - last_preview_t >= preview_gap:
                last_preview_t = now
                with preview_lock:
                    busy = preview_busy
                    if not busy:
                        preview_busy = True
                if not busy:
                    if view_l is not None and view_r is not None:
                        fl, fr = view_l, view_r
                        need_orient = False
                    else:
                        fl, fr = raw_l, raw_r
                        need_orient = True
                    st = dict(live_status)
                    ph, pq = preview_h, preview_q
                    co_snap = cam_orient

                    def _preview_async(
                        a: np.ndarray = fl,
                        b: np.ndarray = fr,
                        status: dict = st,
                        max_h: int = ph,
                        quality: int = pq,
                        do_orient: bool = need_orient,
                        co=co_snap,
                    ) -> None:
                        nonlocal preview_busy, preview_logged
                        nonlocal preview_write_n, preview_hz_t0
                        try:
                            if do_orient:
                                a = orient_side(a, "left", co)
                                b = orient_side(b, "right", co)
                            t_w0 = time.time()
                            stream.publish_frames(
                                a, b, max_h=max_h, quality=quality, status=status,
                            )
                            write_ms = (time.time() - t_w0) * 1000.0
                            preview_write_n += 1
                            if not preview_logged:
                                print(
                                    f"  ✓ LIVE TCP publishing "
                                    f"(target {preview_fps:.0f} fps, "
                                    f"first encode {write_ms:.0f}ms)"
                                )
                                preview_logged = True
                                preview_hz_t0 = time.time()
                                preview_write_n = 0
                            elif time.time() - preview_hz_t0 >= 5.0:
                                dt = max(1e-3, time.time() - preview_hz_t0)
                                print(
                                    f"  · LIVE TCP "
                                    f"{preview_write_n / dt:.1f} fps  "
                                    f"(target {preview_fps:.0f}, "
                                    f"clients={stream.client_count}, "
                                    f"encode {write_ms:.0f}ms)"
                                )
                                preview_hz_t0 = time.time()
                                preview_write_n = 0
                        except Exception as exc:  # noqa: BLE001
                            if (not preview_logged) or frame_i % 60 == 0:
                                print(
                                    f"  ✗ LIVE publish failed: {exc}",
                                    file=sys.stderr,
                                )
                        finally:
                            with preview_lock:
                                preview_busy = False

                    threading.Thread(
                        target=_preview_async, daemon=True,
                    ).start()

            if detect_armed and recording:
                if new_cam and paired:
                    rec_l.append(raw_l)
                    rec_r.append(raw_r)
                    skew_ms = skew_s * 1000.0
                    rec_skew_sum_ms += skew_ms
                    rec_skew_max_ms = max(rec_skew_max_ms, skew_ms)
                    rec_skew_n += 1
                elif new_cam and not paired:
                    skew_dropped += 1
                if motion:
                    last_motion_t = now
                elapsed = now - rec_started
                # Hang after last motion so a brief detect blink does not split one flight
                quiet = (now - last_motion_t) >= lost_s
                max_rec_frames = max(30, int(max_s * max(cam_fps_ema, 15.0)) + preroll_n)
                too_long = elapsed >= max_s or len(rec_l) >= max_rec_frames
                if quiet or too_long:
                    n = min(len(rec_l), len(rec_r))
                    frames_l, frames_r = rec_l[:n], rec_r[:n]
                    skew_stats = {
                        "mean_skew_ms": round(
                            (rec_skew_sum_ms / rec_skew_n) if rec_skew_n else 0.0, 2
                        ),
                        "max_skew_ms": round(rec_skew_max_ms, 2),
                        "n_synced_pairs": int(rec_skew_n),
                        "n_skew_dropped": int(skew_dropped),
                    }
                    recording = False
                    rec_l, rec_r = [], []
                    rec_skew_sum_ms = rec_skew_max_ms = 0.0
                    rec_skew_n = 0
                    skew_dropped = 0
                    motion_hits = both_hits = one_hits = 0
                    cooldown_until = now + cooldown_s
                    # Do NOT reset motion detectors here — keeps background warm so a
                    # continued flight can re-arm quickly after a short cooldown.
                    if n >= 6:
                        with publish_lock:
                            busy = publish_busy
                            if not busy:
                                publish_busy = True
                        if busy:
                            print(f"  Discarded clip ({n} frames) — still publishing prior")
                        else:
                            # Don't block LIVE TCP on share mp4 write
                            write_fps = float(np.clip(cam_fps_ema, 12.0, 30.0))
                            threading.Thread(
                                target=_publish_async,
                                args=(frames_l, frames_r, write_fps, elapsed, skew_stats),
                                daemon=True,
                            ).start()
                            why = "max length" if too_long else f"quiet {lost_s:.1f}s"
                            print(
                                f"  … Publishing clip in background "
                                f"({n} frames ≈{elapsed:.1f}s @~{write_fps:.0f}fps, "
                                f"{why}, skew≤{skew_stats['max_skew_ms']:.0f}ms) "
                                f"— LIVE continues"
                            )
                    else:
                        print(f"  Discarded short motion ({n} frames)")
            elif detect_armed and not recording:
                if motion and now >= cooldown_until:
                    if not ok_l or not ok_r:
                        # Don't publish half-dead clips (frozen/black side kills stereo)
                        motion_hits = both_hits = one_hits = 0
                        if frame_i % 45 == 0:
                            print(
                                "  · Motion ignored — waiting for both cameras live "
                                f"(L={'ok' if ok_l else 'STALE'} "
                                f"R={'ok' if ok_r else 'STALE'})",
                                flush=True,
                            )
                    else:
                        recording = True
                        rec_started = now
                        last_motion_t = now
                        how = (
                            f"both-cams×{hit_need}"
                            if both_hits >= hit_need
                            else f"one-cam×{hit_need_one}"
                        )
                        motion_hits = both_hits = one_hits = 0
                        rec_l = list(preroll_l)
                        rec_r = list(preroll_r)
                        rec_skew_sum_ms = rec_skew_max_ms = 0.0
                        rec_skew_n = 0
                        skew_dropped = 0
                        print(
                            f"  * Motion -> REC  "
                            f"(pre-roll {len(rec_l)} frames, {how}, "
                            f"sync≤{max_skew_s*1000:.0f}ms)"
                        )

            if args.preview:
                show_l = (
                    view_l if view_l is not None
                    else orient_side(raw_l, "left", cam_orient)
                )
                show_r = (
                    view_r if view_r is not None
                    else orient_side(raw_r, "right", cam_orient)
                )
                panel = np.hstack([
                    plane.fit_height(show_l, 480),
                    plane.fit_height(show_r, 480),
                ])
                if not detect_armed:
                    status = "LIVE-ONLY"
                    col = (80, 200, 80)
                elif recording:
                    status = "REC"
                    col = (0, 0, 220)
                elif now < cooldown_until:
                    status = "COOL"
                    col = (180, 180, 180)
                else:
                    status = "WATCH"
                    col = (180, 180, 180)
                cv2.putText(
                    panel,
                    f"EDGE {status}  pub={published}  "
                    f"cam={cam_fps_ema:.0f}Hz loop={fps_ema:.0f}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA,
                )
                cv2.imshow(WINDOW, panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
            else:
                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n  Stopped.")
    finally:
        try:
            stream.stop()
        except Exception:
            pass
        try:
            reader_l.release()
        except Exception:
            pass
        try:
            reader_r.release()
        except Exception:
            pass
        if args.preview:
            cv2.destroyAllWindows()

    print(f"  Done. Saved {published} clip(s) → {events_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
