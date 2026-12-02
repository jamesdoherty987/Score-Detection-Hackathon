"""
Shared app helpers used by local live and laptop --from-pi.

Keeps Align click/snap logic in one place so both modes behave the same.
"""

from __future__ import annotations

from enum import Enum, auto

import cv2
import numpy as np

from hawkeye import stereo_plane_calib as plane

WINDOW = "Hawkeye"


class Mode(Enum):
    START = auto()
    HELP = auto()
    ALIGN = auto()
    PLAY = auto()
    RESULT = auto()
    REPLAY = auto()


def open_main_window(
    width: int = 1400,
    height: int = 900,
    *,
    name: str = WINDOW,
    x: int = 80,
    y: int = 60,
) -> None:
    """Create the OpenCV window on-screen (Windows often leaves it off-monitor)."""
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass
    cv2.resizeWindow(name, int(width), int(height))
    cv2.moveWindow(name, int(x), int(y))
    # Force a first paint so the window actually appears
    boot = np.zeros((max(240, height // 3), max(480, width // 2), 3), dtype=np.uint8)
    boot[:] = (32, 32, 32)
    cv2.putText(
        boot, "Hawkeye", (24, 80),
        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 240, 240), 2, cv2.LINE_AA,
    )
    cv2.imshow(name, boot)
    cv2.waitKey(1)
    _raise_window_win32(name)
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 0)
    except cv2.error:
        pass


def _raise_window_win32(title: str) -> None:
    """Bring the OpenCV window to the foreground on Windows if possible."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
    except Exception:
        pass


def window_client_size(name: str = WINDOW) -> tuple[int, int] | None:
    try:
        rect = cv2.getWindowImageRect(name)
        if rect is not None and len(rect) >= 4 and int(rect[2]) > 16 and int(rect[3]) > 16:
            return int(rect[2]), int(rect[3])
    except cv2.error:
        pass
    return None


def click_to_panel(
    mx: int,
    my: int,
    layout: dict,
    view_l: np.ndarray,
    view_r: np.ndarray,
) -> tuple[str, tuple[int, int]] | None:
    nw, nh = layout["nw"], layout["nh"]
    if nw <= 0 or nh <= 0:
        return None
    x0, y0 = layout["x0"], layout["y0"]
    if not (x0 <= mx < x0 + nw and y0 <= my < y0 + nh):
        return None
    sx = (mx - x0) * layout["src_w"] / nw
    sy = (my - y0) * layout["src_h"] / nh
    pair_y0 = layout.get("pair_y0", 0)
    pair_h = layout["pair_h"]
    split_x = layout["split_x"]
    if not (pair_y0 <= sy < pair_y0 + pair_h):
        return None
    sy_pair = sy - pair_y0
    if sx < split_x and split_x > 0:
        x = max(0, min(view_l.shape[1] - 1, int(sx * view_l.shape[1] / split_x)))
        y = max(0, min(view_l.shape[0] - 1, int(sy_pair * view_l.shape[0] / pair_h)))
        return "L", (x, y)
    if layout["src_w"] > split_x:
        lx = sx - split_x
        rw = layout["src_w"] - split_x
        x = max(0, min(view_r.shape[1] - 1, int(lx * view_r.shape[1] / rw)))
        y = max(0, min(view_r.shape[0] - 1, int(sy_pair * view_r.shape[0] / pair_h)))
        return "R", (x, y)
    return None


def nudge_click_pts(
    pts: list[tuple[int, int]],
    dx: float,
    dy: float,
) -> list[tuple[int, int]]:
    """Shift stored Align clicks with an overlay drag."""
    if not pts or (abs(dx) < 1e-6 and abs(dy) < 1e-6):
        return pts
    return [
        (int(round(p[0] + dx)), int(round(p[1] + dy)))
        for p in pts
    ]


def pin_from_clicks(
    P: np.ndarray,
    pts: list[tuple[int, int]],
    baseline: float,
    extend_up: float,
    preferred_post_x: float,
) -> tuple[
    tuple[tuple[float, float], tuple[float, float]] | None,
    float | None,
]:
    """BOT/TOP click segment + which upright (±half) to draw through it."""
    ordered = plane._ordered_bot_top(pts)
    if ordered is None:
        return None, None
    bot, top = ordered
    half = baseline / 2.0
    y_hi = max(float(extend_up), plane.POST_RAY_Y_HI * 0.25, 8.0)
    px = plane._pick_post_x(
        P, bot, top, half, plane.POST_RAY_Y_LO, y_hi, preferred=preferred_post_x,
    )
    return ((float(bot[0]), float(bot[1])), (float(top[0]), float(top[1]))), px


def try_snap(
    side: str,
    clicks: plane.ClickState,
    P1: np.ndarray,
    P2: np.ndarray,
    baseline: float,
    extend_up: float,
    snap_l: np.ndarray | None,
    snap_r: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    """Per-cam 2D overlay snap (residual fit after geometry lock)."""
    half = baseline / 2.0
    y_hi = max(float(extend_up), plane.POST_RAY_Y_HI * 0.25, 8.0)
    changed = False
    if side == "L" and len(clicks.far_l) >= 2:
        aff, _m, note, _px = plane.overlay_snap_to_clicks(
            P1, clicks.far_l, +half, plane.POST_RAY_Y_LO, y_hi,
        )
        if aff is None:
            print(f"  Left snap skipped — {note}")
        else:
            snap_l = aff
            changed = True
            print(f"  Left overlay locked  {note}")
    if side == "R" and len(clicks.far_r) >= 2:
        aff, _m, note, _px = plane.overlay_snap_to_clicks(
            P2, clicks.far_r, -half, plane.POST_RAY_Y_LO, y_hi,
        )
        if aff is None:
            print(f"  Right snap skipped — {note}")
        else:
            snap_r = aff
            changed = True
            print(f"  Right overlay locked  {note}")
    return snap_l, snap_r, changed


def lock_align_geometry(
    clicks: plane.ClickState,
    P1: np.ndarray,
    P2: np.ndarray,
    Po1: np.ndarray,
    Po2: np.ndarray,
    _baseline: float,
    extend_up: float,
    snap_l: np.ndarray | None,
    snap_r: np.ndarray | None,
) -> tuple[
    bool,
    np.ndarray | None,
    np.ndarray | None,
    str,
]:
    """
    Both-post Align → overlay snaps only.

    Absolute scale is always hawkeye.toml / CLI ``baseline_m`` (never rewritten
    from post triangulation). Returns (ok, snap_l, snap_r, note).
    """
    if not clicks.both_posts_ready():
        return False, snap_l, snap_r, "Need far+near bar/sky marks on both cameras (8 clicks)"

    # Optional sanity check — failures other than stacked/side view still block lock
    _est, check_note = plane.estimate_posts_from_clicks(clicks, P1, P2)
    if _est is None and not (
        check_note.startswith("stacked_view")
        or clicks.looks_like_stacked_posts()
        or clicks.stereo_width_unusable(0.0)
    ):
        return False, snap_l, snap_r, check_note

    baseline = float(_baseline)
    half = baseline / 2.0
    y_hi = max(float(extend_up), plane.POST_RAY_Y_HI * 0.25, 8.0)
    note = f"overlay snaps · config width {baseline:.3f}m"
    if _est is not None:
        measured, _lx, _rx = _est
        note = f"{note} (Align stereo ~{float(measured):.3f}m ignored for scale)"
    elif check_note:
        note = f"{note} [{check_note}]"

    # Snap each cam to its far upright; near is often too short for a stable snap
    aff_l, _m, snote_l, _px = plane.overlay_snap_to_clicks(
        Po1, clicks.far_l, +half, plane.POST_RAY_Y_LO, y_hi,
    )
    if aff_l is None and len(clicks.near_l) >= 2:
        aff_l, _m, snote_l, _px = plane.overlay_snap_to_clicks(
            Po1, clicks.near_l, -half, plane.POST_RAY_Y_LO, y_hi,
        )
        if aff_l is not None:
            snote_l = f"(near) {snote_l}"
    if aff_l is None:
        return False, snap_l, snap_r, f"Left overlay snap failed — {snote_l}"
    print(f"  Left overlay  {snote_l}")

    aff_r, _m, snote_r, _px = plane.overlay_snap_to_clicks(
        Po2, clicks.far_r, -half, plane.POST_RAY_Y_LO, y_hi,
    )
    if aff_r is None and len(clicks.near_r) >= 2:
        aff_r, _m, snote_r, _px = plane.overlay_snap_to_clicks(
            Po2, clicks.near_r, +half, plane.POST_RAY_Y_LO, y_hi,
        )
        if aff_r is not None:
            snote_r = f"(near) {snote_r}"
    if aff_r is None:
        return False, snap_l, snap_r, f"Right overlay snap failed — {snote_r}"
    print(f"  Right overlay  {snote_r}")

    print(f"  Plane locked from posts  {note}")
    return True, aff_l, aff_r, note


def print_mode_banner(mode: str, detail: str = "") -> None:
    line = f"  Mode  {mode}"
    if detail:
        line += f"  ·  {detail}"
    print(line)


def align_rig_health(
    clicks: plane.ClickState,
    *,
    baseline_m: float,
    behind_m: float,
    measured_span_m: float | None = None,
) -> tuple[str, str]:
    """
    One-line Align health after lock.

    Returns (level, message) where level is ok | warn | bad.
    Warns on collapsed stereo width / stacked looking-up; reminds behind-goal mount.
    """
    half = float(baseline_m) * 0.5
    bits = [
        f"width {float(baseline_m):.2f}m",
        f"behind {float(behind_m) * 100:.0f}cm",
        f"posts ±{half:.2f}m",
    ]
    if measured_span_m is not None and float(measured_span_m) > 0.01:
        bits.append(f"stereo~{float(measured_span_m):.2f}m")

    stacked = bool(clicks.looks_like_stacked_posts())
    span = float(measured_span_m) if measured_span_m is not None else 0.0
    collapsed = bool(clicks.stereo_width_unusable(span))

    if collapsed and not stacked:
        return (
            "warn",
            " · ".join(bits)
            + " — stereo width collapsed (check L/R swap or field-side cams)",
        )
    if stacked:
        return (
            "ok",
            " · ".join(bits)
            + " — looking-up / stacked posts OK · cams must be behind the goal",
        )
    # Far/near image order hint: from behind goal, far post is across the mouth
    sep = clicks.far_near_image_sep_px()
    if sep is not None and max(float(sep[0]), float(sep[1])) < 25.0:
        return (
            "warn",
            " · ".join(bits)
            + " — far/near marks almost overlap (re-click posts)",
        )
    return (
        "ok",
        " · ".join(bits) + " — cams behind goal, facing field",
    )


def event_has_ball(result) -> bool:
    """True if YOLO saw a ball on at least one frame (either camera)."""
    dets = getattr(result, "dets", None) or []
    for fd in dets:
        if getattr(fd, "det_l", None) is not None or getattr(fd, "det_r", None) is not None:
            return True
    return False


def event_ball_evidence(result) -> str:
    """Short reason the clip counts as a ball event (or empty if none)."""
    # Prefer real detector hits — motion-only Pi clips must not open Call
    if event_has_ball(result):
        n = 0
        for fd in getattr(result, "dets", None) or []:
            if getattr(fd, "det_l", None) is not None or getattr(fd, "det_r", None) is not None:
                n += 1
        return f"yolo hits={n}"
    if getattr(result, "crossing_xyz", None) is not None:
        return "plane crossing"
    if getattr(result, "n_stereo", 0) and int(result.n_stereo) > 0:
        return f"stereo pts={int(result.n_stereo)}"
    path = getattr(result, "path_xyz", None) or []
    if path:
        return f"path pts={len(path)}"
    return ""


def can_replay(result) -> bool:
    """True when the clip has L/R frames — Replay (I) can open."""
    frames_l = getattr(result, "frames_l", None) or []
    frames_r = getattr(result, "frames_r", None) or []
    return bool(frames_l) and bool(frames_r)


def should_open_instant_replay(result) -> bool:
    """
    Auto-open Call after decide when the clip has real stereo / a crossing.

    YOLO-only or sparse NO_3D clips stay on live with a toast — Replay (I) can
    still open them manually via can_replay().
    """
    if not can_replay(result):
        return False
    if not event_ball_evidence(result):
        return False
    n_stereo = int(getattr(result, "n_stereo", 0) or 0)
    if getattr(result, "crossing_xyz", None) is not None:
        return True
    if n_stereo >= 2:
        return True
    # Decisive banners with almost no 3D still get a Call (rare)
    call = getattr(result, "call", None)
    name = (getattr(call, "value", None) or str(call or "")).upper()
    if name in ("GOAL", "WIDE", "POST"):
        return n_stereo >= 1
    return False


# Rebuilt only when clip size / align changes — stamping every replay frame
# used to rebuild the full plane and made Call play at ~1 fps.
_REPLAY_OV_CACHE: dict = {"key": None, "l": None, "r": None, "ver": 5}


def _scale_click_pts(
    pts: list[tuple[int, int]], sx: float, sy: float,
) -> list[tuple[int, int]]:
    return [(int(round(p[0] * sx)), int(round(p[1] * sy))) for p in pts]


def _scale_affine_2x3(
    aff: np.ndarray | None, sx: float, sy: float,
) -> np.ndarray | None:
    """Map Align-space similarity into clip pixel space."""
    if aff is None:
        return None
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6:
        return np.asarray(aff, dtype=np.float64).copy()
    a = np.asarray(aff, dtype=np.float64)
    R = a[:, :2]
    t = a[:, 2]
    S = np.array([[sx, 0.0], [0.0, sy]], dtype=np.float64)
    Sinv = np.array([[1.0 / max(sx, 1e-9), 0.0], [0.0, 1.0 / max(sy, 1e-9)]], dtype=np.float64)
    return np.hstack([S @ R @ Sinv, (S @ t).reshape(2, 1)])


def _clicks_for_frame_size(
    clicks: plane.ClickState, sx: float, sy: float,
) -> plane.ClickState:
    """Copy of Align clicks remapped into the replay frame pixel grid."""
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6:
        return clicks
    out = plane.ClickState()
    out.far_l = _scale_click_pts(clicks.far_l, sx, sy)
    out.near_l = _scale_click_pts(clicks.near_l, sx, sy)
    out.far_r = _scale_click_pts(clicks.far_r, sx, sy)
    out.near_r = _scale_click_pts(clicks.near_r, sx, sy)
    return out


def stamp_replay_planes(
    img_l: np.ndarray,
    img_r: np.ndarray,
    *,
    Po1: np.ndarray,
    Po2: np.ndarray,
    pos_ol: np.ndarray,
    pos_or: np.ndarray,
    baseline: float,
    extend_up: float,
    snap_l: np.ndarray | None,
    snap_r: np.ndarray | None,
    clicks: plane.ClickState,
    align_wh: tuple[int, int] | None = None,
) -> None:
    """
    Draw goal plane (posts + mouth sheet) onto both replay frames.

    Align clicks/snaps are in LIVE/Align pixel space (`align_wh`). REC clips are
    often full-res — scale pins + snaps so posts stay where they were in LIVE.
    Overlays are cached by frame size + align snaps so replay stays real-time.
    Never raises — a bad overlay must not block the Call / replay window.
    """
    try:
        hl, wl = img_l.shape[:2]
        hr, wr = img_r.shape[:2]
        aw = int(align_wh[0]) if align_wh else wl
        ah = int(align_wh[1]) if align_wh else hl
        sx = float(wl) / float(max(aw, 1))
        sy = float(hl) / float(max(ah, 1))
        # Right panel usually matches left; if not, still use left scale for clicks
        # (Align stores one click space). Snaps follow the same sx/sy.
        ck = _clicks_for_frame_size(clicks, sx, sy)
        sn_l = _scale_affine_2x3(snap_l, sx, sy)
        sn_r = _scale_affine_2x3(snap_r, sx, sy)

        key = (
            _REPLAY_OV_CACHE.get("ver"),
            hl, wl, hr, wr, aw, ah,
            round(float(baseline), 4),
            round(float(extend_up), 4),
            None if snap_l is None else id(snap_l),
            None if snap_r is None else id(snap_r),
            len(ck.far_l), len(ck.near_l),
            len(ck.far_r), len(ck.near_r),
            round(sx, 5), round(sy, 5),
        )
        if (
            _REPLAY_OV_CACHE.get("key") != key
            or _REPLAY_OV_CACHE.get("l") is None
            or _REPLAY_OV_CACHE.get("r") is None
        ):
            half = float(baseline) / 2.0
            vp_l = plane.resolve_post_vp(Po1, ck.far_l, ck.near_l)
            vp_r = plane.resolve_post_vp(Po2, ck.far_r, ck.near_r)

            pin_l = pin_xl = pin2_l = pin2_xl = None
            pin_r = pin_xr = pin2_r = pin2_xr = None
            if len(ck.far_l) >= 2:
                pin_l, pin_xl = pin_from_clicks(
                    Po1, ck.far_l, baseline, extend_up, +half,
                )
            if len(ck.near_l) >= 2:
                pin2_l, pin2_xl = pin_from_clicks(
                    Po1, ck.near_l, baseline, extend_up, -half,
                )
            if len(ck.far_r) >= 2:
                pin_r, pin_xr = pin_from_clicks(
                    Po2, ck.far_r, baseline, extend_up, -half,
                )
            if len(ck.near_r) >= 2:
                pin2_r, pin2_xr = pin_from_clicks(
                    Po2, ck.near_r, baseline, extend_up, +half,
                )

            ov_l = plane.build_plane_overlay(
                (hl, wl), Po1, baseline, extend_up,
                pos_ol, pos_or, "L", affine=sn_l,
                posts_only=False, compact=True,
                pin_uv=pin_l, pin_post_x=pin_xl, pin_vp=vp_l,
                pin2_uv=pin2_l, pin2_post_x=pin2_xl,
            )
            ov_r = plane.build_plane_overlay(
                (hr, wr), Po2, baseline, extend_up,
                pos_ol, pos_or, "R", affine=sn_r,
                posts_only=False, compact=True,
                pin_uv=pin_r, pin_post_x=pin_xr, pin_vp=vp_r,
                pin2_uv=pin2_r, pin2_post_x=pin2_xr,
            )
            _REPLAY_OV_CACHE["key"] = key
            _REPLAY_OV_CACHE["l"] = ov_l
            _REPLAY_OV_CACHE["r"] = ov_r

        # Hard stamp — soft alpha over the full frame was killing replay fps
        plane.stamp_plane_overlay(img_l, _REPLAY_OV_CACHE["l"], soft=False)
        plane.stamp_plane_overlay(img_r, _REPLAY_OV_CACHE["r"], soft=False)
    except Exception as exc:  # noqa: BLE001
        print(f"  ! Replay plane stamp skipped: {exc}")


def bake_replay_planes(
    frames_l: list,
    frames_r: list,
    *,
    Po1: np.ndarray,
    Po2: np.ndarray,
    pos_ol: np.ndarray,
    pos_or: np.ndarray,
    baseline: float,
    extend_up: float,
    snap_l: np.ndarray | None,
    snap_r: np.ndarray | None,
    clicks: plane.ClickState,
    align_wh: tuple[int, int] | None = None,
) -> None:
    """Stamp plane onto every clip frame once — replay then skips per-tick draw."""
    n = min(len(frames_l), len(frames_r))
    for i in range(n):
        stamp_replay_planes(
            frames_l[i], frames_r[i],
            Po1=Po1, Po2=Po2, pos_ol=pos_ol, pos_or=pos_or,
            baseline=baseline, extend_up=extend_up,
            snap_l=snap_l, snap_r=snap_r, clicks=clicks,
            align_wh=align_wh,
        )


def advance_replay_clock(
    *,
    replay_idx: int,
    n_frames: int,
    replay_auto: bool,
    replay_speed: float,
    replay_last_advance: float,
    clip_fps: float,
    now: float,
    max_catch_up: int = 12,
) -> tuple[int, bool, float]:
    """
    Advance replay to stay on wall-clock time (VLC-like).

    If the UI fell behind, jump multiple frames in one tick so the ball box
    stays on the frame that matches the clock — never a stale previous box.
    """
    if not replay_auto or n_frames < 1:
        return int(replay_idx), bool(replay_auto), float(replay_last_advance)
    fps = float(np.clip(float(clip_fps) or 15.0, 8.0, 60.0))
    step_s = (1.0 / fps) / max(0.15, float(replay_speed))
    if step_s <= 1e-9:
        return int(replay_idx), bool(replay_auto), float(replay_last_advance)
    elapsed = float(now) - float(replay_last_advance)
    steps = int(elapsed / step_s) if elapsed > 0.0 else 0
    steps = max(0, min(int(max_catch_up), steps))
    idx = int(replay_idx)
    auto = bool(replay_auto)
    last = float(replay_last_advance)
    if steps > 0:
        idx = min(n_frames - 1, idx + steps)
        last += steps * step_s
        # Avoid huge drift after a long hitch
        if now - last > step_s * 2.0:
            last = now - step_s
        if idx >= n_frames - 1:
            auto = False
            idx = n_frames - 1
    return idx, auto, last


def build_replay_sbs_cache(
    result,
    *,
    Po1: np.ndarray,
    Po2: np.ndarray,
    pos_ol: np.ndarray,
    pos_or: np.ndarray,
    baseline: float,
    extend_up: float,
    snap_l: np.ndarray | None,
    snap_r: np.ndarray | None,
    clicks: plane.ClickState,
    align_wh: tuple[int, int] | None = None,
) -> list[np.ndarray]:
    """
    Pre-render side-by-side replay frames: plane + trail + ball box per index.

    Playback then only blits cache[i] (+ light chrome), so Call stays smooth and
    the yellow box is locked to the same frame as the image (no paint lag).
    """
    from hawkeye import ui  # local — avoid import cycles at module load

    frames_l = list(getattr(result, "frames_l", None) or [])
    frames_r = list(getattr(result, "frames_r", None) or [])
    n = min(len(frames_l), len(frames_r))
    if n < 1:
        return []
    dets = list(getattr(result, "dets", None) or [])
    planes_baked = bool(getattr(result, "planes_baked", False))
    uv_l = getattr(result, "frame_uv_l", None)
    uv_r = getattr(result, "frame_uv_r", None)
    cross_l = getattr(result, "crossing_uv_l", None)
    cross_r = getattr(result, "crossing_uv_r", None)
    out: list[np.ndarray] = []
    for i in range(n):
        fl = frames_l[i].copy()
        fr = frames_r[i].copy()
        if not planes_baked:
            stamp_replay_planes(
                fl, fr,
                Po1=Po1, Po2=Po2, pos_ol=pos_ol, pos_or=pos_or,
                baseline=baseline, extend_up=extend_up,
                snap_l=snap_l, snap_r=snap_r, clicks=clicks,
                align_wh=align_wh,
            )
        ui.paint_triangulation_trail(
            fl, uv_l, i, crossing_uv=cross_l,
        )
        ui.paint_triangulation_trail(
            fr, uv_r, i, crossing_uv=cross_r,
        )
        if i < len(dets):
            fd = dets[i]
            ui.paint_ball_det(fl, getattr(fd, "det_l", None))
            ui.paint_ball_det(fr, getattr(fd, "det_r", None))
        out.append(plane.side_by_side_full(fl, fr)[0])
    return out
