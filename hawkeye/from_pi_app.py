"""
Laptop “from Pi” mode — LIVE TCP + arm + clip inbox (share is fallback).

  LIVE:   Ethernet TCP from Pi (:8765) — dual-cam HUD + HKCT arm/disarm
  Clips:  TCP inbox (:8767) first; shared folder still polled as fallback
  Decide: YOLO on this laptop GPU

  Pi:     python -m hawkeye.edge   (or scripts/pi_session.sh)
  Laptop: python hawkeye.py --from-pi
"""

from __future__ import annotations

import threading
import time
from enum import Enum, auto
from pathlib import Path

import cv2
import numpy as np

from hawkeye.compute import (
    configure_runtime,
    describe_compute,
    warn_cpu_torch_with_nvidia,
)

_COMPUTE = configure_runtime(edge=False)
warn_cpu_torch_with_nvidia()

from hawkeye import clip_stream as cstream
from hawkeye import event_package as pkg
from hawkeye import event_pipeline as ev
from hawkeye import stereo_config as cfg
from hawkeye import stereo_plane_calib as plane
from hawkeye import ui
from hawkeye.app_common import (
    Mode,
    advance_replay_clock,
    align_rig_health,
    bake_replay_planes,
    build_replay_sbs_cache,
    can_replay,
    event_ball_evidence,
    lock_align_geometry,
    nudge_click_pts,
    pin_from_clicks,
    print_mode_banner,
    should_open_instant_replay,
    stamp_replay_planes,
)
from hawkeye import demo_clip
from hawkeye import preview_stream as pstream
from hawkeye.qt_shell import HawkeyeShell
from hawkeye.settings import (
    AppSettings,
    apply_settings,
    goal_label,
    resolve_goal_rig,
    save_config_from_ui,
)
from hawkeye.cam_orient import cycle_and_save, load_cam_orient, orient_side
from hawkeye.lens_calib import load_lens_calib, undistort_pair
from hawkeye.stereo_calibrate import make_proj_for_side


class FromPiPhase(Enum):
    WAIT = auto()
    ALIGN_EVENT = auto()
    PROCESS = auto()
    RESULT = auto()
    REPLAY = auto()


def _call_style(result: ev.EventResult | None) -> tuple[str, str, tuple[int, int, int]]:
    """ball_call, raw banner, color — use ui.explain_call() for operator text."""
    if result is None:
        return "none", "", ui.MUTED
    if result.call == ev.EventCall.GOAL:
        return "goal", "GOAL", plane.COL_CALL_GREEN
    if result.call == ev.EventCall.WIDE:
        return "wide", "WIDE", plane.COL_CALL_RED
    if result.call == ev.EventCall.POST:
        return "post", "ON POST", plane.COL_CALL_BLUE
    if result.call == ev.EventCall.SHORT:
        return "none", result.banner or "TOO SHORT", ui.WARN
    banner = result.banner or "NO GOAL"
    return "none", banner, ui.WARN


def _explain(result: ev.EventResult | None) -> ui.CallCopy:
    if result is None:
        return ui.explain_call("")
    return ui.explain_call(
        result.banner,
        call_value=result.call.value,
        tech_note=result.message or "",
    )


def _no_ball_reason(result: ev.EventResult) -> str:
    """Plain-language why Call/replay was skipped after a Pi motion clip."""
    msg = (result.message or "").lower()
    n_frames = int(getattr(result, "n_frames", 0) or len(getattr(result, "frames_l", []) or []))
    n_stereo = int(getattr(result, "n_stereo", 0) or 0)
    if "yolo_hits=0" in msg or "yolo_hits=0/" in msg.replace(" ", ""):
        return (
            f"Motion clip ({n_frames} frames) but no ball found — "
            "replay skipped (not a shot)"
        )
    if "could not open" in msg or result.banner == "NO VIDEO":
        return "Clip files unreadable — check the share"
    if n_frames and n_frames < ev.MIN_TRACK_FRAMES:
        return f"Clip too short ({n_frames} frames) — not a shot"
    # Ball seen but Call gate wants stereo / crossing
    if event_ball_evidence(result) and n_stereo < 2 and result.crossing_xyz is None:
        return "no stereo / weak 3D — staying on live (I still opens Replay)"
    if "no stereo" in msg or result.banner in ("NO 3D", "NO DEPTH"):
        return "No 3D lock — staying on live"
    return "No ball evidence in clip — staying on live"


def run_from_pi(
    *,
    events_dir: Path,
    settings: AppSettings,
    baseline: float,
    behind: float,
    gaa_mode: bool,
    goal_txt: str,
    h_angle: float,
    v_angle: float,
    extend_up: float,
    rotate_deg: int,
    yolo_imgsz: int,
    model_path: str,
    conf: float,
    no_help: bool,
) -> int:
    events_dir = pkg.ensure_events_dir(events_dir)
    goal_txt = goal_txt or goal_label(gaa_mode, baseline, behind)

    clicks = plane.ClickState()
    clicks.mode = "far"
    snap_l: np.ndarray | None = None
    snap_r: np.ndarray | None = None
    h_left = float(h_angle)
    h_right = -abs(h_left)
    v_ang = float(v_angle)

    model = None
    ball_classes = None
    yolo_device = plane.resolve_yolo_device()

    def ensure_model():
        nonlocal model, ball_classes
        if model is None:
            model, ball_classes = plane.load_ball_model(
                model_path, device=yolo_device,
            )
        return model, ball_classes

    data = plane.load_plane()
    if data is not None:
        h_left = float(data.get("h_left_deg", data.get("h_angle_deg", h_left)))
        h_right = float(data.get("h_right_deg", -abs(h_left)))
        v_ang = float(data.get("v_angle_deg", v_ang))
        extend_up = float(data.get("extend_up_m", extend_up))
        # baseline_m stays from settings/CLI — plane.json must not rewrite scale
        if data.get("baseline_m") is not None:
            stored_b = float(data["baseline_m"])
            if abs(stored_b - baseline) > 0.05:
                print(
                    f"  plane.json baseline {stored_b:.3f}m ignored — "
                    f"keeping config {baseline:.2f}m"
                )
        goal_txt = goal_label(gaa_mode, baseline, behind)
        rd = int(data.get("rotate_deg", rotate_deg))
        if rd in (0, 90, 270):
            rotate_deg = rd
        clicks.load_dict(data.get("clicks", {}))
        sl = data.get("overlay_snap_left")
        sr = data.get("overlay_snap_right")
        snap_l = None if sl is None else np.array(sl, dtype=np.float64)
        snap_r = None if sr is None else np.array(sr, dtype=np.float64)

    aligned = (
        snap_l is not None
        and snap_r is not None
        and clicks.both_posts_ready()
    )
    # Always idle-wait until an event arrives (Align opens on LIVE if needed — no D)
    mode = Mode.START if not no_help else Mode.PLAY
    phase = FromPiPhase.WAIT
    show_help = False
    started = no_help
    event_rotate = rotate_deg
    align_from_live = False  # True = Align on LIVE JPEGs (no clip / no D)

    last_event: ev.EventResult | None = None
    current_pkg: pkg.EventPackage | None = None
    result_until = 0.0
    popup_until = 0.0  # big Call decision card; clears when expired
    replay_idx = 0
    replay_auto = False  # user starts playback; no auto-run-off
    replay_speed = 1.0  # current clip speed
    preferred_replay_speed = 1.0  # sticky across restart / new replays
    replay_last_advance = 0.0
    replay_sbs_cache: list[np.ndarray] = []
    toast = ""
    toast_until = 0.0
    fps_ema = 30.0
    t_prev = time.time()
    processing = False

    # Geometry placeholders until we know frame size from an event / plane.json
    img_w = int(data.get("image_width", 480)) if data else 480
    img_h = int(data.get("image_height", 640)) if data else 640
    # Align click/snap pixel space — keep this when REC/replay is a different size
    align_w, align_h = img_w, img_h
    focal_px, _ = cfg.get_focal_px(img_w)
    focal_r = focal_px

    xyz_l, xyz_r = cfg.camera_positions(baseline, behind)
    pos_l = np.array(xyz_l)
    pos_r = np.array(xyz_r)
    # Overlay uses behind=0 (same as live Align)
    xyz_ol, xyz_or = cfg.camera_positions(baseline, 0.0)
    pos_ol = np.array(xyz_ol)
    pos_or = np.array(xyz_or)

    lens = load_lens_calib()
    print(f"  Lens       {lens.summary()}")
    print(f"  Orient     {load_cam_orient().label()}  (L⟳ / R⟳ to cycle)")

    def build_projs(w: int, h: int, wr: int, hr: int):
        fx, _ = cfg.get_focal_px(w)
        fr, _ = cfg.get_focal_px(wr)
        return (
            make_proj_for_side("left", pos_l, h_left, v_ang, fx, w, h),
            make_proj_for_side("right", pos_r, h_right, v_ang, fr, wr, hr),
            make_proj_for_side("left", pos_ol, h_left, v_ang, fx, w, h),
            make_proj_for_side("right", pos_or, h_right, v_ang, fr, wr, hr),
            fx,
            fr,
        )

    P1, P2, Po1, Po2, focal_px, focal_r = build_projs(img_w, img_h, img_w, img_h)

    def try_lock_plane_from_clicks() -> bool:
        nonlocal snap_l, snap_r, aligned, P1, P2, Po1, Po2, focal_px, focal_r
        if not clicks.both_posts_ready():
            return False
        P1, P2, Po1, Po2, focal_px, focal_r = build_projs(
            img_w, img_h, img_w, img_h,
        )
        ok, sl, sr, note = lock_align_geometry(
            clicks, P1, P2, Po1, Po2, baseline, extend_up, snap_l, snap_r,
        )
        if not ok:
            short = note if len(note) <= 90 else note[:87] + "..."
            _flash(f"Lock failed — {short}", 4.5)
            print(f"  Plane lock failed — {note}")
            return False
        snap_l, snap_r = sl, sr
        aligned = True
        plane.save_plane(
            baseline, behind, abs(h_left), v_ang, extend_up,
            focal_px, img_w, img_h, clicks, event_rotate,
            h_left=h_left, h_right=h_right,
            v_left=v_ang, v_right=v_ang,
            snap_l=snap_l, snap_r=snap_r,
        )
        measured = None
        try:
            est, _ = plane.estimate_posts_from_clicks(clicks, P1, P2)
            if est is not None:
                measured = float(est[0])
        except Exception:  # noqa: BLE001
            measured = None
        health_lvl, health_msg = align_rig_health(
            clicks,
            baseline_m=baseline,
            behind_m=behind,
            measured_span_m=measured,
        )
        finish = (
            f"Plane locked  {baseline:.2f}m — Enter to process clip"
            if current_pkg is not None and not align_from_live
            else f"Plane locked  {baseline:.2f}m — Enter for live"
        )
        print(f"  {note}")
        print(f"  Rig  [{health_lvl}] {health_msg}")
        print(f"  Align locked - {finish}")
        if health_lvl == "warn":
            _flash(f"Plane locked — check: {health_msg}", 5.0)
        else:
            _flash(finish, 3.5)
        return True

    # Align-on-event video caps
    align_cap_l = align_cap_r = None
    align_n = 0
    view_l = view_r = None
    shell: HawkeyeShell | None = None
    drag_last: dict[str, tuple[int, int]] = {}

    def _flash(msg: str, hold: float = 1.5) -> None:
        nonlocal toast, toast_until
        toast, toast_until = msg, time.time() + hold

    def close_align_caps() -> None:
        nonlocal align_cap_l, align_cap_r, align_n, align_from_live
        if align_cap_l is not None:
            align_cap_l.release()
        if align_cap_r is not None:
            align_cap_r.release()
        align_cap_l = align_cap_r = None
        align_n = 0
        align_from_live = False

    def close_call_window() -> None:
        nonlocal call_window_open, popup_until
        popup_until = 0.0
        call_window_open = False
        if shell is not None:
            shell.hide_call()

    def _apply_align_size(vl: np.ndarray, vr: np.ndarray) -> None:
        nonlocal img_w, img_h, align_w, align_h, P1, P2, Po1, Po2, focal_px, focal_r
        nonlocal snap_l, snap_r, aligned, clicks
        img_w, img_h = vl.shape[1], vl.shape[0]
        wr, hr = vr.shape[1], vr.shape[0]
        saved_w = int(data.get("image_width", img_w)) if data else img_w
        saved_h = int(data.get("image_height", img_h)) if data else img_h
        if snap_l is not None and (saved_w != img_w or saved_h != img_h):
            print("  Preview/event size != plane.json — re-Align required")
            snap_l = snap_r = None
            clicks.clear()
            aligned = False
        align_w, align_h = img_w, img_h
        P1, P2, Po1, Po2, focal_px, focal_r = build_projs(img_w, img_h, wr, hr)

    def open_align_from_live() -> bool:
        """Align on LIVE dual preview — no Pi clip and no D required."""
        nonlocal align_from_live, mode, phase, view_l, view_r
        if preview_cache_l is None or preview_cache_r is None:
            return False
        close_align_caps()
        align_from_live = True
        view_l = preview_cache_l.copy()
        view_r = preview_cache_r.copy()
        _apply_align_size(view_l, view_r)
        mode = Mode.ALIGN
        phase = FromPiPhase.ALIGN_EVENT
        return True

    def open_align_from_pkg(package: pkg.EventPackage) -> bool:
        nonlocal align_cap_l, align_cap_r, align_n, align_from_live
        nonlocal event_rotate, view_l, view_r
        close_align_caps()
        event_rotate = int(package.meta.get("rotate_deg", rotate_deg))
        if event_rotate not in (0, 90, 270):
            event_rotate = rotate_deg
        align_cap_l = plane.open_video(package.left)
        align_cap_r = plane.open_video(package.right)
        align_n = min(plane.video_frame_count(align_cap_l), plane.video_frame_count(align_cap_r))
        plane.seek_videos(align_cap_l, align_cap_r, 0, align_n)
        ok_l, fr_l = plane.read_cam(align_cap_l)
        ok_r, fr_r = plane.read_cam(align_cap_r)
        if not ok_l or fr_l is None or not ok_r or fr_r is None:
            close_align_caps()
            return False
        vl, vr = undistort_pair(
            orient_side(fr_l, "left"),
            orient_side(fr_r, "right"),
            lens,
        )
        view_l, view_r = vl, vr
        _apply_align_size(vl, vr)
        plane.seek_videos(align_cap_l, align_cap_r, 0, align_n)
        align_from_live = False
        return True

    def process_package(package: pkg.EventPackage) -> ev.EventResult:
        nonlocal img_w, img_h, P1, P2, Po1, Po2, focal_px, focal_r, event_rotate
        ensure_model()
        event_rotate = int(package.meta.get("rotate_deg", rotate_deg))
        if event_rotate not in (0, 90, 270):
            event_rotate = rotate_deg
        cap_l = cv2.VideoCapture(str(package.left))
        cap_r = cv2.VideoCapture(str(package.right))
        ok_l, fr_l = cap_l.read()
        ok_r, fr_r = cap_r.read()
        cap_l.release()
        cap_r.release()
        if ok_l and fr_l is not None and ok_r and fr_r is not None:
            vl, vr = undistort_pair(
                orient_side(fr_l, "left"),
                orient_side(fr_r, "right"),
                lens,
            )
            img_w, img_h = vl.shape[1], vl.shape[0]
            wr, hr = vr.shape[1], vr.shape[0]
            P1, P2, Po1, Po2, focal_px, focal_r = build_projs(img_w, img_h, wr, hr)
        # Same stereo gate as local live (stacked / looking-up → allow mono)
        stereo_gate = not (
            clicks.looks_like_stacked_posts()
            or clicks.stereo_width_unusable(0.15)
        )
        return ev.decide_from_video_files(
            package.left,
            package.right,
            model=model,
            ball_classes=ball_classes,
            P1=P1,
            P2=P2,
            pos_l=pos_l,
            pos_r=pos_r,
            baseline=baseline,
            imgsz=yolo_imgsz,
            conf=conf,
            yolo_stride=1,
            rotate_deg=event_rotate,
            device=yolo_device,
            require_stereo=stereo_gate,
            z_plane=0.0,
            # Source mp4s already in pi_events; operator K keeps a copy
            auto_save=False,
        )

    def _hold_for(result: ev.EventResult) -> float:
        return {
            ev.EventCall.GOAL: settings.hold_goal_s,
            ev.EventCall.WIDE: settings.hold_wide_s,
            ev.EventCall.POST: settings.hold_post_s,
            ev.EventCall.NO_CROSS: settings.hold_no_cross_s,
            ev.EventCall.SHORT: settings.hold_short_s,
        }.get(result.call, settings.hold_no_3d_s)

    def enter_result(result: ev.EventResult) -> None:
        nonlocal mode, phase, result_until, popup_until, last_event
        nonlocal replay_idx, replay_auto, replay_speed, replay_last_advance
        nonlocal Po1, Po2, focal_px, focal_r, img_w, img_h, replay_sbs_cache
        last_event = result
        copy = _explain(result)
        evidence = event_ball_evidence(result)
        # Instant replay when motion clip has frames + any ball evidence
        if should_open_instant_replay(result):
            mode = Mode.REPLAY
            phase = FromPiPhase.REPLAY
            replay_idx = 0
            replay_auto = True
            replay_speed = float(preferred_replay_speed)
            replay_last_advance = time.time()
            result_until = 0.0
            popup_until = 0.0
            print(
                f"  * DECISION  {copy.short}  - Instant replay  "
                f"({len(result.frames_l)} frames, {evidence})  [{result.message}]"
            )
            qn = pkg.count_ready(
                events_dir, min_mtime=accept_clips_after or None,
            )
            if qn > 0:
                _flash(
                    f"{copy.short} — {qn} more waiting · Enter for next",
                    4.0,
                )
            else:
                _flash(
                    f"{copy.short} — scrub timeline · speeds 1–4 · Space play · Enter close",
                    4.0,
                )
            # Keep clean frames for Save (K), then bake plane for replay
            try:
                result.frames_l_clean = [f.copy() for f in result.frames_l]
                result.frames_r_clean = [f.copy() for f in result.frames_r]
            except Exception as exc:  # noqa: BLE001
                print(f"  ! Clean frame snapshot failed: {exc}")
                result.frames_l_clean = []
                result.frames_r_clean = []
            try:
                fl0 = result.frames_l[0]
                fr0 = result.frames_r[0]
                hl, wl = fl0.shape[:2]
                hr, wr = fr0.shape[:2]
                _p1, _p2, bake_Po1, bake_Po2, _, _ = build_projs(wl, hl, wr, hr)
                bake_replay_planes(
                    result.frames_l, result.frames_r,
                    Po1=bake_Po1, Po2=bake_Po2, pos_ol=pos_ol, pos_or=pos_or,
                    baseline=baseline, extend_up=extend_up,
                    snap_l=snap_l, snap_r=snap_r, clicks=clicks,
                    align_wh=(align_w, align_h),
                )
                setattr(result, "planes_baked", True)
                # Keep LIVE/Align projs at Align size (don't adopt clip res)
                P1, P2, Po1, Po2, focal_px, focal_r = build_projs(
                    align_w, align_h, align_w, align_h,
                )
                img_w, img_h = align_w, align_h
            except Exception as exc:  # noqa: BLE001
                print(f"  ! Replay plane bake failed: {exc}")
                setattr(result, "planes_baked", False)
            # Pre-bake Call frames (plane + ball box per index) for smooth play
            t_bake = time.time()
            try:
                hl0, wl0 = result.frames_l[0].shape[:2]
                hr0, wr0 = result.frames_r[0].shape[:2]
                _p1, _p2, cPo1, cPo2, _, _ = build_projs(wl0, hl0, wr0, hr0)
                replay_sbs_cache = build_replay_sbs_cache(
                    result,
                    Po1=cPo1, Po2=cPo2, pos_ol=pos_ol, pos_or=pos_or,
                    baseline=baseline, extend_up=extend_up,
                    snap_l=snap_l, snap_r=snap_r, clicks=clicks,
                    align_wh=(align_w, align_h),
                )
                print(
                    f"  · Replay cache ready "
                    f"({len(replay_sbs_cache)} frames, "
                    f"{(time.time() - t_bake) * 1000.0:.0f}ms)"
                )
            except Exception as exc:  # noqa: BLE001
                replay_sbs_cache = []
                print(f"  ! Replay cache bake failed: {exc}")
            # Open Call immediately with frame 0 (don't wait a loop tick)
            try:
                if replay_sbs_cache:
                    canvas = replay_sbs_cache[0].copy()
                else:
                    fl = result.frames_l[0].copy()
                    fr = result.frames_r[0].copy()
                    canvas = plane.side_by_side_full(fl, fr)[0]
                ui.draw_replay_chrome(
                    canvas,
                    copy.title,
                    copy.meaning,
                    copy.color,
                    frame_i=0,
                    frame_n=max(len(replay_sbs_cache), len(result.frames_l), 1),
                    playing=True,
                    slow=False,
                    now=time.time(),
                    queue_waiting=qn,
                )
                if shell is not None:
                    shell.set_call_frame(canvas)
                    shell.show_call(
                        copy.short,
                        copy.meaning,
                        color=copy.color,
                        replay=True,
                        queue_waiting=qn,
                    )
                    xyz0 = None
                    side0 = ""
                    fx0 = getattr(result, "frame_xyz", None) or []
                    if fx0 and fx0[0] is not None:
                        xyz0 = fx0[0]
                        side0 = plane.plane_side_label(xyz0[2])
                    elif result.crossing_xyz is not None:
                        xyz0 = result.crossing_xyz
                        side0 = "crossing"
                    shell.set_call_metrics(
                        ui.format_frame_metrics(
                            xyz0, pos_l, pos_r,
                            side_label=side0,
                            frame_i=0,
                            frame_n=max(
                                len(replay_sbs_cache), len(result.frames_l), 1,
                            ),
                            crossing_xyz=result.crossing_xyz,
                            baseline_m=baseline,
                            call_banner=copy.short,
                        )
                    )
                # Reset AFTER Call open — otherwise catch-up skips the whole clip
                replay_last_advance = time.time()
            except Exception as exc:  # noqa: BLE001
                print(f"  ! Could not open Call window for replay: {exc}")
            return
        # Weak / no evidence — stay on live (Replay I still works)
        why = _no_ball_reason(result)
        print(
            f"  * DECISION  {copy.short}  - no replay  ({why})  "
            f"[{result.message}]"
        )
        qn = pkg.count_ready(
            events_dir, min_mtime=accept_clips_after or None,
        )
        if qn > 0:
            _flash(f"{copy.short} — {why}  ·  {qn} more waiting", 3.5)
        else:
            _flash(f"{copy.short} — {why}", 4.0)
        enter_wait()

    def enter_wait() -> None:
        nonlocal mode, phase, processing, current_pkg, last_poll_t, process_outcome
        nonlocal replay_sbs_cache
        mode = Mode.PLAY
        phase = FromPiPhase.WAIT
        processing = False
        current_pkg = None
        replay_sbs_cache = []
        process_outcome = {
            "id": process_id, "result": None, "error": None,
            "done": False, "started": False,
        }
        close_align_caps()
        close_call_window()
        last_poll_t = 0.0  # claim next queued clip on the next loop
        print("  -> LIVE watch  (waiting for next Pi clip)")

    def skip_checking_shot() -> None:
        """Dismiss in-flight check without waiting for YOLO (Close / Esc)."""
        nonlocal process_id, process_outcome, queue_waiting
        pkg_skip = current_pkg
        process_id += 1  # ignore in-flight YOLO when it finishes
        if pkg_skip is not None:
            try:
                pkg.mark_done(
                    pkg_skip.path,
                    call="skipped",
                    message="closed by user during check",
                )
            except OSError as exc:
                print(f"  ! Could not mark skipped: {exc}")
            print(f"  · Closed check  {pkg_skip.event_id}")
        enter_wait()
        try:
            queue_waiting = pkg.count_ready(
                events_dir, min_mtime=accept_clips_after or None,
            )
        except OSError:
            queue_waiting = max(0, queue_waiting)
        if queue_waiting > 0:
            _flash(f"Closed — opening next ({queue_waiting} waiting)", 2.0)
        else:
            _flash("Closed — back to live", 1.5)

    # LIVE = TCP stream from Pi. Last good frames kept if a packet blips.
    preview_cache_l: np.ndarray | None = None
    preview_cache_r: np.ndarray | None = None
    preview_ok = False
    preview_lost_logged = False
    preview_miss_since = 0.0
    preview_hz = 0.0
    preview_last_mt = 0.0
    ir_hint_until = 0.0  # rate-limit dark LIVE toast
    stream_client: pstream.PreviewClient | None = None
    stream_host = str(getattr(settings, "preview_host", "") or "").strip()
    stream_port = int(getattr(settings, "preview_port", pstream.DEFAULT_PORT) or pstream.DEFAULT_PORT)
    last_endpoint_poll_t = 0.0
    stream_frames_seen = 0

    def _ensure_stream_client() -> None:
        nonlocal stream_client, stream_host, stream_port, last_endpoint_poll_t
        if stream_client is not None and stream_client.connected:
            return
        now_e = time.time()
        host = stream_host
        port = stream_port
        if not host and (now_e - last_endpoint_poll_t) >= 1.0:
            last_endpoint_poll_t = now_e
            ep = pstream.read_endpoint(events_dir, max_age_s=180.0)
            if ep is not None:
                host = str(ep["host"])
                port = int(ep["port"])
                stream_host = host
                stream_port = port
        if not host:
            return
        if stream_client is not None and (
            stream_client.host != host or stream_client.port != port
        ):
            stream_client.stop()
            stream_client = None
        if stream_client is None:
            stream_client = pstream.PreviewClient(host, port)
            stream_client.start()
            print(f"  · LIVE TCP dialing {host}:{port}")

    live_ov_cache: dict = {"key": None, "l": None, "r": None}
    # Detect starts OFF — LIVE only until D arms Pi motion + laptop YOLO
    detect_armed = False
    clip_port = int(getattr(settings, "clip_port", cstream.DEFAULT_CLIP_PORT) or cstream.DEFAULT_CLIP_PORT)
    clip_inbox = cstream.ClipInboxServer(events_dir, port=clip_port)
    clip_inbox.start()

    def _set_detect(armed: bool) -> str:
        """Arm/disarm via LIVE TCP first; share DETECT_ON is fallback."""
        tcp_ok = False
        if stream_client is not None:
            tcp_ok = bool(stream_client.send_arm(armed))
        share_ok = False
        try:
            pkg.set_detect_armed(events_dir, armed)
            share_ok = True
        except OSError:
            pass
        if tcp_ok and share_ok:
            return "TCP+share"
        if tcp_ok:
            return "TCP"
        if share_ok:
            return f"share/{pkg.DETECT_ON_NAME}"
        return "none"

    _set_detect(False)
    live_motion_on = False
    live_recording = False
    motion_hold_until = 0.0
    last_poll_t = 0.0
    poll_every_s = 0.45
    # READY clips waiting (not yet claimed) — TCP inbox + optional share
    queue_waiting = 0
    last_queue_t = 0.0
    queue_every_s = 1.0
    # Session window from launch — never poll day-old READY clips (was 0.0/epoch)
    accept_clips_after = time.time() - 180.0
    live_grace_until = 0.0
    try:
        skipped_old = pkg.skip_ready_before(events_dir, accept_clips_after)
        if skipped_old:
            print(
                f"  Skipped {skipped_old} older clip(s) waiting from before this session"
            )
    except OSError:
        pass
    # Non-blocking YOLO job (main window stays on LIVE)
    process_id = 0
    process_outcome: dict = {
        "id": 0, "result": None, "error": None, "done": False, "started": False,
    }
    process_t0 = 0.0
    call_window_open = False

    print_mode_banner("FROM PI (laptop)", str(events_dir))
    host_note = stream_host or "(auto from share endpoint)"
    print(
        f"  Goal      {goal_txt}\n"
        f"  Plane     {'ready' if aligned else 'Align on LIVE feed (no D needed)'}\n"
        f"  Live      TCP {host_note}:{stream_port}  (arm/disarm on same socket)\n"
        f"  Clips     TCP inbox :{clip_port} → {events_dir}\n"
        f"  Detect    OFF until you press D\n"
        f"  Call      Hawkeye Call window for analyze / replay (Close / Enter)\n"
        f"  Keys      Start/Demo · Home · A align · D detect · I replay · Q quit\n"
        f"  Pi runs:  bash scripts/pi_session.sh   (or python -m hawkeye.edge)\n"
        f"  Folder    {events_dir}\n"
    )
    _ensure_stream_client()
    if stream_client is not None and stream_client.connected:
        _set_detect(detect_armed)
    if Path(model_path).exists():
        print(f"  Preloading {Path(model_path).name}…")
        ensure_model()

    shell = HawkeyeShell(
        int(settings.window_width),
        int(settings.window_height),
        title="Hawkeye",
    )
    demo_ok = demo_clip.demo_available()

    def _start_config_dict() -> dict:
        raw_rig = (settings.raw or {}).get("rig", {})
        try:
            file_base = float(raw_rig.get("baseline_m", baseline))
        except (TypeError, ValueError):
            file_base = float(baseline)
        try:
            file_behind = float(raw_rig.get("behind_m", behind))
        except (TypeError, ValueError):
            file_behind = float(behind)
        return {
            "gaa_goal": bool(gaa_mode),
            "baseline_m": float(baseline),
            "behind_m": float(behind),
            "custom_baseline_m": file_base,
            "custom_behind_m": file_behind,
            "h_angle_deg": float(h_left),
            "v_angle_deg": float(v_ang),
            "ball_diameter_m": float(settings.ball_diameter_m),
            "live_imgsz": int(settings.live_imgsz),
            "imgsz": int(yolo_imgsz),
            "yolo_conf": float(conf),
            "show_plane": bool(settings.show_plane),
        }

    def _start_info_dict() -> dict:
        return {
            "plane_ready": aligned,
            "mode_label": "From Pi",
            "goal_txt": goal_txt,
            "baseline_m": baseline,
            "behind_m": behind,
            "h_angle_deg": h_left,
            "v_angle_deg": v_ang,
            "model_name": Path(model_path).name,
            "hint": (
                "Start = live from Pi   ·   Config = edit toml   ·   Q quit"
                if aligned
                else "Start = line up posts   ·   Config = edit toml   ·   Q quit"
            ),
            "demo_available": demo_ok,
            "config": _start_config_dict(),
        }

    shell.build(start_info=_start_info_dict())
    if started:
        shell.show_main()
    else:
        shell.show_start()

    def apply_ui_config(updates: dict) -> None:
        nonlocal settings, baseline, behind, gaa_mode, goal_txt
        nonlocal h_left, h_right, v_ang, yolo_imgsz, conf
        nonlocal pos_l, pos_r, pos_ol, pos_or, P1, P2, Po1, Po2, focal_px, focal_r
        nonlocal snap_l, snap_r, aligned
        old_geo = (baseline, behind, h_left, v_ang, gaa_mode)
        try:
            settings = save_config_from_ui(updates, path=settings.source_path)
        except (OSError, ValueError, TypeError) as exc:
            print(f"  ! Config save failed: {exc}")
            return
        baseline, behind, gaa_mode = resolve_goal_rig(settings)
        settings.baseline_m = baseline
        settings.behind_m = behind
        settings.gaa_goal = gaa_mode
        apply_settings(settings)
        h_left = float(settings.h_angle_deg)
        h_right = -abs(h_left)
        v_ang = float(settings.v_angle_deg)
        goal_txt = goal_label(gaa_mode, baseline, behind)
        yolo_imgsz = max(160, int(settings.imgsz))
        conf = float(settings.yolo_conf)
        xyz_l2, xyz_r2 = cfg.camera_positions(baseline, behind)
        pos_l = np.array(xyz_l2)
        pos_r = np.array(xyz_r2)
        xyz_ol2, xyz_or2 = cfg.camera_positions(baseline, 0.0)
        pos_ol = np.array(xyz_ol2)
        pos_or = np.array(xyz_or2)
        P1, P2, Po1, Po2, focal_px, focal_r = build_projs(
            img_w, img_h, img_w, img_h,
        )
        new_geo = (baseline, behind, h_left, v_ang, gaa_mode)
        if new_geo != old_geo and (snap_l is not None or snap_r is not None):
            snap_l = snap_r = None
            aligned = False
            try:
                plane.save_plane(
                    baseline, behind, abs(h_left), v_ang, extend_up,
                    focal_px, img_w, img_h, clicks, event_rotate,
                    h_left=h_left, h_right=h_right,
                    v_left=v_ang, v_right=v_ang,
                    snap_l=None, snap_r=None,
                )
            except OSError as exc:
                print(f"  ! Could not clear plane snaps: {exc}")
            print("  Config changed geometry — re-Align posts (A) before Start")
        shell.update_start_info(_start_info_dict())
        print(
            f"  Config saved  baseline={baseline:.2f}m  behind={behind:.3f}m  "
            f"H={h_left:.0f}° V={v_ang:.0f}°  imgsz={yolo_imgsz}  conf={conf:.3f}"
        )

    def go_start_menu() -> None:
        """Leave Align / Call / check and return to Start without dangling work."""
        nonlocal mode, started, phase, processing, detect_armed
        nonlocal current_pkg, process_id, process_outcome, replay_sbs_cache
        # Cancel in-flight check the same way Esc does during PROCESS
        if phase == FromPiPhase.PROCESS and processing and current_pkg is not None:
            process_id += 1
            try:
                pkg.mark_done(
                    current_pkg.path,
                    call="skipped",
                    message="left to Start during check",
                )
            except OSError as exc:
                print(f"  ! Could not mark skipped: {exc}")
        close_align_caps()
        close_call_window()
        shell.set_loading(False)
        processing = False
        current_pkg = None
        replay_sbs_cache = []
        process_outcome = {
            "id": process_id, "result": None, "error": None,
            "done": False, "started": False,
        }
        if detect_armed:
            detect_armed = False
            _set_detect(False)
        started = False
        mode = Mode.START
        phase = FromPiPhase.WAIT
        shell.show_start()
        print("  → START")

    def launch_demo_clip() -> None:
        """Spawn bundled demo in a new process, then quit this from-pi session."""
        if not demo_clip.demo_available():
            print("  ! Demo clip missing under samples/demo_*/")
            return
        name = shell.poll_demo()
        try:
            demo_clip.spawn_demo_process(name)
        except FileNotFoundError as exc:
            print(f"  ! {exc}")
            return
        shell.request_quit()

    try:
        while shell.running:
            now = time.time()
            dt = max(1e-3, now - t_prev)
            t_prev = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            # Start page
            if mode == Mode.START and not started:
                shell.render()
                key = shell.poll_key()
                if key in (ord("q"), ord("Q")):
                    break
                if key == 27:
                    # Esc on Start does nothing — Q quits
                    continue
                if key == 1003:  # KEY_DEMO
                    launch_demo_clip()
                    continue
                if key == 1005:  # KEY_CONFIG
                    cfg_updates = shell.poll_config()
                    if cfg_updates:
                        apply_ui_config(cfg_updates)
                    continue
                if key in (13, ord(" "), ord("p"), ord("P")):
                    started = True
                    mode = Mode.PLAY
                    phase = FromPiPhase.WAIT
                    shell.show_main()
                    # Keep clips from the last 3 minutes so a shot just before
                    # Enter is still decided/replayed (was skipping them cold).
                    accept_clips_after = time.time() - 180.0
                    live_grace_until = time.time() + 0.5
                    skipped = pkg.skip_ready_before(events_dir, accept_clips_after)
                    if skipped:
                        print(
                            f"  Skipped {skipped} older clip(s) from before this session"
                        )
                    pending = pkg.count_ready(
                        events_dir, min_mtime=accept_clips_after,
                    )
                    if pending:
                        print(
                            f"  {pending} clip(s) waiting — press D to analyze "
                            f"(or they start once Detect is on)"
                        )
                    if aligned:
                        _flash(
                            "Live view on - press D when ready to watch for shots",
                            3.0,
                        )
                        print("  -> LIVE watch  (detect OFF - press D to arm)")
                    else:
                        _flash(
                            "Waiting for live cameras so you can line up the posts",
                            3.0,
                        )
                        print("  -> will Align on LIVE as soon as preview arrives")
                    print("     A = re-line posts anytime   |   D = detect shots")
                continue

            # Queue depth for HUD (throttled — CIFS list is costly)
            if detect_armed and now - last_queue_t >= queue_every_s:
                last_queue_t = now
                try:
                    queue_waiting = pkg.count_ready(
                        events_dir, min_mtime=accept_clips_after or None,
                    )
                except OSError:
                    pass

            # Poll shared folder only when detect is armed (throttled — CIFS list is costly)
            if (
                detect_armed
                and phase == FromPiPhase.WAIT
                and not processing
                and now >= live_grace_until
                and now - last_poll_t >= poll_every_s
            ):
                last_poll_t = now
                nxt = pkg.poll_next(
                    events_dir,
                    settle_s=0.04,
                    min_mtime=accept_clips_after or None,
                )
                if nxt is not None:
                    current_pkg = nxt
                    try:
                        queue_waiting = pkg.count_ready(
                            events_dir, min_mtime=accept_clips_after or None,
                        )
                    except OSError:
                        queue_waiting = max(0, queue_waiting - 1)
                    last_queue_t = now
                    print(f"  ◆ New clip from Pi  {nxt.event_id}")
                    if queue_waiting > 0:
                        print(f"     ({queue_waiting} more still queued)")
                        _flash(
                            f"Opening clip — {queue_waiting} more in queue",
                            2.2,
                        )
                    if not aligned:
                        # Only open mp4s on the UI thread when Align needs scrub frames
                        if open_align_from_pkg(nxt):
                            mode = Mode.ALIGN
                            phase = FromPiPhase.ALIGN_EVENT
                            _flash("Align posts — BOT→TOP on the bright camera", 3.0)
                            print("  → ALIGN  (mark far post on each camera)")
                        else:
                            pkg.mark_failed(nxt.path, "could not open videos")
                            _flash(f"Bad video — see {nxt.path.name}/FAILED", 3.0)
                            print(f"  ✗ Bad video package  {nxt.event_id}")
                            current_pkg = None
                    else:
                        # Skip VideoCapture open here — YOLO thread opens the files
                        phase = FromPiPhase.PROCESS
                        processing = True
                        print("  → ANALYZING clip on this laptop (YOLO)…")

            # Start YOLO in background — LIVE window keeps updating
            if (
                phase == FromPiPhase.PROCESS
                and current_pkg is not None
                and processing
                and not process_outcome["started"]
            ):
                pkg_ref = current_pkg
                process_id += 1
                this_id = process_id
                process_outcome = {
                    "id": this_id,
                    "result": None,
                    "error": None,
                    "done": False,
                    "started": True,
                }
                process_t0 = time.time()
                _flash(
                    "Checking the shot — Close / Esc to stay on live",
                    4.0,
                )
                print(
                    f"  Analyzing {pkg_ref.event_id} (YOLO)\n"
                    f"     Live dual feed stays up  ·  Close / Esc dismisses check"
                )

                def _worker(
                    pkg_local: pkg.EventPackage = pkg_ref,
                    job_id: int = this_id,
                ) -> None:
                    result = None
                    error = None
                    try:
                        t0 = time.time()
                        result = process_package(pkg_local)
                        print(
                            f"  · YOLO done in {time.time() - t0:.1f}s  "
                            f"{pkg_local.event_id}"
                        )
                    except Exception as exc:  # noqa: BLE001
                        error = exc
                    # Drop result if user already skipped this check
                    if process_outcome.get("id") == job_id:
                        process_outcome["result"] = result
                        process_outcome["error"] = error
                        process_outcome["done"] = True

                threading.Thread(target=_worker, daemon=True).start()
                # Call window opens once from the main loop (PROCESS) — don't
                # pre-open a second "ANALYZING" popup here.

            if (
                phase == FromPiPhase.PROCESS
                and processing
                and process_outcome["started"]
                and process_outcome["done"]
            ):
                if process_outcome["error"] is not None:
                    exc = process_outcome["error"]
                    if current_pkg is not None:
                        pkg.mark_failed(current_pkg.path, str(exc))
                        print(f"  ✗ ERROR {current_pkg.event_id}: {exc}")
                        _flash(f"Failed — see {current_pkg.event_id}/FAILED", 3.0)
                    enter_wait()
                else:
                    result = process_outcome["result"]
                    if current_pkg is not None and result is not None:
                        pkg.mark_done(
                            current_pkg.path,
                            call=result.call.value,
                            message=result.message,
                        )
                        enter_result(result)
                processing = False
                process_outcome = {
                    "id": process_id,
                    "result": None,
                    "error": None,
                    "done": False,
                    "started": False,
                }

            # ── Always refresh LIVE dual feed for the main window ─────────────
            distance_xyz = None
            distance_side = ""
            banner = ""
            color = ui.MUTED
            ball_call = "none"
            call_l = call_r = None  # optional second-window content
            pulse = 0.55 + 0.45 * abs((now * 2.0) % 2.0 - 1.0)

            # LIVE frames + status come only from the TCP stream
            call_focus = phase in (
                FromPiPhase.REPLAY, FromPiPhase.RESULT, FromPiPhase.PROCESS,
            )
            if not call_focus:
                _ensure_stream_client()
            preview = None
            if stream_client is not None:
                preview = stream_client.latest(max_age_s=2.0)
            if preview is not None:
                # LIVE from Pi is already oriented; undistort here for Align/geometry
                preview_cache_l, preview_cache_r = undistort_pair(
                    preview[0], preview[1], lens,
                )
                # Dark / NOIR LIVE — same reminder as local live
                if (
                    aligned
                    and phase == FromPiPhase.WAIT
                    and now >= ir_hint_until
                    and preview_cache_l is not None
                ):
                    med = float(
                        np.median(cv2.cvtColor(preview_cache_l, cv2.COLOR_BGR2GRAY))
                    )
                    if med < 48.0:
                        ir_hint_until = now + 45.0
                        _flash(
                            "Dark LIVE feed — add IR flood / light at the goal mouth",
                            3.5,
                        )
                        print(f"  · Dark L median={med:.0f} — IR / light hint")
                if stream_client is not None:
                    nfr = int(stream_client.frames)
                    if nfr != stream_frames_seen:
                        if preview_last_mt > 0:
                            dt_prev = max(1e-3, now - preview_last_mt)
                            preview_hz = 0.7 * preview_hz + 0.3 * (1.0 / dt_prev)
                        preview_last_mt = now
                        stream_frames_seen = nfr
                preview_miss_since = 0.0
                if not preview_ok:
                    print("  OK LIVE TCP connected")
                    preview_ok = True
                    preview_lost_logged = False
                    # Pi clears sticky arm on disconnect — re-push D state
                    via = _set_detect(detect_armed)
                    print(
                        f"  · Detect re-sync → {'ON' if detect_armed else 'OFF'} "
                        f"via {via}"
                    )
                    if (
                        aligned
                        and preview_cache_l is not None
                        and data is not None
                    ):
                        pw = int(preview_cache_l.shape[1])
                        ph = int(preview_cache_l.shape[0])
                        sw = int(data.get("image_width", pw))
                        sh = int(data.get("image_height", ph))
                        if sw != pw or sh != ph:
                            print("  Preview size != plane.json — re-Align required")
                            snap_l = snap_r = None
                            clicks.clear()
                            aligned = False
                    if not aligned and phase == FromPiPhase.WAIT and started:
                        if open_align_from_live():
                            _flash(
                                "Line up posts - click BOTTOM then TOP on the bright camera",
                                3.0,
                            )
                            print("  -> ALIGN on LIVE (no D needed)")
                        else:
                            _flash("Live cameras on - A re-lines posts, D watches shots", 2.5)
                    elif aligned:
                        _flash("Live cameras on - press D when ready to watch for shots", 2.5)
            else:
                if preview_miss_since <= 0.0:
                    preview_miss_since = now
                elif preview_ok and (now - preview_miss_since) >= 2.5:
                    if not preview_lost_logged:
                        print("  ! LIVE TCP stale — is Pi edge running on :8765?")
                        preview_lost_logged = True
                    preview_ok = False

            live_note = ""
            live_reason = ""
            live_st = (
                stream_client.latest_status(max_age_s=2.5)
                if stream_client is not None else None
            )
            if live_st is not None:
                live_recording = bool(live_st.get("recording"))
                live_note = str(live_st.get("note") or "").strip()
                live_reason = str(live_st.get("reason") or "").strip()
                if live_st.get("motion") or live_recording or live_reason in (
                    "one_cam", "shake", "cooldown", "both",
                ):
                    motion_hold_until = now + 0.55
                live_motion_on = bool(
                    detect_armed and (now < motion_hold_until or live_recording)
                )
            else:
                live_motion_on = bool(
                    detect_armed and (now < motion_hold_until or live_recording)
                )

            def _live_pair() -> tuple[np.ndarray, np.ndarray]:
                if preview_cache_l is not None and preview_cache_r is not None:
                    a = preview_cache_l.copy()
                    b = preview_cache_r.copy()
                    plane.draw_camera_hud(a, "L", event_rotate, show_north=False)
                    plane.draw_camera_hud(b, "R", event_rotate, show_north=False)
                    if live_recording:
                        badge = "REC"
                        badge_col = ui.WIDE
                    elif live_reason == "cam_l_stale":
                        badge = "LEFT STALLED"
                        badge_col = ui.WIDE
                    elif live_reason == "cam_r_stale":
                        badge = "RIGHT STALLED"
                        badge_col = ui.WIDE
                    elif live_reason == "cams_stale":
                        badge = "CAMS STALLED"
                        badge_col = ui.WIDE
                    elif live_reason == "one_cam":
                        badge = "1-CAM MOTION"
                        badge_col = ui.WARN
                    elif live_reason == "shake":
                        badge = "SHAKE"
                        badge_col = ui.MUTED
                    elif live_reason == "cooldown":
                        badge = "COOLDOWN"
                        badge_col = ui.MUTED
                    elif live_reason == "hang":
                        badge = "REC HANG"
                        badge_col = ui.WARN
                    elif live_motion_on:
                        badge = "MOTION"
                        badge_col = ui.WARN
                    elif detect_armed:
                        badge = (
                            f"WATCHING  {preview_hz:.0f} Hz"
                            if preview_ok
                            else "FEED STALE"
                        )
                        badge_col = ui.PLAY if preview_ok else ui.WARN
                    else:
                        badge = (
                            f"VIEW ONLY  {preview_hz:.0f} Hz"
                            if preview_ok
                            else "NO LIVE FEED"
                        )
                        badge_col = ui.ACCENT if preview_ok else ui.WARN
                    # Per-side stall: mark the dead camera clearly
                    if live_reason == "cam_l_stale":
                        ui.draw_live_badge(a, "LEFT STALLED", ui.WIDE, pulse=pulse)
                        ui.draw_live_badge(b, badge if badge != "LEFT STALLED" else "LIVE", ui.PLAY, pulse=pulse)
                    elif live_reason == "cam_r_stale":
                        ui.draw_live_badge(a, badge if badge != "RIGHT STALLED" else "LIVE", ui.PLAY, pulse=pulse)
                        ui.draw_live_badge(b, "RIGHT STALLED", ui.WIDE, pulse=pulse)
                    else:
                        ui.draw_live_badge(a, badge, badge_col, pulse=pulse)
                        if live_motion_on or live_recording or live_reason in (
                            "one_cam", "shake", "cooldown", "hang", "cams_stale",
                        ):
                            ui.draw_live_badge(b, badge, badge_col, pulse=pulse)
                    # Queue is global — show on the right panel so it stays visible
                    if queue_waiting > 0:
                        ui.draw_queue_badge(b if b is not None else a, queue_waiting, pulse=pulse)
                    # Posts overlay when Align is locked — built in align pixel
                    # space, scaled on stamp so LIVE size blips don't move posts.
                    if snap_l is not None or snap_r is not None:
                        ov_key = (
                            int(img_h), int(img_w),
                            round(float(baseline), 4),
                            None if snap_l is None else id(snap_l),
                            None if snap_r is None else id(snap_r),
                            len(clicks.far_l), len(clicks.near_l),
                            len(clicks.far_r), len(clicks.near_r),
                        )
                        if (
                            live_ov_cache.get("key") != ov_key
                            or live_ov_cache.get("l") is None
                            or live_ov_cache.get("r") is None
                        ):
                            half = baseline / 2.0
                            vp_l = plane.resolve_post_vp(
                                Po1, clicks.far_l, clicks.near_l,
                            )
                            vp_r = plane.resolve_post_vp(
                                Po2, clicks.far_r, clicks.near_r,
                            )
                            shape_ref = (int(img_h), int(img_w))
                            ov_l = ov_r = None
                            if snap_l is not None:
                                pin_l = pin_xl = pin2_l = pin2_xl = None
                                if len(clicks.far_l) >= 2:
                                    pin_l, pin_xl = pin_from_clicks(
                                        Po1, clicks.far_l, baseline, extend_up, +half,
                                    )
                                if len(clicks.near_l) >= 2:
                                    pin2_l, pin2_xl = pin_from_clicks(
                                        Po1, clicks.near_l, baseline, extend_up, -half,
                                    )
                                ov_l = plane.build_plane_overlay(
                                    shape_ref, Po1, baseline, extend_up,
                                    pos_ol, pos_or, "L", affine=snap_l,
                                    posts_only=True,
                                    pin_uv=pin_l, pin_post_x=pin_xl, pin_vp=vp_l,
                                    pin2_uv=pin2_l, pin2_post_x=pin2_xl,
                                )
                            if snap_r is not None:
                                pin_r = pin_xr = pin2_r = pin2_xr = None
                                if len(clicks.far_r) >= 2:
                                    pin_r, pin_xr = pin_from_clicks(
                                        Po2, clicks.far_r, baseline, extend_up, -half,
                                    )
                                if len(clicks.near_r) >= 2:
                                    pin2_r, pin2_xr = pin_from_clicks(
                                        Po2, clicks.near_r, baseline, extend_up, +half,
                                    )
                                ov_r = plane.build_plane_overlay(
                                    shape_ref, Po2, baseline, extend_up,
                                    pos_ol, pos_or, "R", affine=snap_r,
                                    posts_only=True,
                                    pin_uv=pin_r, pin_post_x=pin_xr, pin_vp=vp_r,
                                    pin2_uv=pin2_r, pin2_post_x=pin2_xr,
                                )
                            live_ov_cache["key"] = ov_key
                            live_ov_cache["l"] = ov_l
                            live_ov_cache["r"] = ov_r
                        if live_ov_cache.get("l") is not None:
                            plane.stamp_plane_overlay(
                                a, live_ov_cache["l"], soft=False,
                            )
                        if live_ov_cache.get("r") is not None:
                            plane.stamp_plane_overlay(
                                b, live_ov_cache["r"], soft=False,
                            )
                    return a, b
                idle_l = np.zeros((540, 720, 3), dtype=np.uint8)
                idle_r = idle_l.copy()
                idle_l[:] = ui.BG
                idle_r[:] = ui.BG
                msg = "Waiting for live cameras..."
                sub = f"{events_dir.name}"
                for panel in (idle_l, idle_r):
                    tw, _ = ui._text_size(msg, 0.55, 1)
                    ui._text(
                        panel, msg,
                        ((panel.shape[1] - tw) // 2, panel.shape[0] // 2 - 10),
                        0.55, ui.TEXT, 1,
                    )
                    tw, _ = ui._text_size(sub, 0.36, 1)
                    ui._text(
                        panel, sub,
                        ((panel.shape[1] - tw) // 2, panel.shape[0] // 2 + 18),
                        0.36, ui.MUTED, 1,
                    )
                if queue_waiting > 0:
                    ui.draw_queue_badge(idle_r, queue_waiting, pulse=pulse)
                return idle_l, idle_r

            # Main window: Align (LIVE or clip) OR always-on LIVE feed
            aligning = phase == FromPiPhase.ALIGN_EVENT and (
                align_from_live or align_cap_l is not None
            )
            if aligning:
                got_pair = False
                if align_from_live:
                    if preview_cache_l is not None and preview_cache_r is not None:
                        view_l = preview_cache_l.copy()
                        view_r = preview_cache_r.copy()
                        got_pair = True
                else:
                    ok_l, fr_l = plane.read_cam(align_cap_l)
                    ok_r, fr_r = plane.read_cam(align_cap_r)
                    if not ok_l or fr_l is None or not ok_r or fr_r is None:
                        plane.seek_videos(align_cap_l, align_cap_r, 0, align_n)
                        ok_l, fr_l = plane.read_cam(align_cap_l)
                        ok_r, fr_r = plane.read_cam(align_cap_r)
                    if ok_l and fr_l is not None and ok_r and fr_r is not None:
                        view_l, view_r = undistort_pair(
                            orient_side(fr_l, "left"),
                            orient_side(fr_r, "right"),
                            lens,
                        )
                        got_pair = True
                if got_pair and view_l is not None and view_r is not None:
                    disp_l, disp_r = view_l.copy(), view_r.copy()
                    aligned = (
                        snap_l is not None
                        and snap_r is not None
                        and clicks.both_posts_ready()
                    )
                    calib = ui.get_calib_step(
                        len(clicks.far_l), len(clicks.far_r),
                        snap_l is not None, snap_r is not None,
                        near_l=len(clicks.near_l), near_r=len(clicks.near_r),
                        plane_ready=aligned,
                    )
                    clicks.mode = calib.post if calib.post in ("far", "near") else "far"
                    # Yellow overlay only after both posts lock (avoids “one post done” look)
                    if aligned:
                        half = baseline / 2.0
                        vp_l = plane.resolve_post_vp(Po1, clicks.far_l, clicks.near_l)
                        vp_r = plane.resolve_post_vp(Po2, clicks.far_r, clicks.near_r)
                        if snap_l is not None:
                            pin_l = pin_xl = pin2_l = pin2_xl = None
                            if len(clicks.far_l) >= 2:
                                pin_l, pin_xl = pin_from_clicks(
                                    Po1, clicks.far_l, baseline, extend_up, +half,
                                )
                            if len(clicks.near_l) >= 2:
                                pin2_l, pin2_xl = pin_from_clicks(
                                    Po1, clicks.near_l, baseline, extend_up, -half,
                                )
                            ov = plane.build_plane_overlay(
                                disp_l.shape[:2], Po1, baseline, extend_up,
                                pos_ol, pos_or, "L", affine=snap_l, posts_only=True,
                                pin_uv=pin_l, pin_post_x=pin_xl, pin_vp=vp_l,
                                pin2_uv=pin2_l, pin2_post_x=pin2_xl,
                            )
                            plane.stamp_plane_overlay(disp_l, ov)
                        if snap_r is not None:
                            pin_r = pin_xr = pin2_r = pin2_xr = None
                            if len(clicks.far_r) >= 2:
                                pin_r, pin_xr = pin_from_clicks(
                                    Po2, clicks.far_r, baseline, extend_up, -half,
                                )
                            if len(clicks.near_r) >= 2:
                                pin2_r, pin2_xr = pin_from_clicks(
                                    Po2, clicks.near_r, baseline, extend_up, +half,
                                )
                            ov = plane.build_plane_overlay(
                                disp_r.shape[:2], Po2, baseline, extend_up,
                                pos_ol, pos_or, "R", affine=snap_r, posts_only=True,
                                pin_uv=pin_r, pin_post_x=pin_xr, pin_vp=vp_r,
                                pin2_uv=pin2_r, pin2_post_x=pin2_xr,
                            )
                            plane.stamp_plane_overlay(disp_r, ov)
                    clicks.draw_on(disp_l, disp_r, Po1, Po2, pos_ol, pos_or)
                    ui.draw_calib_coach(disp_l, disp_r, calib, now, toast="")
                else:
                    disp_l, disp_r = _live_pair()
            elif phase in (FromPiPhase.REPLAY, FromPiPhase.RESULT):
                # Keep last LIVE freeze — full _live_pair() here made Call ~3 fps
                if preview_cache_l is not None and preview_cache_r is not None:
                    disp_l, disp_r = preview_cache_l, preview_cache_r
                else:
                    disp_l, disp_r = _live_pair()
            else:
                disp_l, disp_r = _live_pair()
                if now < toast_until and toast:
                    ui.draw_toast(disp_l, toast)
                    ui.draw_toast(disp_r, toast)

            # PROCESS: stay on LIVE with a small loading strip (no Call takeover)
            if phase == FromPiPhase.PROCESS and processing and current_pkg is not None:
                call_l = call_r = None

            elif (
                phase == FromPiPhase.REPLAY
                and last_event
                and last_event.frames_l
                and last_event.frames_r
            ):
                n = min(len(last_event.frames_l), len(last_event.frames_r))
                if n < 1:
                    enter_wait()
                    continue
                if not replay_sbs_cache:
                    try:
                        hl0, wl0 = last_event.frames_l[0].shape[:2]
                        hr0, wr0 = last_event.frames_r[0].shape[:2]
                        _p1, _p2, cPo1, cPo2, _, _ = build_projs(wl0, hl0, wr0, hr0)
                        replay_sbs_cache = build_replay_sbs_cache(
                            last_event,
                            Po1=cPo1, Po2=cPo2, pos_ol=pos_ol, pos_or=pos_or,
                            baseline=baseline, extend_up=extend_up,
                            snap_l=snap_l, snap_r=snap_r, clicks=clicks,
                            align_wh=(align_w, align_h),
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"  ! Replay cache bake failed: {exc}")
                        replay_sbs_cache = []
                n_play = min(n, len(replay_sbs_cache) or n)
                clip_fps = float(getattr(last_event, "clip_fps", 0) or 0) or 15.0
                clip_fps = float(np.clip(clip_fps, 8.0, 60.0))
                replay_idx, replay_auto, replay_last_advance = advance_replay_clock(
                    replay_idx=replay_idx,
                    n_frames=n_play,
                    replay_auto=replay_auto,
                    replay_speed=replay_speed,
                    replay_last_advance=replay_last_advance,
                    clip_fps=clip_fps,
                    now=now,
                )
                replay_idx = int(np.clip(replay_idx, 0, n_play - 1))
                # Prefer pre-baked SBS (ball box locked to this frame). Keep
                # call_l/call_r only as a fallback for chrome path below.
                if replay_sbs_cache:
                    call_l = replay_sbs_cache[replay_idx]
                    call_r = None  # single SBS canvas
                else:
                    call_l = last_event.frames_l[replay_idx].copy()
                    call_r = last_event.frames_r[replay_idx].copy()
                distance_xyz = None
                distance_side = ""
                fx = getattr(last_event, "frame_xyz", None) or []
                if fx and 0 <= replay_idx < len(fx) and fx[replay_idx] is not None:
                    distance_xyz = fx[replay_idx]
                    distance_side = plane.plane_side_label(distance_xyz[2])
                elif last_event.crossing_xyz is not None:
                    distance_xyz = last_event.crossing_xyz
                    distance_side = "crossing"
                ball_call, banner, color = _call_style(last_event)
                if last_event.banner == "NO 3D":
                    banner = "NO 3D"

            elif phase == FromPiPhase.RESULT and last_event is not None:
                if last_event.frames_l and last_event.frames_r:
                    call_l = last_event.frames_l[-1].copy()
                    call_r = last_event.frames_r[-1].copy()
                    hl, wl = call_l.shape[:2]
                    hr, wr = call_r.shape[:2]
                    if not getattr(last_event, "planes_baked", False):
                        _p1, _p2, bake_Po1, bake_Po2, _, _ = build_projs(
                            wl, hl, wr, hr,
                        )
                        stamp_replay_planes(
                            call_l, call_r,
                            Po1=bake_Po1, Po2=bake_Po2, pos_ol=pos_ol, pos_or=pos_or,
                            baseline=baseline, extend_up=extend_up,
                            snap_l=snap_l, snap_r=snap_r, clicks=clicks,
                            align_wh=(align_w, align_h),
                        )
                    n_fr = max(0, len(last_event.frames_l) - 1)
                    ui.paint_triangulation_trail(
                        call_l, getattr(last_event, "frame_uv_l", None), n_fr,
                        crossing_uv=getattr(last_event, "crossing_uv_l", None),
                    )
                    ui.paint_triangulation_trail(
                        call_r, getattr(last_event, "frame_uv_r", None), n_fr,
                        crossing_uv=getattr(last_event, "crossing_uv_r", None),
                    )
                    if last_event.dets:
                        fd = last_event.dets[-1]
                        ui.paint_ball_det(call_l, fd.det_l)
                        ui.paint_ball_det(call_r, fd.det_r)
                else:
                    call_l, call_r = _live_pair()
                ball_call, banner, color = _call_style(last_event)
                if last_event.crossing_xyz:
                    distance_xyz = last_event.crossing_xyz
                    distance_side = "crossing"
                if result_until > 0 and now >= result_until:
                    enter_wait()
                    if queue_waiting > 0:
                        _flash(
                            f"Next clip — {queue_waiting} still waiting",
                            2.0,
                        )
                    else:
                        _flash("Call closed - LIVE continues", 1.5)
                    continue

            if disp_l is None or disp_r is None:
                shell.render()
                continue

            # Build optional Call canvas (second window)
            call_canvas = None
            call_title = ""
            call_detail = ""
            if (
                phase == FromPiPhase.REPLAY
                and call_l is not None
                and call_r is None
                and replay_sbs_cache
            ):
                # Pre-baked SBS: blit + light chrome only (ball box already locked)
                try:
                    call_canvas = call_l.copy()
                    copy = _explain(last_event)
                    call_title = copy.short or banner or "CALL"
                    call_detail = copy.meaning
                    plane.draw_flash_border(call_canvas, color, now, False)
                    ui.draw_replay_chrome(
                        call_canvas,
                        copy.title,
                        copy.meaning,
                        copy.color,
                        frame_i=replay_idx,
                        frame_n=len(replay_sbs_cache),
                        playing=replay_auto,
                        slow=replay_speed < 0.75,
                        now=now,
                        queue_waiting=queue_waiting,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  ! Call canvas blit failed: {exc}")
                    call_canvas = call_l
                    call_title = banner or "REPLAY"
            elif call_l is not None and call_r is not None and phase in (
                FromPiPhase.REPLAY, FromPiPhase.RESULT,
            ):
                try:
                    call_canvas = plane.side_by_side_full(call_l, call_r)[0]
                    copy = _explain(last_event)
                    call_title = copy.short or banner or "CALL"
                    call_detail = copy.meaning
                    plane.draw_flash_border(call_canvas, color, now, False)
                    if phase == FromPiPhase.REPLAY:
                        # Light chrome — plane/grid stay visible under the call
                        ui.draw_replay_chrome(
                            call_canvas,
                            copy.title,
                            copy.meaning,
                            copy.color,
                            frame_i=replay_idx,
                            frame_n=max(
                                min(
                                    len(last_event.frames_l),
                                    len(last_event.frames_r),
                                ),
                                1,
                            ),
                            playing=replay_auto,
                            slow=replay_speed < 0.75,
                            now=now,
                            queue_waiting=queue_waiting,
                        )
                    else:
                        eta = (
                            max(0.0, result_until - now)
                            if result_until > now
                            else None
                        )
                        foot = (
                            f"Enter → next ({queue_waiting} waiting)"
                            if queue_waiting > 0
                            else "Enter closes"
                        )
                        ui.draw_decision_popup(
                            call_canvas,
                            copy.title,
                            copy.meaning,
                            copy.color,
                            now,
                            lines=ui.call_popup_lines(copy, eta_s=eta),
                            footer=foot,
                            queue_waiting=queue_waiting,
                        )
                except Exception as exc:  # noqa: BLE001
                    print(f"  ! Call canvas build failed (showing raw frames): {exc}")
                    try:
                        call_canvas = plane.side_by_side_full(call_l, call_r)[0]
                        call_title = banner or "REPLAY"
                        call_detail = ""
                    except Exception:
                        call_canvas = None

            primary, keys, _accent = ui.dock_for_mode(
                mode.name if mode != Mode.PLAY else "PLAY",
                aligned=aligned,
                far_l=len(clicks.far_l),
                far_r=len(clicks.far_r),
                ball_status="FROM PI",
                ae_on=False,
                replay_idx=replay_idx,
                replay_n=len(last_event.frames_l) if last_event else 0,
                event=(last_event.banner if last_event else ""),
                snap_l=snap_l is not None,
                snap_r=snap_r is not None,
                play_phase="WATCH" if phase == FromPiPhase.WAIT else mode.name,
                result_eta=f"{max(0.0, result_until - now):.1f}s" if result_until > now else "",
                processing=processing,
            )
            q_note = (
                f"  ·  {queue_waiting} waiting"
                if queue_waiting > 0
                else ""
            )
            if phase == FromPiPhase.WAIT:
                if now < live_grace_until:
                    primary = "Starting live view"
                elif not preview_ok:
                    primary = (
                        "Live feed stale - is the Pi edge running?"
                        if preview_cache_l is not None
                        else "Waiting for live cameras from the Pi"
                    )
                elif live_note:
                    primary = live_note + q_note
                elif live_recording:
                    primary = f"Recording motion clip  ({preview_hz:.0f} Hz){q_note}"
                elif live_motion_on:
                    primary = (
                        f"Motion seen — waiting for a solid streak before recording  "
                        f"({preview_hz:.0f} Hz){q_note}"
                    )
                elif detect_armed:
                    if queue_waiting > 0:
                        primary = (
                            f"Queue: {queue_waiting} clip"
                            f"{'s' if queue_waiting != 1 else ''} waiting — "
                            f"opening next…  ({preview_hz:.0f} Hz)"
                        )
                    else:
                        primary = (
                            f"Watching for shots — motion must become a ball for replay  "
                            f"({preview_hz:.0f} Hz)"
                        )
                else:
                    primary = f"View only  ({preview_hz:.0f} Hz)  -  press D to watch for shots"
                keys = [
                    "D watch" if not detect_armed else "D stop",
                    "A re-line", "I replay", "Q quit",
                ]
            elif mode == Mode.ALIGN:
                if aligned:
                    primary = (
                        "Plane locked — press Enter to check the clip"
                        if current_pkg is not None and not align_from_live
                        else "Plane locked — press Enter for live  |  D after that to detect"
                    )
                    keys = ["Drag", "Z undo", "Enter done", "Esc cancel", "Q quit"]
                else:
                    primary = "LEFT: far then near · then RIGHT: far then near"
                    keys = ["Click", "Z undo", "C restart", "Enter/Esc leave", "Q quit"]
            elif phase == FromPiPhase.PROCESS:
                primary = (
                    f"Preparing replay…  ({queue_waiting} queued)"
                    if queue_waiting > 0
                    else "Preparing replay…"
                )
                keys = ["Close / Esc", "Q quit"]
            elif mode == Mode.RESULT:
                eta = max(0.0, result_until - now) if result_until > now else 0.0
                copy = _explain(last_event)
                if queue_waiting > 0:
                    primary = (
                        f"{copy.short}  -  {copy.meaning}  ·  "
                        f"{queue_waiting} more waiting  ({eta:.0f}s)"
                    )
                    keys = ["Enter next", "I replay", "Q quit"]
                else:
                    primary = f"{copy.short}  -  {copy.meaning}  ({eta:.0f}s)"
                    keys = ["Enter close", "I replay", "Q quit"]
            elif mode == Mode.REPLAY:
                nrep = max(len(last_event.frames_l) if last_event else 1, 1)
                copy = _explain(last_event)
                state = "PLAY" if replay_auto else "PAUSE"
                spd = f"{replay_speed:g}x"
                if queue_waiting > 0:
                    primary = (
                        f"Replay {state} {spd}  {replay_idx + 1}/{nrep}  -  "
                        f"{copy.short}  ·  {queue_waiting} more waiting"
                    )
                    keys = [
                        "scrub timeline", "Space play", "1-4 speed",
                        "Enter next", "Q quit",
                    ]
                else:
                    primary = (
                        f"Replay {state} {spd}  {replay_idx + 1}/{nrep}  -  {copy.short}"
                    )
                    keys = [
                        "scrub timeline", "Space play", "1-4 speed",
                        "Enter close", "Q quit",
                    ]
            if phase == FromPiPhase.WAIT and detect_armed and queue_waiting > 0:
                phase_chip = f"QUEUE {queue_waiting}"
            else:
                phase_chip = {
                    FromPiPhase.WAIT: ("WATCHING" if detect_armed else "VIEW ONLY"),
                    FromPiPhase.ALIGN_EVENT: "LINE UP",
                    FromPiPhase.PROCESS: (
                        f"LIVE · {queue_waiting}Q"
                        if queue_waiting > 0
                        else "LIVE"
                    ),
                    FromPiPhase.REPLAY: (
                        f"REPLAY · {queue_waiting}Q"
                        if queue_waiting > 0
                        else "REPLAY"
                    ),
                    FromPiPhase.RESULT: (
                        f"CALL · {queue_waiting}Q"
                        if queue_waiting > 0
                        else "CALL"
                    ),
                }.get(phase, phase.name)
            align_title = ""
            align_detail = ""
            align_ready = False
            align_side = ""
            align_step = 0
            if mode == Mode.ALIGN:
                calib_hud = ui.get_calib_step(
                    len(clicks.far_l), len(clicks.far_r),
                    snap_l is not None, snap_r is not None,
                    near_l=len(clicks.near_l), near_r=len(clicks.near_r),
                    plane_ready=aligned,
                )
                align_title = calib_hud.title
                align_detail = (
                    toast if now < toast_until and toast else calib_hud.detail
                )
                align_ready = bool(calib_hud.done)
                align_side = calib_hud.side or ""
                align_step = int(calib_hud.index)
                clicks.mode = calib_hud.post or clicks.mode or "far"
            shell.set_cameras(disp_l, disp_r)
            shell_mode = (
                "ALIGN" if mode == Mode.ALIGN
                else ("REPLAY" if mode == Mode.REPLAY
                      else ("RESULT" if mode == Mode.RESULT else "LIVE"))
            )
            shell.set_state(
                primary=primary,
                keys=keys,
                mode=shell_mode,
                phase=phase_chip,
                aligned=aligned,
                fps=preview_hz if preview_hz > 0.05 else fps_ema,
                toast=toast if now < toast_until else "",
                align_title=align_title,
                align_detail=align_detail,
                align_ready=align_ready,
                align_side=align_side,
                align_step=align_step,
                detect_on=detect_armed,
                motion_on=live_motion_on,
                recording=live_recording,
                goal_txt=goal_txt,
                extra=(
                    current_pkg.event_id if current_pkg
                    else (f"preview {preview_hz:.1f}Hz" if preview_ok else "no preview")
                ),
            )
            if phase == FromPiPhase.PROCESS and processing:
                qhint = (
                    f"{queue_waiting} more waiting · Close / Esc to skip"
                    if queue_waiting > 0
                    else "Close / Esc to skip · replay opens when ready"
                )
                shell.set_loading(True, "Preparing replay…", hint=qhint)
                if call_window_open:
                    close_call_window()
            else:
                shell.set_loading(False)

            if call_canvas is not None and phase in (
                FromPiPhase.REPLAY, FromPiPhase.RESULT,
            ):
                shell.set_call_frame(call_canvas)
                call_col = None
                if last_event is not None:
                    call_col = _explain(last_event).color
                shell.show_call(
                    call_title or "CALL",
                    call_detail,
                    color=call_col,
                    replay=(phase == FromPiPhase.REPLAY),
                    queue_waiting=queue_waiting,
                    checking=False,
                )
                if phase == FromPiPhase.REPLAY and last_event is not None:
                    n_rep = (
                        len(replay_sbs_cache) if replay_sbs_cache
                        else max(len(last_event.frames_l), 1)
                    )
                    n_rep = max(n_rep, 1)
                    shell.set_call_metrics(
                        ui.format_frame_metrics(
                            distance_xyz,
                            pos_l,
                            pos_r,
                            side_label=distance_side,
                            frame_i=replay_idx,
                            frame_n=n_rep,
                            crossing_xyz=getattr(last_event, "crossing_xyz", None),
                            baseline_m=baseline,
                            call_banner=getattr(last_event, "banner", "") or "",
                        )
                    )
                    shell.set_call_transport(
                        frame_i=replay_idx,
                        frame_n=n_rep,
                        playing=replay_auto,
                        speed=replay_speed,
                    )
                else:
                    shell.set_call_metrics(None)
                call_window_open = True
            elif call_window_open and phase not in (
                FromPiPhase.REPLAY, FromPiPhase.RESULT,
            ):
                close_call_window()

            mouse_events = shell.poll_mouse()
            if mode == Mode.ALIGN and view_l is not None and view_r is not None:
                for mev in mouse_events:
                    side, xy = mev.side, (mev.x, mev.y)
                    if mev.kind == "drag" and aligned:
                        prev = drag_last.get(side)
                        if prev is not None:
                            idx = float(xy[0] - prev[0])
                            idy = float(xy[1] - prev[1])
                            if side == "L":
                                snap_l = plane.nudge_affine(snap_l, idx, idy)
                                clicks.far_l = nudge_click_pts(clicks.far_l, idx, idy)
                                clicks.near_l = nudge_click_pts(clicks.near_l, idx, idy)
                            else:
                                snap_r = plane.nudge_affine(snap_r, idx, idy)
                                clicks.far_r = nudge_click_pts(clicks.far_r, idx, idy)
                                clicks.near_r = nudge_click_pts(clicks.near_r, idx, idy)
                        drag_last[side] = xy
                    elif mev.kind == "down":
                        drag_last[side] = xy
                    elif mev.kind == "up":
                        if mev.dragging:
                            if aligned:
                                try_lock_plane_from_clicks()
                                _flash("Posts nudged — plane updated", 1.2)
                        else:
                            calib_now = ui.get_calib_step(
                                len(clicks.far_l), len(clicks.far_r),
                                snap_l is not None, snap_r is not None,
                                near_l=len(clicks.near_l), near_r=len(clicks.near_r),
                                plane_ready=aligned,
                            )
                            if calib_now.done:
                                pass
                            elif calib_now.side and side != calib_now.side:
                                want = "LEFT" if calib_now.side == "L" else "RIGHT"
                                _flash(f"Use the {want} camera for this step")
                            else:
                                clicks.mode = (
                                    calib_now.post if calib_now.post in ("far", "near") else "far"
                                )
                                n = clicks.add(side, xy)
                                which = clicks.mode.upper()
                                point = calib_now.point or ("BOTTOM" if n == 1 else "TOP")
                                _flash(f"{side} {which} {point} marked", 1.2)
                                if clicks.both_posts_ready():
                                    try_lock_plane_from_clicks()
                                elif (
                                    len(clicks.far_l) >= 2
                                    and len(clicks.near_l) >= 2
                                    and len(clicks.far_r) == 0
                                    and n >= 2
                                    and side == "L"
                                    and clicks.mode == "near"
                                ):
                                    _flash(
                                        "LEFT done (far + near) — now RIGHT far post BOTTOM",
                                        3.5,
                                    )
                                elif n >= 2 and clicks.mode == "far":
                                    _flash(
                                        "Far done — now NEAR post at the TOP of this frame",
                                        2.5,
                                    )
                        drag_last.pop(side, None)

            shell.render()
            key = shell.poll_key()
            if key in (255, -1):
                key = -1
            if key in (ord("q"), ord("Q")):
                break
            if key == 1004:  # KEY_HOME
                go_start_menu()
                key = -1
            if key in (1001, ord("[")):
                # Writes cam_orient.json — Pi LIVE/clips pick it up (~1s)
                o = cycle_and_save("left", base=load_cam_orient(reload=True))
                _flash(
                    f"Left cam  {o.left.label()}  — saved (Pi LIVE follows ~1s)",
                    2.5,
                )
                print(f"  Cam orient  {o.label()}")
                key = -1
            if key in (1002, ord("]")):
                o = cycle_and_save("right", base=load_cam_orient(reload=True))
                _flash(
                    f"Right cam  {o.right.label()}  — saved (Pi LIVE follows ~1s)",
                    2.5,
                )
                print(f"  Cam orient  {o.label()}")
                key = -1
            # Leave CHECKING SHOT (Back / Close / Esc / Enter) — don't get stuck
            if (
                key in (10, 13, 27, ord("x"), ord("X"))
                and phase == FromPiPhase.PROCESS
                and processing
            ):
                skip_checking_shot()
                key = -1
            # Close replay/result first (Enter / Esc / Call Close / window X)
            if (
                key in (10, 13, 27, ord("p"), ord("P"))
                and mode in (Mode.REPLAY, Mode.RESULT)
            ):
                enter_wait()
                if queue_waiting > 0:
                    _flash(
                        f"Opening next — {queue_waiting} still waiting",
                        2.0,
                    )
                else:
                    _flash("Replay closed — live cameras continue", 1.5)
                key = -1
            # Esc on idle live → Start menu (Q still quits)
            if (
                key == 27
                and mode == Mode.PLAY
                and phase == FromPiPhase.WAIT
                and not processing
                and not bool(getattr(shell.state, "loading", False))
                and not bool(getattr(shell.state, "call_visible", False))
            ):
                go_start_menu()
                key = -1
            if key in (ord("d"), ord("D")) and mode not in (Mode.ALIGN, Mode.REPLAY, Mode.RESULT):
                detect_armed = not detect_armed
                via = _set_detect(detect_armed)
                if detect_armed:
                    # Do NOT bump accept_clips_after / skip here — that was
                    # throwing away READY clips waiting to be replayed.
                    live_grace_until = time.time() + 0.2
                    last_poll_t = 0.0  # claim any waiting clip on next tick
                    pending = pkg.count_ready(
                        events_dir, min_mtime=accept_clips_after or None,
                    )
                    msg = "Watching for shots - Pi will record motion, laptop decides"
                    if pending:
                        msg = f"Detect ON — {pending} clip(s) waiting, opening next"
                        print(f"  ◆ {pending} READY clip(s) — claiming now")
                    _flash(msg, 3.0)
                    print(f"  -> {msg}  (via {via})")
                else:
                    if phase in (FromPiPhase.PROCESS, FromPiPhase.REPLAY, FromPiPhase.RESULT):
                        pass
                    elif phase != FromPiPhase.ALIGN_EVENT:
                        enter_wait()
                    _flash("View only - Pi stops recording shots (live cameras keep running)", 2.5)
                    print(
                        f"  -> DETECT OFF  (via {via} — "
                        "Pi should stop REC; LIVE preview only)"
                    )
            if key in (10, 13, ord("p"), ord("P"), 27):  # Enter / P / Esc
                if mode == Mode.ALIGN:
                    if aligned and key != 27:
                        if current_pkg is not None and not align_from_live:
                            # Process this clip only — do not silently arm Detect
                            close_align_caps()
                            phase = FromPiPhase.PROCESS
                            processing = True
                            mode = Mode.PLAY
                            _flash(
                                "Checking this shot…  (Detect stays as it was — press D to arm)",
                                2.5,
                            )
                            print(
                                "  -> Checking aligned clip — "
                                f"detect {'ON' if detect_armed else 'OFF'}"
                            )
                        else:
                            # LIVE Align done — stay detect-OFF until user presses D
                            close_align_caps()
                            mode = Mode.PLAY
                            phase = FromPiPhase.WAIT
                            _flash(
                                "Posts saved - live view on  |  press D to watch for shots",
                                3.0,
                            )
                            print("  -> Align saved from LIVE - detect still OFF")
                    else:
                        # Esc, or Enter before lock — leave Align back to live
                        close_align_caps()
                        mode = Mode.PLAY
                        phase = FromPiPhase.WAIT
                        if aligned:
                            _flash("Back to live  |  press D to detect", 2.0)
                        else:
                            _flash(
                                "Left Align (plane not locked)  |  A to re-line  |  D detect",
                                3.0,
                            )
                            print("  -> Left ALIGN without lock — LIVE view")
            if key in (ord("z"), ord("Z"), 8) and mode == Mode.ALIGN:
                undone = clicks.undo_far()
                if undone and not clicks.both_posts_ready():
                    snap_l = snap_r = None
                    aligned = False
                _flash(f"Undid {undone}" if undone else "Nothing to undo", 1.2)
            if key in (ord("c"), ord("C")) and mode == Mode.ALIGN:
                clicks.clear()
                snap_l = snap_r = None
                aligned = False
                _flash("Calibration restarted", 1.2)
            if key in (ord("a"), ord("A")) and mode not in (Mode.REPLAY, Mode.RESULT):
                snap_l = snap_r = None
                clicks.clear()
                aligned = False
                if phase in (FromPiPhase.PROCESS, FromPiPhase.REPLAY, FromPiPhase.RESULT):
                    enter_wait()
                if open_align_from_live():
                    _flash("Re-line — mark FAR then NEAR posts on both cameras", 2.5)
                    print("  -> ALIGN on LIVE (A)")
                else:
                    _flash("Waiting for live cameras before re-lining posts", 2.5)
                    print("  Re-Align armed - waiting for LIVE preview")
                    if phase != FromPiPhase.ALIGN_EVENT:
                        enter_wait()
            if mode == Mode.REPLAY and last_event and last_event.frames_l:
                n_rep = len(last_event.frames_l)
                seek_i = shell.poll_seek() if shell is not None else None
                if seek_i is not None:
                    replay_auto = False
                    replay_idx = int(np.clip(seek_i, 0, n_rep - 1))
                    replay_last_advance = now
                spd_req = shell.poll_speed() if shell is not None else None
                if spd_req is not None:
                    replay_speed = float(np.clip(spd_req, 0.05, 2.0))
                    preferred_replay_speed = replay_speed
                    replay_last_advance = now
                    _flash(f"Speed {replay_speed:g}x", 0.9)
                    print(f"  Replay speed {replay_speed:g}x")
                if key == ord(" "):
                    replay_auto = not replay_auto
                    replay_last_advance = now
                    _flash("Replay " + ("play" if replay_auto else "pause"), 1.0)
                    print(f"  Replay {'PLAY' if replay_auto else 'PAUSE'}")
                elif key in (ord("k"), ord("K")):
                    try:
                        path = ev.save_kept_recording(last_event)
                    except Exception as exc:  # noqa: BLE001
                        path = None
                        print(f"  ! Save recording failed: {exc}")
                    if path:
                        _flash(f"Saved recording → {path}", 4.0)
                        print(f"  ✓ Kept recording  {path}")
                    else:
                        _flash("Could not save recording (no frames)", 2.5)
                elif key in (ord("r"), ord("R")):
                    replay_idx = 0
                    replay_auto = True
                    replay_speed = float(preferred_replay_speed)
                    replay_last_advance = now
                    _flash(f"Replay restart ({replay_speed:g}x)", 1.0)
                    print(f"  Replay RESTART @ {replay_speed:g}x")
                elif key in (ord("s"), ord("S")):
                    # Cycle presets: 1x → ½ → ¼ → ⅛ → 1x
                    for nxt in (0.5, 0.25, 0.125, 1.0):
                        if replay_speed > nxt + 0.02:
                            replay_speed = nxt
                            break
                    else:
                        replay_speed = 1.0
                    preferred_replay_speed = replay_speed
                    replay_last_advance = now
                    _flash(f"Speed {replay_speed:g}x", 1.0)
                    print(f"  Replay speed {replay_speed:g}x")
                elif key in (81, 2, ord("a"), ord("A")):  # left / A — step back
                    replay_auto = False
                    replay_idx = max(0, replay_idx - 1)
                    replay_last_advance = now
                elif key in (83, 3, ord("d"), ord("D")):  # right / D — step forward
                    replay_auto = False
                    replay_idx = min(n_rep - 1, replay_idx + 1)
                    replay_last_advance = now
                elif key == ord(","):
                    replay_auto = False
                    replay_idx = max(0, replay_idx - 5)
                    replay_last_advance = now
                elif key == ord("."):
                    replay_auto = False
                    replay_idx = min(n_rep - 1, replay_idx + 5)
                    replay_last_advance = now
            elif key in (ord("i"), ord("I")) and mode not in (Mode.ALIGN, Mode.START, Mode.REPLAY):
                if last_event is not None and can_replay(last_event):
                    mode = Mode.REPLAY
                    phase = FromPiPhase.REPLAY
                    popup_until = 0.0
                    replay_idx = 0
                    replay_auto = True
                    replay_speed = float(preferred_replay_speed)
                    replay_last_advance = now
                    if shell is not None:
                        copy = _explain(last_event)
                        shell.show_call(
                            copy.short,
                            copy.meaning,
                            color=copy.color,
                            replay=True,
                            queue_waiting=queue_waiting,
                        )
                    _flash(
                        "Instant replay — scrub timeline · speeds 1–4 · Space play · Enter close",
                        3.0,
                    )
                    print("  -> Replay (I)")
                else:
                    _flash("No clip to replay yet — wait for a motion recording", 2.5)

    finally:
        try:
            _set_detect(False)
        except Exception:
            pass
        try:
            clip_inbox.stop()
        except Exception:
            pass
        if stream_client is not None:
            try:
                stream_client.stop()
            except Exception:
                pass
        if current_pkg is not None and not (current_pkg.path / pkg.DONE_NAME).is_file():
            if not (current_pkg.path / pkg.FAILED_NAME).is_file():
                pkg.mark_failed(current_pkg.path, "laptop quit before finish")
                print(f"  Released {current_pkg.event_id} (FAILED - retry later)")
        close_align_caps()
        if shell is not None:
            shell.shutdown()

    return 0
