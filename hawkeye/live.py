"""
Hawkeye live — Align → event Play → Result / Replay.

Play pipeline (Pi-efficient):
  WATCH   motion only + pre-roll
  CHECK   YOLO only when motion wakes
  REC     buffer clip until ball lost
  decide  background thread → GOAL / WIDE / NO GOAL
  RESULT  banner; I = instant replay of that event

Usage
─────
  python hawkeye.py                         # local live cams
  python hawkeye.py --gaa-goal              # 6.5 m GAA posts, behind 5 cm
  python hawkeye.py --video-left L.mp4 --video-right R.mp4
  python hawkeye.py --from-pi               # laptop: clips from Pi
  python -m hawkeye.edge                    # Pi: record into same folder
  python hawkeye.py --list
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from hawkeye.compute import (
    configure_runtime,
    describe_compute,
    warn_cpu_torch_with_nvidia,
)

# Laptop: use CUDA + enough CPU threads for resize/CLAHE. Pi edge sets its own.
_COMPUTE = configure_runtime(edge=False)
warn_cpu_torch_with_nvidia()

from hawkeye import event_pipeline as ev
from hawkeye import stereo_config as cfg
from hawkeye import stereo_plane_calib as plane
from hawkeye import ui
from hawkeye.auto_exposure import SoftwareAutoExposure
from hawkeye.ball_fusion import fuse_ball_detection
from hawkeye.ball_kalman import BallKalman
from hawkeye.ball_physics import BallFlightModel
from hawkeye.app_common import (
    Mode,
    advance_replay_clock,
    align_rig_health,
    build_replay_sbs_cache,
    can_replay,
    event_ball_evidence,
    lock_align_geometry as _lock_align_geometry,

    nudge_click_pts as _nudge_click_pts,
    pin_from_clicks as _pin_from_clicks,
    print_mode_banner,
    should_open_instant_replay,
    stamp_replay_planes,
)
from hawkeye import demo_clip
from hawkeye.qt_shell import HawkeyeShell
from hawkeye.settings import (
    apply_settings,
    get_settings,
    goal_label,
    resolve_goal_rig,
    save_config_from_ui,
)
from hawkeye.sky_motion import SkyMotionDetector, is_significant_motion
from hawkeye.cam_orient import (
    cycle_and_save,
    cycle_both_matched_and_save,
    load_cam_orient,
    orient_side,
)
from hawkeye.lens_calib import load_lens_calib, undistort_pair
from hawkeye.stereo_calibrate import make_proj_for_side

KALMAN_SEARCH_RADIUS = 160.0
KALMAN_MAX_MISSES = 24  # keep yellow box through brief YOLO/motion gaps


@dataclass
class CamTrackState:
    kalman: BallKalman = field(default_factory=BallKalman)
    flight: BallFlightModel = field(default_factory=BallFlightModel)
    misses: int = 0
    track_id: int | None = None
    source: str = ""
    last_wh: tuple[float, float] | None = None
    last_conf: float = 0.25
    _pred: tuple[float, float] | None = None

    def reset(self) -> None:
        self.kalman.reset()
        self.flight.reset()
        self.misses = 0
        self.track_id = None
        self.source = ""
        self.last_wh = None
        self.last_conf = 0.25
        self._pred = None

    def begin_frame(self, time_s: float) -> tuple[tuple[float, float] | None, float]:
        if self.flight.can_predict():
            try:
                prediction = self.flight.predict(time_s)
            except (np.linalg.LinAlgError, ValueError):
                prediction = None
            if prediction is not None:
                self._pred = prediction
                return prediction, self.flight.search_radius(
                    base_radius=KALMAN_SEARCH_RADIUS
                )
        if not self.kalman.initialized:
            self._pred = None
            return None, KALMAN_SEARCH_RADIUS
        prediction = self.kalman.predict()
        self._pred = prediction
        return prediction, self.kalman.search_radius(base_radius=KALMAN_SEARCH_RADIUS)

    def _coast_det(self):
        """Keep the yellow box on the predicted path through brief misses."""
        if self.last_wh is None:
            return None
        pred = self._pred if self._pred is not None else self.kalman.position
        if pred is None:
            return None
        cx, cy = float(pred[0]), float(pred[1])
        w, h = self.last_wh
        xyxy = np.array(
            [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h],
            dtype=np.float64,
        )
        return cx, cy, float(self.last_conf), xyxy

    def accept(self, pick, time_s: float, fps: float):
        if pick is None:
            self.misses += 1
            self.source = ""
            if self.misses > KALMAN_MAX_MISSES:
                self.reset()
                return None
            return self._coast_det()

        cx, cy = float(pick.cx), float(pick.cy)
        # Keep the yellow box glued to motion/YOLO. Flight gate is advisory only —
        # rejecting here made the box vanish for most of the flight.
        self.kalman.update(cx, cy)
        self.last_wh = (
            max(4.0, float(pick.x2 - pick.x1)),
            max(4.0, float(pick.y2 - pick.y1)),
        )
        self.last_conf = float(pick.conf)
        if self.flight.point_count > 0:
            last_t = self.flight._points[-1][0]
            if abs(time_s - last_t) <= 1e-6:
                # Same wall-clock tick — nudge so the arc still gets this hit
                time_s = float(last_t) + 1e-4
        try:
            self.flight.add(time_s, cx, cy)
        except Exception:
            pass
        self.misses = 0
        self.source = pick.source
        self.track_id = pick.track_id if pick.track_id is not None else (self.track_id or 1)
        return _pick_to_det(pick)


def _pick_to_det(pick) -> tuple[float, float, float, np.ndarray]:
    xyxy = np.array([pick.x1, pick.y1, pick.x2, pick.y2], dtype=np.float64)
    return float(pick.cx), float(pick.cy), float(pick.conf), xyxy


def print_startup_guide(
    left: int | str,
    right: int | str,
    model_path: str,
    plane_loaded: bool,
    ae_on: bool,
    *,
    goal_txt: str = "",
) -> None:
    bar = "═" * 64
    thin = "─" * 64
    print(
        f"\n{bar}\n"
        f"  HAWKEYE  —  event goal line (Pi-efficient)\n"
        f"{bar}\n"
        f"  Sources   L={left}   R={right}\n"
        f"  Goal      {goal_txt or '—'}\n"
        f"  Model     {model_path}\n"
        f"  Plane     {'loaded' if plane_loaded else 'Align first'}\n"
        f"  Exposure  {'sky AE on' if ae_on else 'off'}\n"
        f"{thin}\n"
        f"  PLAY FLOW\n"
        f"    WATCH → motion → CHECK ball → REC → decide GOAL/WIDE\n"
        f"    GOAL/WIDE auto-replay → brief RESULT → Watch\n"
        f"    NO GOAL / NO 3D flash briefly then Watch (Enter skips wait)\n"
        f"{thin}\n"
        f"  CALIBRATE\n"
        f"    Bright panel = active camera · 8 clicks (far then near, L then R)\n"
        f"    Z undo · drag nudge · auto-save · Enter → Watch\n"
        f"{thin}\n"
        f"  KEYS\n"
        f"    Start / Demo clip · Home back to Start · A align · I replay\n"
        f"    Esc leaves overlays · Q quit\n"
        f"{bar}\n"
    )


def _fuse_side(
    frame: np.ndarray,
    model: YOLO,
    boxes,
    motion,
    track: CamTrackState,
    time_s: float,
    fps: float,
    conf: float,
    imgsz: int,
    use_motion: bool,
    enable_crop: bool,
    *,
    device: str | None = None,
):
    prediction, radius = track.begin_frame(time_s)
    pred_active = track.flight.can_predict() or track.kalman.initialized
    pick = fuse_ball_detection(
        frame,
        model,
        boxes,
        motion,
        prediction,
        radius,
        track.track_id,
        pred_active,
        conf,
        imgsz,
        use_motion,
        enable_crop=enable_crop,
        crop_max=2 if enable_crop else 0,
        device=device,
    )
    return track.accept(pick, time_s, fps)


def _scale_motion_result(mr, inv: float):
    """Map motion blobs from downscaled space back to full-frame pixels."""
    from hawkeye.sky_motion import MotionBlob, MotionResult

    shake = bool(getattr(mr, "shake", False))
    mask_frac = float(getattr(mr, "mask_frac", 0.0))
    if inv == 1.0 or not mr.blobs:
        # Still re-wrap so shake/mask_frac survive even when blobs empty
        return MotionResult(
            blobs=list(mr.blobs),
            ready=mr.ready,
            mask=None,
            mask_frac=mask_frac,
            shake=shake,
        )

    blobs = [
        MotionBlob(
            x1=int(b.x1 * inv),
            y1=int(b.y1 * inv),
            x2=int(b.x2 * inv),
            y2=int(b.y2 * inv),
            cx=b.cx * inv,
            cy=b.cy * inv,
            area=b.area * inv * inv,
            compactness=b.compactness,
        )
        for b in mr.blobs
    ]
    return MotionResult(
        blobs=blobs,
        ready=mr.ready,
        mask=None,
        mask_frac=mask_frac,
        shake=shake,
    )


def run_motion(
    motion_l: SkyMotionDetector,
    motion_r: SkyMotionDetector,
    view_l: np.ndarray,
    view_r: np.ndarray,
    scale: float = 0.5,
):
    """Cheap path — motion on half-res by default (big Pi win)."""
    scale = float(np.clip(scale, 0.25, 1.0))
    if scale >= 0.999:
        return motion_l.process(view_l), motion_r.process(view_r)

    def _small(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        return cv2.resize(
            frame,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    inv = 1.0 / scale
    mr_l = _scale_motion_result(motion_l.process(_small(view_l)), inv)
    mr_r = _scale_motion_result(motion_r.process(_small(view_r)), inv)
    return mr_l, mr_r


def run_yolo_pair(
    model: YOLO,
    view_l: np.ndarray,
    view_r: np.ndarray,
    mr_l,
    mr_r,
    track_l: CamTrackState,
    track_r: CamTrackState,
    conf: float,
    classes: list[int] | None,
    imgsz: int,
    now: float,
    fps: float,
    enable_crop: bool,
    *,
    run_yolo: bool = True,
    device: str | None = None,
) -> tuple:
    """YOLO + motion fusion — call every CHECK/REC frame (YOLO itself may skip)."""
    boxes_l = boxes_r = None
    dev = device if device is not None else plane.resolve_yolo_device()
    if run_yolo and model is not None:
        kw: dict = dict(
            conf=conf, imgsz=int(imgsz), verbose=False, iou=0.5, device=dev,
        )
        if classes:
            kw["classes"] = classes
        results = model.predict([view_l, view_r], **kw)
        boxes_l = results[0].boxes
        boxes_r = results[1].boxes
    crop = bool(enable_crop)
    det_l = _fuse_side(
        view_l, model, boxes_l, mr_l, track_l, now, fps, conf, imgsz, True, crop,
        device=dev,
    )
    det_r = _fuse_side(
        view_r, model, boxes_r, mr_r, track_r, now, fps, conf, imgsz, True, crop,
        device=dev,
    )
    return det_l, det_r


def _moving_ball_hit(det_l, det_r, track_l: CamTrackState, track_r: CamTrackState) -> bool:
    """
    True when CHECK should arm REC.

    Require a YOLO hit that fusion tied to motion (yolo+motion / yolo+crop).
    Bare static YOLO (posts, brackets) must not start a clip that ends before
    the real ball arrives.
    """
    if det_l is None and det_r is None:
        return False
    for tr, det in ((track_l, det_l), (track_r, det_r)):
        if det is None:
            continue
        src = str(getattr(tr, "source", "") or "")
        if "motion" in src or "crop" in src:
            return True
    return False


def _start_record_from_hit(
    record: ev.RecordBuffer,
    preroll: ev.PreRoll,
    now: float,
    view_l: np.ndarray,
    view_r: np.ndarray,
    det_l,
    det_r,
) -> int:
    pre_l, pre_r = preroll.snapshot()
    if pre_l:
        bw, bh = pre_l[-1].shape[1], pre_l[-1].shape[0]
        det_l_b = ev.scale_det_to_buffer(
            det_l, (view_l.shape[1], view_l.shape[0]), (bw, bh),
        )
        det_r_b = ev.scale_det_to_buffer(
            det_r, (view_r.shape[1], view_r.shape[0]), (bw, bh),
        )
    else:
        det_l_b, det_r_b = det_l, det_r
    record.start_from_preroll(pre_l, pre_r, now, det_l_b, det_r_b)
    return len(pre_l)


def main() -> int:
    settings = get_settings(reload=True)

    parser = argparse.ArgumentParser(
        description="Hawkeye live — Align + event Play (motion→ball→record→decide)",
    )
    parser.add_argument(
        "--left", type=int, default=None,
        help="Left camera index (default: auto-detect)",
    )
    parser.add_argument(
        "--right", type=int, default=None,
        help="Right camera index (default: auto-detect)",
    )
    parser.add_argument(
        "--video-left", type=str, default=None,
        help="Left-camera video (use with --video-right instead of live cams)",
    )
    parser.add_argument(
        "--video-right", type=str, default=None,
        help="Right-camera video (use with --video-left instead of live cams)",
    )
    parser.add_argument(
        "--gaa-goal",
        action="store_true",
        help="GAA goal: 6.5 m between posts, behind_m=5 cm (overrides compact 2 cm)",
    )
    parser.add_argument(
        "--baseline", type=float, default=None,
        help="Lens-to-lens baseline metres (default from toml / --gaa-goal)",
    )
    parser.add_argument(
        "--behind", type=float, default=None,
        help="Lens behind post face metres (GAA 0.05 / else 0.02 unless set)",
    )
    parser.add_argument("--h-angle", type=float, default=settings.h_angle_deg)
    parser.add_argument("--v-angle", type=float, default=settings.v_angle_deg)
    parser.add_argument("--extend", type=float, default=4.0)
    parser.add_argument("--focal", type=float, default=None)
    parser.add_argument("--rotate", type=int, default=None, choices=(0, 90, 270))
    parser.add_argument(
        "--flip", dest="flip_ud", action="store_true", default=None,
        help="Flip image upside-down after sideways rotate (overrides stereo_config.FLIP_UD)",
    )
    parser.add_argument(
        "--no-flip", dest="flip_ud", action="store_false",
        help="Disable upside-down flip (overrides stereo_config.FLIP_UD)",
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--conf", type=float, default=settings.yolo_conf)
    parser.add_argument(
        "--imgsz", type=int, default=settings.imgsz,
        help=f"Quality/decide YOLO size (default {settings.imgsz} from hawkeye.toml)",
    )
    parser.add_argument(
        "--live-imgsz", type=int, default=None,
        help=(
            f"Live CHECK YOLO size (default {settings.live_imgsz} from hawkeye.toml); "
            "quality retrack still uses --imgsz"
        ),
    )
    parser.add_argument("--buffer-scale", type=float, default=settings.buffer_scale)
    parser.add_argument("--pre-roll", type=float, default=settings.pre_roll_s)
    parser.add_argument("--lost-s", type=float, default=settings.lost_s)
    parser.add_argument("--confirm-s", type=float, default=settings.confirm_s)
    parser.add_argument(
        "--crop", action="store_true", default=settings.crop_yolo,
        help="Enable motion-crop YOLO (heavier)",
    )
    parser.add_argument("--no-ae", action="store_true")
    parser.add_argument("--no-help", action="store_true")
    parser.add_argument(
        "--fast", action="store_true",
        help="Extra boost: force process_every≥2 and start with plane off",
    )
    parser.add_argument(
        "--process-every", type=int, default=None,
        help="WATCH motion every Nth frame (default from hawkeye.toml, usually 2)",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to hawkeye.toml (default: ./hawkeye.toml)",
    )
    parser.add_argument(
        "--from-pi",
        nargs="?",
        const="DEFAULT",
        default=None,
        metavar="FOLDER",
        help="Laptop mode: LIVE+arm TCP :8765, clip inbox :8767, optional share "
             "fallback (hawkeye.toml [share].pi_events_dir / HawkeyeShare). "
             "On the Pi: bash scripts/pi_session.sh",
    )
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.config:
        settings = get_settings(Path(args.config), reload=True)

    baseline, behind, gaa_mode = resolve_goal_rig(
        settings,
        gaa_goal=True if args.gaa_goal else None,
        baseline=args.baseline,
        behind=args.behind,
    )
    settings.baseline_m = baseline
    settings.behind_m = behind
    settings.gaa_goal = gaa_mode
    apply_settings(settings)
    goal_txt = goal_label(gaa_mode, baseline, behind)

    if args.list:
        print("Probing cameras:")
        found = plane.list_cameras()
        if not found:
            print("  (none)")
            return 1
        for i, sz in found:
            print(f"  → {i} OK  {sz}")
        saved = plane.load_saved_cameras()
        if saved:
            print(f"  Saved pair: L={saved[0]} R={saved[1]}")
        return 0

    from_pi_arg = args.from_pi
    want_from_pi = from_pi_arg is not None
    want_video = bool(args.video_left or args.video_right)
    if want_from_pi and want_video:
        print("ERROR: use either --from-pi or --video-left/right, not both.", file=sys.stderr)
        return 1
    if want_video and not (args.video_left and args.video_right):
        print("ERROR: pass both --video-left and --video-right.", file=sys.stderr)
        return 1

    extend_up = float(args.extend)
    h_left = float(args.h_angle)
    h_right = -float(args.h_angle)
    v_angle = float(args.v_angle)
    rotate_deg = int(args.rotate) if args.rotate is not None else int(cfg.SIDEWAYS_ROTATE_DEG)
    if rotate_deg not in (0, 90, 270):
        rotate_deg = 90
    # flip_ud: CLI overrides cfg.FLIP_UD; default None means use cfg value
    flip_ud: bool = bool(cfg.FLIP_UD) if args.flip_ud is None else bool(args.flip_ud)
    # Quality retrack / decide — keep high; live CHECK can be lighter
    yolo_imgsz = max(160, int(args.imgsz))
    live_imgsz = max(
        160,
        int(args.live_imgsz if args.live_imgsz is not None else settings.live_imgsz),
    )
    # Laptop --from-pi decide needs a sharper YOLO pass than the Pi live default
    from_pi_conf = float(args.conf)
    if want_from_pi:
        # Thorough laptop decide (LIVE TCP path does not run YOLO)
        yolo_imgsz = max(yolo_imgsz, 800)
        if from_pi_conf > 0.08:
            from_pi_conf = 0.08
    enable_crop = bool(args.crop)
    ae_enabled = not bool(args.no_ae)
    # Recording/decide quality: never downscale clip frames for speed
    buf_scale = 1.0
    _ = args.buffer_scale  # live WATCH may use other knobs; REC keeps full res
    lost_s = max(0.3, float(args.lost_s))
    confirm_s = max(0.4, float(args.confirm_s))
    model_path = args.model or plane.default_ball_model()

    # ── From Pi (LIVE TCP + clip inbox; share optional) ─────────────────────
    if want_from_pi:
        from hawkeye import event_package as pkg
        from hawkeye.from_pi_app import run_from_pi

        if args.left is not None or args.right is not None:
            print("  Note: --from-pi ignores --left/--right (cams are on the Pi).", file=sys.stderr)
        configured = getattr(settings, "pi_events_dir", "") or None
        events_dir = pkg.resolve_pi_events_dir(
            None if from_pi_arg in (None, "", "DEFAULT") else from_pi_arg,
            configured=configured,
        )
        from hawkeye import preview_stream as pstream
        ep = pstream.read_endpoint(events_dir, max_age_s=180.0)
        print_mode_banner("FROM PI", f"{goal_txt}  ·  {events_dir}")
        if ep is None:
            print(
                f"  ! No LIVE stream endpoint yet in {events_dir}\n"
                f"     Start Pi edge — it writes preview_stream.json here,\n"
                f"     then streams LIVE over TCP (Ethernet port 8765).",
                file=sys.stderr,
            )
        else:
            print(f"  ✓ Pi stream endpoint {ep['host']}:{ep['port']}")
        print(
            f"  Compute    {describe_compute(_COMPUTE)}\n"
            f"  From-Pi YOLO  imgsz={yolo_imgsz}  conf={from_pi_conf:.2f}  "
            f"device={plane.resolve_yolo_device()}  "
            f"(laptop GPU decide; Pi only records motion)"
        )
        return run_from_pi(
            events_dir=events_dir,
            settings=settings,
            baseline=baseline,
            behind=behind,
            gaa_mode=gaa_mode,
            goal_txt=goal_txt,
            h_angle=h_left,
            v_angle=v_angle,
            extend_up=extend_up,
            rotate_deg=rotate_deg,
            yolo_imgsz=yolo_imgsz,
            model_path=model_path,
            conf=from_pi_conf,
            no_help=bool(args.no_help),
        )

    cam_left = cam_right = None
    src_label_l: int | str
    src_label_r: int | str
    if not want_video:
        try:
            cam_left, cam_right = plane.resolve_camera_pair(args.left, args.right)
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        src_label_l, src_label_r = cam_left, cam_right
    else:
        src_label_l, src_label_r = args.video_left, args.video_right

    clicks = plane.ClickState()
    clicks.mode = "far"  # wizard sets far/near per step
    snap_l: np.ndarray | None = None
    snap_r: np.ndarray | None = None
    # Start screen first (video/cams idle). --no-help jumps straight in.
    mode = Mode.ALIGN if args.no_help else Mode.START
    return_mode = Mode.ALIGN
    show_help = False
    started = bool(args.no_help)

    model: YOLO | None = None
    ball_classes: list[int] | None = None
    def _make_motion() -> tuple[SkyMotionDetector, SkyMotionDetector]:
        kwargs = dict(
            warmup_frames=settings.motion_warmup_frames,
            min_blob_area=settings.motion_min_blob_area,
            max_blob_area=settings.motion_max_blob_area,
            diff_threshold=settings.motion_diff_threshold,
            max_mask_frac=settings.motion_max_mask_frac,
        )
        return SkyMotionDetector(**kwargs), SkyMotionDetector(**kwargs)

    motion_l, motion_r = _make_motion()
    track_l = CamTrackState()
    track_r = CamTrackState()

    play_phase = ev.PlayPhase.WATCH
    preroll = ev.PreRoll(float(args.pre_roll), 20.0, buf_scale)
    record = ev.RecordBuffer()
    worker = ev.DecideWorker()
    last_event: ev.EventResult | None = None
    confirm_until = 0.0
    processing_hint = False
    hit_need = max(1, int(settings.motion_hit_frames))
    motion_hits = 0

    replay_idx = 0
    replay_auto = False
    replay_speed = 1.0
    preferred_replay_speed = 1.0  # sticky — restart / new replay keep last choice
    replay_last_advance = 0.0
    replay_sbs_cache: list[np.ndarray] = []
    ir_hint_until = 0.0  # rate-limit dark-feed / IR toast
    result_until = 0.0  # RESULT hold only when used; replay does not auto-close
    motion_cool_until = 0.0  # ignore motion after false CHECK
    yolo_stride_i = 0
    last_yolo_dets: tuple = (None, None)
    decide_clip_frames = 0  # frames in the clip currently being decided
    raw_wh_l = (
        int(getattr(settings, "capture_width", plane.DEFAULT_CAM_W)),
        int(getattr(settings, "capture_height", plane.DEFAULT_CAM_H)),
    )
    raw_wh_r = raw_wh_l
    fps_ema = 0.0
    last_t = time.time()
    frame_i = 0
    toast = ""
    toast_until = 0.0
    just_locked = False
    view_l: np.ndarray | None = None
    view_r: np.ndarray | None = None
    display_canvas: np.ndarray | None = None
    if args.process_every is not None:
        process_every = int(args.process_every)
    else:
        process_every = int(settings.process_every)
    if args.fast:
        process_every = max(2, process_every)
    process_every = max(1, min(4, process_every))
    show_plane = bool(settings.show_plane) and not bool(args.fast)
    last_mr_l = last_mr_r = None
    motion_scale = float(np.clip(settings.motion_scale, 0.25, 1.0))
    # CHECK confirms ball with YOLO; REC buffers only; quality retrack for replay
    yolo_stride_check = 1
    track_conf = float(args.conf)
    enable_crop = True
    motion_cooldown_s = float(settings.motion_cooldown_s)

    shell: HawkeyeShell | None = None
    drag_last: dict[str, tuple[int, int]] = {}

    def _flash(msg: str, seconds: float = 2.0) -> None:
        nonlocal toast, toast_until
        toast = msg
        toast_until = time.time() + seconds

    def result_hold_s(ev_result: ev.EventResult) -> float:
        """How long RESULT stays before returning to Watch."""
        if ev_result.call == ev.EventCall.GOAL:
            return float(settings.hold_goal_s)
        if ev_result.call == ev.EventCall.WIDE:
            return float(settings.hold_wide_s)
        if ev_result.call == ev.EventCall.POST:
            return float(settings.hold_post_s)
        if ev_result.call == ev.EventCall.SHORT:
            return float(settings.hold_short_s)
        if ev_result.n_stereo <= 0:
            return float(settings.hold_no_3d_s)
        return float(settings.hold_no_cross_s)

    def enter_result(ev_result: ev.EventResult, *, after_replay: bool = False) -> None:
        """Show call briefly, then auto-return to Watch (does not block forever)."""
        nonlocal mode, result_until, replay_auto
        mode = Mode.RESULT
        hold = result_hold_s(ev_result)
        if after_replay:
            hold = min(hold, 1.8)
        result_until = time.time() + hold
        replay_auto = False

    def persist_plane_if_ready() -> None:
        """Keep plane.json in sync after nudge / angle tweaks."""
        if snap_l is None or snap_r is None or not clicks.both_posts_ready():
            return
        plane.save_plane(
            baseline, behind, abs(h_left), v_angle, extend_up,
            focal_px, img_w, img_h, clicks, rotate_deg,
            h_left=h_left, h_right=h_right,
            v_left=v_angle, v_right=v_angle,
            snap_l=snap_l, snap_r=snap_r,
            left_index=cam_left, right_index=cam_right,
        )

    def _prep_replay(ev_result: ev.EventResult) -> None:
        """Pre-bake Call side-by-side frames so replay blit stays realtime."""
        nonlocal replay_sbs_cache, replay_idx, replay_auto, replay_speed
        nonlocal replay_last_advance, result_until, mode
        mode = Mode.REPLAY
        result_until = 0.0
        replay_idx = 0
        replay_auto = True
        replay_speed = float(preferred_replay_speed)
        replay_last_advance = time.time()
        t0 = time.time()
        try:
            replay_sbs_cache = build_replay_sbs_cache(
                ev_result,
                Po1=Po1, Po2=Po2, pos_ol=pos_ol, pos_or=pos_or,
                baseline=baseline, extend_up=extend_up,
                snap_l=snap_l, snap_r=snap_r, clicks=clicks,
                align_wh=(img_w, img_h),
            )
        except Exception as exc:  # noqa: BLE001
            replay_sbs_cache = []
            print(f"  ! Replay cache bake failed: {exc}")
        ms = (time.time() - t0) * 1000.0
        n_c = len(replay_sbs_cache)
        if n_c:
            print(f"  · Replay cache ready ({n_c} frames, {ms:.0f}ms)")

    def enter_watch() -> None:
        nonlocal mode, play_phase, confirm_until, processing_hint, result_until
        nonlocal last_yolo_dets, yolo_stride_i, motion_hits, replay_sbs_cache
        mode = Mode.PLAY
        play_phase = ev.PlayPhase.WATCH
        confirm_until = 0.0
        result_until = 0.0
        processing_hint = worker.busy
        replay_sbs_cache = []
        record.clear()
        track_l.reset()
        track_r.reset()
        motion_l.reset()
        motion_r.reset()
        motion_hits = 0
        last_yolo_dets = (None, None)
        yolo_stride_i = 0
        if shell is not None:
            shell.hide_call()

    def ensure_model() -> bool:
        nonlocal model, ball_classes
        if model is not None:
            return True
        model, ball_classes = plane.load_ball_model(model_path)
        return model is not None

    ae_l = ae_r = None
    cap_l = cap_r = None
    video_n = 0
    video_play_fps = 0.0
    video_next_t = 0.0  # wall-clock deadline for next file-frame advance
    video_eof = False  # offline clips play once — freeze on last frame
    try:
        if want_video:
            path_l = plane.resolve_media_path(args.video_left, "Video")
            path_r = plane.resolve_media_path(args.video_right, "Video")
            print(f"\nOpening left video:  {path_l}")
            cap_l = plane.open_video(path_l)
            print(f"Opening right video: {path_r}")
            cap_r = plane.open_video(path_r)
            src_label_l, src_label_r = path_l.name, path_r.name
            video_n = min(plane.video_frame_count(cap_l), plane.video_frame_count(cap_r))
            plane.seek_videos(cap_l, cap_r, 0, video_n)
            # Pace to source capture rate — uncapped file reads run ~90fps on Mac
            # and break motion / Kalman / decide timing that assume real time.
            video_play_fps = min(
                plane.resolve_video_play_fps(cap_l, path_l),
                plane.resolve_video_play_fps(cap_r, path_r),
            )
            fps_ema = float(video_play_fps)
            print(
                f"  Playback paced at {video_play_fps:.1f} fps "
                f"({video_n} frames ≈ {video_n / max(video_play_fps, 1.0):.1f}s, play once)"
            )
            # File playback: skip camera AE (no UVC exposure controls)
            ae_enabled = False
        else:
            cap_w = max(160, int(getattr(settings, "capture_width", plane.DEFAULT_CAM_W)))
            cap_h = max(120, int(getattr(settings, "capture_height", plane.DEFAULT_CAM_H)))
            print(f"\nOpening left camera ({cam_left}) at {cap_w}×{cap_h}...")
            cap_l = plane.open_camera(cam_left, width=cap_w, height=cap_h)
            time.sleep(0.4)
            print(f"Opening right camera ({cam_right}) at {cap_w}×{cap_h}...")
            cap_r = plane.open_camera(cam_right, width=cap_w, height=cap_h)
            plane.save_cameras(cam_left, cam_right)

            if ae_enabled:
                print("Starting sky auto-exposure (left)...")
                ae_l = SoftwareAutoExposure(cap_l)
                print("Starting sky auto-exposure (right)...")
                ae_r = SoftwareAutoExposure(cap_r)
                # Hardware-only AE — software tone-map crushes ball contrast for YOLO.
                ae_l.software_enabled = False
                ae_r.software_enabled = False
                ae_l.software_compensation = 1.0
                ae_r.software_compensation = 1.0
                ae_l.settle(loops=24, label="L (hw)")
                ae_r.settle(loops=24, label="R (hw)")

            # Dual-stream probe then background readers (avoids USB/V4L2 stalls).
            try:
                probe_l, probe_r = plane.probe_dual_stream(cap_l, cap_r, pairs=40)
            except RuntimeError as e:
                print(f"ERROR: {e}", file=sys.stderr)
                return 1
            cap_l = plane.LatestFrameCam(cap_l, name="L")
            cap_r = plane.LatestFrameCam(cap_r, name="R")
            # Point AE at the wrappers so exposure set() goes through LatestFrameCam.
            if ae_l is not None:
                ae_l.cap = cap_l
            if ae_r is not None:
                ae_r.cap = cap_r
            time.sleep(0.2)

        if want_video:
            ok_l, probe_l = plane.read_cam(cap_l)
            ok_r, probe_r = plane.read_cam(cap_r)
        else:
            ok_l, probe_l = cap_l.read(retries=20)
            ok_r, probe_r = cap_r.read(retries=20)
        if not ok_l or probe_l is None or not ok_r or probe_r is None:
            print("ERROR: could not read initial frames.", file=sys.stderr)
            return 1
        if ae_l is not None:
            probe_l = ae_l.process(probe_l)
        if ae_r is not None:
            probe_r = ae_r.process(probe_r)

        raw_wh_l = (probe_l.shape[1], probe_l.shape[0])
        raw_wh_r = (probe_r.shape[1], probe_r.shape[0])

        lens = load_lens_calib()
        cam_orient = load_cam_orient(reload=True)
        # Offline clips: prefer sidecar meta orient (raw UVC + capture rotate/flip)
        video_orient_locked = False
        if want_video:
            from hawkeye.cam_orient import orient_from_clip_meta
            meta_o = orient_from_clip_meta(path_l.parent / "meta.json")
            if meta_o is not None:
                cam_orient = meta_o
                video_orient_locked = True
                print(f"  Orient     {cam_orient.label()}  (clip meta)")
        # Seed from CLI/global if no saved per-cam file yet
        if not video_orient_locked and cam_orient.path is None:
            from hawkeye.cam_orient import CamOrient, SideOrient, save_cam_orient
            side = SideOrient(rotate_deg=rotate_deg, flip_ud=flip_ud).normalized()
            cam_orient = CamOrient(
                left=SideOrient(**side.to_dict()),
                right=SideOrient(**side.to_dict()),
            )
            save_cam_orient(cam_orient)
        if not video_orient_locked:
            print(f"  Orient     {cam_orient.label()}")
        view_l = orient_side(probe_l, "left", cam_orient)
        view_r = orient_side(probe_r, "right", cam_orient)
        view_l, view_r = undistort_pair(view_l, view_r, lens)
        frame_l, frame_r = probe_l, probe_r
        img_w, img_h = view_l.shape[1], view_l.shape[0]
        img_w_r, img_h_r = view_r.shape[1], view_r.shape[0]
        if args.focal is not None:
            focal_px = float(args.focal)
            focal_r = focal_px * (img_w_r / img_w) if img_w else focal_px
            focal_src = "cli"
        else:
            focal_px, focal_src = cfg.get_focal_px(img_w)
            focal_r, _ = cfg.get_focal_px(img_w_r)
            if lens.left is not None or lens.right is not None:
                focal_src = f"lens_calib ({lens.summary()})"

        data = plane.load_plane()
        plane_loaded = data is not None
        cfg.print_summary(focal_px, focal_src, behind_m=behind)
        print(f"  Lens       {lens.summary()}")
        print_mode_banner(
            "VIDEO" if want_video else "LOCAL LIVE",
            goal_txt,
        )
        print_startup_guide(
            src_label_l, src_label_r, model_path, plane_loaded, ae_enabled,
            goal_txt=goal_txt,
        )
        cfg_note = settings.source_path.name if settings.source_path else "defaults"
        print(
            f"  Config     {cfg_note}\n"
            f"  Compute    {describe_compute(_COMPUTE)}\n"
            f"  Event defaults: live_imgsz={live_imgsz}  quality_imgsz={yolo_imgsz}  "
            f"buffer×{buf_scale:.2f}  "
            f"crop={'on' if enable_crop else 'off'}  "
            f"WATCH every {process_every} frame(s)  plane={'on' if show_plane else 'off'}"
            + ("  [fast]" if args.fast else "")
            + (f"  video frames={video_n}" if want_video else "")
            + "\n"
        )

        # behind_m = lens offset for stereo 3D only. Align snaps posts in the
        # image against a Z=0 coplanar post model (behind=0) so changing behind
        # never slides the goal-plane / post overlay.
        xyz_l, xyz_r = cfg.camera_positions(baseline, behind)
        pos_l = np.array(xyz_l)
        pos_r = np.array(xyz_r)
        xyz_ol, xyz_or = cfg.camera_positions(baseline, 0.0)
        pos_ol = np.array(xyz_ol)
        pos_or = np.array(xyz_or)

        def build_projs():
            return (
                make_proj_for_side("left", pos_l, h_left, v_angle, focal_px, img_w, img_h),
                make_proj_for_side("right", pos_r, h_right, v_angle, focal_r, img_w_r, img_h_r),
            )

        def build_overlay_projs():
            return (
                make_proj_for_side("left", pos_ol, h_left, v_angle, focal_px, img_w, img_h),
                make_proj_for_side("right", pos_or, h_right, v_angle, focal_r, img_w_r, img_h_r),
            )

        # Cache projection + plane overlays (rebuilding the grid every frame was expensive)
        P1, P2 = build_projs()
        Po1, Po2 = build_overlay_projs()
        y_vis = max(0.0, float(cfg.lowest_visible_on_far_post(baseline, behind, v_angle)[1]))
        plane_cache_key: tuple | None = None
        plane_overlay_l: np.ndarray | None = None
        plane_overlay_r: np.ndarray | None = None

        def invalidate_plane_cache() -> None:
            nonlocal plane_cache_key, plane_overlay_l, plane_overlay_r, P1, P2, Po1, Po2, y_vis
            plane_cache_key = None
            plane_overlay_l = plane_overlay_r = None
            P1, P2 = build_projs()
            Po1, Po2 = build_overlay_projs()
            y_vis = max(
                0.0,
                float(cfg.lowest_visible_on_far_post(baseline, behind, v_angle)[1]),
            )

        def try_lock_plane_from_clicks() -> bool:
            """Both-post Align → overlay snaps (baseline_m stays from config)."""
            nonlocal snap_l, snap_r, just_locked, goal_txt
            if not clicks.both_posts_ready():
                return False
            cur_p1, cur_p2 = build_projs()
            cur_po1, cur_po2 = build_overlay_projs()
            ok, sl, sr, note = _lock_align_geometry(
                clicks, cur_p1, cur_p2, cur_po1, cur_po2,
                baseline, extend_up, snap_l, snap_r,
            )
            if not ok:
                short = note if len(note) <= 90 else note[:87] + "..."
                _flash(f"Lock failed — {short}", 4.5)
                print(f"  Plane lock failed — {note}")
                return False
            snap_l, snap_r = sl, sr
            goal_txt = goal_label(gaa_mode, baseline, behind)
            invalidate_plane_cache()
            just_locked = True
            persist_plane_if_ready()
            measured = None
            try:
                est, _ = plane.estimate_posts_from_clicks(clicks, cur_p1, cur_p2)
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
            print(f"  {note}")
            print(f"  Rig  [{health_lvl}] {health_msg}")
            if health_lvl == "warn":
                _flash(f"Plane locked — check: {health_msg}", 5.0)
            else:
                _flash(
                    f"Plane locked  {baseline:.2f}m — Enter when yellow looks right",
                    3.5,
                )
            return True

        def ensure_plane_overlays(
            shape_l: tuple[int, int],
            shape_r: tuple[int, int],
            *,
            posts_only: bool,
            compact: bool,
        ) -> tuple[np.ndarray, np.ndarray]:
            nonlocal plane_cache_key, plane_overlay_l, plane_overlay_r, P1, P2, Po1, Po2
            half = baseline / 2.0
            pin_l = pin_xl = pin2_l = pin2_xl = None
            pin_r = pin_xr = pin2_r = pin2_xr = None
            if snap_l is not None and len(clicks.far_l) >= 2:
                pin_l, pin_xl = _pin_from_clicks(
                    Po1, clicks.far_l, baseline, extend_up, +half,
                )
            if snap_l is not None and len(clicks.near_l) >= 2:
                pin2_l, pin2_xl = _pin_from_clicks(
                    Po1, clicks.near_l, baseline, extend_up, -half,
                )
            if snap_r is not None and len(clicks.far_r) >= 2:
                pin_r, pin_xr = _pin_from_clicks(
                    Po2, clicks.far_r, baseline, extend_up, -half,
                )
            if snap_r is not None and len(clicks.near_r) >= 2:
                pin2_r, pin2_xr = _pin_from_clicks(
                    Po2, clicks.near_r, baseline, extend_up, +half,
                )
            key = (
                shape_l, shape_r, posts_only, compact,
                round(h_left, 3), round(h_right, 3), round(v_angle, 3),
                round(extend_up, 3), round(float(focal_px), 2), round(float(focal_r), 2),
                round(baseline, 4), rotate_deg,
                None if snap_l is None else id(snap_l),
                None if snap_r is None else id(snap_r),
                tuple(clicks.far_l), tuple(clicks.far_r),
                tuple(clicks.near_l), tuple(clicks.near_r),
                pin_xl, pin_xr, pin2_xl, pin2_xr,
            )
            if (
                plane_cache_key != key
                or plane_overlay_l is None
                or plane_overlay_r is None
            ):
                P1, P2 = build_projs()
                Po1, Po2 = build_overlay_projs()
                # Recompute pins with fresh Po (size / aim may have changed)
                if snap_l is not None and len(clicks.far_l) >= 2:
                    pin_l, pin_xl = _pin_from_clicks(
                        Po1, clicks.far_l, baseline, extend_up, +half,
                    )
                if snap_l is not None and len(clicks.near_l) >= 2:
                    pin2_l, pin2_xl = _pin_from_clicks(
                        Po1, clicks.near_l, baseline, extend_up, -half,
                    )
                if snap_r is not None and len(clicks.far_r) >= 2:
                    pin_r, pin_xr = _pin_from_clicks(
                        Po2, clicks.far_r, baseline, extend_up, -half,
                    )
                if snap_r is not None and len(clicks.near_r) >= 2:
                    pin2_r, pin2_xr = _pin_from_clicks(
                        Po2, clicks.near_r, baseline, extend_up, +half,
                    )
                vp_l = plane.resolve_post_vp(Po1, clicks.far_l, clicks.near_l)
                vp_r = plane.resolve_post_vp(Po2, clicks.far_r, clicks.near_r)
                plane_overlay_l = plane.build_plane_overlay(
                    shape_l, Po1, baseline, extend_up, pos_ol, pos_or, "L",
                    affine=snap_l, compact=compact, posts_only=posts_only,
                    pin_uv=pin_l, pin_post_x=pin_xl, pin_vp=vp_l,
                    pin2_uv=pin2_l, pin2_post_x=pin2_xl,
                )
                plane_overlay_r = plane.build_plane_overlay(
                    shape_r, Po2, baseline, extend_up, pos_ol, pos_or, "R",
                    affine=snap_r, compact=compact, posts_only=posts_only,
                    pin_uv=pin_r, pin_post_x=pin_xr, pin_vp=vp_r,
                    pin2_uv=pin2_r, pin2_post_x=pin2_xr,
                )
                plane_cache_key = key
            return plane_overlay_l, plane_overlay_r

        if data is not None:
            h_left = float(data.get("h_left_deg", data.get("h_angle_deg", h_left)))
            h_right = float(data.get("h_right_deg", -abs(h_left)))
            v_angle = float(data.get("v_angle_deg", v_angle))
            extend_up = float(data.get("extend_up_m", extend_up))
            # baseline_m / behind stay from hawkeye.toml / CLI — never from plane.json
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
            invalidate_plane_cache()
            if snap_l is not None and snap_r is not None:
                return_mode = Mode.PLAY
                if args.no_help:
                    enter_watch()
                print(f"  Loaded snaps → ready for PLAY  ({plane.PLANE_PATH.name})")
            else:
                print(f"  Loaded {plane.PLANE_PATH.name} — finish Align")

        # Warm YOLO during idle start so the first ball hit doesn't stall FPS
        if Path(model_path).exists():
            print(f"  Preloading model {Path(model_path).name}…")
            ensure_model()

        shell = HawkeyeShell(
            int(settings.window_width),
            int(settings.window_height),
            title="Hawkeye",
        )
        on_demo = demo_clip.is_demo_session(args.video_left, args.video_right)
        # Demo button is for normal live runs — not when already on --video-left/right
        demo_btn = demo_clip.demo_available() and not want_video
        if on_demo:
            mode_label = "Demo clip"
            start_hint = "Start plays this sample   ·   Home returns here from live   ·   Q quit"
        elif want_video:
            mode_label = "Video"
            start_hint = "Start = play this video pair   ·   Home returns here   ·   Q quit"
        else:
            mode_label = "Local live"
            start_hint = (
                "Start = live cameras   ·   Demo clip = bundled GOAL sample   ·   Q quit"
                if demo_btn
                else "Start = live cameras   ·   Q quit"
            )
        def _start_config_dict() -> dict:
            raw_rig = (settings.raw or {}).get("rig", {}) if settings else {}
            # File baseline/behind (may differ from runtime when GAA is on)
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
                "v_angle_deg": float(v_angle),
                "ball_diameter_m": float(settings.ball_diameter_m),
                "live_imgsz": int(live_imgsz),
                "imgsz": int(yolo_imgsz),
                "yolo_conf": float(track_conf),
                "show_plane": bool(show_plane),
            }

        def _start_info_dict() -> dict:
            return {
                "plane_ready": snap_l is not None and snap_r is not None,
                "mode_label": mode_label,
                "goal_txt": goal_txt,
                "baseline_m": baseline,
                "behind_m": behind,
                "h_angle_deg": h_left,
                "v_angle_deg": v_angle,
                "model_name": Path(model_path).name,
                "hint": start_hint,
                "demo_available": demo_btn,
                "config": _start_config_dict(),
            }

        shell.build(start_info=_start_info_dict())
        if started:
            shell.show_main()
        else:
            shell.show_start()

        def apply_ui_config(updates: dict) -> None:
            """Save Config dialog → hawkeye.toml and refresh runtime geometry."""
            nonlocal settings, baseline, behind, gaa_mode, goal_txt
            nonlocal h_left, h_right, v_angle, show_plane
            nonlocal pos_l, pos_r, pos_ol, pos_or
            nonlocal live_imgsz, yolo_imgsz, track_conf
            nonlocal snap_l, snap_r
            old_geo = (baseline, behind, h_left, v_angle, gaa_mode)
            try:
                settings = save_config_from_ui(
                    updates, path=settings.source_path,
                )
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
            v_angle = float(settings.v_angle_deg)
            goal_txt = goal_label(gaa_mode, baseline, behind)
            show_plane = bool(settings.show_plane)
            live_imgsz = max(160, int(settings.live_imgsz))
            yolo_imgsz = max(160, int(settings.imgsz))
            track_conf = float(settings.yolo_conf)
            xyz_l2, xyz_r2 = cfg.camera_positions(baseline, behind)
            pos_l = np.array(xyz_l2)
            pos_r = np.array(xyz_r2)
            xyz_ol2, xyz_or2 = cfg.camera_positions(baseline, 0.0)
            pos_ol = np.array(xyz_ol2)
            pos_or = np.array(xyz_or2)
            new_geo = (baseline, behind, h_left, v_angle, gaa_mode)
            if new_geo != old_geo and (snap_l is not None or snap_r is not None):
                # Old overlay snaps were fit to the previous half-width / angles
                snap_l = snap_r = None
                try:
                    plane.save_plane(
                        baseline, behind, abs(h_left), v_angle, extend_up,
                        focal_px, img_w, img_h, clicks, rotate_deg,
                        h_left=h_left, h_right=h_right,
                        v_left=v_angle, v_right=v_angle,
                        snap_l=None, snap_r=None,
                    )
                except OSError as exc:
                    print(f"  ! Could not clear plane snaps: {exc}")
                print("  Config changed geometry — re-Align posts (A) before Start")
            invalidate_plane_cache()
            shell.update_start_info(_start_info_dict())
            print(
                f"  Config saved  baseline={baseline:.2f}m  behind={behind:.3f}m  "
                f"H={h_left:.0f}° V={v_angle:.0f}°  live_imgsz={live_imgsz}  "
                f"imgsz={yolo_imgsz}  conf={track_conf:.3f}"
            )

        def leave_start() -> None:
            """Enter app from splash — Align if needed, else Play."""
            nonlocal mode, show_help, started, return_mode, video_next_t, video_eof
            started = True
            show_help = False
            if shell is not None:
                shell.show_main()
            if want_video and cap_l is not None and cap_r is not None:
                plane.seek_videos(cap_l, cap_r, 0, video_n)
                video_next_t = 0.0
                video_eof = False
            if snap_l is not None and snap_r is not None:
                enter_watch()
                print("  -> WATCH")
            else:
                mode = Mode.ALIGN
                return_mode = Mode.ALIGN
                print("  -> ALIGN")

        def go_start_menu() -> None:
            """Leave live/Align/Call and show the Start screen again."""
            nonlocal mode, started, show_help, return_mode, play_phase
            nonlocal processing_hint, result_until, replay_sbs_cache, last_event
            show_help = False
            started = False
            mode = Mode.START
            return_mode = Mode.START
            play_phase = ev.PlayPhase.WATCH
            processing_hint = False
            result_until = 0.0
            replay_sbs_cache = []
            last_event = None
            record.clear()
            worker.discard()  # don't open Call for a decide that finishes after Home
            if shell is not None:
                shell.set_loading(False)
                shell.hide_call()
                shell.show_start()
            print("  → START")

        def launch_demo_clip() -> None:
            """Start menu Demo: spawn bundled sample in a new process, then quit."""
            if want_video:
                # Already offline video — Start plays this pair; don't nest another run
                leave_start()
                return
            if not demo_clip.demo_available():
                print("  ! Demo clip missing under samples/demo_*/")
                return
            name = shell.poll_demo() if shell is not None else None
            try:
                demo_clip.spawn_demo_process(name)
            except FileNotFoundError as exc:
                print(f"  ! {exc}")
                return
            if shell is not None:
                shell.request_quit()

        def _ui_sleep(s: float) -> bool:
            """Pump Qt during waits so Quit/Close respond. False = quit."""
            if shell is not None:
                return bool(shell.sleep(s))
            time.sleep(s)
            return True

        while shell.running:
            worker.pump()
            force_rec_end = False

            # ── Start screen: no video advance / no processing ──────────────
            if mode == Mode.START and not started:
                # Never surface a decide result while parked on Start
                _ = worker.pop_result()
                shell.render()
                if not shell.running:
                    break
                key = shell.poll_key()
                if key in (ord("q"), ord("Q")):
                    break
                if key == 27:
                    # Esc on Start = Quit (same as Quit button)
                    break
                if key == 1003:  # KEY_DEMO
                    launch_demo_clip()
                    continue
                if key == 1005:  # KEY_CONFIG
                    cfg_updates = shell.poll_config()
                    if cfg_updates:
                        apply_ui_config(cfg_updates)
                    continue
                if key in (10, 13, ord(" "), ord("p"), ord("P"), ord("s"), ord("S")):
                    leave_start()
                continue

            done = worker.pop_result()
            if done is not None:
                last_event = done
                processing_hint = False
                decide_clip_frames = 0
                copy = ui.explain_call(
                    done.banner,
                    call_value=done.call.value,
                    tech_note=done.message or "",
                )
                print(
                    f"  Event -> {copy.short}  "
                    f"({done.message})  saved={done.saved_path}"
                )
                # Instant replay only with stereo / crossing evidence
                if should_open_instant_replay(done):
                    _prep_replay(done)
                    _flash(
                        f"{copy.short} — scrub timeline · speeds 1–4 · Space play · Enter close",
                        4.0,
                    )
                    try:
                        if replay_sbs_cache:
                            canvas0 = replay_sbs_cache[0].copy()
                            ui.draw_replay_chrome(
                                canvas0,
                                copy.title,
                                copy.meaning,
                                copy.color,
                                frame_i=0,
                                frame_n=len(replay_sbs_cache),
                                playing=True,
                                slow=False,
                                now=time.time(),
                            )
                            if shell is not None:
                                shell.set_call_frame(canvas0)
                                shell.show_call(
                                    copy.short, copy.meaning,
                                    color=copy.color, replay=True,
                                )
                                xyz0 = None
                                side0 = ""
                                fx0 = getattr(done, "frame_xyz", None) or []
                                if fx0 and fx0[0] is not None:
                                    xyz0 = fx0[0]
                                    side0 = plane.plane_side_label(xyz0[2])
                                elif done.crossing_xyz is not None:
                                    xyz0 = done.crossing_xyz
                                    side0 = "crossing"
                                shell.set_call_metrics(
                                    ui.format_frame_metrics(
                                        xyz0, pos_l, pos_r,
                                        side_label=side0,
                                        frame_i=0,
                                        frame_n=len(replay_sbs_cache),
                                        crossing_xyz=done.crossing_xyz,
                                        baseline_m=baseline,
                                        call_banner=copy.short,
                                    )
                                )
                    except Exception as exc:  # noqa: BLE001
                        print(f"  ! Could not open Call window for replay: {exc}")
                else:
                    why = (
                        "no stereo / weak 3D"
                        if event_ball_evidence(done)
                        else "no ball in clip"
                    )
                    _flash(
                        f"{copy.short} — {why}, staying on watch",
                        3.0,
                    )
                    enter_watch()

            ring_call = ""
            # Freeze feed on RESULT so video doesn't burn through under a stuck banner
            if mode == Mode.REPLAY:
                if (
                    last_event is None
                    or not last_event.frames_l
                    or not last_event.frames_r
                ):
                    enter_watch()
                    print("  Replay empty → WATCH")
                    continue
                n_rep = min(len(last_event.frames_l), len(last_event.frames_r))
                if n_rep < 1:
                    enter_watch()
                    print("  Replay empty → WATCH")
                    continue
                if not replay_sbs_cache:
                    try:
                        replay_sbs_cache = build_replay_sbs_cache(
                            last_event,
                            Po1=Po1, Po2=Po2, pos_ol=pos_ol, pos_or=pos_or,
                            baseline=baseline, extend_up=extend_up,
                            snap_l=snap_l, snap_r=snap_r, clicks=clicks,
                            align_wh=(img_w, img_h),
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"  ! Replay cache bake failed: {exc}")
                        replay_sbs_cache = []
                n_rep = min(n_rep, len(replay_sbs_cache) or n_rep)
                clip_fps = float(getattr(last_event, "clip_fps", 0) or 0) or max(fps_ema, 12.0)
                if want_video and video_play_fps >= 8.0:
                    clip_fps = float(video_play_fps)
                clip_fps = float(np.clip(clip_fps, 8.0, 60.0))
                now_rep = time.time()
                replay_idx, replay_auto, replay_last_advance = advance_replay_clock(
                    replay_idx=replay_idx,
                    n_frames=n_rep,
                    replay_auto=replay_auto,
                    replay_speed=replay_speed,
                    replay_last_advance=replay_last_advance,
                    clip_fps=clip_fps,
                    now=now_rep,
                )
                replay_idx = int(np.clip(replay_idx, 0, n_rep - 1))
                frame_l = last_event.frames_l[replay_idx]
                frame_r = last_event.frames_r[replay_idx]
                ring_call = last_event.call.value
                view_l, view_r = frame_l, frame_r
            elif mode != Mode.RESULT:
                if want_video and video_eof and frame_l is not None and frame_r is not None:
                    # Hold last raw frame, but re-orient so L/R ⟳ still works
                    view_l = orient_side(frame_l, "left", cam_orient)
                    view_r = orient_side(frame_r, "right", cam_orient)
                    view_l, view_r = undistort_pair(view_l, view_r, lens)
                    if not _ui_sleep(0.03):
                        break
                elif want_video:
                    # Hold to source FPS so offline clips behave like live capture.
                    if video_play_fps >= 5.0:
                        period = 1.0 / video_play_fps
                        now_p = time.time()
                        if video_next_t <= 0.0:
                            video_next_t = now_p
                        delay = video_next_t - now_p
                        if delay > 0.0:
                            if not _ui_sleep(min(delay, period)):
                                break
                        now_p = time.time()
                        video_next_t += period
                        if video_next_t < now_p - period:
                            video_next_t = now_p + period
                    ok_l, next_l = plane.read_cam(cap_l)
                    ok_r, next_r = plane.read_cam(cap_r)
                    if not ok_l or next_l is None or not ok_r or next_r is None:
                        video_eof = True
                        print("  Video ended (play once — no loop)")
                        _flash("Clip finished", 2.0)
                        if (
                            mode == Mode.PLAY
                            and play_phase == ev.PlayPhase.RECORD
                            and len(record.frames_l) >= ev.MIN_TRACK_FRAMES
                        ):
                            force_rec_end = True
                            record.note_flight_motion(time.time())
                        elif view_l is None or view_r is None:
                            if not _ui_sleep(0.02):
                                break
                            continue
                        # else: fall through with frozen view_l/view_r
                    else:
                        if ae_l is not None and ae_enabled:
                            next_l = ae_l.process(next_l)
                        if ae_r is not None and ae_enabled:
                            next_r = ae_r.process(next_r)
                        frame_l, frame_r = next_l, next_r
                        raw_wh_l = (frame_l.shape[1], frame_l.shape[0])
                        raw_wh_r = (frame_r.shape[1], frame_r.shape[0])
                        if not video_orient_locked:
                            cam_orient = load_cam_orient()
                        view_l = orient_side(frame_l, "left", cam_orient)
                        view_r = orient_side(frame_r, "right", cam_orient)
                        view_l, view_r = undistort_pair(view_l, view_r, lens)
                else:
                    # Best-effort L/R time sync (refresh older cam once).
                    ok_l, next_l, ok_r, next_r, _skew, _paired = plane.read_synced_pair(
                        cap_l, cap_r,
                    )
                    if not ok_l or next_l is None or not ok_r or next_r is None:
                        if not _ui_sleep(0.02):
                            break
                        continue
                    if ae_l is not None and ae_enabled:
                        next_l = ae_l.process(next_l)
                    if ae_r is not None and ae_enabled:
                        next_r = ae_r.process(next_r)
                    frame_l, frame_r = next_l, next_r
                    raw_wh_l = (frame_l.shape[1], frame_l.shape[0])
                    raw_wh_r = (frame_r.shape[1], frame_r.shape[0])
                    if not video_orient_locked:
                        cam_orient = load_cam_orient()
                    view_l = orient_side(frame_l, "left", cam_orient)
                    view_r = orient_side(frame_r, "right", cam_orient)
                    view_l, view_r = undistort_pair(view_l, view_r, lens)
            elif view_l is None or view_r is None:
                # RESULT with no frozen frame yet — grab one
                if want_video:
                    ok_l, next_l = plane.read_cam(cap_l)
                    ok_r, next_r = plane.read_cam(cap_r)
                else:
                    ok_l, next_l, ok_r, next_r, _skew, _paired = plane.read_synced_pair(
                        cap_l, cap_r,
                    )
                if ok_l and next_l is not None and ok_r and next_r is not None:
                    if not video_orient_locked:
                        cam_orient = load_cam_orient()
                    view_l = orient_side(next_l, "left", cam_orient)
                    view_r = orient_side(next_r, "right", cam_orient)
                    view_l, view_r = undistort_pair(view_l, view_r, lens)

            if view_l is None or view_r is None:
                if shell is not None:
                    if not shell.sleep(0.02):
                        break
                else:
                    time.sleep(0.02)
                continue

            # Size / focal can change if rotate flips portrait; refresh cache then
            if (
                view_l.shape[1] != img_w
                or view_l.shape[0] != img_h
                or view_r.shape[1] != img_w_r
                or view_r.shape[0] != img_h_r
            ):
                img_w, img_h = view_l.shape[1], view_l.shape[0]
                img_w_r, img_h_r = view_r.shape[1], view_r.shape[0]
                if args.focal is not None:
                    focal_px = float(args.focal)
                    focal_r = focal_px * (img_w_r / img_w) if img_w else focal_px
                else:
                    focal_px, _ = cfg.get_focal_px(img_w)
                    focal_r, _ = cfg.get_focal_px(img_w_r)
                invalidate_plane_cache()

            now = time.time()
            dt = max(now - last_t, 1e-6)
            last_t = now
            inst_fps = 1.0 / dt
            # Ignore the first frames (window / decode warmup) so EMA doesn't stick at 8–10
            if frame_i < 12:
                fps_ema = inst_fps
            else:
                fps_ema = 0.8 * fps_ema + 0.2 * inst_fps
            frame_i += 1
            if frame_i % 15 == 0:
                preroll.resize_for_fps(fps_ema)

            # RESULT is temporary — auto-return to Watch (NO GOAL used to stick forever)
            if (
                mode == Mode.RESULT
                and result_until > 0.0
                and now >= result_until
                and not show_help
            ):
                enter_watch()
                _flash("Watching", 0.9)
                print("  → WATCH (auto)")
                continue

            disp_l = view_l.copy()
            disp_r = view_r.copy()
            aligned = (
                snap_l is not None
                and snap_r is not None
                and clicks.both_posts_ready()
            )

            # Dark / NOIR feed — toast rarely (README IR advice)
            if mode == Mode.PLAY and aligned and time.time() >= ir_hint_until:
                med = float(np.median(cv2.cvtColor(view_l, cv2.COLOR_BGR2GRAY)))
                if med < 48.0:
                    ir_hint_until = time.time() + 45.0
                    _flash("Dark feed — add IR flood / light at the goal mouth", 3.5)
                    print(f"  · Dark L median={med:.0f} — IR / light hint")

            # During Align: only show yellow posts after BOTH far+near are locked
            # (otherwise it looks like one-post Align is already finished).
            if show_plane and mode != Mode.START:
                show_overlay = mode != Mode.ALIGN or aligned
                if show_overlay and mode != Mode.HELP:
                    # WATCH/ALIGN: posts+bar; REPLAY/RESULT: full grid (cross strings)
                    posts_only = mode in (Mode.ALIGN, Mode.PLAY)
                    compact = mode not in (Mode.REPLAY, Mode.RESULT)
                    ov_l, ov_r = ensure_plane_overlays(
                        disp_l.shape[:2], disp_r.shape[:2],
                        posts_only=posts_only,
                        compact=compact,
                    )
                    plane.stamp_plane_overlay(disp_l, ov_l)
                    plane.stamp_plane_overlay(disp_r, ov_r)

            calib = ui.get_calib_step(
                len(clicks.far_l), len(clicks.far_r),
                snap_l is not None, snap_r is not None,
                near_l=len(clicks.near_l), near_r=len(clicks.near_r),
                plane_ready=aligned,
            )
            if mode == Mode.ALIGN:
                clicks.mode = calib.post if calib.post in ("far", "near") else "far"
                clicks.draw_on(disp_l, disp_r, Po1, Po2, pos_ol, pos_or)
                # Compact per-cam cues; full instructions on chrome Align strip
                ui.draw_calib_coach(disp_l, disp_r, calib, now, toast="")

            ball_call = "none"
            banner = ""
            color = (80, 80, 80)
            det_l = det_r = None
            phase_name = "PLAY"
            rec_frames_ui = None
            has_motion = False

            if mode == Mode.PLAY and aligned:
                # WATCH: optional frame skip for motion (display still updates every frame).
                # CHECK/REC always process — skipping there misses the ball.
                run_sense = (
                    play_phase != ev.PlayPhase.WATCH
                    or (frame_i % process_every) == 0
                    or last_mr_l is None
                )
                if run_sense:
                    last_mr_l, last_mr_r = run_motion(
                        motion_l, motion_r, view_l, view_r, scale=motion_scale,
                    )
                mr_l, mr_r = last_mr_l, last_mr_r
                raw_hit = (
                    is_significant_motion(mr_l) or is_significant_motion(mr_r)
                )
                if getattr(mr_l, "shake", False) or getattr(mr_r, "shake", False):
                    motion_hits = 0
                    raw_hit = False
                if now < motion_cool_until:
                    raw_hit = False
                    motion_hits = 0
                if run_sense:
                    if raw_hit:
                        motion_hits += 1
                    else:
                        motion_hits = 0
                has_motion = motion_hits >= hit_need

                def _maybe_yolo(force: bool = False):
                    """
                    CHECK-only confirm: YOLO (+ motion fuse) to arm REC.
                    Live never draws boxes — quality retrack paints replay.
                    """
                    nonlocal yolo_stride_i, last_yolo_dets
                    yolo_stride_i += 1
                    stride = yolo_stride_check
                    do_yolo = bool(
                        force
                        or yolo_stride_i == 1
                        or (yolo_stride_i % max(1, stride)) == 0
                    )
                    if not (ensure_model() and model is not None):
                        return last_yolo_dets
                    last_yolo_dets = run_yolo_pair(
                        model, view_l, view_r, mr_l, mr_r, track_l, track_r,
                        track_conf, ball_classes, live_imgsz, now, fps_ema,
                        bool(enable_crop and do_yolo),
                        run_yolo=do_yolo,
                        device=plane.resolve_yolo_device(),
                    )
                    return last_yolo_dets

                if play_phase == ev.PlayPhase.WATCH:
                    preroll.push(view_l, view_r)  # keep every frame for pre-roll fidelity
                    phase_name = "WATCH"
                    if has_motion and run_sense and ensure_model() and model is not None:
                        play_phase = ev.PlayPhase.CONFIRM
                        confirm_until = now + confirm_s
                        yolo_stride_i = 0
                        motion_hits = 0
                        print("  motion -> CHECK")
                        det_l, det_r = _maybe_yolo(force=True)
                        # Arm only on a mover-confirmed ball (not static phantom YOLO)
                        if _moving_ball_hit(det_l, det_r, track_l, track_r):
                            n_pre = _start_record_from_hit(
                                record, preroll, now, view_l, view_r, det_l, det_r,
                            )
                            if has_motion:
                                record.note_flight_motion(now)
                            play_phase = ev.PlayPhase.RECORD
                            phase_name = "REC"
                            yolo_stride_i = 0
                            _flash("Ball detected — recording", 1.8)
                            print(f"  ball → REC  (preroll={n_pre})")

                elif play_phase == ev.PlayPhase.CONFIRM:
                    preroll.push(view_l, view_r)
                    phase_name = "CHECK"
                    det_l, det_r = _maybe_yolo()
                    if _moving_ball_hit(det_l, det_r, track_l, track_r):
                        n_pre = _start_record_from_hit(
                            record, preroll, now, view_l, view_r, det_l, det_r,
                        )
                        if has_motion:
                            record.note_flight_motion(now)
                        play_phase = ev.PlayPhase.RECORD
                        phase_name = "REC"
                        yolo_stride_i = 0
                        _flash("Ball detected — recording", 1.8)
                        print(f"  ball → REC  (preroll={n_pre})")
                    elif now > confirm_until:
                        play_phase = ev.PlayPhase.WATCH
                        track_l.reset()
                        track_r.reset()
                        last_yolo_dets = (None, None)
                        motion_cool_until = now + motion_cooldown_s
                        _flash("No ball — still watching", 1.0)
                        print("  CHECK timeout → WATCH")

                elif play_phase == ev.PlayPhase.RECORD:
                    # Live stays light: buffer frames + motion keep-alive only.
                    # No YOLO / no yellow box here — quality retrack fills replay.
                    phase_name = "REC"
                    max_frames = max(
                        ev.MIN_TRACK_FRAMES + 1,
                        int(ev.MAX_BUFFER_S * max(fps_ema, 12.0)),
                    )
                    moving = (
                        is_significant_motion(mr_l) or is_significant_motion(mr_r)
                    )
                    small_l = ev.shrink(view_l, buf_scale)
                    small_r = ev.shrink(view_r, buf_scale)
                    if len(record.frames_l) < max_frames:
                        record.frames_l.append(small_l)
                        record.frames_r.append(small_r)
                        # Placeholder dets — quality retrack replaces before decide
                        record.dets.append(ev.FrameDet(det_l=None, det_r=None))
                        if moving:
                            record.note_flight_motion(now)
                    rec_frames_ui = len(record.frames_l)

                    # Ghost arm (YOLO hit, then silence before the real flight):
                    # drop buffer and keep watching so we don't decide on preroll-only.
                    wait_flight_s = max(float(confirm_s) + 1.0, float(lost_s) + 1.5)
                    if record.false_arm_timeout(now, wait_flight_s):
                        print(
                            f"  REC cancel — no flight motion after arm "
                            f"({len(record.frames_l)} frames)"
                        )
                        record.clear()
                        preroll.clear()
                        play_phase = ev.PlayPhase.WATCH
                        track_l.reset()
                        track_r.reset()
                        last_yolo_dets = (None, None)
                        motion_cool_until = now + motion_cooldown_s
                        _flash("False arm — still watching", 1.2)
                        continue

                    if (
                        force_rec_end
                        or record.both_lost(now, lost_s)
                        or len(record.frames_l) >= max_frames
                    ):
                        n = len(record.frames_l)
                        if n >= ev.MIN_TRACK_FRAMES and record.frames_l:
                            bw = record.frames_l[0].shape[1]
                            bh = record.frames_l[0].shape[0]
                            br = record.frames_r[0].shape[1]
                            bhr = record.frames_r[0].shape[0]
                            fx_l, _ = cfg.get_focal_px(bw)
                            fx_r, _ = cfg.get_focal_px(br)
                            Pb1 = make_proj_for_side(
                                "left", pos_l, h_left, v_angle, fx_l, bw, bh,
                            )
                            Pb2 = make_proj_for_side(
                                "right", pos_r, h_right, v_angle, fx_r, br, bhr,
                            )
                            # Offline video: use paced source FPS (not Mac loop rate)
                            decide_fps = float(fps_ema)
                            if want_video and video_play_fps >= 8.0:
                                decide_fps = float(video_play_fps)
                            # Quality retrack runs on the decide worker (UI stays live)
                            decide_dets = list(record.dets)
                            do_retrack = bool(ensure_model() and model is not None)
                            stereo_gate = not (
                                clicks.looks_like_stacked_posts()
                                or clicks.stereo_width_unusable(0.15)
                            )
                            if do_retrack:
                                _flash("Processing — quality retrack…", 2.0)
                                print(
                                    f"  · Quality retrack queued ({n} frames, "
                                    f"conf≤{track_conf:.2f}"
                                    f"{'' if stereo_gate else ', mono fallback'})"
                                )
                            # Posts / green at Z=0; cams at Z=−behind.
                            ok = worker.submit(
                                decide_dets, record.frames_l, record.frames_r,
                                Pb1, Pb2, pos_l, pos_r, baseline, decide_fps,
                                z_plane=0.0,
                                quality_retrack=do_retrack,
                                model=model if do_retrack else None,
                                ball_classes=ball_classes,
                                imgsz=yolo_imgsz,
                                conf=track_conf,
                                require_stereo=stereo_gate,
                            )
                            processing_hint = True
                            decide_clip_frames = int(n)
                            _flash("Ball locked — processing…", 2.5)
                            if ok:
                                print(f"  REC end → decide ({n} frames)")
                            else:
                                _flash("Queued — finishing previous decide", 2.0)
                                print(f"  REC end → queued ({n} frames)")
                        else:
                            print(f"  REC discarded (short: {n})")
                            _flash("Too short — still watching", 1.1)
                        record.clear()
                        preroll.clear()
                        track_l.reset()
                        track_r.reset()
                        play_phase = ev.PlayPhase.WATCH
                        phase_name = "WATCH"

                processing_hint = processing_hint or worker.busy

            elif mode == Mode.RESULT and last_event is not None:
                phase_name = "RESULT"
                copy = ui.explain_call(
                    last_event.banner,
                    call_value=last_event.call.value,
                    tech_note=last_event.message or "",
                )
                ball_call = {
                    ev.EventCall.GOAL: "goal",
                    ev.EventCall.WIDE: "wide",
                    ev.EventCall.POST: "post",
                }.get(last_event.call, "none")
                banner, color = copy.short, copy.color
                # Drop big flash near auto-return so Watch doesn't feel stuck
                if (
                    last_event.call not in (
                        ev.EventCall.GOAL, ev.EventCall.WIDE, ev.EventCall.POST,
                    )
                    and result_until > 0
                    and (result_until - now) < 0.35
                ):
                    banner = ""

            elif mode == Mode.REPLAY and last_event is not None:
                phase_name = "REPLAY"
                copy = ui.explain_call(
                    last_event.banner,
                    call_value=last_event.call.value,
                    tech_note=last_event.message or "",
                )
                ball_call = {
                    ev.EventCall.GOAL: "goal",
                    ev.EventCall.WIDE: "wide",
                    ev.EventCall.POST: "post",
                }.get(last_event.call, ring_call or "none")
                banner, color = copy.short, copy.color
                # Ball box lives only in Call replay (pre-baked in replay_sbs_cache).
                # Main dual stays clean so live never carries yellow boxes.

            # Replay distance: lookup only (triangulated during decide worker)
            distance_xyz: tuple[float, float, float] | None = None
            distance_side = ""
            if mode == Mode.REPLAY and last_event is not None:
                fx = last_event.frame_xyz
                if fx and 0 <= replay_idx < len(fx) and fx[replay_idx] is not None:
                    distance_xyz = fx[replay_idx]
                    distance_side = plane.plane_side_label(distance_xyz[2])
                elif last_event.crossing_xyz is not None:
                    # Fallback: show crossing if this frame had no stereo
                    distance_xyz = last_event.crossing_xyz
                    distance_side = "crossing"
            elif mode == Mode.RESULT and last_event is not None and last_event.crossing_xyz:
                distance_xyz = last_event.crossing_xyz
                distance_side = "crossing"

            if mode not in (Mode.ALIGN, Mode.HELP, Mode.REPLAY, Mode.START):
                plane.draw_camera_hud(disp_l, "L", rotate_deg, show_north=False)
                plane.draw_camera_hud(disp_r, "R", rotate_deg, show_north=False)

            # Live dual stays clean (no MOTION/REC badges / no ball box).
            # Status goes to the Call loading popup + HUD chips instead.

            if banner and mode in (Mode.RESULT, Mode.REPLAY):
                ui.draw_call_banner(disp_l, ball_call, banner, color)
                ui.draw_call_banner(disp_r, ball_call, banner, color)

            event_label = ""
            if last_event is not None:
                event_label = last_event.banner or last_event.call.value

            play_phase_ui = phase_name if mode == Mode.PLAY else mode.name
            result_left = ""
            if mode == Mode.RESULT and result_until > now:
                result_left = f"{max(0.0, result_until - now):.1f}s"
            primary, key_chips, _dock_accent = ui.dock_for_mode(
                mode.name if mode != Mode.PLAY else "PLAY",
                aligned=aligned,
                far_l=len(clicks.far_l),
                far_r=len(clicks.far_r),
                near_l=len(clicks.near_l),
                near_r=len(clicks.near_r),
                ball_status=ev.phase_label(play_phase) if mode == Mode.PLAY else "",
                ae_on=ae_enabled,
                replay_idx=replay_idx,
                replay_n=len(last_event.frames_l) if last_event else 0,
                event=event_label,
                result_eta=result_left,
                snap_l=snap_l is not None,
                snap_r=snap_r is not None,
                play_phase=play_phase_ui if mode == Mode.PLAY else "WATCH",
                rec_frames=len(record.frames_l),
                processing=processing_hint and mode == Mode.PLAY,
            )

            align_title = align_detail = ""
            align_ready = False
            align_side = ""
            align_step = 0
            if mode == Mode.ALIGN:
                align_title = calib.title
                align_detail = toast if now < toast_until and toast else calib.detail
                align_ready = bool(calib.done)
                align_side = calib.side or ""
                align_step = int(calib.index)

            frame_note = ""
            if want_video and video_n > 0 and cap_l is not None:
                pos = int(cap_l.get(cv2.CAP_PROP_POS_FRAMES) or 0)
                frame_note = f"frame {max(1, pos)}/{video_n}"

            shell.set_cameras(disp_l, disp_r)
            shell.set_state(
                primary=primary,
                keys=key_chips,
                mode=("ALIGN" if mode == Mode.ALIGN else mode.name),
                phase=phase_name if mode == Mode.PLAY else mode.name,
                aligned=aligned,
                fps=fps_ema,
                toast=toast if now < toast_until else "",
                align_title=align_title,
                align_detail=align_detail,
                align_ready=align_ready,
                align_side=align_side,
                align_step=align_step,
                detect_on=True,
                motion_on=bool(
                    mode == Mode.PLAY
                    and aligned
                    and has_motion
                    and play_phase in (ev.PlayPhase.WATCH, ev.PlayPhase.CONFIRM)
                ),
                recording=bool(
                    mode == Mode.PLAY and play_phase == ev.PlayPhase.RECORD
                ),
                goal_txt=goal_txt,
                extra=frame_note or str(src_label_l),
            )
            # Loading popup only while decide/retrack runs (replay about to open)
            # Loading as soon as a shot looks likely (CHECK/REC), not only after decide
            early_shot = bool(
                mode == Mode.PLAY
                and aligned
                and play_phase in (ev.PlayPhase.CONFIRM, ev.PlayPhase.RECORD)
            )
            live_ball_busy = bool(
                early_shot or (mode == Mode.PLAY and aligned and worker.busy)
            )
            if mode in (Mode.RESULT, Mode.REPLAY) and last_event is not None:
                shell.set_loading(False)
                # Call must open even if plane stamp / chrome painting glitches
                try:
                    copy = ui.explain_call(
                        last_event.banner,
                        call_value=last_event.call.value,
                        tech_note=last_event.message or "",
                    )
                    if mode == Mode.REPLAY and replay_sbs_cache:
                        # Blit pre-baked frame (plane+box already locked to this index)
                        ri = int(np.clip(replay_idx, 0, len(replay_sbs_cache) - 1))
                        call_pair = replay_sbs_cache[ri].copy()
                        ui.draw_replay_chrome(
                            call_pair,
                            copy.title,
                            copy.meaning,
                            copy.color,
                            frame_i=ri,
                            frame_n=len(replay_sbs_cache),
                            playing=replay_auto,
                            slow=replay_speed < 0.75,
                            now=now,
                        )
                    else:
                        call_pair = plane.side_by_side_full(disp_l, disp_r)[0]
                        eta = (
                            max(0.0, result_until - now)
                            if result_until > now
                            else None
                        )
                        ui.draw_decision_popup(
                            call_pair,
                            copy.title,
                            copy.meaning,
                            copy.color,
                            now,
                            lines=ui.call_popup_lines(copy, eta_s=eta),
                            footer="Enter closes",
                        )
                    shell.set_call_frame(call_pair)
                    shell.show_call(
                        copy.short or banner or "CALL",
                        event_label or copy.meaning,
                        color=copy.color,
                        replay=(mode == Mode.REPLAY),
                    )
                    # Distance/coords + timeline above Call buttons — not on cameras
                    if mode == Mode.REPLAY:
                        n_rep = len(replay_sbs_cache) if replay_sbs_cache else (
                            len(last_event.frames_l) if last_event else 0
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
                                crossing_xyz=(
                                    last_event.crossing_xyz if last_event else None
                                ),
                                baseline_m=baseline,
                                call_banner=(
                                    last_event.banner if last_event else ""
                                ),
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
                except Exception as exc:  # noqa: BLE001
                    print(f"  ! Call window update failed: {exc}")
                    try:
                        if replay_sbs_cache and mode == Mode.REPLAY:
                            ri = int(np.clip(replay_idx, 0, len(replay_sbs_cache) - 1))
                            shell.set_call_frame(replay_sbs_cache[ri])
                        else:
                            shell.set_call_frame(
                                plane.side_by_side_full(disp_l, disp_r)[0]
                            )
                        shell.show_call(
                            banner or "REPLAY",
                            event_label or "",
                        )
                    except Exception:
                        pass
            elif live_ball_busy or worker.busy or processing_hint:
                # Stay on live cams — clear status while we detect / decide
                if worker.busy or processing_hint:
                    load_msg = "Ball locked — working out the call…"
                    if decide_clip_frames > 0:
                        load_hint = (
                            f"Quality-tracking {decide_clip_frames} frames · "
                            "replay opens when ready"
                        )
                    else:
                        load_hint = (
                            "Tracking every frame · replay opens when ready"
                        )
                elif play_phase == ev.PlayPhase.RECORD:
                    n_rec = len(record.frames_l)
                    load_msg = "Ball detected — recording…"
                    load_hint = (
                        f"{n_rec} frames · call runs when the ball leaves view"
                    )
                else:
                    load_msg = "Motion — confirming ball…"
                    load_hint = "Checking both cameras for the ball"
                shell.set_loading(True, load_msg, hint=load_hint)
                if mode not in (Mode.RESULT, Mode.REPLAY):
                    shell.hide_call()
            else:
                shell.set_loading(False)
                if mode not in (Mode.RESULT, Mode.REPLAY):
                    shell.hide_call()

            mouse_events = shell.poll_mouse()
            if mode == Mode.ALIGN and not show_help and view_l is not None:
                for mev in mouse_events:
                    side, xy = mev.side, (mev.x, mev.y)
                    if mev.kind == "drag" and aligned:
                        prev = drag_last.get(side)
                        if prev is not None:
                            idx = float(xy[0] - prev[0])
                            idy = float(xy[1] - prev[1])
                            if abs(idx) >= 0.5 or abs(idy) >= 0.5:
                                if side == "L":
                                    snap_l = plane.nudge_affine(snap_l, idx, idy)
                                    clicks.far_l = _nudge_click_pts(clicks.far_l, idx, idy)
                                    clicks.near_l = _nudge_click_pts(clicks.near_l, idx, idy)
                                else:
                                    snap_r = plane.nudge_affine(snap_r, idx, idy)
                                    clicks.far_r = _nudge_click_pts(clicks.far_r, idx, idy)
                                    clicks.near_r = _nudge_click_pts(clicks.near_r, idx, idy)
                                invalidate_plane_cache()
                                just_locked = False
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
                                if clicks.both_posts_ready() and not just_locked:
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
                                elif n >= 2 and clicks.mode == "far" and side == "L":
                                    _flash("Far done — now NEAR post at the TOP of this frame", 2.5)
                                elif n >= 2 and clicks.mode == "far" and side == "R":
                                    _flash("Far done — now NEAR post at the TOP of this frame", 2.5)
                        drag_last.pop(side, None)

            shell.render()
            if not shell.running:
                break
            key = shell.poll_key()
            if key in (255, -1):
                key = -1
            # Close replay/result before Esc-to-quit
            if (
                key in (10, 13, 27, ord("p"), ord("P"))
                and mode in (Mode.REPLAY, Mode.RESULT)
            ):
                enter_watch()
                _flash("Replay closed — watching", 1.2)
                print("  → WATCH (closed replay)")
                key = -1
            # Loading strip or Call while still in PLAY — leave without quitting
            elif (
                key in (10, 13, 27)
                and shell is not None
                and mode == Mode.PLAY
                and (
                    bool(getattr(shell.state, "loading", False))
                    or bool(getattr(shell.state, "call_visible", False))
                )
            ):
                shell.set_loading(False)
                shell.hide_call()
                _flash("Back to live", 0.8)
                key = -1
            if key in (ord("q"), ord("Q")):
                break
            # Home button / keyboard Home → Start menu
            if key == 1004:  # KEY_HOME
                go_start_menu()
                key = -1
            if key == 27:
                # Esc on Align → Watch (if locked) or Start
                if mode == Mode.ALIGN and aligned:
                    enter_watch()
                    _flash("Align closed — watching", 1.0)
                    key = -1
                elif mode == Mode.ALIGN:
                    go_start_menu()
                    key = -1
                elif mode in (Mode.PLAY, Mode.HELP):
                    # Esc on live → Start (Q still quits)
                    go_start_menu()
                    key = -1
                else:
                    break

            if key in (ord("h"), ord("H")):
                if mode == Mode.HELP or show_help:
                    show_help = False
                    if mode == Mode.HELP:
                        if aligned and return_mode == Mode.PLAY:
                            enter_watch()
                        else:
                            mode = Mode.ALIGN
                    print(f"  → {mode.name}")
                else:
                    return_mode = (
                        Mode.PLAY if mode in (Mode.PLAY, Mode.RESULT, Mode.REPLAY) else mode
                    )
                    show_help = True
                    if mode not in (Mode.ALIGN, Mode.PLAY, Mode.RESULT, Mode.REPLAY):
                        mode = Mode.HELP
                    print("  → HELP")
                continue

            if mode == Mode.REPLAY and last_event and last_event.frames_l:
                n_rep = len(last_event.frames_l)
                # Timeline scrub + speed chips from Call window
                seek_i = shell.poll_seek() if shell is not None else None
                if seek_i is not None:
                    replay_auto = False
                    replay_idx = int(np.clip(seek_i, 0, n_rep - 1))
                    replay_last_advance = time.time()
                spd_req = shell.poll_speed() if shell is not None else None
                if spd_req is not None:
                    replay_speed = float(np.clip(spd_req, 0.05, 2.0))
                    preferred_replay_speed = replay_speed
                    replay_last_advance = time.time()
                    _flash(f"Speed {replay_speed:g}x", 0.9)
                if key == ord(" "):
                    replay_auto = not replay_auto
                    replay_last_advance = time.time()
                    _flash("Replay " + ("play" if replay_auto else "pause"), 1.0)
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
                    replay_last_advance = time.time()
                    _flash(f"Replay restart ({replay_speed:g}x)", 1.0)
                elif key in (ord("s"), ord("S")):
                    # Cycle presets: 1x → ½ → ¼ → ⅛ → 1x
                    for nxt in (0.5, 0.25, 0.125, 1.0):
                        if replay_speed > nxt + 0.02:
                            replay_speed = nxt
                            break
                    else:
                        replay_speed = 1.0
                    preferred_replay_speed = replay_speed
                    replay_last_advance = time.time()
                    _flash(f"Speed {replay_speed:g}x", 1.0)
                elif key in (ord("a"), ord("A"), 81, 2):
                    replay_auto = False
                    replay_idx = max(0, replay_idx - 1)
                    replay_last_advance = time.time()
                elif key in (ord("d"), ord("D"), 83, 3):
                    replay_auto = False
                    replay_idx = min(n_rep - 1, replay_idx + 1)
                    replay_last_advance = time.time()
                elif key == ord(","):
                    replay_auto = False
                    replay_idx = max(0, replay_idx - 5)
                    replay_last_advance = time.time()
                elif key == ord("."):
                    replay_auto = False
                    replay_idx = min(n_rep - 1, replay_idx + 5)
                    replay_last_advance = time.time()
            elif key in (ord("a"), ord("A")) and mode not in (Mode.HELP, Mode.REPLAY, Mode.START):
                # Re-line always restarts the wizard — mis-clicks must not stick
                show_help = False
                result_until = 0.0
                clicks.clear()
                snap_l = snap_r = None
                just_locked = False
                invalidate_plane_cache()
                mode = Mode.ALIGN
                _flash("Re-line — mark FAR then NEAR posts on both cameras", 2.5)
                print("  → ALIGN (cleared clicks)")
            elif key in (10, 13, ord("p"), ord("P"), 27):  # Enter / P / Esc
                if mode == Mode.HELP:
                    show_help = False
                    if aligned:
                        enter_watch()
                    else:
                        mode = Mode.ALIGN
                    print(f"  → {mode.name}")
                elif mode == Mode.ALIGN and not aligned:
                    show_help = False
                    enter_watch()
                    _flash("Left Align (plane not locked) — A to re-line", 2.5)
                    print("  → WATCH (left ALIGN without lock)")
                elif mode == Mode.ALIGN:
                    show_help = False
                    enter_watch()
                    print("  → WATCH")
                elif mode == Mode.PLAY and key != 27:
                    show_help = False
                    enter_watch()
                    print("  → WATCH")
            elif (
                key in (ord("i"), ord("I"))
                and mode not in (Mode.HELP, Mode.START, Mode.REPLAY)
                and last_event is not None
                and can_replay(last_event)
            ):
                # Manual I: any clip with frames (auto-open still needs ball evidence)
                _prep_replay(last_event)
                print(f"  → EVENT REPLAY  ({len(last_event.frames_l)} frames)")
            elif key in (ord("f"), ord("F")):
                flip_ud = not flip_ud
                motion_l.reset()
                motion_r.reset()
                track_l.reset()
                track_r.reset()
                invalidate_plane_cache()
                _flash(f"Flip {'ON' if flip_ud else 'off'}", 1.0)
                print(f"  flip_ud={'ON' if flip_ud else 'off'}")
            elif key in (ord("e"), ord("E")):
                ae_enabled = not ae_enabled
                print(f"  Auto-exposure {'ON' if ae_enabled else 'OFF'}")
            elif key in (ord("g"), ord("G")):
                show_plane = not show_plane
                _flash("Plane " + ("on" if show_plane else "off"), 1.0)
            elif key in (ord("["),) and mode == Mode.ALIGN:
                h_left = max(5.0, h_left - 1.0)
                h_right = -abs(h_left)
                invalidate_plane_cache()
                persist_plane_if_ready()
                _flash(f"H angle {h_left:.0f}°", 1.0)
            elif key in (ord("]"),) and mode == Mode.ALIGN:
                h_left = min(175.0, h_left + 1.0)
                h_right = -abs(h_left)
                invalidate_plane_cache()
                persist_plane_if_ready()
                _flash(f"H angle {h_left:.0f}°", 1.0)
            elif key in (ord("-"), ord("_")) and mode == Mode.ALIGN:
                v_angle = max(0.0, v_angle - 1.0)
                invalidate_plane_cache()
                persist_plane_if_ready()
                _flash(f"V angle {v_angle:.0f}°", 1.0)
            elif key in (ord("="), ord("+")) and mode == Mode.ALIGN:
                v_angle = min(89.0, v_angle + 1.0)
                invalidate_plane_cache()
                persist_plane_if_ready()
                _flash(f"V angle {v_angle:.0f}°", 1.0)
            elif key in (ord(","),) and mode == Mode.ALIGN:
                extend_up = max(0.5, extend_up - 0.25)
                invalidate_plane_cache()
                persist_plane_if_ready()
                _flash(f"Extend {extend_up:.2f}m", 1.0)
            elif key in (ord("."),) and mode == Mode.ALIGN:
                extend_up = min(12.0, extend_up + 0.25)
                invalidate_plane_cache()
                persist_plane_if_ready()
                _flash(f"Extend {extend_up:.2f}m", 1.0)
            elif key in (ord("z"), ord("Z"), 8) and mode == Mode.ALIGN:
                undone = clicks.undo_far()
                if undone:
                    if not clicks.both_posts_ready():
                        snap_l = snap_r = None
                        just_locked = False
                    invalidate_plane_cache()
                _flash(f"Undid {undone} click" if undone else "Nothing to undo", 1.5)
            elif key in (ord("c"), ord("C")) and mode == Mode.ALIGN:
                clicks.clear()
                snap_l = snap_r = None
                just_locked = False
                invalidate_plane_cache()
                _flash("Calibration restarted", 1.5)
            elif key in (ord("k"), ord("K")) and mode == Mode.ALIGN:
                if clicks.both_posts_ready():
                    if try_lock_plane_from_clicks():
                        _flash("Re-locked plane — press Enter to Play", 2.0)
                else:
                    _flash("Mark far + near on both cameras first", 2.0)
            elif key in (1001,):
                # Cycle from on-screen orient (clip meta), not a stale cam_orient.json
                cam_orient = cycle_and_save("left", base=cam_orient)
                video_orient_locked = True
                rotate_deg = cam_orient.left.rotate_deg
                flip_ud = cam_orient.left.flip_ud
                invalidate_plane_cache()
                if frame_l is not None and frame_r is not None:
                    view_l = orient_side(frame_l, "left", cam_orient)
                    view_r = orient_side(frame_r, "right", cam_orient)
                    view_l, view_r = undistort_pair(view_l, view_r, lens)
                _flash(f"Left cam  {cam_orient.left.label()}", 2.0)
                print(f"  Cam orient  {cam_orient.label()}")
            elif key in (1002,):
                cam_orient = cycle_and_save("right", base=cam_orient)
                video_orient_locked = True
                invalidate_plane_cache()
                if frame_l is not None and frame_r is not None:
                    view_l = orient_side(frame_l, "left", cam_orient)
                    view_r = orient_side(frame_r, "right", cam_orient)
                    view_l, view_r = undistort_pair(view_l, view_r, lens)
                _flash(f"Right cam  {cam_orient.right.label()}", 2.0)
                print(f"  Cam orient  {cam_orient.label()}")
            elif key in (ord("o"), ord("O")):
                # Cycle both cams together — keep L/R matched
                cam_orient = cycle_both_matched_and_save(base=cam_orient)
                video_orient_locked = True
                rotate_deg = cam_orient.left.rotate_deg
                flip_ud = cam_orient.left.flip_ud
                clicks.clear()
                snap_l = snap_r = None
                just_locked = False
                motion_l.reset()
                motion_r.reset()
                track_l.reset()
                track_r.reset()
                show_help = False
                mode = Mode.ALIGN
                invalidate_plane_cache()
                print(f"  Cam orient  {cam_orient.label()} → ALIGN")
            elif key in (ord("r"), ord("R")) and mode == Mode.ALIGN:
                h_left = float(cfg.H_ANGLE_DEG)
                h_right = -float(cfg.H_ANGLE_DEG)
                v_angle = float(cfg.V_ANGLE_DEG)
                snap_l = snap_r = None
                clicks.clear()
                just_locked = False
                invalidate_plane_cache()
                _flash("Angles reset", 1.5)
            elif key in (ord("s"), ord("S")):
                plane.save_plane(
                    baseline, behind, abs(h_left), v_angle, extend_up,
                    focal_px, img_w, img_h, clicks, rotate_deg,
                    h_left=h_left, h_right=h_right,
                    v_left=v_angle, v_right=v_angle,
                    snap_l=snap_l, snap_r=snap_r,
                    left_index=cam_left, right_index=cam_right,
                )
            elif key in (ord("l"), ord("L")):
                data = plane.load_plane()
                if data is None:
                    print("  No plane.json")
                else:
                    h_left = float(data.get("h_left_deg", data.get("h_angle_deg", h_left)))
                    h_right = float(data.get("h_right_deg", -abs(h_left)))
                    v_angle = float(data.get("v_angle_deg", v_angle))
                    extend_up = float(data.get("extend_up_m", extend_up))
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
                    invalidate_plane_cache()
                    print(
                        f"  Loaded {plane.PLANE_PATH.name} "
                        f"(baseline={baseline:.3f}m; behind={behind:.3f}m from config)"
                    )

    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    finally:
        worker.shutdown()
        if cap_l is not None:
            cap_l.release()
        if cap_r is not None:
            cap_r.release()
        if shell is not None:
            shell.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
