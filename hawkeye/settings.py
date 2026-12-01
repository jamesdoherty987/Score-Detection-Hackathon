"""
Load hawkeye.toml and apply values across the app.

Priority: CLI args > hawkeye.toml > code defaults.
"""

from __future__ import annotations

import math
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOML = PROJECT_ROOT / "hawkeye.toml"

# Goal presets
GAA_BASELINE_M = 6.5          # senior GAA goal width between posts
GAA_BEHIND_M = 0.05           # lens ~5 cm behind post face on a full GAA goal
COMPACT_BEHIND_M = 0.02       # small / test goals — lens ~2 cm behind face


@dataclass
class AppSettings:
    """Flat view of everything tweakable from hawkeye.toml."""

    # rig
    gaa_goal: bool = False
    baseline_m: float = 1.0
    behind_m: float = COMPACT_BEHIND_M
    h_angle_deg: float = 90.0
    v_angle_deg: float = 60.0
    ball_diameter_m: float = 0.22
    cameras_sideways: bool = True
    sideways_rotate_deg: int = 90

    # lens
    datasheet_hfov_deg: float = 70.0
    datasheet_vfov_deg: float = 47.3
    datasheet_width: int = 1280
    datasheet_height: int = 800
    # UVC open size (OV9281: 1280×800 = full FOV; 640×480 ≈ center crop)
    capture_width: int = 1280
    capture_height: int = 800

    # pipeline
    process_every: int = 1
    imgsz: int = 800  # quality retrack / decide (never sacrifice for speed)
    live_imgsz: int = 512  # live CHECK gate only — GPU-friendly; retrack uses imgsz
    buffer_scale: float = 1.0  # recording quality — never downscale clips for speed
    pre_roll_s: float = 3.5  # keep enough history so early motion is in the clip
    lost_s: float = 1.5  # hang after last motion before ending REC
    confirm_s: float = 1.4
    yolo_conf: float = 0.08
    yolo_stride_check: int = 1  # recording path: every frame
    yolo_stride_rec: int = 1
    min_track_frames: int = 6
    max_buffer_s: float = 12.0
    show_plane: bool = True
    crop_yolo: bool = True

    # motion (stricter defaults — ignore tiny camera nudges / IR flicker)
    motion_warmup_frames: int = 12
    motion_min_blob_area: float = 160.0
    motion_max_blob_area: float = 14000.0
    motion_diff_threshold: int = 40
    motion_scale: float = 0.5
    motion_cooldown_s: float = 0.6  # short — don't drop the second half of a flight
    motion_max_mask_frac: float = 0.040  # >this fraction moving = camera shake
    motion_hit_frames: int = 1  # arm REC ASAP; preroll covers the lead-in

    # decide
    plane_cross_m: float = 0.05
    reproj_max_px: float = 40.0
    call_latch_s: float = 1.2
    post_margin_m: float = 0.02

    # result holds
    hold_goal_s: float = 2.2
    hold_wide_s: float = 2.2
    hold_post_s: float = 2.2
    hold_no_cross_s: float = 1.6
    hold_no_3d_s: float = 1.4
    hold_short_s: float = 1.2

    # ui
    window_width: int = 1520
    window_height: int = 920

    # Pi → laptop shared folder (Ethernet / CIFS). Empty → auto-detect.
    # Share is optional fallback; LIVE + arm + clips prefer TCP.
    pi_events_dir: str = ""
    # LIVE TCP preview (fixed host preferred; empty → preview_stream.json)
    preview_port: int = 8765
    preview_host: str = ""  # e.g. "192.168.137.147" for ICS
    # Laptop listens here for Pi clip uploads (HKCL)
    clip_port: int = 8767

    source_path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def _g(section: dict, key: str, default):
    if key not in section:
        return default
    val = section[key]
    if isinstance(default, bool):
        return bool(val)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(val)
    if isinstance(default, float):
        return float(val)
    return val


def load_settings(path: Path | None = None) -> AppSettings:
    """Read hawkeye.toml if present; otherwise return defaults."""
    s = AppSettings()
    p = Path(path) if path else DEFAULT_TOML
    if not p.is_file():
        print(f"  (no {p.name} — using built-in defaults)", file=sys.stderr)
        return s

    with p.open("rb") as f:
        data = tomllib.load(f)
    s.raw = data
    s.source_path = p

    rig = data.get("rig", {})
    s.gaa_goal = _g(rig, "gaa_goal", s.gaa_goal)
    if s.gaa_goal:
        # Full GAA posts — width/behind presets (CLI can still override)
        s.baseline_m = GAA_BASELINE_M
        s.behind_m = GAA_BEHIND_M
    else:
        s.baseline_m = _g(rig, "baseline_m", 1.0)
        s.behind_m = _g(rig, "behind_m", COMPACT_BEHIND_M)
    s.h_angle_deg = _g(rig, "h_angle_deg", s.h_angle_deg)
    s.v_angle_deg = _g(rig, "v_angle_deg", s.v_angle_deg)
    s.ball_diameter_m = _g(rig, "ball_diameter_m", s.ball_diameter_m)
    s.cameras_sideways = _g(rig, "cameras_sideways", s.cameras_sideways)
    s.sideways_rotate_deg = _g(rig, "sideways_rotate_deg", s.sideways_rotate_deg)

    lens = data.get("lens", {})
    s.datasheet_hfov_deg = _g(lens, "datasheet_hfov_deg", s.datasheet_hfov_deg)
    s.datasheet_vfov_deg = _g(lens, "datasheet_vfov_deg", s.datasheet_vfov_deg)
    s.datasheet_width = _g(lens, "datasheet_width", s.datasheet_width)
    s.datasheet_height = _g(lens, "datasheet_height", s.datasheet_height)
    s.capture_width = max(160, int(_g(lens, "capture_width", s.capture_width)))
    s.capture_height = max(120, int(_g(lens, "capture_height", s.capture_height)))

    pipe = data.get("pipeline", {})
    s.process_every = max(1, min(4, _g(pipe, "process_every", s.process_every)))
    s.imgsz = _g(pipe, "imgsz", s.imgsz)
    s.live_imgsz = max(160, int(_g(pipe, "live_imgsz", s.live_imgsz)))
    s.buffer_scale = _g(pipe, "buffer_scale", s.buffer_scale)
    s.pre_roll_s = _g(pipe, "pre_roll_s", s.pre_roll_s)
    s.lost_s = _g(pipe, "lost_s", s.lost_s)
    s.confirm_s = _g(pipe, "confirm_s", s.confirm_s)
    s.yolo_conf = _g(pipe, "yolo_conf", s.yolo_conf)
    s.yolo_stride_check = max(1, _g(pipe, "yolo_stride_check", s.yolo_stride_check))
    s.yolo_stride_rec = max(1, _g(pipe, "yolo_stride_rec", s.yolo_stride_rec))
    s.min_track_frames = _g(pipe, "min_track_frames", s.min_track_frames)
    s.max_buffer_s = _g(pipe, "max_buffer_s", s.max_buffer_s)
    s.show_plane = _g(pipe, "show_plane", s.show_plane)
    s.crop_yolo = _g(pipe, "crop_yolo", s.crop_yolo)

    motion = data.get("motion", {})
    s.motion_warmup_frames = _g(motion, "warmup_frames", s.motion_warmup_frames)
    s.motion_min_blob_area = _g(motion, "min_blob_area", s.motion_min_blob_area)
    s.motion_max_blob_area = _g(motion, "max_blob_area", s.motion_max_blob_area)
    s.motion_diff_threshold = _g(motion, "diff_threshold", s.motion_diff_threshold)
    s.motion_scale = _g(motion, "motion_scale", s.motion_scale)
    s.motion_cooldown_s = _g(motion, "cooldown_s", s.motion_cooldown_s)
    s.motion_max_mask_frac = _g(motion, "max_mask_frac", s.motion_max_mask_frac)
    s.motion_hit_frames = max(1, int(_g(motion, "hit_frames", s.motion_hit_frames)))

    decide = data.get("decide", {})
    s.plane_cross_m = _g(decide, "plane_cross_m", s.plane_cross_m)
    s.reproj_max_px = _g(decide, "reproj_max_px", s.reproj_max_px)
    s.call_latch_s = _g(decide, "call_latch_s", s.call_latch_s)
    s.post_margin_m = _g(decide, "post_margin_m", s.post_margin_m)

    result = data.get("result", {})
    s.hold_goal_s = _g(result, "hold_goal_s", s.hold_goal_s)
    s.hold_wide_s = _g(result, "hold_wide_s", s.hold_wide_s)
    s.hold_post_s = _g(result, "hold_post_s", s.hold_post_s)
    s.hold_no_cross_s = _g(result, "hold_no_cross_s", s.hold_no_cross_s)
    s.hold_no_3d_s = _g(result, "hold_no_3d_s", s.hold_no_3d_s)
    s.hold_short_s = _g(result, "hold_short_s", s.hold_short_s)

    ui = data.get("ui", {})
    s.window_width = _g(ui, "window_width", s.window_width)
    s.window_height = _g(ui, "window_height", s.window_height)

    share = data.get("share", {})
    s.pi_events_dir = str(share.get("pi_events_dir", s.pi_events_dir) or "").strip()
    s.preview_port = max(1, int(_g(share, "preview_port", s.preview_port)))
    s.preview_host = str(share.get("preview_host", s.preview_host) or "").strip()
    s.clip_port = max(1, int(_g(share, "clip_port", s.clip_port)))
    return s


def resolve_goal_rig(
    s: AppSettings,
    *,
    gaa_goal: bool | None = None,
    baseline: float | None = None,
    behind: float | None = None,
) -> tuple[float, float, bool]:
    """
    Resolve (baseline_m, behind_m, gaa_mode).

    GAA mode → 6.5 m posts, 5 cm behind (unless CLI overrides a value).
    Otherwise → toml/custom baseline, 2 cm behind by default.
    """
    gaa = bool(s.gaa_goal if gaa_goal is None else gaa_goal)
    if gaa:
        b = GAA_BASELINE_M if baseline is None else float(baseline)
        d = GAA_BEHIND_M if behind is None else float(behind)
    else:
        b = float(s.baseline_m if baseline is None else baseline)
        d = float(s.behind_m if behind is None else behind)
    return b, d, gaa


def goal_label(gaa: bool, baseline_m: float, behind_m: float) -> str:
    if gaa:
        return f"GAA  {baseline_m:.1f}m wide  ·  behind {behind_m * 100:.0f}cm"
    return f"Custom  {baseline_m:.2f}m wide  ·  behind {behind_m * 100:.0f}cm"


def apply_settings(s: AppSettings) -> None:
    """Push settings into stereo_config / plane / event_pipeline modules."""
    from hawkeye import event_pipeline as ev
    from hawkeye import stereo_config as cfg
    from hawkeye import stereo_plane_calib as plane

    cfg.BASELINE_M = float(s.baseline_m)
    cfg.CAM_BEHIND_POST_M = float(s.behind_m)
    cfg.H_ANGLE_DEG = float(s.h_angle_deg)
    cfg.V_ANGLE_DEG = float(s.v_angle_deg)
    cfg.BALL_DIAMETER_M = float(s.ball_diameter_m)
    cfg.BALL_RADIUS_M = float(s.ball_diameter_m) / 2.0
    cfg.CAMERAS_SIDEWAYS = bool(s.cameras_sideways)
    cfg.SIDEWAYS_ROTATE_DEG = int(s.sideways_rotate_deg)

    cfg.DATASHEET_HFOV_DEG = float(s.datasheet_hfov_deg)
    cfg.DATASHEET_VFOV_DEG = float(s.datasheet_vfov_deg)
    cfg.DATASHEET_WIDTH = int(s.datasheet_width)
    cfg.DATASHEET_HEIGHT = int(s.datasheet_height)
    plane.DEFAULT_CAM_W = max(160, int(s.capture_width))
    plane.DEFAULT_CAM_H = max(120, int(s.capture_height))
    cfg.HFOV_DEG = cfg.DATASHEET_VFOV_DEG if cfg.CAMERAS_SIDEWAYS else cfg.DATASHEET_HFOV_DEG
    cfg.VFOV_DEG = cfg.DATASHEET_HFOV_DEG if cfg.CAMERAS_SIDEWAYS else cfg.DATASHEET_VFOV_DEG
    cfg.NATIVE_WIDTH = cfg.DATASHEET_HEIGHT if cfg.CAMERAS_SIDEWAYS else cfg.DATASHEET_WIDTH
    cfg.NATIVE_HEIGHT = cfg.DATASHEET_WIDTH if cfg.CAMERAS_SIDEWAYS else cfg.DATASHEET_HEIGHT
    cfg.FOCAL_FX_SPEC = (cfg.NATIVE_WIDTH / 2.0) / math.tan(math.radians(cfg.HFOV_DEG / 2.0))
    cfg.FOCAL_FY_SPEC = (cfg.NATIVE_HEIGHT / 2.0) / math.tan(math.radians(cfg.VFOV_DEG / 2.0))
    cfg.FOCAL_PX_SPEC = cfg.FOCAL_FX_SPEC
    cfg.LOWEST_RAY_DEG = cfg.V_ANGLE_DEG - (cfg.VFOV_DEG / 2.0)

    plane.CONFIDENCE = float(s.yolo_conf)
    plane.PLANE_CROSS_M = float(s.plane_cross_m)
    plane.REPROJ_MAX_PX = float(s.reproj_max_px)
    plane.CALL_LATCH_S = float(s.call_latch_s)
    plane.POST_MARGIN_M = float(s.post_margin_m)
    plane.IDLE_YOLO_STRIDE = int(s.yolo_stride_check)

    ev.PRE_ROLL_S = float(s.pre_roll_s)
    ev.LOST_S = float(s.lost_s)
    ev.CONFIRM_ARM_S = float(s.confirm_s)
    ev.MIN_TRACK_FRAMES = int(s.min_track_frames)
    ev.MAX_BUFFER_S = float(s.max_buffer_s)
    ev.BUFFER_SCALE = float(s.buffer_scale)
    ev.DEFAULT_IMGSZ = int(s.imgsz)


_SETTINGS: AppSettings | None = None


def get_settings(path: Path | None = None, *, reload: bool = False) -> AppSettings:
    global _SETTINGS
    if _SETTINGS is None or reload:
        _SETTINGS = load_settings(path)
        apply_settings(_SETTINGS)
    return _SETTINGS


# Keys the Start Config UI may edit → (section, key)
CONFIG_UI_KEYS: tuple[tuple[str, str], ...] = (
    ("rig", "gaa_goal"),
    ("rig", "baseline_m"),
    ("rig", "behind_m"),
    ("rig", "h_angle_deg"),
    ("rig", "v_angle_deg"),
    ("rig", "ball_diameter_m"),
    ("pipeline", "live_imgsz"),
    ("pipeline", "imgsz"),
    ("pipeline", "yolo_conf"),
    ("pipeline", "show_plane"),
)


def validate_config_updates(updates: dict[tuple[str, str], Any]) -> dict[tuple[str, str], Any]:
    """Clamp / coerce UI edits. Raises ValueError on bad input."""
    out: dict[tuple[str, str], Any] = {}
    for (sec, key), raw in updates.items():
        if (sec, key) not in CONFIG_UI_KEYS:
            raise ValueError(f"Not editable from UI: [{sec}].{key}")
        if key == "gaa_goal" or key == "show_plane":
            out[(sec, key)] = bool(raw)
            continue
        try:
            num = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key}: need a number") from exc
        if key == "baseline_m":
            if not (0.2 <= num <= 12.0):
                raise ValueError("baseline_m: use 0.2 … 12 m")
            out[(sec, key)] = round(num, 4)
        elif key == "behind_m":
            if not (0.0 <= num <= 0.5):
                raise ValueError("behind_m: use 0 … 0.5 m")
            out[(sec, key)] = round(num, 4)
        elif key in ("h_angle_deg", "v_angle_deg"):
            if not (5.0 <= num <= 175.0):
                raise ValueError(f"{key}: use 5 … 175°")
            out[(sec, key)] = round(num, 2)
        elif key == "ball_diameter_m":
            if not (0.03 <= num <= 0.5):
                raise ValueError("ball_diameter_m: use 0.03 … 0.5 m")
            out[(sec, key)] = round(num, 4)
        elif key in ("live_imgsz", "imgsz"):
            iv = int(round(num))
            if iv < 160 or iv > 1280:
                raise ValueError(f"{key}: use 160 … 1280")
            out[(sec, key)] = iv
        elif key == "yolo_conf":
            if not (0.01 <= num <= 0.95):
                raise ValueError("yolo_conf: use 0.01 … 0.95")
            out[(sec, key)] = round(num, 3)
        else:
            out[(sec, key)] = num
    return out


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        # Keep a stable, readable float (avoid 1.0 → 1)
        if abs(value - round(value)) < 1e-9:
            return f"{value:.2f}" if abs(value) < 100 else str(int(round(value)))
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return text if text else "0"
    if isinstance(value, str):
        esc = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{esc}"'
    raise TypeError(f"Unsupported toml value type: {type(value)!r}")


def patch_toml_keys(
    path: Path | None,
    updates: dict[tuple[str, str], Any],
) -> Path:
    """
    Patch existing keys in hawkeye.toml in place (keeps comments / layout).

    Only replaces `key = …` lines under the named [section]. Missing keys are
    appended at the end of that section.
    """
    p = Path(path) if path else DEFAULT_TOML
    if not updates:
        return p
    if not p.is_file():
        raise FileNotFoundError(f"Config not found: {p}")

    cleaned = validate_config_updates(updates)
    text = p.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    # Track section spans: name → list of line indices belonging to it
    section_of: list[str | None] = [None] * len(lines)
    current: str | None = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]") and not stripped.startswith("[["):
            current = stripped[1:-1].strip()
            section_of[i] = None  # header itself
            continue
        section_of[i] = current

    pending = dict(cleaned)
    for i, line in enumerate(lines):
        sec = section_of[i]
        if sec is None:
            continue
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        # key = value  [# comment]
        if "=" not in stripped:
            continue
        key_part, _, rest = stripped.partition("=")
        key = key_part.strip()
        if (sec, key) not in pending:
            continue
        value = pending.pop((sec, key))
        # Preserve indentation + trailing comment
        indent = line[: len(line) - len(line.lstrip())]
        comment = ""
        # Don't treat # inside strings — our values are simple
        if "#" in rest:
            # comment only if # is outside a quoted string (ours aren't quoted floats)
            hash_i = rest.find("#")
            comment = rest[hash_i:]
            # keep leading space before #
            if not comment.startswith(" ") and hash_i > 0 and rest[hash_i - 1].isspace():
                comment = " " + comment.lstrip()
            elif not comment.startswith((" ", "\t")):
                comment = "  " + comment
        newline = "\n" if line.endswith("\n") else ""
        if line.endswith("\r\n"):
            newline = "\r\n"
        lines[i] = f"{indent}{key} = {_format_toml_value(value)}{comment}{newline}"

    # Append any keys that were missing from their section
    if pending:
        # Find last line index per section
        last_in_sec: dict[str, int] = {}
        for i, sec in enumerate(section_of):
            if sec is not None:
                last_in_sec[sec] = i
        # Group remaining by section (stable order from CONFIG_UI_KEYS)
        for sec, key in CONFIG_UI_KEYS:
            if (sec, key) not in pending:
                continue
            value = pending.pop((sec, key))
            insert_at = last_in_sec.get(sec)
            new_line = f"{key} = {_format_toml_value(value)}\n"
            if insert_at is None:
                # Section missing entirely — append section + key
                if lines and not lines[-1].endswith("\n"):
                    lines[-1] = lines[-1] + "\n"
                lines.append(f"\n[{sec}]\n")
                lines.append(new_line)
                last_in_sec[sec] = len(lines) - 1
                section_of.extend([None, sec])
            else:
                lines.insert(insert_at + 1, new_line)
                # Fix last_in_sec offsets for this and later sections
                for s2, idx in list(last_in_sec.items()):
                    if idx >= insert_at + 1:
                        last_in_sec[s2] = idx + 1
                last_in_sec[sec] = insert_at + 1

    p.write_text("".join(lines), encoding="utf-8")
    return p


def save_config_from_ui(
    updates: dict[str, Any],
    *,
    path: Path | None = None,
) -> AppSettings:
    """
    Validate UI field dict, patch hawkeye.toml, reload settings.

    ``updates`` keys are flat names: baseline_m, gaa_goal, live_imgsz, …
    """
    keyed: dict[tuple[str, str], Any] = {}
    for sec, key in CONFIG_UI_KEYS:
        if key in updates:
            keyed[(sec, key)] = updates[key]
    if not keyed:
        raise ValueError("No config fields to save")
    p = patch_toml_keys(path, keyed)
    return get_settings(p, reload=True)
