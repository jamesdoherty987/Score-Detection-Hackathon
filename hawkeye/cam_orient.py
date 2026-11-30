"""
Per-camera rotate / flip (left and right independently).

Saved to exports/stereo/cam_orient.json and, when present, the Windows share
so the Pi edge can match LIVE orientation.

Cycle with UI buttons or keys [ / ] (left) and ; / ' (right) — see from_pi.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hawkeye import stereo_config as cfg
from hawkeye.stereo_plane_calib import normalize_orient, orient_frame

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = PROJECT_ROOT / "exports" / "stereo" / "cam_orient.json"
SHARE_PATH = Path(r"C:\HawkeyeShare\cam_orient.json")
PI_SHARE_PATH = Path("/mnt/share/cam_orient.json")

# Useful mounts for sideways goal cams (rotate then optional upside-down)
_CYCLE: list[tuple[int, bool]] = [
    (90, False),
    (90, True),
    (270, False),
    (270, True),
    (0, False),
    (0, True),
]


@dataclass
class SideOrient:
    rotate_deg: int = 90
    flip_ud: bool = False

    def normalized(self) -> SideOrient:
        rd, fu = normalize_orient(self.rotate_deg, self.flip_ud)
        return SideOrient(rotate_deg=rd, flip_ud=fu)

    def label(self) -> str:
        s = self.normalized()
        if s.rotate_deg == 0:
            base = "rot0"
        elif s.rotate_deg == 270:
            base = "rot270"
        else:
            base = f"rot{s.rotate_deg}"
        return f"{base}{' flip' if s.flip_ud else ''}"

    def to_dict(self) -> dict:
        s = self.normalized()
        return {"rotate_deg": int(s.rotate_deg), "flip_ud": bool(s.flip_ud)}

    @classmethod
    def from_dict(cls, data: dict | None, *, fallback: SideOrient | None = None) -> SideOrient:
        fb = fallback or SideOrient(
            rotate_deg=int(cfg.SIDEWAYS_ROTATE_DEG),
            flip_ud=bool(cfg.FLIP_UD),
        )
        if not data:
            return fb.normalized()
        return SideOrient(
            rotate_deg=int(data.get("rotate_deg", fb.rotate_deg)),
            flip_ud=bool(data.get("flip_ud", fb.flip_ud)),
        ).normalized()


@dataclass
class CamOrient:
    left: SideOrient
    right: SideOrient
    path: Path | None = None
    mtime: float = 0.0

    def get(self, side: str) -> SideOrient:
        s = side.strip().lower()
        if s in ("l", "left"):
            return self.left
        return self.right

    def label(self) -> str:
        return f"L[{self.left.label()}]  R[{self.right.label()}]"

    def to_dict(self) -> dict:
        return {
            "schema": 1,
            "note": "Per-camera orient. Cycle from the laptop UI (L ⟳ / R ⟳).",
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
        }


_STORE: CamOrient | None = None
_LAST_LOAD_CHECK = 0.0


def _default_orient() -> CamOrient:
    side = SideOrient(
        rotate_deg=int(cfg.SIDEWAYS_ROTATE_DEG),
        flip_ud=bool(cfg.FLIP_UD),
    ).normalized()
    return CamOrient(left=SideOrient(**side.to_dict()), right=SideOrient(**side.to_dict()))


def default_paths() -> list[Path]:
    return [
        DEFAULT_PATH,
        SHARE_PATH,
        PI_SHARE_PATH,
        Path(r"C:\HawkeyeShare\exports\stereo\cam_orient.json"),
        Path("/mnt/share/exports/stereo/cam_orient.json"),
    ]


def orient_from_clip_meta(meta_path: Path | str | None) -> CamOrient | None:
    """
    Build CamOrient from an edge/event meta.json (rotate_left_deg / flip_*).

    Offline --video-* clips are raw UVC frames; meta records the orient used
    at capture. Returns None when meta is missing or has no rotate fields.
    """
    if meta_path is None:
        return None
    p = Path(meta_path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not any(
        k in data
        for k in (
            "rotate_left_deg", "rotate_right_deg", "rotate_deg",
            "flip_left", "flip_right", "flip_ud",
        )
    ):
        return None
    rot = int(data.get("rotate_deg", cfg.SIDEWAYS_ROTATE_DEG))
    flip = bool(data.get("flip_ud", cfg.FLIP_UD))
    left = SideOrient(
        rotate_deg=int(data.get("rotate_left_deg", rot)),
        flip_ud=bool(data.get("flip_left", flip)),
    ).normalized()
    right = SideOrient(
        rotate_deg=int(data.get("rotate_right_deg", rot)),
        flip_ud=bool(data.get("flip_right", flip)),
    ).normalized()
    return CamOrient(left=left, right=right, path=p)


def load_cam_orient(
    path: Path | str | None = None,
    *,
    reload: bool = False,
) -> CamOrient:
    """Load per-cam orient (cached). Missing file → stereo_config defaults."""
    global _STORE, _LAST_LOAD_CHECK
    now = time.time()
    if _STORE is not None and not reload and path is None:
        # Cheap mtime poll so Pi picks up laptop UI changes
        if now - _LAST_LOAD_CHECK < 0.8:
            return _STORE
        _LAST_LOAD_CHECK = now
        p = _STORE.path
        if p is not None and p.is_file():
            try:
                mt = p.stat().st_mtime
            except OSError:
                mt = _STORE.mtime
            if mt <= _STORE.mtime + 1e-6:
                return _STORE
            reload = True
        else:
            return _STORE

    store = _default_orient()
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    candidates.extend(default_paths())

    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            mt = p.stat().st_mtime
        except (OSError, json.JSONDecodeError):
            continue
        store = CamOrient(
            left=SideOrient.from_dict(data.get("left"), fallback=store.left),
            right=SideOrient.from_dict(data.get("right"), fallback=store.right),
            path=p,
            mtime=mt,
        )
        break

    _STORE = store
    _LAST_LOAD_CHECK = now
    return store


def save_cam_orient(orient: CamOrient, path: Path | str | None = None) -> Path:
    """Write cam_orient.json (project + share copy when available)."""
    global _STORE, _LAST_LOAD_CHECK
    out = Path(path) if path is not None else DEFAULT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = orient.to_dict()
    text = json.dumps(payload, indent=2)
    out.write_text(text, encoding="utf-8")
    orient.path = out
    try:
        orient.mtime = out.stat().st_mtime
    except OSError:
        orient.mtime = time.time()

    for extra in (SHARE_PATH, PI_SHARE_PATH):
        try:
            if extra == out:
                continue
            if extra.parent.is_dir() or extra == SHARE_PATH:
                if extra == SHARE_PATH:
                    extra.parent.mkdir(parents=True, exist_ok=True)
                if extra.parent.is_dir():
                    extra.write_text(text, encoding="utf-8")
        except OSError:
            pass

    _STORE = orient
    _LAST_LOAD_CHECK = time.time()
    return out


def orient_side(
    frame: np.ndarray,
    side: str,
    orient: CamOrient | None = None,
) -> np.ndarray:
    """Apply that camera's rotate + flip."""
    o = orient if orient is not None else load_cam_orient()
    s = o.get(side)
    return orient_frame(frame, s.rotate_deg, s.flip_ud)


def cycle_side(orient: CamOrient, side: str) -> CamOrient:
    """Advance L or R to the next rotate/flip combo and return updated orient."""
    cur = orient.get(side).normalized()
    cur_t = (cur.rotate_deg, cur.flip_ud)
    try:
        idx = _CYCLE.index(cur_t)
    except ValueError:
        idx = -1
    nxt = _CYCLE[(idx + 1) % len(_CYCLE)]
    new_side = SideOrient(rotate_deg=nxt[0], flip_ud=nxt[1])
    if side.strip().lower() in ("l", "left"):
        return CamOrient(left=new_side, right=orient.right, path=orient.path, mtime=orient.mtime)
    return CamOrient(left=orient.left, right=new_side, path=orient.path, mtime=orient.mtime)


def cycle_and_save(side: str, base: CamOrient | None = None) -> CamOrient:
    """
    Advance one camera and save.

    Pass ``base`` to cycle from the on-screen orient (clip meta / live memory).
    Without it, reloads from cam_orient.json.
    """
    cur = base if base is not None else load_cam_orient(reload=True)
    return save_cam_orient(cycle_side(cur, side))


def cycle_both_matched_and_save(base: CamOrient | None = None) -> CamOrient:
    """
    Advance left one step and copy that orient onto right.

    Legacy O key = both cams together (not two independent cycles).
    """
    cur = base if base is not None else load_cam_orient(reload=True)
    o = cycle_side(cur, "left")
    matched = CamOrient(
        left=o.left,
        right=SideOrient(rotate_deg=o.left.rotate_deg, flip_ud=o.left.flip_ud),
        path=o.path,
        mtime=o.mtime,
    )
    return save_cam_orient(matched)
