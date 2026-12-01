"""
Pi → laptop event clip packages (TCP inbox or share fallback).

Layout (READY written last so pollers only see complete events):

  pi_events/event_YYYYMMDD_HHMMSS/
    left.mp4
    right.mp4
    meta.json
    READY

Default folder: exports/stereo/pi_events/ (or [share].pi_events_dir / HawkeyeShare).
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PI_EVENTS = PROJECT_ROOT / "exports" / "stereo" / "pi_events"

LEFT_NAME = "left.mp4"
RIGHT_NAME = "right.mp4"
META_NAME = "meta.json"
READY_NAME = "READY"
DONE_NAME = "DONE"          # laptop finished processing
FAILED_NAME = "FAILED"      # laptop failed (kept for debug)
CLAIMED_NAME = "CLAIMED"    # laptop is working on it

# Laptop presses D → creates this file; Pi only motion/REC while it exists
DETECT_ON_NAME = "DETECT_ON"
# Pi writes this so the laptop can dial the LIVE TCP stream (not video itself)
STREAM_ENDPOINT_NAME = "preview_stream.json"


def detect_is_armed(events_dir: Path) -> bool:
    return (Path(events_dir) / DETECT_ON_NAME).is_file()


def set_detect_armed(events_dir: Path, armed: bool) -> None:
    """Laptop ↔ Pi handshake: armed means Pi may motion-REC clips."""
    path = Path(events_dir) / DETECT_ON_NAME
    try:
        if armed:
            path.write_text(
                f"armed_at={time.time():.3f}\n",
                encoding="utf-8",
            )
        elif path.is_file():
            path.unlink()
    except OSError:
        pass

# Common Windows ICS share used with the Pi Ethernet setup
_SHARE_CANDIDATES = (
    Path(r"C:\HawkeyeShare\pi_events"),
    Path.home() / "HawkeyeShare" / "pi_events",
)


def _looks_like_live_share(folder: Path) -> bool:
    """True if this folder has a fresh stream endpoint or recent event packages."""
    if not folder.is_dir():
        return False
    ep = folder / STREAM_ENDPOINT_NAME
    if ep.is_file():
        try:
            if (time.time() - ep.stat().st_mtime) <= 120.0:
                return True
        except OSError:
            pass
    try:
        for child in folder.iterdir():
            if child.is_dir() and child.name.startswith("event_"):
                return True
    except OSError:
        pass
    return False


def resolve_pi_events_dir(
    explicit: Path | str | None = None,
    *,
    configured: Path | str | None = None,
) -> Path:
    """
    Pick the shared Pi→laptop folder.

    Order: CLI path → hawkeye.toml path → live HawkeyeShare → project default.
    Bare `--from-pi` used to always watch the empty project folder while the Pi
    wrote into C:\\HawkeyeShare\\pi_events — that looked like “no live feed”.
    """
    if explicit is not None and str(explicit).strip() and str(explicit) != "DEFAULT":
        return ensure_events_dir(Path(explicit))

    if configured is not None and str(configured).strip():
        return ensure_events_dir(Path(configured))

    for cand in _SHARE_CANDIDATES:
        if _looks_like_live_share(cand):
            return ensure_events_dir(cand)

    return ensure_events_dir(DEFAULT_PI_EVENTS)


@dataclass
class EventPackage:
    path: Path
    left: Path
    right: Path
    meta: dict[str, Any]

    @property
    def event_id(self) -> str:
        return self.path.name


def ensure_events_dir(root: Path | str | None = None) -> Path:
    """Create/return the shared Pi→laptop events folder."""
    folder = Path(root) if root else DEFAULT_PI_EVENTS
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PermissionError(
            f"Cannot create/write {folder}: {exc}. "
            "Mount the Windows share (bash scripts/pi_session.sh) "
            "or use a local --out path."
        ) from exc
    # Probe write access (CIFS sometimes mounts read-only for the user)
    probe = folder / ".hawkeye_write_probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        try:
            probe.unlink()
        except OSError:
            pass
    except OSError as exc:
        raise PermissionError(
            f"Cannot write {folder}: {exc}. "
            "Remount share with uid=$(id -u) or use a local --out."
        ) from exc
    return folder


def new_event_id(now: datetime | None = None) -> str:
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"event_{stamp}"


def begin_package(events_dir: Path, event_id: str | None = None) -> Path:
    """
    Create a temp work dir under events_dir/.tmp_<id>/.
    Caller writes mp4s + meta, then calls publish_package().
    """
    ensure_events_dir(events_dir)
    eid = event_id or new_event_id()
    tmp = events_dir / f".tmp_{eid}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def write_meta(tmp_dir: Path, **fields: Any) -> Path:
    payload = {
        "schema": 1,
        "created": datetime.now().isoformat(timespec="seconds"),
        **fields,
    }
    path = tmp_dir / META_NAME
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def publish_package(tmp_dir: Path, events_dir: Path) -> Path:
    """
    Mark READY and atomically rename .tmp_<id> → <id>.
    Returns the final event directory.
    """
    eid = tmp_dir.name
    if eid.startswith(".tmp_"):
        eid = eid[len(".tmp_"):]
    final = events_dir / eid
    if final.exists():
        shutil.rmtree(final, ignore_errors=True)
    (tmp_dir / READY_NAME).write_text(
        datetime.now().isoformat(timespec="seconds"), encoding="utf-8",
    )
    # Same-filesystem rename is atomic on Linux/Windows NTFS shares when local.
    tmp_dir.rename(final)
    return final


def _load_meta(event_dir: Path) -> dict[str, Any]:
    meta_path = event_dir / META_NAME
    if not meta_path.is_file():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


CLAIMED_STALE_S = 15 * 60  # reclaim packages stuck mid-process


def _claimed_is_stale(event_dir: Path, *, max_age_s: float = CLAIMED_STALE_S) -> bool:
    claimed = event_dir / CLAIMED_NAME
    if not claimed.is_file():
        return False
    try:
        age = time.time() - claimed.stat().st_mtime
    except OSError:
        return True
    return age >= max_age_s


def is_ready(event_dir: Path) -> bool:
    if not event_dir.is_dir():
        return False
    if event_dir.name.startswith("."):
        return False
    if not (event_dir / READY_NAME).is_file():
        return False
    if (event_dir / DONE_NAME).is_file() or (event_dir / FAILED_NAME).is_file():
        return False
    if (event_dir / CLAIMED_NAME).is_file() and not _claimed_is_stale(event_dir):
        return False
    left = event_dir / LEFT_NAME
    right = event_dir / RIGHT_NAME
    return left.is_file() and right.is_file() and left.stat().st_size > 0 and right.stat().st_size > 0


def list_ready(
    events_dir: Path,
    *,
    min_mtime: float | None = None,
) -> list[Path]:
    ensure_events_dir(events_dir)
    ready = [p for p in events_dir.iterdir() if is_ready(p)]
    if min_mtime is not None:
        filtered: list[Path] = []
        for p in ready:
            try:
                ready_t = (p / READY_NAME).stat().st_mtime
            except OSError:
                continue
            if ready_t >= min_mtime:
                filtered.append(p)
        ready = filtered
    return sorted(ready, key=lambda p: p.name)


def count_ready(
    events_dir: Path,
    *,
    min_mtime: float | None = None,
) -> int:
    """How many complete clips are waiting for the laptop (not yet claimed)."""
    return len(list_ready(events_dir, min_mtime=min_mtime))


def skip_ready_before(events_dir: Path, cutoff_t: float) -> int:
    """
    Mark older READY clips as DONE so Enter doesn't drain a backlog.
    Returns how many were skipped.
    """
    n = 0
    for p in list_ready(events_dir):
        try:
            ready_t = (p / READY_NAME).stat().st_mtime
        except OSError:
            continue
        if ready_t < cutoff_t:
            mark_done(p, call="skipped", message="older than this laptop session")
            n += 1
    return n


def claim_package(event_dir: Path) -> EventPackage | None:
    """Mark CLAIMED so another laptop process won't double-take."""
    if not is_ready(event_dir):
        return None
    try:
        (event_dir / CLAIMED_NAME).write_text(
            datetime.now().isoformat(timespec="seconds"), encoding="utf-8",
        )
    except OSError:
        return None
    return EventPackage(
        path=event_dir,
        left=event_dir / LEFT_NAME,
        right=event_dir / RIGHT_NAME,
        meta=_load_meta(event_dir),
    )


def mark_done(event_dir: Path, *, call: str = "", message: str = "") -> None:
    payload = {
        "done_at": datetime.now().isoformat(timespec="seconds"),
        "call": call,
        "message": message,
    }
    (event_dir / DONE_NAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    claimed = event_dir / CLAIMED_NAME
    if claimed.exists():
        try:
            claimed.unlink()
        except OSError:
            pass


def mark_failed(event_dir: Path, message: str) -> None:
    (event_dir / FAILED_NAME).write_text(
        json.dumps(
            {
                "failed_at": datetime.now().isoformat(timespec="seconds"),
                "message": message,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    claimed = event_dir / CLAIMED_NAME
    if claimed.exists():
        try:
            claimed.unlink()
        except OSError:
            pass


def poll_next(
    events_dir: Path,
    *,
    settle_s: float = 0.05,
    min_mtime: float | None = None,
) -> EventPackage | None:
    """
    Return the oldest ready package (claimed), or None.
    Brief settle wait avoids racing a half-published rename on slow shares.
    min_mtime: ignore READY files older than this (unix time).

    Callers should throttle this — list_ready walks every event folder on the share.
    """
    ready = list_ready(events_dir, min_mtime=min_mtime)
    if not ready:
        return None
    if settle_s > 0:
        time.sleep(settle_s)
        if not is_ready(ready[0]):
            return None
    return claim_package(ready[0])
