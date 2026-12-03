"""Bundled offline demo clips under samples/demo_*/."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
ENTRY = ROOT / "hawkeye.py"

# Prefer this order in pickers / default launch
_PREFERRED = ("demo_goal", "demo_goal_2", "demo_no_cross", "demo_post", "demo_wide")


@dataclass(frozen=True)
class DemoClip:
    """One stereo demo folder: samples/<name>/{left,right}.mp4."""

    name: str
    path: Path
    call: str = ""  # expected call label if known (goal / post / wide / no_cross)

    @property
    def left(self) -> Path:
        return self.path / "left.mp4"

    @property
    def right(self) -> Path:
        return self.path / "right.mp4"

    def label(self) -> str:
        tag = _call_display(self.call)
        return f"{self.name}  ({tag})" if tag else self.name


def _call_display(call: str) -> str:
    c = (call or "").strip().lower()
    if c in ("no_cross", "no_goal"):
        return "NO GOAL"
    if not c:
        return ""
    return c.upper().replace("_", " ")


_DEMO_ALIASES: dict[str, str] = {
    "no_cross": "demo_no_cross",
    "no_goal": "demo_no_cross",
}


# Back-compat aliases (first / default demo)
DEMO_DIR = SAMPLES / "demo_goal"
DEMO_LEFT = DEMO_DIR / "left.mp4"
DEMO_RIGHT = DEMO_DIR / "right.mp4"


def _read_expected_call(folder: Path) -> str:
    for name in ("expected.json", "DONE"):
        p = folder / name
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            call = str(data.get("call") or "").strip().lower()
            if call:
                return call
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    # Infer from folder name: demo_goal → goal
    stem = folder.name.lower()
    for key in ("goal", "wide", "post", "no_cross", "no_goal"):
        if key in stem:
            return key
    return ""


def list_demos() -> list[DemoClip]:
    """All valid demo_* folders with left.mp4 + right.mp4."""
    if not SAMPLES.is_dir():
        return []
    found: list[DemoClip] = []
    for d in sorted(SAMPLES.iterdir()):
        if not d.is_dir() or not d.name.startswith("demo_"):
            continue
        if not (d / "left.mp4").is_file() or not (d / "right.mp4").is_file():
            continue
        found.append(DemoClip(name=d.name, path=d, call=_read_expected_call(d)))

    def sort_key(c: DemoClip) -> tuple[int, str]:
        try:
            return (_PREFERRED.index(c.name), c.name)
        except ValueError:
            return (len(_PREFERRED), c.name)

    return sorted(found, key=sort_key)


def demo_available() -> bool:
    return bool(list_demos())


def demo_paths(name: str | None = None) -> tuple[Path, Path] | None:
    """Default demo (first) or a named one."""
    demos = list_demos()
    if not demos:
        return None
    if name:
        key = name.strip().lower()
        canon = _DEMO_ALIASES.get(key, name)
        for d in demos:
            if d.name == canon or d.name == f"demo_{canon}" or d.name == name or d.name == f"demo_{name}":
                return d.left, d.right
        return None
    return demos[0].left, demos[0].right


def get_demo(name: str | None = None) -> DemoClip | None:
    demos = list_demos()
    if not demos:
        return None
    if not name:
        return demos[0]
    key = name.strip().lower()
    canon = _DEMO_ALIASES.get(key, name)
    for d in demos:
        if d.name == canon or d.name == f"demo_{canon}" or d.name == name or d.name == f"demo_{name}":
            return d
    return None


def is_demo_session(video_left: str | None, video_right: str | None) -> bool:
    """True when this process was started on any bundled demo pair."""
    if not video_left or not video_right:
        return False
    try:
        left = Path(video_left).resolve()
        right = Path(video_right).resolve()
    except OSError:
        return False
    for d in list_demos():
        try:
            if left == d.left.resolve() and right == d.right.resolve():
                return True
        except OSError:
            continue
    return False


def spawn_demo_process(name: str | None = None) -> None:
    """
    Start a fresh Hawkeye on a bundled demo pair, then let the caller quit.

    Do not use os.execv — Qt/CUDA on Windows leaves a dead shell after replace.
    """
    demo = get_demo(name)
    if demo is None:
        raise FileNotFoundError(
            f"Demo clip missing — expected samples/demo_*/left.mp4 + right.mp4 under {SAMPLES}"
        )
    cmd = [
        sys.executable,
        str(ENTRY),
        "--video-left",
        str(demo.left),
        "--video-right",
        str(demo.right),
    ]
    print(f"  Starting demo: {demo.label()}")
    kwargs: dict = {"cwd": str(ROOT)}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE  # type: ignore[attr-defined]
    subprocess.Popen(cmd, **kwargs)
