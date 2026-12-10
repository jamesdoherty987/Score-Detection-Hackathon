"""
Hawkeye UI helpers — paint, call copy, Align coach, replay chrome, dock text.

Qt owns the main shell; these are OpenCV overlays for camera frames + Call.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ── Palette (BGR) ────────────────────────────────────────────────────────────
BG = (18, 18, 20)
BG_ELEV = (28, 28, 32)
BG_SOFT = (36, 36, 42)
LINE = (52, 54, 60)
TEXT = (242, 242, 245)
MUTED = (150, 154, 162)
FAINT = (100, 104, 112)
ACCENT = (210, 170, 70)       # soft steel-blue — brand / setup
PLAY = (130, 210, 140)        # mint — live
REPLAY = (200, 160, 90)       # cool — replay
OK = (120, 200, 140)
WARN = (80, 170, 240)
BAD = (70, 70, 240)
GOAL = (90, 220, 130)
WIDE = (70, 70, 240)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _fill_round(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    radius: int = 10,
    alpha: float = 0.92,
) -> None:
    """Alpha panel — blends only the ROI (full-frame copy was a major FPS hit)."""
    h, w = img.shape[:2]
    x1, y1 = _clamp(x1, 0, w - 1), _clamp(y1, 0, h - 1)
    x2, y2 = _clamp(x2, 0, w - 1), _clamp(y2, 0, h - 1)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2 + 1, x1:x2 + 1]
    overlay = roi.copy()
    rh, rw = overlay.shape[:2]
    r = max(1, min(radius, rw // 2, rh // 2))
    # Local coords inside ROI
    cv2.rectangle(overlay, (r, 0), (rw - 1 - r, rh - 1), color, -1)
    cv2.rectangle(overlay, (0, r), (rw - 1, rh - 1 - r), color, -1)
    for cx, cy in ((r, r), (rw - 1 - r, r), (r, rh - 1 - r), (rw - 1 - r, rh - 1 - r)):
        cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


# OpenCV Hershey fonts are ASCII-only — Unicode shows up as "???"
_ASCII_MAP = str.maketrans({
    "\u2014": "-",   # —
    "\u2013": "-",   # –
    "\u00b7": "-",   # ·
    "\u2022": "-",   # •
    "\u2026": "...", # …
    "\u2192": "->",  # →
    "\u2190": "<-",  # ←
    "\u2713": "OK",  # ✓
    "\u2717": "X",   # ✗
    "\u2605": "*",   # ★
    "\u25c6": "*",   # ◆
    "\u201c": '"',   # “
    "\u201d": '"',   # ”
    "\u2018": "'",   # ‘
    "\u2019": "'",   # ’
    "\u2248": "~",   # ≈
})


def _ascii(s: str) -> str:
    t = str(s).translate(_ASCII_MAP)
    return t.encode("ascii", "replace").decode("ascii")


def _text(
    img: np.ndarray,
    s: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thick: int = 1,
) -> None:
    cv2.putText(
        img, _ascii(s), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA,
    )


def _text_size(s: str, scale: float, thick: int = 1) -> tuple[int, int]:
    (tw, th), _ = cv2.getTextSize(
        _ascii(s), cv2.FONT_HERSHEY_SIMPLEX, scale, thick,
    )
    return tw, th


def paint_ball_det(
    img: np.ndarray,
    det,
    color: tuple[int, int, int] = (0, 255, 255),
) -> None:
    """Draw YOLO ball box + centre (xyxy midpoint — same as trail)."""
    if det is None or img is None:
        return
    try:
        x1, y1, x2, y2 = map(int, det[3])
        cx = int(round(0.5 * (float(det[3][0]) + float(det[3][2]))))
        cy = int(round(0.5 * (float(det[3][1]) + float(det[3][3]))))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.circle(img, (cx, cy), 5, color, -1)
        conf = float(det[2])
        _text(img, f"ball {conf:.2f}", (x1, max(18, y1 - 6)), 0.45, color, 1)
    except (TypeError, ValueError, IndexError):
        return


def _catmull_rom_polyline(
    pts: list[tuple[int, int]],
    *,
    samples_per_seg: int = 6,
) -> list[tuple[int, int]]:
    """
    Smooth polyline through the samples (centripetal Catmull-Rom).

    Passes through every control point (ball centres). Centripetal
    parametrization reduces overshoot vs uniform Catmull-Rom.
    """
    if len(pts) < 3:
        return pts
    pts_f = [(float(x), float(y)) for x, y in pts]
    n = len(pts_f)

    def _tj(ti: float, a: tuple[float, float], b: tuple[float, float]) -> float:
        dx, dy = b[0] - a[0], b[1] - a[1]
        return ti + (dx * dx + dy * dy) ** 0.25  # alpha = 0.5

    def _lerp(pa, pb, ta, tb, tt):
        if abs(tb - ta) < 1e-9:
            return pa
        u = (tt - ta) / (tb - ta)
        return (pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u)

    out: list[tuple[int, int]] = []
    for i in range(n - 1):
        p0 = pts_f[i - 1] if i > 0 else pts_f[i]
        p1 = pts_f[i]
        p2 = pts_f[i + 1]
        p3 = pts_f[i + 2] if i + 2 < n else pts_f[i + 1]
        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)
        if abs(t2 - t1) < 1e-6:
            out.append((int(round(p1[0])), int(round(p1[1]))))
            continue
        steps = samples_per_seg if i < n - 2 else samples_per_seg + 1
        for s in range(steps):
            t = t1 + (t2 - t1) * (s / float(samples_per_seg))
            a1 = _lerp(p0, p1, t0, t1, t)
            a2 = _lerp(p1, p2, t1, t2, t)
            a3 = _lerp(p2, p3, t2, t3, t)
            b1 = _lerp(a1, a2, t0, t2, t)
            b2 = _lerp(a2, a3, t1, t3, t)
            c = _lerp(b1, b2, t1, t2, t)
            out.append((int(round(c[0])), int(round(c[1]))))
    return out if out else pts


def paint_triangulation_trail(
    img: np.ndarray,
    frame_uvs: list | None,
    frame_i: int,
    *,
    crossing_uv: tuple[float, float] | None = None,
    color: tuple[int, int, int] = (0, 220, 255),
    crossing_color: tuple[int, int, int] = (0, 255, 80),
) -> None:
    """
    Draw the ball path up to this replay frame.

    UVs are decide-time yellow-box centres. Smooth curve still passes through
    each centre; current-frame dot stays on the exact ball centre.
    """
    if img is None:
        return
    pts: list[tuple[int, int]] = []
    if frame_uvs:
        end = min(max(0, int(frame_i) + 1), len(frame_uvs))
        for uv in frame_uvs[:end]:
            if uv is None:
                continue
            try:
                pts.append((int(round(uv[0])), int(round(uv[1]))))
            except (TypeError, ValueError, IndexError):
                continue
    if len(pts) >= 2:
        # Break on huge jumps so a bad sample doesn't draw a reverse slash
        seg: list[tuple[int, int]] = [pts[0]]
        for p in pts[1:]:
            if abs(p[0] - seg[-1][0]) + abs(p[1] - seg[-1][1]) > 420:
                smooth = _catmull_rom_polyline(seg)
                if len(smooth) >= 2:
                    arr = np.array(smooth, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(img, [arr], False, color, 2, cv2.LINE_AA)
                seg = [p]
            else:
                seg.append(p)
        smooth = _catmull_rom_polyline(seg)
        if len(smooth) >= 2:
            arr = np.array(smooth, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [arr], False, color, 2, cv2.LINE_AA)
    for p in pts[-8:]:
        cv2.circle(img, p, 3, color, -1, cv2.LINE_AA)
    # Current frame centre — exact ball centre (trail endpoint)
    if pts:
        cv2.circle(img, pts[-1], 5, color, -1, cv2.LINE_AA)
    if crossing_uv is not None:
        try:
            cx, cy = int(round(crossing_uv[0])), int(round(crossing_uv[1]))
            cv2.drawMarker(
                img, (cx, cy), crossing_color,
                markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2,
                line_type=cv2.LINE_AA,
            )
            cv2.circle(img, (cx, cy), 8, crossing_color, 2, cv2.LINE_AA)
        except (TypeError, ValueError, IndexError):
            return


@dataclass(frozen=True)
class CallCopy:
    """Plain-language decision text for operators (not engineers)."""

    title: str
    meaning: str
    next_step: str
    color: tuple[int, int, int]
    short: str = ""  # compact dock / chip label


def explain_call(
    banner: str | None,
    *,
    call_value: str | None = None,
    tech_note: str = "",
) -> CallCopy:
    """
    Turn GOAL / WIDE / NO 3D / … into a headline + what it means + what to do.

    Prefer the decide `banner` string; `call_value` is a fallback (e.g. event_call.value).
    """
    raw = (banner or call_value or "").strip().upper().replace("_", " ")
    note = (tech_note or "").strip()

    if raw in ("GOAL",):
        return CallCopy(
            title="GOAL",
            meaning="Ball centre crossed the goal plane between the posts.",
            next_step="Call stands. Press Enter to close, or I to watch again.",
            color=GOAL,
            short="GOAL",
        )
    if raw in ("WIDE",):
        return CallCopy(
            title="WIDE",
            meaning="Ball centre crossed the goal plane outside the posts.",
            next_step="Missed left or right of the uprights. Enter closes Call.",
            color=WIDE,
            short="WIDE",
        )
    if raw in ("ON POST", "POST"):
        return CallCopy(
            title="ON POST",
            meaning="Ball centre hit an upright at the goal plane.",
            next_step="Borderline hit. Enter closes Call, I replays.",
            color=ACCENT,
            short="ON POST",
        )
    if raw in ("TOO SHORT", "SHORT"):
        return CallCopy(
            title="TOO SHORT",
            meaning="The clip was too brief to make a fair call.",
            next_step="Wait for a longer shot, or arm detect again with D.",
            color=WARN,
            short="TOO SHORT",
        )
    if raw in ("NO 3D", "NO DEPTH", "NODEPTH"):
        return CallCopy(
            title="NO DEPTH",
            meaning=(
                "Ball was never locked in BOTH cameras at once, "
                "so depth could not be measured. This is not a stereo crash."
            ),
            next_step=(
                "Press A to re-line posts if yellow looks off. "
                "Check lighting and that the ball is visible left+right."
            ),
            color=WARN,
            short="NO DEPTH",
        )
    if raw in ("NO GOAL", "NO_GOAL", "NO CROSS", "NO_CROSS", "NONE"):
        return CallCopy(
            title="NO GOAL",
            meaning=(
                "Ball was tracked in 3D but never crossed the goal plane "
                "(stayed short or stayed field-side)."
            ),
            next_step="Not a goal/wide. Enter closes Call, I replays the clip.",
            color=WARN,
            short="NO GOAL",
        )

    # Unknown / custom banner — still explain something useful
    title = raw or "NO CALL"
    meaning = note or "Hawkeye could not classify this clip."
    return CallCopy(
        title=title,
        meaning=meaning,
        next_step="Enter closes Call. Press A to re-Align if posts look off.",
        color=WARN,
        short=title[:16] or "NO CALL",
    )


def call_popup_lines(copy: CallCopy, *, eta_s: float | None = None) -> list[str]:
    """Extra lines under the decision title for draw_decision_popup."""
    lines = [copy.meaning, copy.next_step]
    if eta_s is not None and eta_s > 0:
        lines.append(f"Closes automatically in {eta_s:.1f}s")
    return lines


@dataclass(frozen=True)
class CalibStep:
    """One guided click in the Align wizard."""

    index: int
    side: str
    point: str
    title: str
    detail: str
    done: bool
    post: str = "far"  # "far" | "near" | ""


def get_calib_step(
    far_l: int,
    far_r: int,
    snap_l: bool,
    snap_r: bool,
    near_l: int = 0,
    near_r: int = 0,
    plane_ready: bool | None = None,
) -> CalibStep:
    """
    Both-post Align wizard (8 clicks) then READY.

    Per camera, then the other camera:
      1–2  LEFT  far  BOTTOM → TOP
      3–4  LEFT  near BOTTOM → TOP
      5–6  RIGHT far  BOTTOM → TOP
      7–8  RIGHT near BOTTOM → TOP

    plane_ready: when set, overrides snap_l/snap_r for the done state.
    """
    ready = (
        bool(plane_ready)
        if plane_ready is not None
        else bool(snap_l and snap_r and far_l >= 2 and far_r >= 2 and near_l >= 2 and near_r >= 2)
    )
    # —— LEFT camera: far then near ——
    if far_l < 1:
        return CalibStep(
            0, "L", "BOTTOM",
            "LEFT · 1/4 — FAR post BOTTOM",
            "Checklist: FAR post → NEAR post → Enter when yellow matches wood",
            False, "far",
        )
    if far_l < 2:
        return CalibStep(
            1, "L", "TOP",
            "LEFT · 2/4 — FAR post TOP",
            "Same far upright — higher on the screen",
            False, "far",
        )
    if near_l < 1:
        return CalibStep(
            2, "L", "BOTTOM",
            "LEFT · 3/4 — NEAR post (bar end)",
            "Tiny mark at the TOP of the frame — often almost a dot on the near upright",
            False, "near",
        )
    if near_l < 2:
        return CalibStep(
            3, "L", "TOP",
            "LEFT · 4/4 — NEAR post (sky end)",
            "Second point on that tiny near upright (may be only a few pixels away)",
            False, "near",
        )
    # —— RIGHT camera: far then near ——
    if far_r < 1:
        return CalibStep(
            4, "R", "BOTTOM",
            "RIGHT · 1/4 — FAR post BOTTOM",
            "Same far post as on the left — lower on the screen",
            False, "far",
        )
    if far_r < 2:
        return CalibStep(
            5, "R", "TOP",
            "RIGHT · 2/4 — FAR post TOP",
            "Same far upright — higher on the screen",
            False, "far",
        )
    if near_r < 1:
        return CalibStep(
            6, "R", "BOTTOM",
            "RIGHT · 3/4 — NEAR post (bar end)",
            "Tiny mark at the TOP of the frame — often almost a dot on the near upright",
            False, "near",
        )
    if near_r < 2:
        return CalibStep(
            7, "R", "TOP",
            "RIGHT · 4/4 — NEAR post (sky end)",
            "Last mark on that tiny near upright — then the plane locks",
            False, "near",
        )
    # All eight clicks present
    if ready:
        return CalibStep(
            8, "", "",
            "Looks good? Press Enter to finish",
            "FAR → NEAR done · yellow should match wood · Enter → Watch (cams behind goal)",
            True, "",
        )
    return CalibStep(
        8, "", "",
        "Lock failed — fix marks, then retry",
        "Far and near must be two different posts · Z undoes · C restarts · Enter retries",
        False, "",
    )


def _draw_post_guide(
    img: np.ndarray,
    point: str,
    pulse: float,
    *,
    post: str = "far",
) -> None:
    """Small upright silhouette so the operator knows where to click.

    Far post sits mid/lower in frame (bottom→up). Near post sits at the top
    of frame (bar end lower on screen, sky end at the top edge).
    """
    h, w = img.shape[:2]
    if post == "near":
        x = int(w * 0.12)
        y_top = int(h * 0.08)   # sky end — top of image
        y_bot = int(h * 0.42)   # toward bar — lower on the near upright
        labels = ("BAR", "SKY")
    else:
        x = int(w * 0.88)
        y_top = int(h * 0.28)
        y_bot = int(h * 0.72)
        labels = ("BOT", "TOP")
    col = ACCENT
    cv2.line(img, (x, y_top), (x, y_bot), col, 2, cv2.LINE_AA)
    for yy, name, active in (
        (y_bot, labels[0], point == "BOTTOM"),
        (y_top, labels[1], point == "TOP"),
    ):
        r = int((8 if active else 5) + (2 * pulse if active else 0))
        fill = col if active else BG_SOFT
        cv2.circle(img, (x, yy), r, fill, -1, cv2.LINE_AA)
        cv2.circle(img, (x, yy), r, col, 1, cv2.LINE_AA)
        tw, _ = _text_size(name, 0.28, 1)
        _text(img, name, (x - tw // 2, yy - r - 4), 0.28, col if active else MUTED, 1)


def draw_toast(img: np.ndarray, toast: str, now: float = 0.0) -> None:
    """Centered bottom toast — works on any single panel or full frame."""
    if not toast:
        return
    h, w = img.shape[:2]
    shown = toast
    while shown and _text_size(shown, 0.36, 1)[0] > w - 40:
        shown = shown[:-1]
    if shown != toast and len(shown) > 3:
        shown = shown[:-3] + "..."
    tw, th = _text_size(shown, 0.36, 1)
    x0 = (w - tw) // 2 - 10
    y0 = h - 36
    _fill_round(img, x0, y0, x0 + tw + 20, y0 + th + 12, BG, 6, 0.88)
    cv2.rectangle(img, (x0, y0), (x0 + tw + 20, y0 + th + 12), WARN, 1, cv2.LINE_AA)
    _text(img, shown, (x0 + 10, y0 + th + 6), 0.36, WARN, 1)


def draw_calib_coach(
    img_l: np.ndarray,
    img_r: np.ndarray,
    step: CalibStep,
    now: float,
    toast: str = "",
) -> None:
    """Per-camera Align cues only (dim / border / click target)."""
    pulse = 0.55 + 0.45 * abs((now * 2.0) % 2.0 - 1.0)

    def _dim(img: np.ndarray, amount: float = 0.55) -> None:
        overlay = np.zeros_like(img)
        cv2.addWeighted(overlay, amount, img, 1.0 - amount, 0, img)

    def _active_border(img: np.ndarray, color: tuple[int, int, int]) -> None:
        hh, ww = img.shape[:2]
        cv2.rectangle(img, (1, 1), (ww - 2, hh - 2), color, 3, cv2.LINE_AA)

    def _idle_badge(img: np.ndarray, label: str) -> None:
        hh, ww = img.shape[:2]
        tw, th = _text_size(label, 0.34, 1)
        x0 = (ww - tw) // 2 - 8
        y0 = max(16, hh // 2 - 8)
        _fill_round(img, x0, y0, x0 + tw + 16, y0 + th + 10, BG, 6, 0.72)
        _text(img, label, (x0 + 8, y0 + th + 4), 0.34, FAINT, 1)

    def _click_target(img: np.ndarray) -> None:
        hh, ww = img.shape[:2]
        post = step.post or "far"
        _draw_post_guide(img, step.point, pulse, post=post)
        if post == "near":
            # Near upright lives in the top of the frame
            tx = int(ww * 0.18)
            if step.point == "BOTTOM":
                ty = int(hh * 0.38)  # toward bar
                tip = "bar end"
            elif step.point == "TOP":
                ty = int(hh * 0.10)  # toward sky
                tip = "sky end"
            else:
                return
        else:
            tx = int(ww * 0.82)
            if step.point == "BOTTOM":
                ty = int(hh * 0.72)
                tip = "bottom"
            elif step.point == "TOP":
                ty = int(hh * 0.30)
                tip = "top"
            else:
                return
        r = int(18 + 5 * pulse)
        cv2.circle(img, (tx, ty), r, ACCENT, 2, cv2.LINE_AA)
        cv2.drawMarker(img, (tx, ty), ACCENT, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        tw, _ = _text_size(tip, 0.32, 1)
        _fill_round(
            img, tx - tw // 2 - 6, ty + r + 4, tx + tw // 2 + 6, ty + r + 18, BG, 5, 0.75,
        )
        _text(img, tip, (tx - tw // 2, ty + r + 14), 0.32, ACCENT, 1)

    def _side_chip(img: np.ndarray, label: str, color: tuple[int, int, int]) -> None:
        hh, ww = img.shape[:2]
        tw, th = _text_size(label, 0.32, 1)
        x0, y0 = 8, max(8, hh - th - 16)
        _fill_round(img, x0, y0, x0 + tw + 12, y0 + th + 8, BG, 5, 0.78)
        cv2.rectangle(
            img, (x0, y0), (x0 + tw + 12, y0 + th + 8), color, 1, cv2.LINE_AA,
        )
        _text(img, label, (x0 + 6, y0 + th + 4), 0.32, color, 1)

    post_tag = (step.post or "far").upper()
    if step.done:
        _active_border(img_l, OK)
        _active_border(img_r, OK)
        _side_chip(img_l, "LOCKED - drag or Enter", OK)
        _side_chip(img_r, "LOCKED - drag or Enter", OK)
    elif step.side == "L":
        _dim(img_r, 0.58)
        _idle_badge(img_r, "RIGHT waiting")
        _active_border(img_l, ACCENT)
        _click_target(img_l)
        _side_chip(img_l, f"LEFT · {post_tag} — click here", ACCENT)
    elif step.side == "R":
        _dim(img_l, 0.58)
        _idle_badge(img_l, "LEFT done")
        _active_border(img_r, ACCENT)
        _click_target(img_r)
        _side_chip(img_r, f"RIGHT · {post_tag} — click here", ACCENT)

    if toast:
        draw_toast(img_l, toast)
        draw_toast(img_r, toast)


def draw_call_banner(
    img: np.ndarray,
    call: str,
    banner: str,
    color: tuple[int, int, int],
    *,
    subtitle: str = "",
) -> None:
    if not banner:
        return
    h, w = img.shape[:2]
    copy = explain_call(banner, call_value=call)
    label = copy.short or banner.upper()
    sub = (subtitle or copy.meaning).strip()
    if len(sub) > 52:
        sub = sub[:49] + "..."
    tw, th = _text_size(label, 0.70, 2)
    tw2, th2 = _text_size(sub, 0.32, 1) if sub else (0, 0)
    pw = min(w - 24, max(tw, tw2) + 28)
    ph = th + (th2 + 8 if sub else 0) + 16
    x0 = (w - pw) // 2
    y0 = 48
    _fill_round(img, x0, y0, x0 + pw, y0 + ph, BG, 8, 0.80)
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), color, 2, cv2.LINE_AA)
    _text(img, label, (x0 + (pw - tw) // 2, y0 + th + 8), 0.70, color, 2)
    if sub:
        _text(img, sub, (x0 + (pw - tw2) // 2, y0 + ph - 8), 0.32, MUTED, 1)


def draw_live_badge(
    img: np.ndarray,
    text: str,
    color: tuple[int, int, int] = PLAY,
    *,
    pulse: float = 1.0,
) -> None:
    """Top-left LIVE / status pill — readable over camera preview."""
    if not text:
        return
    # Keep badge short so it doesn't cover the feed
    shown = text
    while shown and _text_size(shown, 0.36, 1)[0] > img.shape[1] - 40:
        shown = shown[:-1]
    if shown != text and len(shown) > 3:
        shown = shown[:-3] + "..."
    tw, th = _text_size(shown, 0.36, 1)
    x0, y0 = 8, 8
    _fill_round(img, x0, y0, x0 + tw + 24, y0 + th + 12, BG, 8, 0.78)
    cv2.rectangle(
        img, (x0, y0), (x0 + tw + 24, y0 + th + 12), color, 1, cv2.LINE_AA,
    )
    r = int(3 + 1.5 * pulse)
    cv2.circle(img, (x0 + 10, y0 + (th + 12) // 2), r, color, -1, cv2.LINE_AA)
    _text(img, shown, (x0 + 18, y0 + th + 6), 0.36, TEXT, 1)


def draw_queue_badge(
    img: np.ndarray,
    waiting: int,
    *,
    pulse: float = 1.0,
) -> None:
    """Top-right queue chip when clips are waiting behind the current one."""
    n = int(waiting)
    if n <= 0 or img is None or img.size == 0:
        return
    if n == 1:
        text = "1 MORE IN QUEUE"
    else:
        text = f"QUEUE · {n} WAITING"
    tw, th = _text_size(text, 0.42, 1)
    h, w = img.shape[:2]
    pad_x, pad_y = 16, 12
    box_w, box_h = tw + pad_x * 2, th + pad_y * 2
    x0 = max(8, w - box_w - 10)
    y0 = 10
    _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG_ELEV, 8, 0.92)
    border = tuple(int(c * pulse + 60 * (1 - pulse)) for c in WARN)
    cv2.rectangle(
        img, (x0, y0), (x0 + box_w, y0 + box_h), border, 2, cv2.LINE_AA,
    )
    # Soft fill pulse so the queue never looks like a static mute chip
    glow = tuple(int(c * (0.35 + 0.25 * pulse)) for c in WARN)
    cv2.rectangle(
        img, (x0 + 2, y0 + 2), (x0 + box_w - 2, y0 + box_h - 2), glow, 1, cv2.LINE_AA,
    )
    _text(img, text, (x0 + pad_x, y0 + pad_y + th - 2), 0.42, WARN, 1)


def draw_decision_popup(
    img: np.ndarray,
    banner: str,
    detail: str,
    color: tuple[int, int, int],
    now: float,
    *,
    footer: str = "Enter dismiss  |  I replay",
    lines: list[str] | None = None,
    queue_waiting: int = 0,
) -> None:
    """
    Compact centered decision card over the pair (GOAL / WIDE / …).
    Dims the feed; keeps text small so it fits on Pi/laptop windows.
    Prefer draw_replay_chrome for instant replay so the plane stays visible.
    """
    if not banner:
        return
    h, w = img.shape[:2]
    dim = np.zeros_like(img)
    cv2.addWeighted(dim, 0.40, img, 0.60, 0, img)

    pulse = 0.55 + 0.45 * abs((now * 1.6) % 2.0 - 1.0)
    title = banner.upper()
    detail = (detail or "").strip()
    # Cap detail / extra lines so the card stays modest
    if len(detail) > 72:
        detail = detail[:69] + "..."
    extra = [ln.strip() for ln in (lines or []) if ln and ln.strip()][:3]
    extra = [(ln[:70] + "...") if len(ln) > 70 else ln for ln in extra]
    tw1, th1 = _text_size(title, 0.85, 2)
    tw2, th2 = _text_size(detail, 0.38, 1) if detail else (0, 0)
    extra_sizes = [_text_size(ln, 0.34, 1) for ln in extra]
    tw3, th3 = _text_size(footer, 0.30, 1)
    box_w = min(
        w - 32,
        max([tw1, tw2, tw3] + [t for t, _ in extra_sizes], default=tw1) + 40,
    )
    box_h = (
        th1
        + (th2 + 10 if detail else 0)
        + sum(eh + 6 for _, eh in extra_sizes)
        + th3
        + 36
    )
    x0 = (w - box_w) // 2
    y0 = max(24, (h - box_h) // 2 - 12)
    _fill_round(img, x0, y0, x0 + box_w, y0 + box_h, BG_ELEV, 12, 0.92)
    border = tuple(int(c * pulse + 40 * (1 - pulse)) for c in color)
    cv2.rectangle(
        img, (x0, y0), (x0 + box_w, y0 + box_h), border, 2, cv2.LINE_AA,
    )
    y = y0 + 18 + th1
    _text(img, title, (x0 + (box_w - tw1) // 2, y), 0.85, color, 2)
    if detail:
        y += th2 + 10
        _text(img, detail, (x0 + (box_w - tw2) // 2, y), 0.38, TEXT, 1)
    for ln, (tw, th) in zip(extra, extra_sizes):
        y += th + 6
        _text(img, ln, (x0 + (box_w - tw) // 2, y), 0.34, MUTED, 1)
    y = y0 + box_h - 12
    _text(img, footer, (x0 + (box_w - tw3) // 2, y), 0.30, MUTED, 1)
    # Queue chip — keep visible even when the card is the focus
    qn = max(0, int(queue_waiting))
    if qn > 0:
        draw_queue_badge(img, qn, pulse=pulse)


def draw_replay_chrome(
    img: np.ndarray,
    title: str,
    detail: str,
    color: tuple[int, int, int],
    *,
    frame_i: int,
    frame_n: int,
    playing: bool,
    slow: bool,
    now: float = 0.0,
    queue_waiting: int = 0,
) -> None:
    """
    Slim replay HUD — title only. Transport lives in the Call window UI
    so the video stays as large as possible.
    """
    if img is None or img.size == 0:
        return
    h, w = img.shape[:2]
    _ = (playing, slow, h)  # kept for API compat
    title = (title or "REPLAY").upper()
    detail = (detail or "").strip()
    if len(detail) > 56:
        detail = detail[:53] + "..."
    qn = max(0, int(queue_waiting))

    # —— Compact top call strip (no bottom chrome over the video) ——
    top_h = 36 if not detail else 48
    _fill_round(img, 8, 8, w - 8, 8 + top_h, BG_ELEV, 8, 0.88)
    cv2.rectangle(img, (8, 8), (w - 8, 8 + top_h), color, 2, cv2.LINE_AA)
    tw, th = _text_size(title, 0.58, 2)
    _text(img, title, (16, 8 + 10 + th), 0.58, color, 2)
    if detail:
        _text(img, detail, (16, 8 + top_h - 8), 0.32, TEXT, 1)
    n = max(1, int(frame_n))
    i = max(0, min(int(frame_i), n - 1))
    frame_txt = f"{i + 1}/{n}"
    if qn > 0:
        frame_txt = f"{frame_txt}  +{qn}"
    ftw, fth = _text_size(frame_txt, 0.36, 1)
    _text(img, frame_txt, (w - 16 - ftw, 8 + 10 + fth), 0.36, MUTED, 1)

    if playing and now > 0:
        pulse = 0.55 + 0.45 * abs((now * 1.6) % 2.0 - 1.0)
        border = tuple(int(c * pulse + 40 * (1 - pulse)) for c in color)
        cv2.rectangle(img, (8, 8), (w - 8, 8 + top_h), border, 2, cv2.LINE_AA)


def format_crossing_summary(
    crossing_xyz: tuple[float, float, float] | None,
    baseline_m: float,
    *,
    call_banner: str = "",
) -> str:
    """Short plain-language crossing line for Call metrics."""
    half = float(baseline_m) * 0.5
    if crossing_xyz is None:
        return "No plane crossing"
    x = float(crossing_xyz[0])
    if abs(x) < 0.02:
        lat = "Centre of mouth"
    elif abs(x) <= half:
        side = "left" if x < 0 else "right"
        lat = f"{(half - abs(x)) * 100:.0f} cm inside {side} post"
    else:
        side = "left" if x < 0 else "right"
        lat = f"{(abs(x) - half) * 100:.0f} cm outside {side} post"
    _ = call_banner  # kept for callers / logging
    return f"{lat}   ·   posts ±{half:.2f}m"


def format_frame_metrics(
    xyz: tuple[float, float, float] | None,
    pos_l: np.ndarray | None,
    pos_r: np.ndarray | None,
    *,
    side_label: str = "",
    frame_i: int | None = None,
    frame_n: int | None = None,
    crossing_xyz: tuple[float, float, float] | None = None,
    baseline_m: float | None = None,
    call_banner: str = "",
) -> str:
    """
    Compact Call metrics (Qt label under the video).

    Frame count lives on the timeline — keep this to short readable lines.
    """
    _ = (side_label, frame_i, frame_n)  # timeline already shows frame
    lines: list[str] = []
    if baseline_m is not None:
        lines.append(
            format_crossing_summary(
                crossing_xyz, float(baseline_m), call_banner=call_banner,
            )
        )
    if xyz is None or pos_l is None or pos_r is None:
        lines.append("No 3D this frame")
        return "\n".join(lines)
    x, y, z = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    p = np.asarray(xyz, dtype=np.float64)
    d_l = float(np.linalg.norm(p - np.asarray(pos_l, dtype=np.float64)))
    d_r = float(np.linalg.norm(p - np.asarray(pos_r, dtype=np.float64)))
    lines.append(f"X {x:+.2f}m     Y {y:+.2f}m     Z {z:+.2f}m")
    lines.append(f"Range     L {d_l:.2f}m     R {d_r:.2f}m")
    return "\n".join(lines)


def dock_for_mode(
    mode_name: str,
    *,
    aligned: bool,
    far_l: int,
    far_r: int,
    ball_status: str,
    ae_on: bool,
    replay_idx: int,
    replay_n: int,
    event: str,
    snap_l: bool = False,
    snap_r: bool = False,
    near_l: int = 0,
    near_r: int = 0,
    play_phase: str = "WATCH",
    rec_frames: int = 0,
    processing: bool = False,
    result_eta: str = "",
) -> tuple[str, list[str], tuple[int, int, int] | None]:
    if mode_name == "START":
        return (
            "Ready when you are",
            ["Start", "Demo clip", "Q quit"],
            ACCENT,
        )
    if mode_name == "HELP":
        return (
            "Help — press Enter to close",
            ["Enter close", "Home start", "Q quit"],
            ACCENT,
        )
    if mode_name == "ALIGN":
        step = get_calib_step(
            far_l, far_r, snap_l, snap_r,
            near_l=near_l, near_r=near_r, plane_ready=aligned,
        )
        if step.done or aligned:
            return (
                "Plane locked from your posts — press Enter when yellow looks right",
                ["Drag nudge", "Z undo", "Enter done", "Esc close"],
                PLAY,
            )
        return (
            f"{step.title}  -  {step.detail}",
            ["Click mark", "Z undo", "C restart", "Esc cancel"],
            ACCENT,
        )
    if mode_name == "RESULT":
        copy = explain_call(event)
        eta = f" in {result_eta}" if result_eta else ""
        return (
            f"{copy.short}  -  {copy.meaning}  -  back to live{eta}",
            ["Enter close", "I replay", "A re-line", "Home"],
            copy.color,
        )
    if mode_name == "REPLAY":
        copy = explain_call(event)
        return (
            f"Replay {replay_idx + 1}/{max(replay_n, 1)}  -  {copy.short}  -  scrub timeline in Call",
            ["Space play", "1-4 speed", "← → step", "Close"],
            REPLAY,
        )
    if processing:
        return (
            "Working out the call in the background - live view keeps running",
            ["A re-line", "Home", "Close"],
            WARN,
        )
    if play_phase == "REC":
        return (
            f"Recording possible ball  -  {rec_frames} frames (box in replay)",
            ["stops when motion ends", "A re-line", "Home"],
            BAD,
        )
    if play_phase == "CHECK":
        return (
            "Possible moving ball - checking (box only in replay)",
            ["A re-line", "Home", "Q quit"],
            WARN,
        )
    ae = "auto-exposure on" if ae_on else "auto-exposure off"
    return (
        f"Watching for motion  -  {ae}  -  {ball_status}",
        ["A re-line", "Home", "Q quit"],
        PLAY,
    )
