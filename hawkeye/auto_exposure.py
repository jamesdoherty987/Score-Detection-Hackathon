"""
Software auto-exposure for sky-facing USB cameras.

Meters a horizontal band through the middle of the frame (where the ball
crosses) instead of the whole image. Uses camera exposure/gain when the
driver supports it, and always applies software tone mapping on top so
direct sun / sky views do not blow out.
"""

from __future__ import annotations

import platform
import time

import cv2
import numpy as np

# Sky-facing setup: meter the middle band where the ball crosses the frame.
TARGET_BRIGHTNESS = 120.0  # 0–255; slightly below mid keeps ball contrast on sky
BRIGHTNESS_TOLERANCE = 10.0
ROI_Y_FRAC = (0.35, 0.65)
ROI_X_FRAC = (0.10, 0.90)

# Typical Windows/Mac UVC exposure range is about -13 (dark) to -1 (bright).
MIN_EXPOSURE = -13.0
MAX_EXPOSURE = -1.0
DEFAULT_EXPOSURE = -8.0
EXPOSURE_STEP = 1.0
GAIN_MIN = 0.0
GAIN_MAX = 64.0
DEFAULT_GAIN = 0.0
GAIN_STEP = 2.0
AE_EVERY_N_FRAMES = 2
AE_SETTLE_LOOPS = 100
AE_SETTLE_AFTER_CHANGE_S = 0.05
LOCK_AFTER_SETTLE = False
SOFTWARE_COMP_MIN = 0.02
SOFTWARE_COMP_MAX = 1.0
OUTDOOR_RAW_THRESHOLD = 200.0


def try_set(cap: cv2.VideoCapture, prop: int, value: float | int) -> bool:
    try:
        # Keep ints as ints (FOURCC codes are corrupted if cast to float).
        return bool(cap.set(prop, value))
    except Exception:
        return False


def try_get(cap: cv2.VideoCapture, prop: int, default: float = 0.0) -> float:
    try:
        value = cap.get(prop)
        if value is None or value < 0:
            return default
        return float(value)
    except Exception:
        return default


def manual_auto_exposure_values() -> tuple[float, ...]:
    """Values that mean 'manual exposure' vary by OS/driver."""
    system = platform.system()
    if system == "Linux":
        return (1.0, 0.25, 0.0)
    if system == "Darwin":
        return (0.0, 0.25)
    # Windows MSMF/DirectShow: 0.25 = manual, 0.75/1.0 = auto — do not use 1.0 here.
    return (0.25, 0.0)


def force_manual_exposure_mode(cap: cv2.VideoCapture) -> None:
    """Turn off the camera's own AE so our software loop can drive exposure."""
    for value in manual_auto_exposure_values():
        if try_set(cap, cv2.CAP_PROP_AUTO_EXPOSURE, value):
            break
    try_set(cap, cv2.CAP_PROP_AUTO_WB, 1)


def prefer_camera_auto_exposure(cap: cv2.VideoCapture) -> str:
    """
    Prefer the camera's own auto-exposure (Pi dual USB NOIR).

    Safer than aggressive software tone-map for ball contrast. V4L2 often uses
    3 = auto; some UVC drivers use 0.75 / 1.0.
    """
    for value in (3.0, 0.75, 1.0):
        if try_set(cap, cv2.CAP_PROP_AUTO_EXPOSURE, value):
            try_set(cap, cv2.CAP_PROP_AUTO_WB, 1)
            return f"camera AE on (mode={value:g})"
    try_set(cap, cv2.CAP_PROP_AUTO_WB, 1)
    return "camera AE unchanged"


# Outdoor LIVE/decide target — keep sky from clipping so the ball stays visible
SKY_TARGET_BRIGHT = 95.0
SKY_BRIGHT_MAX = 125.0
# Was 40: R often stalled ~40–45 while L≈100, so adapt/software stopped early
SKY_DARK_MIN = 58.0


def prefer_short_shutter(cap: cv2.VideoCapture, *, label: str = "cam") -> str:
    """
    One-shot outdoor bias: short shutter + pull gain down if the sky is blown.

    Called at cam open (and on reopen). Keeps LIVE FPS by not running every
    frame — pair with adapt_exposure_for_sky() for slow sun changes.
    """
    force_manual_exposure_mode(cap)
    # Prefer shorter first outdoors. Linux UVC often uses absolute; Win = log.
    if platform.system() == "Linux":
        candidates = (20.0, 40.0, 10.0, 5.0, 80.0, 100.0, -13.0, -12.0, -11.0)
    else:
        candidates = (-13.0, -12.0, -11.0, -10.0, 20.0, 40.0, 10.0, 5.0)

    set_exp = None
    for exp in candidates:
        if try_set(cap, cv2.CAP_PROP_EXPOSURE, float(exp)):
            set_exp = float(exp)
            break

    # Start with low gain outdoors — bumping gain blows out sun/sky
    gain = try_get(cap, cv2.CAP_PROP_GAIN, 0.0)
    new_gain = float(np.clip(min(gain, 8.0), GAIN_MIN, 16.0))
    try_set(cap, cv2.CAP_PROP_GAIN, new_gain)
    time.sleep(0.08)
    ok, frame = read_frame(cap, retries=4)
    bright = frame_brightness(frame) if ok and frame is not None else -1.0

    # Still too bright → walk exposure/gain down a few steps
    if bright > SKY_BRIGHT_MAX:
        bright, set_exp, new_gain = _darken_sky(
            cap, bright, set_exp if set_exp is not None else gain, new_gain,
        )

    # Dim room / indoor: lengthen shutter + gain (don't leave the feed black)
    if bright >= 0.0 and bright < SKY_TARGET_BRIGHT - 15.0:
        bright, set_exp, new_gain = _brighten_sky(
            cap,
            bright,
            set_exp if set_exp is not None else 40.0,
            new_gain,
            steps=8,
        )

    # Extra UVC knobs when exposure is already at the floor but sky is clipped
    if bright > SKY_BRIGHT_MAX:
        for prop, val in (
            (cv2.CAP_PROP_BRIGHTNESS, 0),
            (cv2.CAP_PROP_CONTRAST, 32),
            (cv2.CAP_PROP_GAMMA, 80),
        ):
            try_set(cap, prop, float(val))
        time.sleep(0.05)
        ok2, frame2 = read_frame(cap, retries=3)
        if ok2 and frame2 is not None:
            bright = frame_brightness(frame2)

    exp_s = f"exp={set_exp:g}" if set_exp is not None else "exp=unchanged"
    note = ""
    if bright > SKY_BRIGHT_MAX:
        note = " — hw floor, use software darken"
    elif 0.0 <= bright < SKY_DARK_MIN:
        note = " — hw dim, use software brighten"
    return (
        f"{label}: outdoor shutter ({exp_s} gain→{new_gain:.0f} "
        f"bright≈{bright:.0f}){note}"
    )


class SkySoftwareGain:
    """
    Per-camera software gain so displayed brightness ≈ shared target.

    Always drives bright×scale → target (not sticky boost). Pair with
    balance_stereo_software_gains() so L and R match each other.
    """

    def __init__(self, *, label: str = "cam") -> None:
        self.label = label
        self.scale = 1.0

    def set_toward_target(
        self, bright: float, *, target: float = SKY_TARGET_BRIGHT
    ) -> str | None:
        if bright < 1.0:
            return None
        old = self.scale
        want = float(np.clip(target / bright, 0.22, 3.5))
        # Snap hard on first correction; otherwise ease so LIVE doesn't flicker
        if abs(old - 1.0) < 0.05 and abs(want - 1.0) > 0.12:
            self.scale = want
        else:
            self.scale = float(np.clip(0.35 * old + 0.65 * want, 0.22, 3.5))
        if abs(self.scale - old) < 0.03:
            return None
        tag = "brighten" if self.scale > 1.02 else "darken"
        return (
            f"{self.label}: software {tag} ×{self.scale:.2f} "
            f"(roi≈{bright:.0f}→{bright * self.scale:.0f})"
        )

    def update_from_brightness(self, bright: float) -> str | None:
        return self.set_toward_target(bright, target=SKY_TARGET_BRIGHT)

    def update_from_frame(self, frame: np.ndarray | None) -> str | None:
        if frame is None or not getattr(frame, "size", 0):
            return None
        return self.update_from_brightness(frame_brightness(frame))

    def apply(self, frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None:
            return None
        if 0.97 <= self.scale <= 1.03:
            return frame
        # In-place-safe copy for shared buffers from the cam reader
        return cv2.convertScaleAbs(frame, alpha=float(self.scale), beta=0)


def balance_stereo_software_gains(
    gain_l: SkySoftwareGain,
    gain_r: SkySoftwareGain,
    bright_l: float,
    bright_r: float,
    *,
    target: float | None = None,
) -> list[str]:
    """
    Drive L and R to the same displayed brightness.

    Sensors/lenses differ, so hardware AE alone won't match — software scale
    equalizes both eyes to one target (shared mid / SKY_TARGET).
    """
    msgs: list[str] = []
    vals = [b for b in (bright_l, bright_r) if b >= 0.0]
    if not vals:
        return msgs
    if target is None:
        # Prefer shared mid of the two raw ROIs, clamped to outdoor band
        mid = float(sum(vals) / len(vals))
        target = float(np.clip(mid, 70.0, SKY_TARGET_BRIGHT))
        # If one eye is fine and the other is way off, lock to the good eye
        if bright_l >= 70.0 and 0.0 <= bright_r < bright_l - 20.0:
            target = float(np.clip(bright_l, 70.0, SKY_TARGET_BRIGHT))
        elif bright_r >= 70.0 and 0.0 <= bright_l < bright_r - 20.0:
            target = float(np.clip(bright_r, 70.0, SKY_TARGET_BRIGHT))
    for bright, gain in ((bright_l, gain_l), (bright_r, gain_r)):
        if bright < 0.0:
            continue
        msg = gain.set_toward_target(bright, target=target)
        if msg:
            msgs.append(msg)
    return msgs


def match_exposure_from_ref(
    dark_cap: cv2.VideoCapture,
    ref_cap: cv2.VideoCapture,
    *,
    label: str = "cam",
) -> str | None:
    """
    Mild hardware nudge on a dim eye. Software balance does the real matching —
    never copy a short shutter from the bright eye (that would darken R further).
    """
    dark_exp = try_get(dark_cap, cv2.CAP_PROP_EXPOSURE, 0.0)
    dark_gain = try_get(dark_cap, cv2.CAP_PROP_GAIN, 0.0)
    force_manual_exposure_mode(dark_cap)

    # Absolute UVC (Linux): larger exp = brighter. Small step only.
    if dark_exp > 1.0:
        want_exp = min(800.0, dark_exp * 1.2 + 20.0)
    else:
        want_exp = min(MAX_EXPOSURE, dark_exp + 1.0)

    want_gain = float(np.clip(dark_gain + 6.0, GAIN_MIN, GAIN_MAX))
    if abs(want_exp - dark_exp) < 1.0 and abs(want_gain - dark_gain) < 1.0:
        return None

    try_set(dark_cap, cv2.CAP_PROP_EXPOSURE, float(want_exp))
    try_set(dark_cap, cv2.CAP_PROP_GAIN, want_gain)
    time.sleep(0.05)
    return (
        f"{label}: hw nudge dim eye "
        f"(exp {dark_exp:g}→{want_exp:g} gain {dark_gain:.0f}→{want_gain:.0f})"
    )


def _darken_sky(
    cap: cv2.VideoCapture,
    bright: float,
    exp: float,
    gain: float,
    *,
    steps: int = 6,
) -> tuple[float, float, float]:
    """Pull exposure/gain down until ROI is near SKY_TARGET_BRIGHT."""
    cur_exp, cur_gain, cur_bright = float(exp), float(gain), float(bright)
    for _ in range(max(1, steps)):
        if cur_bright <= SKY_TARGET_BRIGHT:
            break
        # Prefer cutting gain first, then shorten exposure
        if cur_gain > GAIN_MIN + 0.5:
            cur_gain = float(np.clip(cur_gain - 8.0, GAIN_MIN, GAIN_MAX))
            try_set(cap, cv2.CAP_PROP_GAIN, cur_gain)
        else:
            if platform.system() == "Linux":
                # Absolute-style: smaller = darker
                nxt = max(1.0, cur_exp * 0.55) if cur_exp > 1.5 else cur_exp
                if abs(nxt - cur_exp) < 0.05 and cur_exp > 1.0:
                    nxt = max(1.0, cur_exp - 5.0)
                # Also try more-negative log-style if absolute stalls
                if not try_set(cap, cv2.CAP_PROP_EXPOSURE, float(nxt)):
                    try_set(cap, cv2.CAP_PROP_EXPOSURE, max(-13.0, cur_exp - 1.0))
                    nxt = max(-13.0, cur_exp - 1.0)
                cur_exp = float(nxt)
            else:
                cur_exp = float(max(MIN_EXPOSURE, cur_exp - 1.0))
                try_set(cap, cv2.CAP_PROP_EXPOSURE, cur_exp)
        time.sleep(0.06)
        ok, frame = read_frame(cap, retries=3)
        if ok and frame is not None:
            cur_bright = frame_brightness(frame)
    return cur_bright, cur_exp, cur_gain


def _brighten_sky(
    cap: cv2.VideoCapture,
    bright: float,
    exp: float,
    gain: float,
    *,
    steps: int = 6,
) -> tuple[float, float, float]:
    """Raise exposure/gain until ROI is nearer SKY_TARGET_BRIGHT."""
    cur_exp, cur_gain, cur_bright = float(exp), float(gain), float(bright)
    force_manual_exposure_mode(cap)
    for _ in range(max(1, steps)):
        if cur_bright >= SKY_TARGET_BRIGHT - 10.0:
            break
        if platform.system() == "Linux":
            # Absolute-style: larger = brighter (typical UVC)
            if cur_exp < 800.0:
                nxt = max(cur_exp * 1.8, cur_exp + 25.0)
                if try_set(cap, cv2.CAP_PROP_EXPOSURE, float(nxt)):
                    cur_exp = float(nxt)
                else:
                    try_set(cap, cv2.CAP_PROP_EXPOSURE, min(-1.0, cur_exp + 1.0))
                    cur_exp = min(-1.0, cur_exp + 1.0)
            if cur_gain < GAIN_MAX - 0.5:
                cur_gain = float(np.clip(cur_gain + 10.0, GAIN_MIN, GAIN_MAX))
                try_set(cap, cv2.CAP_PROP_GAIN, cur_gain)
        else:
            if cur_exp < MAX_EXPOSURE - 0.1:
                cur_exp = float(min(MAX_EXPOSURE, cur_exp + 1.0))
                try_set(cap, cv2.CAP_PROP_EXPOSURE, cur_exp)
            if cur_gain < GAIN_MAX - 0.5:
                cur_gain = float(np.clip(cur_gain + 10.0, GAIN_MIN, GAIN_MAX))
                try_set(cap, cv2.CAP_PROP_GAIN, cur_gain)
        time.sleep(0.06)
        ok, frame = read_frame(cap, retries=3)
        if ok and frame is not None:
            cur_bright = frame_brightness(frame)
        if cur_gain >= GAIN_MAX - 0.5 and cur_exp >= 750.0:
            break
    return cur_bright, cur_exp, cur_gain


def adapt_exposure_for_sky(
    cap: cv2.VideoCapture,
    frame: np.ndarray | None,
    *,
    label: str = "cam",
) -> str | None:
    """
    Lightweight LIVE nudge when the sky ROI is blown out or too dark.

    Returns a short status string when it changes something, else None.
    """
    if frame is None or not getattr(frame, "size", 0):
        return None
    bright = frame_brightness(frame)
    if SKY_DARK_MIN <= bright <= SKY_BRIGHT_MAX:
        return None

    force_manual_exposure_mode(cap)
    exp = try_get(cap, cv2.CAP_PROP_EXPOSURE, DEFAULT_EXPOSURE)
    gain = try_get(cap, cv2.CAP_PROP_GAIN, 0.0)

    if bright > SKY_BRIGHT_MAX:
        new_bright, new_exp, new_gain = _darken_sky(cap, bright, exp, gain, steps=2)
        # At hw floor the numbers barely move — stay quiet (software darken handles it)
        if abs(new_bright - bright) < 3.0 and abs(new_gain - gain) < 0.5:
            return None
        return (
            f"{label}: sky bright {bright:.0f}→{new_bright:.0f} "
            f"(exp={new_exp:g} gain={new_gain:.0f})"
        )

    # Too dark — lengthen shutter and/or bump gain (app's job, not the user's)
    new_bright, new_exp, new_gain = _brighten_sky(cap, bright, exp, gain, steps=2)
    if abs(new_bright - bright) < 2.0 and abs(new_gain - gain) < 0.5:
        return None
    return (
        f"{label}: sky dark {bright:.0f}→{new_bright:.0f} "
        f"(exp={new_exp:g} gain={new_gain:.0f})"
    )


def nudge_if_too_dark(
    cap: cv2.VideoCapture,
    *,
    label: str = "cam",
    target_min: float = 55.0,
) -> str:
    """
    If the first frames are very dark, bump gain one step (still leave AE on).

    Does not apply software tone-map — that crushed ball contrast for YOLO.
    """
    ok, frame = read_frame(cap, retries=6)
    if not ok or frame is None:
        return f"{label}: no frame for brightness check"
    bright = frame_brightness(frame)
    if bright >= target_min:
        return f"{label}: brightness OK ({bright:.0f})"
    gain = try_get(cap, cv2.CAP_PROP_GAIN, 0.0)
    new_gain = float(np.clip(gain + 8.0, GAIN_MIN, GAIN_MAX))
    try_set(cap, cv2.CAP_PROP_GAIN, new_gain)
    time.sleep(0.05)
    ok2, frame2 = read_frame(cap, retries=4)
    bright2 = frame_brightness(frame2) if ok2 and frame2 is not None else bright
    return f"{label}: dark ({bright:.0f}) → gain {gain:.0f}→{new_gain:.0f} now {bright2:.0f}"


def frame_brightness(
    frame,
    roi_y_frac: tuple[float, float] = ROI_Y_FRAC,
    roi_x_frac: tuple[float, float] = ROI_X_FRAC,
) -> float:
    """Median brightness of the ball-path ROI (0–255)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    y0 = int(h * roi_y_frac[0])
    y1 = int(h * roi_y_frac[1])
    x0 = int(w * roi_x_frac[0])
    x1 = int(w * roi_x_frac[1])
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return float(np.mean(gray))
    return float(np.median(roi))


def read_frame(cap: cv2.VideoCapture, retries: int = 5) -> tuple[bool, object | None]:
    for _ in range(max(retries, 1)):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True, frame
        time.sleep(0.02)
    return False, None


def exposure_step_for_error(error: float) -> float:
    magnitude = abs(error)
    if magnitude > 100:
        return 4.0
    if magnitude > 50:
        return 2.0
    return EXPOSURE_STEP


def gain_step_for_error(error: float) -> float:
    magnitude = abs(error)
    if magnitude > 100:
        return 10.0
    if magnitude > 50:
        return 5.0
    return GAIN_STEP


def software_blend_step(raw_brightness: float, output_error: float) -> float:
    """How fast to move software compensation toward the target."""
    if abs(output_error) > 100:
        return 0.92
    if abs(output_error) > 50:
        return 0.80
    if raw_brightness >= OUTDOOR_RAW_THRESHOLD:
        return 0.70
    return 0.50


class SoftwareAutoExposure:
    """
    Hybrid auto-exposure for sky-facing cameras.

    Hardware exposure/gain is used when the driver responds, but software
    tone mapping always runs as a second stage so outdoor sky views do not
    stay blown out when the sensor minimum is still too bright.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self.min_exposure = MIN_EXPOSURE
        self.max_exposure = MAX_EXPOSURE
        self.exposure = DEFAULT_EXPOSURE
        self.gain = DEFAULT_GAIN
        self.camera_brightness = 128.0
        self.frame_count = 0
        self.last_raw_brightness = 0.0
        self.last_brightness = 0.0
        self.locked = False
        self.hardware_controls = True
        self.software_compensation = SOFTWARE_COMP_MAX
        # When False, only drive camera exposure/gain (no tone-map). Prefer for YOLO.
        self.software_enabled = True
        self._last_hw_adjust_brightness: float | None = None
        self._hw_stuck_count = 0

        force_manual_exposure_mode(cap)
        self._read_camera_exposure_limits()
        self.camera_brightness = try_get(cap, cv2.CAP_PROP_BRIGHTNESS, 128.0)
        try_set(cap, cv2.CAP_PROP_EXPOSURE, self.exposure)
        try_set(cap, cv2.CAP_PROP_GAIN, self.gain)
        self.hardware_controls = self._probe_hardware_exposure()
        self._push_hardware_to_minimum_if_bright()

    def _read_camera_exposure_limits(self) -> None:
        current = try_get(self.cap, cv2.CAP_PROP_EXPOSURE, self.exposure)
        if current != 0.0:
            self.exposure = current

    def _push_hardware_to_minimum_if_bright(self) -> None:
        """Start outdoor sessions with the shortest exposure the driver allows."""
        ok, frame = read_frame(self.cap, retries=8)
        if not ok or frame is None:
            return

        raw = frame_brightness(frame)
        self.last_raw_brightness = raw
        if raw < OUTDOOR_RAW_THRESHOLD:
            return

        print(f"Bright scene detected (raw={raw:.0f}); pushing camera to minimum exposure.")
        self.exposure = self.min_exposure
        self.gain = GAIN_MIN
        try_set(self.cap, cv2.CAP_PROP_GAIN, self.gain)
        try_set(self.cap, cv2.CAP_PROP_EXPOSURE, self.exposure)
        self._lower_camera_brightness()
        time.sleep(AE_SETTLE_AFTER_CHANGE_S)

        ok, frame = read_frame(self.cap, retries=8)
        if ok and frame is not None:
            raw = frame_brightness(frame)
            self.last_raw_brightness = raw
            if raw > TARGET_BRIGHTNESS + BRIGHTNESS_TOLERANCE:
                desired = TARGET_BRIGHTNESS / raw
                self.software_compensation = float(
                    np.clip(desired, SOFTWARE_COMP_MIN, SOFTWARE_COMP_MAX)
                )

    def _lower_camera_brightness(self) -> None:
        """Some UVC drivers expose a brightness slider separate from exposure."""
        if self.camera_brightness <= 0:
            return
        self.camera_brightness = 0.0
        try_set(self.cap, cv2.CAP_PROP_BRIGHTNESS, self.camera_brightness)

    def _probe_hardware_exposure(self) -> bool:
        """Return False when exposure property changes do not affect brightness."""
        original_exp = self.exposure
        original_gain = self.gain

        ok, frame = read_frame(self.cap, retries=8)
        if not ok or frame is None:
            return True

        bright_before = frame_brightness(frame)

        dark_exp = self.min_exposure
        bright_exp = self.max_exposure
        try_set(self.cap, cv2.CAP_PROP_GAIN, GAIN_MIN)
        try_set(self.cap, cv2.CAP_PROP_EXPOSURE, dark_exp)
        time.sleep(AE_SETTLE_AFTER_CHANGE_S)
        ok, dark_frame = read_frame(self.cap, retries=8)
        bright_at_dark = (
            frame_brightness(dark_frame) if ok and dark_frame is not None else bright_before
        )

        try_set(self.cap, cv2.CAP_PROP_EXPOSURE, bright_exp)
        time.sleep(AE_SETTLE_AFTER_CHANGE_S)
        ok, bright_frame = read_frame(self.cap, retries=8)
        bright_at_bright = (
            frame_brightness(bright_frame) if ok and bright_frame is not None else bright_before
        )

        try_set(self.cap, cv2.CAP_PROP_EXPOSURE, original_exp)
        try_set(self.cap, cv2.CAP_PROP_GAIN, original_gain)
        time.sleep(AE_SETTLE_AFTER_CHANGE_S)

        delta = abs(bright_at_bright - bright_at_dark)
        if delta < 8.0:
            print(
                "Camera exposure property has little effect; relying on software "
                "tone mapping for bright scenes."
            )
            return False

        if bright_at_dark > bright_at_bright:
            self.min_exposure, self.max_exposure = self.max_exposure, self.min_exposure
            print("Inverted camera exposure range detected.")

        if bright_at_dark > OUTDOOR_RAW_THRESHOLD:
            print(
                "Minimum camera exposure is still very bright outdoors; software "
                "tone mapping will be used."
            )

        return True

    def status_text(self) -> str:
        lock = "locked" if self.locked else "adjusting"
        mode = "hybrid" if self.hardware_controls else "sw"
        return (
            f"AutoExp ({lock}/{mode}) raw={self.last_raw_brightness:.0f} "
            f"out={self.last_brightness:.0f} exp={self.exposure:.0f} "
            f"gain={self.gain:.0f} comp={self.software_compensation:.2f}"
        )

    def lock(self) -> None:
        self.locked = True

    def unlock(self) -> None:
        self.locked = False

    def apply(self, frame):
        """Return frame with software tone mapping applied."""
        if not self.software_enabled or self.software_compensation >= 0.999:
            return frame

        # Linear scale works even when the sensor has clipped to pure white.
        corrected = np.clip(
            frame.astype(np.float32) * self.software_compensation,
            0,
            255,
        )
        return corrected.astype(np.uint8)

    def process(self, frame, force: bool = False):
        """Update exposure from frame and return a corrected copy."""
        self.update(frame, force=force)
        return self.apply(frame)

    def _hardware_exhausted(self, error: float) -> bool:
        if error > 0:
            return self.exposure <= self.min_exposure and self.gain <= GAIN_MIN
        return self.exposure >= self.max_exposure and self.gain >= GAIN_MAX

    def _adjust_hardware(self, error: float, wait: bool = False) -> None:
        exp_step = exposure_step_for_error(error)
        gain_step = gain_step_for_error(error)

        if error > 0:
            if self.exposure > self.min_exposure:
                self.exposure = max(self.min_exposure, self.exposure - exp_step)
                if try_set(self.cap, cv2.CAP_PROP_EXPOSURE, self.exposure) and wait:
                    time.sleep(AE_SETTLE_AFTER_CHANGE_S)
            elif self.gain > GAIN_MIN:
                self.gain = max(GAIN_MIN, self.gain - gain_step)
                try_set(self.cap, cv2.CAP_PROP_GAIN, self.gain)
            elif self.camera_brightness > 0:
                self._lower_camera_brightness()
        else:
            if self.exposure < self.max_exposure:
                self.exposure = min(self.max_exposure, self.exposure + exp_step)
                if try_set(self.cap, cv2.CAP_PROP_EXPOSURE, self.exposure) and wait:
                    time.sleep(AE_SETTLE_AFTER_CHANGE_S)
            elif self.gain < GAIN_MAX:
                self.gain = min(GAIN_MAX, self.gain + gain_step)
                try_set(self.cap, cv2.CAP_PROP_GAIN, self.gain)

    def _adjust_software(self, raw_brightness: float, output_brightness: float) -> None:
        output_error = output_brightness - TARGET_BRIGHTNESS
        if abs(output_error) <= BRIGHTNESS_TOLERANCE:
            if (
                raw_brightness < TARGET_BRIGHTNESS - BRIGHTNESS_TOLERANCE
                and self.software_compensation < SOFTWARE_COMP_MAX
            ):
                self.software_compensation = float(
                    min(
                        SOFTWARE_COMP_MAX,
                        self.software_compensation + 0.08,
                    )
                )
            return

        if output_error > 0:
            desired = TARGET_BRIGHTNESS / max(output_brightness, 1.0)
            desired = float(np.clip(desired, SOFTWARE_COMP_MIN, SOFTWARE_COMP_MAX))
            step = software_blend_step(raw_brightness, output_error)
            self.software_compensation = float(
                self.software_compensation
                + (desired - self.software_compensation) * step
            )
        elif self.software_compensation < SOFTWARE_COMP_MAX:
            self.software_compensation = float(
                min(
                    SOFTWARE_COMP_MAX,
                    self.software_compensation + 0.06,
                )
            )

    def _track_hardware_effect(self, brightness: float, error: float) -> None:
        if not self.hardware_controls or abs(error) <= BRIGHTNESS_TOLERANCE:
            self._hw_stuck_count = 0
            return

        if self._last_hw_adjust_brightness is None:
            self._last_hw_adjust_brightness = brightness
            return

        if abs(brightness - self._last_hw_adjust_brightness) < 3.0:
            self._hw_stuck_count += 1
        else:
            self._hw_stuck_count = 0

        self._last_hw_adjust_brightness = brightness

        if self._hw_stuck_count >= 5:
            self._hw_stuck_count = 0
            if self.software_enabled:
                # Only abandon hardware when software can take over.
                self.hardware_controls = False
                print(
                    "Hardware exposure stopped responding; software tone mapping "
                    "will carry the full correction."
                )
            # Else: stay at the limit and keep trying — scene may darken later.

    def update(self, frame, force: bool = False) -> None:
        if self.locked and not force:
            return

        raw_brightness = frame_brightness(frame)
        self.last_raw_brightness = raw_brightness

        if self.software_enabled:
            if raw_brightness > TARGET_BRIGHTNESS + BRIGHTNESS_TOLERANCE:
                if self.software_compensation >= 0.95:
                    instant = TARGET_BRIGHTNESS / raw_brightness
                    self.software_compensation = float(
                        np.clip(instant, SOFTWARE_COMP_MIN, SOFTWARE_COMP_MAX)
                    )

            output_brightness = raw_brightness * self.software_compensation
            self.last_brightness = output_brightness
            self._adjust_software(raw_brightness, output_brightness)
            self.last_brightness = raw_brightness * self.software_compensation
        else:
            self.software_compensation = SOFTWARE_COMP_MAX
            self.last_brightness = raw_brightness

        raw_error = raw_brightness - TARGET_BRIGHTNESS
        if not self.hardware_controls or abs(raw_error) <= BRIGHTNESS_TOLERANCE:
            return

        self.frame_count += 1
        if not force and self.frame_count % AE_EVERY_N_FRAMES != 0:
            return

        self._adjust_hardware(raw_error, wait=force)
        if self._hardware_exhausted(raw_error):
            # Don't kill hardware AE when software is off — otherwise bright
            # outdoor settle leaves the camera permanently overexposed.
            if self.software_enabled:
                self.hardware_controls = False
        else:
            self._track_hardware_effect(raw_brightness, raw_error)

    def settle(
        self,
        lock: bool = LOCK_AFTER_SETTLE,
        loops: int | None = None,
        label: str = "",
    ) -> None:
        """Run a loop so sky brightness is corrected before tracking."""
        tag = f"{label} " if label else ""
        print(f"Auto-adjusting {tag}exposure for sky view (ball-path band)...")
        stable_count = 0
        n = AE_SETTLE_LOOPS if loops is None else max(1, int(loops))
        for _ in range(n):
            ok, frame = read_frame(self.cap)
            if not ok or frame is None:
                continue
            self.process(frame, force=True)
            if abs(self.last_brightness - TARGET_BRIGHTNESS) <= BRIGHTNESS_TOLERANCE:
                stable_count += 1
                if stable_count >= 4:
                    break
            else:
                stable_count = 0

        if lock:
            self.lock()
        elif self.last_brightness == 0.0:
            ok, frame = read_frame(self.cap)
            if ok and frame is not None:
                self.last_brightness = frame_brightness(self.apply(frame))
        print(f"  {tag}Exposure ready: {self.status_text()}")
