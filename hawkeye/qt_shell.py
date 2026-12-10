"""
Hawkeye operator UI — PySide6 (Qt).

Simple dual-cam shell: Start → live L/R → Align clicks → Call window.
OpenCV draws overlays on frames; Qt displays them and handles input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QImage, QKeyEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

# Replay speed presets shown in the Call window (label → multiplier)
REPLAY_SPEEDS: tuple[tuple[str, float], ...] = (
    ("1x", 1.0),
    ("½", 0.5),
    ("¼", 0.25),
    ("⅛", 0.125),
)

# Synthetic key: Start → Config dialog finished (app loop applies + saves)
KEY_CONFIG = 1005


class ConfigDialog(QDialog):
    """Edit hawkeye.toml values from the Start screen (rig + a few pipeline knobs)."""

    def __init__(self, values: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Hawkeye — Config")
        self.setModal(True)
        self.setMinimumWidth(420)
        self._values = dict(values)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        tip = QLabel("Save writes hawkeye.toml and applies immediately on this Start screen.")
        tip.setObjectName("muted")
        tip.setWordWrap(True)
        root.addWidget(tip)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.gaa = QCheckBox("GAA posts (6.5 m · behind 5 cm)")
        self.gaa.setChecked(bool(values.get("gaa_goal", False)))
        form.addRow("Goal", self.gaa)

        self.baseline = QDoubleSpinBox()
        self.baseline.setRange(0.2, 12.0)
        self.baseline.setDecimals(3)
        self.baseline.setSingleStep(0.05)
        self.baseline.setSuffix(" m")
        self.baseline.setValue(float(values.get("baseline_m", 1.0)))
        form.addRow("Baseline", self.baseline)

        self.behind = QDoubleSpinBox()
        self.behind.setRange(0.0, 0.5)
        self.behind.setDecimals(3)
        self.behind.setSingleStep(0.01)
        self.behind.setSuffix(" m")
        self.behind.setValue(float(values.get("behind_m", 0.02)))
        form.addRow("Behind", self.behind)

        # File custom sizes (preserved when GAA is on — never overwrite on Save)
        self._custom_baseline = float(values.get("custom_baseline_m", values.get("baseline_m", 1.0)))
        self._custom_behind = float(values.get("custom_behind_m", values.get("behind_m", 0.02)))
        if self.gaa.isChecked():
            self.baseline.setValue(6.5)
            self.behind.setValue(0.05)
        self.baseline.setEnabled(not self.gaa.isChecked())
        self.behind.setEnabled(not self.gaa.isChecked())
        self.gaa.toggled.connect(self._on_gaa_toggled)

        self.h_angle = QDoubleSpinBox()
        self.h_angle.setRange(5.0, 175.0)
        self.h_angle.setDecimals(1)
        self.h_angle.setSuffix(" °")
        self.h_angle.setValue(float(values.get("h_angle_deg", 90.0)))
        form.addRow("H angle", self.h_angle)

        self.v_angle = QDoubleSpinBox()
        self.v_angle.setRange(5.0, 175.0)
        self.v_angle.setDecimals(1)
        self.v_angle.setSuffix(" °")
        self.v_angle.setValue(float(values.get("v_angle_deg", 60.0)))
        form.addRow("V angle", self.v_angle)

        self.ball = QDoubleSpinBox()
        self.ball.setRange(0.03, 0.5)
        self.ball.setDecimals(3)
        self.ball.setSingleStep(0.01)
        self.ball.setSuffix(" m")
        self.ball.setValue(float(values.get("ball_diameter_m", 0.22)))
        form.addRow("Ball Ø", self.ball)

        self.live_imgsz = QSpinBox()
        self.live_imgsz.setRange(160, 1280)
        self.live_imgsz.setSingleStep(32)
        self.live_imgsz.setValue(int(values.get("live_imgsz", 512)))
        form.addRow("Live imgsz", self.live_imgsz)

        self.imgsz = QSpinBox()
        self.imgsz.setRange(160, 1280)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(int(values.get("imgsz", 800)))
        form.addRow("Quality imgsz", self.imgsz)

        self.yolo_conf = QDoubleSpinBox()
        self.yolo_conf.setRange(0.01, 0.95)
        self.yolo_conf.setDecimals(3)
        self.yolo_conf.setSingleStep(0.01)
        self.yolo_conf.setValue(float(values.get("yolo_conf", 0.08)))
        form.addRow("YOLO conf", self.yolo_conf)

        self.show_plane = QCheckBox("Show plane overlay")
        self.show_plane.setChecked(bool(values.get("show_plane", True)))
        form.addRow("Plane", self.show_plane)

        root.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _on_gaa_toggled(self, on: bool) -> None:
        if on:
            # Stash only while spinboxes still show custom values
            if self.baseline.isEnabled():
                self._custom_baseline = float(self.baseline.value())
                self._custom_behind = float(self.behind.value())
            self.baseline.setValue(6.5)
            self.behind.setValue(0.05)
        else:
            self.baseline.setValue(float(self._custom_baseline))
            self.behind.setValue(float(self._custom_behind))
        self.baseline.setEnabled(not on)
        self.behind.setEnabled(not on)

    def result_values(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "gaa_goal": bool(self.gaa.isChecked()),
            "h_angle_deg": float(self.h_angle.value()),
            "v_angle_deg": float(self.v_angle.value()),
            "ball_diameter_m": float(self.ball.value()),
            "live_imgsz": int(self.live_imgsz.value()),
            "imgsz": int(self.imgsz.value()),
            "yolo_conf": float(self.yolo_conf.value()),
            "show_plane": bool(self.show_plane.isChecked()),
        }
        if self.gaa.isChecked():
            # Keep custom baseline_m / behind_m in toml for when GAA is turned off
            pass
        else:
            out["baseline_m"] = float(self.baseline.value())
            out["behind_m"] = float(self.behind.value())
        return out



@dataclass
class MouseEvent:
    side: str  # "L" | "R"
    x: int
    y: int
    kind: str  # "down" | "up" | "drag"
    dragging: bool = False


@dataclass
class ShellState:
    primary: str = ""
    keys: list[str] = field(default_factory=list)
    mode: str = "LIVE"
    phase: str = ""
    aligned: bool = False
    fps: float = 0.0
    toast: str = ""
    align_title: str = ""
    align_detail: str = ""
    align_ready: bool = False
    align_side: str = ""  # "L" | "R" | ""
    align_step: int = 0
    call_title: str = ""
    call_detail: str = ""
    call_visible: bool = False
    loading: bool = False
    loading_msg: str = ""
    detect_on: bool = False
    motion_on: bool = False
    recording: bool = False
    goal_txt: str = ""
    extra: str = ""


STYLESHEET = """
QMainWindow, QWidget {
    background-color: #141418;
    color: #f0f0f4;
    font-size: 15px;
}
QLabel#brand {
    font-size: 40px;
    font-weight: 700;
    color: #f2f2f5;
    letter-spacing: 1px;
}
QLabel#subtitle { font-size: 16px; color: #9a9ea6; }
QLabel#section { font-size: 11px; color: #6a6e76; font-weight: 700; }
QLabel#headline { font-size: 18px; font-weight: 600; }
QLabel#body { font-size: 15px; color: #e6e6ea; }
QLabel#muted { font-size: 14px; color: #9a9ea6; }
QFrame#card {
    background-color: #1c1c22;
    border: 1px solid #2e3038;
    border-radius: 12px;
}
QFrame#header, QFrame#footer, QFrame#alignStrip {
    background-color: #1a1a20;
    border: 1px solid #2a2c34;
    border-radius: 10px;
}
QFrame#alignStripReady {
    background-color: #18241c;
    border: 1px solid #3d7a4e;
    border-radius: 10px;
}
QLabel#camTitle {
    font-size: 12px;
    color: #6a6e76;
    font-weight: 700;
}
QLabel#camTitleActive {
    font-size: 12px;
    color: #4aa3c8;
    font-weight: 700;
}
QLabel#status { font-size: 17px; color: #f0f0f4; }
QFrame#loadingBar {
    background-color: #241c10;
    border: 1px solid #c4892a;
    border-radius: 10px;
}
QLabel#loadingText {
    font-size: 16px;
    font-weight: 700;
    color: #ffc060;
}
QLabel#loadingHint {
    font-size: 13px;
    color: #c8b090;
}
QPushButton#loadingCancel {
    background-color: #2a2a30;
    border: 1px solid #3a3a44;
    padding: 8px 14px;
    font-size: 13px;
}
QPushButton {
    background-color: #282830;
    color: #f0f0f4;
    border: 1px solid #3a3a44;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 14px;
    font-weight: 600;
}
QPushButton:hover { background-color: #32323c; }
QPushButton:pressed { background-color: #4aa3c8; color: #0c0c0e; }
QPushButton:disabled {
    color: #5a5e66;
    background-color: #1e1e24;
    border: 1px solid #2a2c34;
}
QPushButton#cta {
    background-color: #4aa3c8;
    color: #0c0c0e;
    border: none;
    font-size: 16px;
    padding: 12px 28px;
}
QPushButton#cta:hover { background-color: #5bb4d8; }
QDoubleSpinBox, QSpinBox {
    background-color: #1c1c22;
    color: #f0f0f4;
    border: 1px solid #3a3a44;
    border-radius: 6px;
    padding: 6px 8px;
    min-width: 120px;
}
QCheckBox { spacing: 8px; color: #e6e6ea; }
QDialog { background-color: #141418; }
QPushButton#ctaDone {
    background-color: #78c88c;
    color: #0c0c0e;
    border: none;
    font-size: 16px;
    padding: 12px 24px;
}
QPushButton#ctaDone:hover { background-color: #8ad69c; }
QWidget#callWin { background-color: #141418; }
QLabel#callTitle { font-size: 22px; font-weight: 700; }
QLabel#callDetail { font-size: 13px; color: #9a9ea6; padding: 0 2px; }
QLabel#callMetrics {
    font-size: 12px;
    font-weight: 600;
    color: #e8ecf2;
    background-color: #1c1e26;
    border: 1px solid #3a3f4a;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 2px 0 4px 0;
}
QLabel#callFrame {
    font-size: 12px;
    font-weight: 600;
    color: #c8ccd4;
    min-width: 72px;
}
QSlider#callTimeline::groove:horizontal {
    height: 6px;
    background: #2a2c34;
    border-radius: 3px;
}
QSlider#callTimeline::handle:horizontal {
    background: #4aa3c8;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider#callTimeline::sub-page:horizontal {
    background: #4aa3c8;
    border-radius: 3px;
}
QPushButton#speedBtn {
    padding: 4px 10px;
    min-width: 36px;
    max-height: 30px;
    font-size: 12px;
}
QPushButton#speedBtn:checked {
    background-color: #4aa3c8;
    color: #0c0c0e;
    border: 1px solid #5bb4d8;
}
QPushButton#transportBtn {
    padding: 4px 10px;
    min-width: 36px;
    max-height: 30px;
    font-size: 12px;
}
QPushButton#callAction {
    padding: 4px 12px;
    max-height: 30px;
    font-size: 12px;
}
"""


def _bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _chip_style(fg: str) -> str:
    return (
        f"color: {fg}; background-color: #24242c; border-radius: 6px; "
        f"padding: 5px 11px; font-size: 13px; font-weight: 700;"
    )


class CamView(QLabel):
    """Video panel: letterboxed frame + mouse → source coords."""

    mouse_event = Signal(str, int, int, str, bool)

    def __init__(self, side: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.side = side
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(360, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "background-color: #0e0e12; border: 1px solid #2a2c34; border-radius: 10px;"
        )
        self.setMouseTracking(True)
        self._src_w = 1
        self._src_h = 1
        self._last_bgr: np.ndarray | None = None
        self._drag = False
        self._down = False
        self._last: tuple[int, int] | None = None
        self._empty = QLabel("Waiting for camera…", self)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setStyleSheet("color: #6a6e76; font-size: 15px; border: none; background: transparent;")
        self._empty.setGeometry(0, 0, self.width(), self.height())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._empty.setGeometry(0, 0, self.width(), self.height())
        if self._last_bgr is not None:
            self._paint(self._last_bgr)

    def set_frame(self, bgr: np.ndarray | None) -> None:
        if bgr is None or bgr.size == 0:
            self._last_bgr = None
            self.clear()
            self._empty.show()
            return
        self._empty.hide()
        self._last_bgr = bgr
        self._src_h, self._src_w = bgr.shape[:2]
        self._paint(bgr)

    def _paint(self, bgr: np.ndarray) -> None:
        pm = _bgr_to_pixmap(bgr)
        # Fast scale for live video; still looks clean at typical sizes
        scaled = pm.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.setPixmap(scaled)

    def _map(self, pos) -> tuple[int, int] | None:
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        lw, lh = self.width(), self.height()
        pw, ph = pm.width(), pm.height()
        x0 = (lw - pw) // 2
        y0 = (lh - ph) // 2
        x, y = int(pos.x()), int(pos.y())
        if not (x0 <= x < x0 + pw and y0 <= y < y0 + ph):
            return None
        fx = int((x - x0) * self._src_w / max(pw, 1))
        fy = int((y - y0) * self._src_h / max(ph, 1))
        return (
            max(0, min(self._src_w - 1, fx)),
            max(0, min(self._src_h - 1, fy)),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        mapped = self._map(event.position())
        if mapped is None:
            return
        self._down = True
        self._drag = False
        self._last = mapped
        self.mouse_event.emit(self.side, mapped[0], mapped[1], "down", False)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._down:
            return
        mapped = self._map(event.position())
        if mapped is None or self._last is None:
            return
        if abs(mapped[0] - self._last[0]) + abs(mapped[1] - self._last[1]) >= 2:
            self._drag = True
            self.mouse_event.emit(self.side, mapped[0], mapped[1], "drag", True)
        self._last = mapped

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._down:
            return
        mapped = self._map(event.position()) or self._last
        self._down = False
        if mapped is not None:
            self.mouse_event.emit(self.side, mapped[0], mapped[1], "up", self._drag)
        self._drag = False
        self._last = None


class CallPage(QWidget):
    """In-app Call / replay screen (stacked page — not a separate window)."""

    key_pressed = Signal(int)
    seek_requested = Signal(int)
    speed_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("callWin")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._last_bgr: np.ndarray | None = None
        self._checking = False
        self._scrubbing = False
        self._frame_n = 1
        self._playing = False
        self._speed = 1.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        self.title = QLabel("CALL")
        self.title.setObjectName("callTitle")
        self.detail = QLabel("")
        self.detail.setObjectName("callDetail")
        self.detail.setWordWrap(True)
        self.detail.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum,
        )

        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumHeight(360)
        self.image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image.setStyleSheet(
            "background-color: #0e0e12; border: 1px solid #2a2c34; border-radius: 8px;"
        )

        # Crossing + XYZ strip under the video (must not be height-capped)
        self.metrics = QLabel("")
        self.metrics.setObjectName("callMetrics")
        self.metrics.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.metrics.setWordWrap(True)
        self.metrics.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum,
        )
        self.metrics.setMinimumHeight(64)
        self.metrics.hide()

        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setObjectName("callTimeline")
        self.timeline.setMinimum(0)
        self.timeline.setMaximum(0)
        self.timeline.setSingleStep(1)
        self.timeline.setPageStep(5)
        self.timeline.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.timeline.setFixedHeight(22)
        self.timeline.sliderPressed.connect(self._on_scrub_press)
        self.timeline.sliderReleased.connect(self._on_scrub_release)
        self.timeline.sliderMoved.connect(self._on_scrub_moved)
        self.timeline.valueChanged.connect(self._on_timeline_value)

        self.frame_label = QLabel("0 / 0")
        self.frame_label.setObjectName("callFrame")
        self.frame_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        self.btn_restart = QPushButton("⏮")
        self.btn_step_back = QPushButton("◀")
        self.btn_play = QPushButton("▶")
        self.btn_step_fwd = QPushButton("▸")
        self.btn_save = QPushButton("Save")
        for b, tip in (
            (self.btn_restart, "Restart (R)"),
            (self.btn_step_back, "Back one frame (←)"),
            (self.btn_play, "Play / Pause (Space)"),
            (self.btn_step_fwd, "Forward one frame (→)"),
            (self.btn_save, "Save recording (K)"),
        ):
            b.setObjectName("transportBtn")
            b.setToolTip(tip)
            b.setAutoDefault(False)
            b.setDefault(False)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.speed_group = QButtonGroup(self)
        self.speed_group.setExclusive(True)
        self._speed_btns: dict[float, QPushButton] = {}
        speed_btns: list[QPushButton] = []
        for label, speed in REPLAY_SPEEDS:
            btn = QPushButton(label)
            btn.setObjectName("speedBtn")
            btn.setCheckable(True)
            btn.setAutoDefault(False)
            btn.setDefault(False)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(f"Speed {label}")
            if abs(speed - 1.0) < 1e-6:
                btn.setChecked(True)
            self.speed_group.addButton(btn)
            self._speed_btns[speed] = btn
            speed_btns.append(btn)
            btn.clicked.connect(lambda _=False, s=speed: self._on_speed_clicked(s))

        # One leave CTA — Enter / Esc / Close all return to live
        self.btn_close = QPushButton("Close")
        self.btn_replay = QPushButton("Replay")
        for b in (self.btn_close, self.btn_replay):
            b.setObjectName("callAction")
            b.setAutoDefault(False)
            b.setDefault(False)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.setToolTip("Return to live (Enter / Esc)")
        # Compat aliases (older checking-mode helpers)
        self.btn_back = self.btn_close
        self.btn_skip = self.btn_close

        # Two clear rows so timeline + speeds never get crushed
        self.controls = QWidget()
        controls_col = QVBoxLayout(self.controls)
        controls_col.setContentsMargins(0, 2, 0, 0)
        controls_col.setSpacing(6)

        # Row 1: full-width timeline
        row_timeline = QHBoxLayout()
        row_timeline.setSpacing(8)
        row_timeline.addWidget(self.timeline, 1)
        row_timeline.addWidget(self.frame_label)
        controls_col.addLayout(row_timeline)

        # Row 2: transport · speeds · leave actions (always available)
        row_btns = QHBoxLayout()
        row_btns.setSpacing(6)
        for b in (
            self.btn_restart, self.btn_step_back, self.btn_play, self.btn_step_fwd,
        ):
            row_btns.addWidget(b)
        row_btns.addSpacing(10)
        speed_lbl = QLabel("Speed")
        speed_lbl.setObjectName("muted")
        self._speed_label = speed_lbl
        row_btns.addWidget(speed_lbl)
        for b in speed_btns:
            row_btns.addWidget(b)
        row_btns.addStretch(1)
        row_btns.addWidget(self.btn_save)
        row_btns.addWidget(self.btn_close)
        row_btns.addWidget(self.btn_replay)
        controls_col.addLayout(row_btns)

        layout.addWidget(self.title)
        layout.addWidget(self.detail)
        layout.addWidget(self.image, 1)
        layout.addWidget(self.metrics)
        layout.addWidget(self.controls)

        self.btn_play.clicked.connect(lambda: self.key_pressed.emit(ord(" ")))
        self.btn_restart.clicked.connect(lambda: self.key_pressed.emit(ord("r")))
        self.btn_save.clicked.connect(lambda: self.key_pressed.emit(ord("k")))
        self.btn_step_back.clicked.connect(lambda: self.key_pressed.emit(81))
        self.btn_step_fwd.clicked.connect(lambda: self.key_pressed.emit(83))
        self.btn_close.clicked.connect(self._request_close)
        self.btn_replay.clicked.connect(lambda: self.key_pressed.emit(ord("i")))
        self.set_replay_transport_visible(False)

    def _request_close(self) -> None:
        """Leave Call — Enter / Esc / Close all return to live."""
        self.key_pressed.emit(13)

    def _on_speed_clicked(self, speed: float) -> None:
        self.speed_requested.emit(float(speed))

    def _on_scrub_press(self) -> None:
        self._scrubbing = True

    def _on_scrub_release(self) -> None:
        self._scrubbing = False
        self.seek_requested.emit(int(self.timeline.value()))

    def _on_scrub_moved(self, value: int) -> None:
        self._update_frame_label(int(value), self._frame_n)
        if self._scrubbing:
            self.seek_requested.emit(int(value))

    def _on_timeline_value(self, value: int) -> None:
        if not self._scrubbing:
            self._update_frame_label(int(value), self._frame_n)

    def _update_frame_label(self, frame_i: int, frame_n: int) -> None:
        n = max(1, int(frame_n))
        i = max(0, min(int(frame_i), n - 1))
        text = f"{i + 1} / {n}"
        if self.frame_label.text() != text:
            self.frame_label.setText(text)

    def set_replay_transport_visible(self, visible: bool) -> None:
        """Show timeline / transport / speeds only during instant replay."""
        vis = bool(visible)
        # Keep Close (+ Replay when not replaying); hide scrub/transport otherwise
        widgets = [
            self.btn_restart, self.btn_step_back, self.btn_play, self.btn_step_fwd,
            self.btn_save, self.timeline, self.frame_label,
            *self._speed_btns.values(),
        ]
        if getattr(self, "_speed_label", None) is not None:
            widgets.append(self._speed_label)
        for w in widgets:
            w.setVisible(vis)
        self.btn_close.setVisible(True)
        if not self._checking:
            self.btn_replay.setVisible(not vis)
        if not vis:
            self.set_replay_metrics(None)
            self._scrubbing = False

    def set_replay_transport_state(
        self,
        *,
        frame_i: int,
        frame_n: int,
        playing: bool,
        speed: float,
    ) -> None:
        """Keep slider / play label / speed chips in sync with the app loop."""
        # Always force transport on while we have a frame count (replay active)
        if not self.timeline.isVisible() and not self._checking:
            self.set_replay_transport_visible(True)

        n = max(1, int(frame_n))
        i = max(0, min(int(frame_i), n - 1))
        self._frame_n = n
        self._playing = bool(playing)
        self._speed = float(speed)

        play_txt = "⏸" if self._playing else "▶"
        if self.btn_play.text() != play_txt:
            self.btn_play.setText(play_txt)

        # Don't fight the user while dragging the timeline
        if not self._scrubbing:
            if self.timeline.maximum() != max(0, n - 1):
                self.timeline.blockSignals(True)
                self.timeline.setMaximum(max(0, n - 1))
                self.timeline.blockSignals(False)
            if self.timeline.value() != i:
                self.timeline.blockSignals(True)
                self.timeline.setValue(i)
                self.timeline.blockSignals(False)
            self._update_frame_label(i, n)

        # Highlight nearest speed preset
        best = min(REPLAY_SPEEDS, key=lambda kv: abs(kv[1] - self._speed))[1]
        for spd, btn in self._speed_btns.items():
            want = abs(spd - best) < 1e-6
            if btn.isChecked() != want:
                btn.blockSignals(True)
                btn.setChecked(want)
                btn.blockSignals(False)
            if not btn.isVisible() and not self._checking:
                btn.show()

    def set_replay_metrics(self, text: str | None) -> None:
        """Per-frame distance/coords strip above the buttons (replay only)."""
        t = (text or "").strip()
        if t:
            if self.metrics.text() != t:
                self.metrics.setText(t)
            if not self.metrics.isVisible():
                self.metrics.show()
        else:
            if self.metrics.text():
                self.metrics.clear()
            if self.metrics.isVisible():
                self.metrics.hide()

    def set_checking_mode(self, checking: bool) -> None:
        """Loading / process: hide Replay transport; keep Close reachable."""
        self._checking = bool(checking)
        self.btn_close.setVisible(True)
        if self._checking:
            self.btn_replay.hide()
            self.set_replay_transport_visible(False)
            self.set_replay_metrics(None)
            self.btn_close.setText("Close")
        else:
            self.btn_replay.show()
            self.btn_close.setText("Close")

    def set_queue_next(self, waiting: int) -> None:
        """Close becomes Next when more clips are queued."""
        n = max(0, int(waiting))
        if n > 0:
            self.btn_close.setText(f"Next  ·  {n} waiting")
        else:
            self.btn_close.setText("Close")

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._last_bgr is not None:
            self.set_frame(self._last_bgr)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        text = event.text()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._request_close()
        elif key == Qt.Key.Key_Escape:
            self.key_pressed.emit(27)
        elif key == Qt.Key.Key_Space:
            self.key_pressed.emit(ord(" "))
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_A):
            self.key_pressed.emit(81)  # step back (matches OpenCV left)
        elif key in (Qt.Key.Key_Right, Qt.Key.Key_D):
            self.key_pressed.emit(83)  # step forward
        elif key == Qt.Key.Key_Home:
            # Same as main window Home — leave Call and return to Start
            self.key_pressed.emit(1004)
        elif text == "1":
            self.speed_requested.emit(1.0)
        elif text == "2":
            self.speed_requested.emit(0.5)
        elif text == "3":
            self.speed_requested.emit(0.25)
        elif text == "4":
            self.speed_requested.emit(0.125)
        elif text and len(text) == 1 and text.isprintable():
            self.key_pressed.emit(ord(text.lower()))
        else:
            super().keyPressEvent(event)

    def show_call(self, title: str, detail: str, color: str | None = None) -> None:
        # Labels only — MainWindow switches the stacked page.
        if self.title.text() != title:
            self.title.setText(title)
        if self.detail.text() != (detail or ""):
            self.detail.setText(detail or "")
        if color:
            css = f"color: {color}; font-size: 22px; font-weight: 700;"
            if self.title.styleSheet() != css:
                self.title.setStyleSheet(css)
        elif not self.title.styleSheet():
            self.title.setStyleSheet(
                "font-size: 22px; font-weight: 700; color: #f0aa50;"
            )

    def set_frame(self, bgr: np.ndarray | None) -> None:
        if bgr is None or bgr.size == 0:
            return
        self._last_bgr = bgr
        pm = _bgr_to_pixmap(bgr)
        target = self.image.size()
        if target.width() < 40 or target.height() < 40:
            target = pm.size()
        # Fast scale — SmoothTransformation every replay frame dropped us to ~3 fps
        self.image.setPixmap(
            pm.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        )


class MainWindow(QMainWindow):
    # Stacked pages: 0=start, 1=live, 2=call/replay
    PAGE_START = 0
    PAGE_MAIN = 1
    PAGE_CALL = 2

    def __init__(self, start_info: dict[str, Any], width: int, height: int) -> None:
        super().__init__()
        self.setWindowTitle("Hawkeye")
        self.resize(width, height)
        self.setMinimumSize(1000, 700)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._keys: list[int] = []
        self._mouse: list[MouseEvent] = []
        self._seeks: list[int] = []
        self._speeds: list[float] = []
        self._quit = False
        self.page = "start"
        # Synthetic key codes (avoid clashing with Align [ ] H-angle in live)
        self.KEY_ROT_L = 1001
        self.KEY_ROT_R = 1002
        self.KEY_DEMO = 1003
        self.KEY_HOME = 1004
        self.KEY_CONFIG = KEY_CONFIG
        self._config_values: dict[str, Any] = dict(start_info.get("config") or {})
        self._pending_config: dict[str, Any] | None = None
        self._pending_demo: str | None = None

        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.stack = QStackedWidget()
        root_layout.addWidget(self.stack)

        self.page_start = self._build_start(start_info)
        self.page_main = self._build_main()
        self.call = CallPage(self)
        self.stack.addWidget(self.page_start)
        self.stack.addWidget(self.page_main)
        self.stack.addWidget(self.call)

        self.call.key_pressed.connect(self._push_key)
        self.call.seek_requested.connect(self._push_seek)
        self.call.speed_requested.connect(self._push_speed)

    def _build_start(self, info: dict[str, Any]) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(48, 40, 48, 40)
        layout.setSpacing(14)

        brand = QLabel("HAWKEYE")
        brand.setObjectName("brand")
        sub = QLabel("Line up the posts, then watch for the ball")
        sub.setObjectName("subtitle")
        layout.addWidget(brand)
        layout.addWidget(sub)
        layout.addSpacing(10)

        ready = bool(info.get("plane_ready"))
        cards = QHBoxLayout()
        cards.setSpacing(16)

        session = QFrame()
        session.setObjectName("card")
        s_lay = QVBoxLayout(session)
        s_lay.setContentsMargins(22, 20, 22, 20)
        s_lay.setSpacing(8)
        s_title = QLabel("SESSION")
        s_title.setObjectName("section")
        s_head = QLabel("Ready to watch" if ready else "Next: line up the posts")
        s_head.setObjectName("headline")
        s_head.setStyleSheet(
            f"color: {'#78c88c' if ready else '#4aa3c8'}; font-size: 18px; font-weight: 600;"
        )
        s_lay.addWidget(s_title)
        s_lay.addWidget(s_head)
        steps = (
            [
                "1. Start — live dual cameras",
                "2. D — watch for shots",
                "3. A — re-line posts if needed",
                "4. Q — quit",
            ]
            if ready
            else [
                "1. Start — live view, then mark both posts",
                "2. LEFT: far BOTTOM→TOP, then near BOTTOM→TOP",
                "3. RIGHT: far BOTTOM→TOP, then near BOTTOM→TOP",
                "4. Plane locks from your marks — Enter when yellow looks right",
            ]
        )
        for line in steps:
            lab = QLabel(line)
            lab.setObjectName("body")
            s_lay.addWidget(lab)
        s_lay.addStretch(1)
        mode = QLabel(f"Mode  {info.get('mode_label', 'From Pi')}")
        mode.setObjectName("muted")
        s_lay.addWidget(mode)
        cards.addWidget(session, 1)

        rig = QFrame()
        rig.setObjectName("card")
        r_lay = QVBoxLayout(rig)
        r_lay.setContentsMargins(22, 20, 22, 20)
        r_lay.setSpacing(6)
        r_title = QLabel("RIG")
        r_title.setObjectName("section")
        r_lay.addWidget(r_title)
        rows = [
            ("Goal", str(info.get("goal_txt") or "—")),
            (
                "Baseline",
                f"{info['baseline_m']:.2f} m" if info.get("baseline_m") is not None else "—",
            ),
            (
                "Behind",
                f"{info['behind_m'] * 100:.0f} cm" if info.get("behind_m") is not None else "—",
            ),
            (
                "H angle",
                f"{info['h_angle_deg']:+.0f}°" if info.get("h_angle_deg") is not None else "—",
            ),
            (
                "V angle",
                f"{info['v_angle_deg']:.0f}° up" if info.get("v_angle_deg") is not None else "—",
            ),
            ("Plane", "Locked" if ready else "Not set"),
            ("Model", str(info.get("model_name") or "—")),
        ]
        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(8)
        self._rig_value_labels: dict[str, QLabel] = {}
        for i, (lab, val) in enumerate(rows):
            a = QLabel(lab)
            a.setObjectName("muted")
            b = QLabel(val)
            b.setObjectName("body")
            grid.addWidget(a, i, 0)
            grid.addWidget(b, i, 1)
            self._rig_value_labels[lab] = b
        r_lay.addLayout(grid)
        r_lay.addStretch(1)
        cards.addWidget(rig, 1)
        layout.addLayout(cards)

        calls = QFrame()
        calls.setObjectName("card")
        c_lay = QVBoxLayout(calls)
        c_lay.setContentsMargins(22, 18, 22, 18)
        c_title = QLabel("WHAT CALLS MEAN")
        c_title.setObjectName("section")
        c_lay.addWidget(c_title)
        row = QHBoxLayout()
        left = QVBoxLayout()
        for text, color in (
            ("GOAL — ball crossed between the posts", "#78c88c"),
            ("WIDE — crossed outside the posts", "#f05a5a"),
        ):
            lab = QLabel(text)
            lab.setStyleSheet(f"color: {color}; font-size: 14px;")
            left.addWidget(lab)
        right = QVBoxLayout()
        for text in (
            "NO DEPTH — not locked in both cams",
            "NO GOAL — tracked, never reached plane",
        ):
            lab = QLabel(text)
            lab.setStyleSheet("color: #f0aa50; font-size: 14px;")
            right.addWidget(lab)
        row.addLayout(left, 1)
        row.addLayout(right, 1)
        c_lay.addLayout(row)
        layout.addWidget(calls)

        layout.addSpacing(6)
        start_row = QHBoxLayout()
        start_row.setSpacing(10)
        self.btn_start = QPushButton("Start")
        self.btn_start.setObjectName("cta")
        self.btn_start.setFixedWidth(170)
        self.btn_start.setToolTip("Enter live dual-camera view (or play this video pair)")
        self.btn_start.clicked.connect(self._start_clicked)
        self.btn_config = QPushButton("Config")
        self.btn_config.setFixedWidth(120)
        self.btn_config.setToolTip("Edit hawkeye.toml rig / pipeline values")
        self.btn_config.clicked.connect(self._config_clicked)
        self.btn_demo = QPushButton("Demo clip")
        self.btn_demo.setFixedWidth(150)
        self.btn_demo.setToolTip(
            "Pick a bundled sample under samples/demo_* (GOAL / NO GOAL / …)"
        )
        self.btn_demo.clicked.connect(self._demo_clicked)
        demo_ok = bool(info.get("demo_available", False))
        self.btn_demo.setEnabled(demo_ok)
        self.btn_demo.setVisible(demo_ok)
        self.btn_quit_start = QPushButton("Quit")
        self.btn_quit_start.setFixedWidth(110)
        self.btn_quit_start.setToolTip("Exit Hawkeye")
        self.btn_quit_start.clicked.connect(self._quit_clicked)
        start_row.addWidget(self.btn_start)
        start_row.addWidget(self.btn_config)
        start_row.addWidget(self.btn_demo)
        start_row.addWidget(self.btn_quit_start)
        start_row.addStretch(1)
        layout.addLayout(start_row)

        hint = QLabel(
            str(
                info.get("hint")
                or "Start = live   ·   Config = edit toml   ·   Q quit"
            )
        )
        hint.setObjectName("muted")
        layout.addWidget(hint)
        layout.addStretch(1)
        return page

    def _build_main(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(10)

        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(54)
        h = QHBoxLayout(header)
        h.setContentsMargins(14, 8, 14, 8)
        h.setSpacing(10)
        brand = QLabel("HAWKEYE")
        brand.setStyleSheet("font-size: 17px; font-weight: 700;")
        self.hud_mode = QLabel("LIVE")
        self.hud_mode.setStyleSheet(_chip_style("#4aa3c8"))
        self.hud_phase = QLabel("VIEW ONLY")
        self.hud_phase.setStyleSheet(_chip_style("#9a9ea6"))
        self.hud_posts = QLabel("NEED ALIGN")
        self.hud_posts.setStyleSheet(_chip_style("#f0aa50"))
        self.hud_motion = QLabel("MOTION")
        self.hud_motion.setStyleSheet(_chip_style("#f05a5a"))
        self.hud_motion.hide()
        self.hud_fps = QLabel("0 fps")
        self.hud_fps.setStyleSheet("color: #82d28c; font-weight: 700; font-size: 14px;")
        self.hud_goal = QLabel("")
        self.hud_goal.setObjectName("muted")
        for w in (brand, self.hud_mode, self.hud_phase, self.hud_posts, self.hud_motion):
            h.addWidget(w)
        h.addStretch(1)
        h.addWidget(self.hud_goal)
        h.addSpacing(10)
        h.addWidget(self.hud_fps)
        layout.addWidget(header)

        self.align_strip = QFrame()
        self.align_strip.setObjectName("alignStrip")
        self.align_strip.setMinimumHeight(72)
        a = QHBoxLayout(self.align_strip)
        a.setContentsMargins(16, 12, 16, 12)
        a.setSpacing(14)
        copy_col = QVBoxLayout()
        copy_col.setSpacing(4)
        self.align_steps = QLabel("")
        self.align_steps.setStyleSheet(
            "color: #6a6e76; font-size: 12px; font-weight: 700; letter-spacing: 1px;"
        )
        self.align_title = QLabel("")
        self.align_title.setStyleSheet("color: #4aa3c8; font-size: 17px; font-weight: 700;")
        self.align_detail = QLabel("")
        self.align_detail.setObjectName("muted")
        self.align_detail.setWordWrap(True)
        copy_col.addWidget(self.align_steps)
        copy_col.addWidget(self.align_title)
        copy_col.addWidget(self.align_detail)
        a.addLayout(copy_col, 1)
        self.btn_align_back = QPushButton("Cancel")
        self.btn_align_back.setMinimumHeight(48)
        self.btn_align_back.setMinimumWidth(100)
        self.btn_align_back.setToolTip("Leave Align — Start if unlocked, Watch if posts locked (Esc)")
        self.btn_align_back.clicked.connect(lambda: self._push_key(27))
        self.btn_align_enter = QPushButton("Enter  —  Done")
        self.btn_align_enter.setObjectName("ctaDone")
        self.btn_align_enter.setMinimumHeight(48)
        self.btn_align_enter.setMinimumWidth(168)
        self.btn_align_enter.clicked.connect(lambda: self._push_key(13))
        self.btn_align_enter.hide()
        a.addWidget(self.btn_align_back, 0, Qt.AlignmentFlag.AlignVCenter)
        a.addWidget(self.btn_align_enter, 0, Qt.AlignmentFlag.AlignVCenter)
        self.align_strip.hide()
        layout.addWidget(self.align_strip)

        # Small loading strip — stay on live cams; no full-screen Call takeover
        self.loading_bar = QFrame()
        self.loading_bar.setObjectName("loadingBar")
        self.loading_bar.setFixedHeight(58)
        load_row = QHBoxLayout(self.loading_bar)
        load_row.setContentsMargins(16, 8, 14, 8)
        load_row.setSpacing(12)
        self.loading_text = QLabel("Ball detected…")
        self.loading_text.setObjectName("loadingText")
        self.loading_hint = QLabel("Recording / processing — replay opens when ready")
        self.loading_hint.setObjectName("loadingHint")
        load_copy = QVBoxLayout()
        load_copy.setSpacing(0)
        load_copy.addWidget(self.loading_text)
        load_copy.addWidget(self.loading_hint)
        load_row.addLayout(load_copy, 1)
        self.btn_loading_cancel = QPushButton("Close")
        self.btn_loading_cancel.setObjectName("loadingCancel")
        self.btn_loading_cancel.setToolTip("Dismiss loading — stay on live (Esc)")
        self.btn_loading_cancel.clicked.connect(lambda: self._push_key(27))
        load_row.addWidget(self.btn_loading_cancel)
        self.loading_bar.hide()
        layout.addWidget(self.loading_bar)

        cams = QHBoxLayout()
        cams.setSpacing(12)
        left_col = QVBoxLayout()
        left_col.setSpacing(4)
        self.cam_l_title = QLabel("LEFT")
        self.cam_l_title.setObjectName("camTitle")
        self.cam_l = CamView("L")
        left_col.addWidget(self.cam_l_title)
        left_col.addWidget(self.cam_l, 1)

        right_col = QVBoxLayout()
        right_col.setSpacing(4)
        self.cam_r_title = QLabel("RIGHT")
        self.cam_r_title.setObjectName("camTitle")
        self.cam_r = CamView("R")
        right_col.addWidget(self.cam_r_title)
        right_col.addWidget(self.cam_r, 1)

        cams.addLayout(left_col, 1)
        cams.addLayout(right_col, 1)
        layout.addLayout(cams, 1)

        self.cam_l.mouse_event.connect(self._on_cam_mouse)
        self.cam_r.mouse_event.connect(self._on_cam_mouse)

        footer = QFrame()
        footer.setObjectName("footer")
        footer.setFixedHeight(96)
        f = QVBoxLayout(footer)
        f.setContentsMargins(16, 12, 16, 12)
        f.setSpacing(10)
        self.hud_primary = QLabel("Ready")
        self.hud_primary.setObjectName("status")
        self.hud_primary.setWordWrap(True)
        f.addWidget(self.hud_primary)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_d = QPushButton("D  Watch")
        self.btn_a = QPushButton("A  Re-line")
        self.btn_rot_l = QPushButton("L ⟳")
        self.btn_rot_r = QPushButton("R ⟳")
        self.btn_rot_l.setToolTip("Cycle left-camera rotate / flip")
        self.btn_rot_r.setToolTip("Cycle right-camera rotate / flip")
        self.btn_i = QPushButton("I  Replay")
        self.btn_enter = QPushButton("Enter")
        self.btn_close = QPushButton("Close")
        self.btn_close.setToolTip("Close → Start / dismiss overlay (Esc)")
        self.btn_home = QPushButton("Home")
        self.btn_home.setToolTip("Back to Start menu")
        self.btn_q = QPushButton("Quit")
        self.btn_q.setToolTip("Exit Hawkeye")
        self.btn_d.clicked.connect(lambda: self._push_key(ord("d")))
        self.btn_a.clicked.connect(lambda: self._push_key(ord("a")))
        self.btn_rot_l.clicked.connect(lambda: self._push_key(self.KEY_ROT_L))
        self.btn_rot_r.clicked.connect(lambda: self._push_key(self.KEY_ROT_R))
        self.btn_i.clicked.connect(lambda: self._push_key(ord("i")))
        self.btn_enter.clicked.connect(lambda: self._push_key(13))
        self.btn_close.clicked.connect(self._close_clicked)
        self.btn_home.clicked.connect(self._home_clicked)
        self.btn_q.clicked.connect(self._quit_clicked)
        for b in (
            self.btn_d, self.btn_a, self.btn_rot_l, self.btn_rot_r,
            self.btn_i, self.btn_enter, self.btn_close, self.btn_home, self.btn_q,
        ):
            btns.addWidget(b)
        btns.addStretch(1)
        f.addLayout(btns)
        layout.addWidget(footer)
        return page

    def _start_clicked(self) -> None:
        self._push_key(13)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _demo_clicked(self) -> None:
        # Optional picker when several samples/demo_* folders exist
        try:
            from hawkeye.demo_clip import list_demos

            demos = list_demos()
        except Exception:
            demos = []
        if len(demos) > 1:
            labels = [d.label() for d in demos]
            choice, ok = QInputDialog.getItem(
                self,
                "Demo clip",
                "Choose a bundled sample:",
                labels,
                0,
                False,
            )
            if not ok or not choice:
                self.setFocus(Qt.FocusReason.OtherFocusReason)
                return
            idx = labels.index(choice)
            self._pending_demo = demos[idx].name
        elif len(demos) == 1:
            self._pending_demo = demos[0].name
        else:
            self._pending_demo = None
        self._push_key(self.KEY_DEMO)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _home_clicked(self) -> None:
        self._push_key(self.KEY_HOME)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _config_clicked(self) -> None:
        dlg = ConfigDialog(self._config_values, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            self.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        self._pending_config = dlg.result_values()
        self._push_key(self.KEY_CONFIG)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def update_start_rig(self, info: dict[str, Any]) -> None:
        """Refresh Start RIG labels + cached config after a successful save."""
        if info.get("config") is not None:
            self._config_values = dict(info["config"])
        labels = getattr(self, "_rig_value_labels", None) or {}
        mapping = {
            "Goal": str(info.get("goal_txt") or "—"),
            "Baseline": (
                f"{info['baseline_m']:.2f} m"
                if info.get("baseline_m") is not None
                else "—"
            ),
            "Behind": (
                f"{info['behind_m'] * 100:.0f} cm"
                if info.get("behind_m") is not None
                else "—"
            ),
            "H angle": (
                f"{info['h_angle_deg']:+.0f}°"
                if info.get("h_angle_deg") is not None
                else "—"
            ),
            "V angle": (
                f"{info['v_angle_deg']:.0f}° up"
                if info.get("v_angle_deg") is not None
                else "—"
            ),
        }
        if "plane_ready" in info:
            mapping["Plane"] = "Locked" if info.get("plane_ready") else "Not set"
        if info.get("model_name"):
            mapping["Model"] = str(info["model_name"])
        for lab, text in mapping.items():
            widget = labels.get(lab)
            if widget is not None:
                widget.setText(text)

    def take_pending_config(self) -> dict[str, Any] | None:
        cfg = self._pending_config
        self._pending_config = None
        return cfg

    def take_pending_demo(self) -> str | None:
        name = self._pending_demo
        self._pending_demo = None
        return name

    def _close_clicked(self) -> None:
        """Always-available Close: leave Call/loading/Align, else back to Start."""
        if getattr(self, "page", "") == "call":
            self._push_key(13)
        elif getattr(self, "loading_bar", None) is not None and self.loading_bar.isVisible():
            self._push_key(27)
        elif getattr(self, "align_strip", None) is not None and self.align_strip.isVisible():
            self._push_key(27)
        else:
            # Live Watch / Play — Esc returns to Start
            self._push_key(27)

    def _push_key(self, code: int) -> None:
        self._keys.append(int(code))

    def _push_seek(self, frame_i: int) -> None:
        self._seeks.append(int(frame_i))

    def _push_speed(self, speed: float) -> None:
        self._speeds.append(float(speed))

    def _quit_clicked(self) -> None:
        # Flag first so the live loop exits even if close is delayed
        self._quit = True
        self._keys.clear()
        self._keys.append(ord("q"))
        self.close()

    def _on_cam_mouse(self, side: str, x: int, y: int, kind: str, dragging: bool) -> None:
        self._mouse.append(MouseEvent(side=side, x=x, y=y, kind=kind, dragging=dragging))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        text = event.text()
        if key == Qt.Key.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._push_key(13)
        elif key == Qt.Key.Key_Escape:
            # Esc always leaves (Close). F11 toggles fullscreen — don't eat Esc.
            self._push_key(27)
        elif key == Qt.Key.Key_Home:
            self._push_key(self.KEY_HOME)
        elif key == Qt.Key.Key_Backspace:
            self._push_key(8)
        elif key == Qt.Key.Key_Space:
            self._push_key(ord(" "))
        elif text and len(text) == 1 and text.isprintable():
            self._push_key(ord(text.lower()))
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._quit = True
        super().closeEvent(event)

    def show_page(self, name: str) -> None:
        """Switch stacked screen: start | main | call."""
        self.page = name
        idx = {
            "start": self.PAGE_START,
            "main": self.PAGE_MAIN,
            "call": self.PAGE_CALL,
        }.get(name, self.PAGE_MAIN)
        self.stack.setCurrentIndex(idx)
        if name == "call":
            self.call.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            self.setFocus(Qt.FocusReason.OtherFocusReason)


class HawkeyeShell:
    """
    Qt dual-cam shell for live / from-pi.

        shell = HawkeyeShell(1440, 900)
        shell.build(start_info={...})
        while shell.running:
            shell.set_cameras(l, r)
            shell.set_state(...)
            shell.render()
            key = shell.poll_key()
        shell.shutdown()
    """

    def __init__(
        self,
        width: int = 1440,
        height: int = 900,
        *,
        title: str = "Hawkeye",
        cam_w: int = 640,
        cam_h: int = 480,
        call_w: int = 960,
        call_h: int = 400,
    ) -> None:
        self.viewport_w = int(width)
        self.viewport_h = int(height)
        self.title = title
        self.cam_w = int(cam_w)
        self.cam_h = int(cam_h)
        self.call_w = int(call_w)
        self.call_h = int(call_h)

        self.app: QApplication | None = None
        self.win: MainWindow | None = None
        self.state = ShellState()
        self._built = False
        self._on_start: Callable[[], None] | None = None
        self._page = "start"

    def build(self, *, start_info: dict[str, Any] | None = None) -> None:
        if self._built:
            return
        self.app = QApplication.instance() or QApplication([])
        self.app.setStyle("Fusion")
        self.app.setStyleSheet(STYLESHEET)
        self.app.setFont(QFont("Segoe UI", 11))

        self.win = MainWindow(start_info or {}, self.viewport_w, self.viewport_h)
        self.win.setWindowTitle(self.title)
        self.win.showFullScreen()
        self.win.raise_()
        self.win.activateWindow()
        self.win.setFocus(Qt.FocusReason.OtherFocusReason)
        self._built = True
        self.show_start()

    def shutdown(self) -> None:
        if self.win is not None:
            self.win.close()
            self.win = None
        self._built = False

    @property
    def running(self) -> bool:
        if not self._built or self.win is None:
            return False
        if self.win._quit:
            return False
        return self.win.isVisible()

    def request_quit(self) -> None:
        if self.win is not None:
            self.win._quit = True
            self.win.close()

    def render(self) -> None:
        if self.app is not None:
            self.app.processEvents()

    def sleep(self, seconds: float) -> bool:
        """
        Sleep while pumping Qt so Quit/Close stay responsive.
        Returns False if the user quit during the wait.
        """
        end = time.time() + max(0.0, float(seconds))
        while time.time() < end:
            if not self.running:
                return False
            self.render()
            left = end - time.time()
            if left <= 0.0:
                break
            time.sleep(min(0.016, left))
        return self.running

    def show_start(self) -> None:
        self._page = "start"
        self.state.call_visible = False
        if self.win is not None:
            self.win.show_page("start")

    def poll_config(self) -> dict[str, Any] | None:
        """Pending Config dialog result (once), or None."""
        if self.win is None:
            return None
        return self.win.take_pending_config()

    def poll_demo(self) -> str | None:
        """Pending Demo picker name (once), or None for default."""
        if self.win is None:
            return None
        return self.win.take_pending_demo()

    def update_start_info(self, info: dict[str, Any]) -> None:
        """Refresh Start RIG card after config save."""
        if self.win is not None:
            self.win.update_start_rig(info)

    def show_main(self) -> None:
        self._page = "main"
        self.state.call_visible = False
        if self.win is not None:
            self.win.show_page("main")

    def show_call_page(self) -> None:
        self._page = "call"
        self.state.call_visible = True
        if self.win is not None:
            if self.win.page != "call":
                self.win.show_page("call")
                self.win.setWindowTitle(f"{self.title}  ·  Call")

    def set_on_start(self, cb: Callable[[], None]) -> None:
        self._on_start = cb

    def set_cameras(self, left: np.ndarray | None, right: np.ndarray | None) -> None:
        if self.win is None:
            return
        self.win.cam_l.set_frame(left)
        self.win.cam_r.set_frame(right)

    def set_call_frame(self, frame: np.ndarray | None) -> None:
        if self.win is not None:
            self.win.call.set_frame(frame)

    def show_call(
        self,
        title: str,
        detail: str = "",
        *,
        color: tuple[int, int, int] | None = None,
        replay: bool = False,
        queue_waiting: int = 0,
        checking: bool = False,
    ) -> None:
        self.state.call_visible = True
        self.state.call_title = title
        self.state.call_detail = detail
        if self.win is None:
            return
        css = None
        if color is not None:
            b, g, r = color
            css = f"#{r:02x}{g:02x}{b:02x}"
        else:
            t = title.upper()
            if "GOAL" in t:
                css = "#78c88c"
            elif "WIDE" in t:
                css = "#f05a5a"
            elif any(k in t for k in ("NO DEPTH", "NO GOAL", "NO CROSS", "SHORT", "POST", "CHECK")):
                css = "#f0aa50"
        qn = max(0, int(queue_waiting))
        shown_detail = (detail or "").strip()
        if qn > 0 and not checking:
            qbit = f"{qn} more waiting — Enter for next"
            shown_detail = f"{shown_detail}  ·  {qbit}" if shown_detail else qbit
        # Keep Call header short and readable
        if len(shown_detail) > 96:
            shown_detail = shown_detail[:93] + "…"
        self.win.call.show_call(title, shown_detail, css)
        # Order matters: leave checking first, then show/hide transport for replay
        self.win.call.set_checking_mode(bool(checking))
        if checking:
            self.win.call.set_replay_transport_visible(False)
        else:
            self.win.call.set_replay_transport_visible(bool(replay))
        self.win.call.set_queue_next(qn)
        # Same window — switch stacked screen (no popup)
        self.show_call_page()
        self._sync()

    def set_call_metrics(self, text: str | None) -> None:
        """Update per-frame distance/coords above Call transport buttons."""
        if self.win is not None:
            self.win.call.set_replay_metrics(text)

    def set_call_transport(
        self,
        *,
        frame_i: int,
        frame_n: int,
        playing: bool,
        speed: float,
    ) -> None:
        """Sync Call timeline / play / speed chips with the current replay frame."""
        if self.win is not None:
            self.win.call.set_replay_transport_state(
                frame_i=frame_i,
                frame_n=frame_n,
                playing=playing,
                speed=speed,
            )

    def hide_call(self) -> None:
        self.state.call_visible = False
        if self.win is not None:
            self.win.call.set_checking_mode(False)
            self.win.call.set_replay_transport_visible(False)
            self.win.call.set_replay_metrics(None)
            self.win.setWindowTitle(self.title)
            # Back to live dual-cam screen in the same window
            self.show_main()
            self._sync()

    def set_loading(
        self,
        active: bool,
        message: str = "Preparing replay…",
        *,
        hint: str = "Replay opens when ready · Close / Esc to stay on live",
    ) -> None:
        """
        Small on-main loading strip. Keeps dual cams visible — no Call takeover.
        """
        self.state.loading = bool(active)
        self.state.loading_msg = (message or "").strip() if active else ""
        if self.win is None:
            return
        bar = getattr(self.win, "loading_bar", None)
        if bar is None:
            return
        if active:
            msg = self.state.loading_msg or "Preparing replay…"
            if self.win.loading_text.text() != msg:
                self.win.loading_text.setText(msg)
            tip = (hint or "").strip()
            if tip and self.win.loading_hint.text() != tip:
                self.win.loading_hint.setText(tip)
            if not bar.isVisible():
                bar.show()
            # Prefer live page while loading
            if self.win.page == "call" and not self.state.call_visible:
                self.show_main()
        else:
            if bar.isVisible():
                bar.hide()

    def set_state(
        self,
        *,
        primary: str | None = None,
        keys: list[str] | None = None,
        mode: str | None = None,
        phase: str | None = None,
        aligned: bool | None = None,
        fps: float | None = None,
        toast: str | None = None,
        align_title: str | None = None,
        align_detail: str | None = None,
        align_ready: bool | None = None,
        align_side: str | None = None,
        align_step: int | None = None,
        detect_on: bool | None = None,
        motion_on: bool | None = None,
        recording: bool | None = None,
        goal_txt: str | None = None,
        extra: str | None = None,
    ) -> None:
        s = self.state
        if primary is not None:
            s.primary = primary
        if keys is not None:
            s.keys = list(keys)
        if mode is not None:
            s.mode = mode
        if phase is not None:
            s.phase = phase
        if aligned is not None:
            s.aligned = aligned
        if fps is not None:
            s.fps = fps
        if toast is not None:
            s.toast = toast
        if align_title is not None:
            s.align_title = align_title
        if align_detail is not None:
            s.align_detail = align_detail
        if align_ready is not None:
            s.align_ready = align_ready
        if align_side is not None:
            s.align_side = align_side
        if align_step is not None:
            s.align_step = int(align_step)
        if detect_on is not None:
            s.detect_on = detect_on
        if motion_on is not None:
            s.motion_on = motion_on
        if recording is not None:
            s.recording = recording
        if goal_txt is not None:
            s.goal_txt = goal_txt
        if extra is not None:
            s.extra = extra
        self._sync()

    def _sync(self) -> None:
        if self.win is None:
            return
        w = self.win
        s = self.state

        mode = (s.mode or "LIVE").upper()
        phase = (s.phase or "").upper()
        w.hud_mode.setText(mode)
        w.hud_mode.setStyleSheet(
            _chip_style("#f0aa50") if mode == "ALIGN" else _chip_style("#4aa3c8")
        )

        # Align / check / call beat "watching" so the chip matches what to do now
        aligning = bool(s.align_title) or mode == "ALIGN" or phase in ("LINE UP", "ALIGN")
        ready = bool(s.align_ready) and aligning
        if aligning:
            phase_txt, phase_fg = ("READY", "#78c88c") if ready else ("LINE UP", "#f0aa50")
        elif phase in ("CHECKING", "CALL", "RESULT", "REPLAY"):
            phase_txt, phase_fg = phase, "#f0aa50"
        elif s.detect_on:
            phase_txt, phase_fg = "WATCHING", "#82d28c"
        else:
            phase_txt, phase_fg = "VIEW ONLY", "#9a9ea6"
        w.hud_phase.setText(phase_txt)
        w.hud_phase.setStyleSheet(_chip_style(phase_fg))

        w.hud_posts.setText("POSTS OK" if s.aligned else "NEED ALIGN")
        w.hud_posts.setStyleSheet(
            _chip_style("#78c88c") if s.aligned else _chip_style("#f0aa50")
        )
        if s.recording:
            w.hud_motion.setText("REC")
            w.hud_motion.setStyleSheet(_chip_style("#f05a5a"))
            w.hud_motion.show()
        elif s.motion_on:
            w.hud_motion.setText("MOTION")
            w.hud_motion.setStyleSheet(_chip_style("#f0aa50"))
            w.hud_motion.show()
        else:
            w.hud_motion.hide()
        w.hud_fps.setText(f"{s.fps:.0f} fps")
        w.hud_goal.setText(s.goal_txt or "")

        status = s.toast if s.toast else (s.primary or "Ready")
        if s.loading and not s.toast:
            status = s.loading_msg or "Preparing replay…"
        elif ready and not s.toast:
            status = "Plane locked — Enter when it looks right"
        elif s.recording and not s.toast and not aligning:
            status = "Recording…"
        elif s.motion_on and not s.toast and not aligning:
            status = "Motion — checking for ball…"
        w.hud_primary.setText(status)
        if s.loading and not s.toast:
            w.hud_primary.setStyleSheet("font-size: 17px; color: #f0aa50; font-weight: 600;")
        elif ready and not s.toast:
            w.hud_primary.setStyleSheet("font-size: 17px; color: #78c88c;")
        elif s.toast:
            w.hud_primary.setStyleSheet("font-size: 17px; color: #f0aa50;")
        else:
            w.hud_primary.setStyleSheet("font-size: 17px; color: #f0f0f4;")

        w.btn_d.setText("D  Stop" if s.detect_on and not aligning else "D  Watch")
        w.btn_d.setEnabled(not aligning)
        w.btn_enter.setObjectName("")
        if ready:
            w.btn_enter.setText("Enter  —  Done")
            w.btn_enter.setObjectName("ctaDone")
            w.btn_enter.setEnabled(True)
        elif aligning:
            w.btn_enter.setText("Enter")
            w.btn_enter.setEnabled(False)
        elif s.call_visible:
            w.btn_enter.setText("Enter  Close")
            w.btn_enter.setEnabled(True)
        else:
            w.btn_enter.setText("Enter")
            w.btn_enter.setEnabled(True)
        # Re-polish after objectName change
        w.btn_enter.style().unpolish(w.btn_enter)
        w.btn_enter.style().polish(w.btn_enter)
        w.btn_i.setEnabled(s.call_visible or phase in ("CALL", "RESULT", "REPLAY", "CHECKING"))

        side = (s.align_side or "").upper()
        if aligning and side == "L":
            w.cam_l_title.setText("LEFT  ·  click here")
            w.cam_l_title.setObjectName("camTitleActive")
            w.cam_r_title.setText("RIGHT")
            w.cam_r_title.setObjectName("camTitle")
        elif aligning and side == "R":
            w.cam_l_title.setText("LEFT")
            w.cam_l_title.setObjectName("camTitle")
            w.cam_r_title.setText("RIGHT  ·  click here")
            w.cam_r_title.setObjectName("camTitleActive")
        else:
            w.cam_l_title.setText("LEFT")
            w.cam_l_title.setObjectName("camTitle")
            w.cam_r_title.setText("RIGHT")
            w.cam_r_title.setObjectName("camTitle")
        for lab in (w.cam_l_title, w.cam_r_title):
            lab.style().unpolish(lab)
            lab.style().polish(lab)

        if aligning:
            w.align_strip.show()
            step = max(0, min(8, int(s.align_step)))
            dots = []
            for i in range(8):
                if ready or i < step:
                    dots.append("●")
                elif i == step:
                    dots.append("◉")
                else:
                    dots.append("○")
            if ready:
                phase_tag = "READY"
            elif step < 4:
                phase_tag = "LEFT"
            else:
                phase_tag = "RIGHT"
            checklist = "FAR post → NEAR post → Enter when yellow matches wood"
            w.align_steps.setText(
                "  ".join(dots)
                + (
                    f"   READY  ·  {checklist}"
                    if ready
                    else f"   {phase_tag}  {min(step + 1, 8)}/8  ·  {checklist}"
                )
            )
            w.align_title.setText(
                s.align_title or ("Looks good? Press Enter" if ready else "Line up both posts")
            )
            w.align_detail.setText(
                s.align_detail
                or (
                    "Plane locked · drag to nudge · cams behind goal · Enter finishes"
                    if ready
                    else checklist
                )
            )
            if getattr(w, "btn_align_back", None) is not None:
                w.btn_align_back.show()
                if ready:
                    w.btn_align_back.setText("Close")
                    w.btn_align_back.setToolTip("Back to Watch (Esc)")
                else:
                    w.btn_align_back.setText("Cancel")
                    w.btn_align_back.setToolTip("Cancel Align — back to Start (Esc)")
            if ready:
                w.align_strip.setObjectName("alignStripReady")
                w.align_title.setStyleSheet(
                    "color: #78c88c; font-size: 18px; font-weight: 700;"
                )
                w.btn_align_enter.show()
            else:
                w.align_strip.setObjectName("alignStrip")
                w.align_title.setStyleSheet(
                    "color: #4aa3c8; font-size: 17px; font-weight: 700;"
                )
                w.btn_align_enter.hide()
            w.align_strip.style().unpolish(w.align_strip)
            w.align_strip.style().polish(w.align_strip)
        else:
            w.align_strip.hide()
            w.btn_align_enter.hide()
            if getattr(w, "btn_align_back", None) is not None:
                w.btn_align_back.hide()

        # Close on every screen (live, Align, loading, Call) — not the same as Quit
        if getattr(w, "btn_close", None) is not None:
            w.btn_close.setVisible(True)
            w.btn_close.setEnabled(True)
            if s.loading:
                w.btn_close.setText("Close")
                w.btn_close.setToolTip("Dismiss processing — stay on live (Esc)")
            elif aligning:
                w.btn_close.setText("Close")
                w.btn_close.setToolTip("Leave Align (Esc)")
            elif s.call_visible:
                w.btn_close.setText("Close")
                w.btn_close.setToolTip("Close Call / replay → live (Enter / Esc)")
            else:
                w.btn_close.setText("Close")
                w.btn_close.setToolTip("Close → Start menu (Esc)")
        if getattr(w, "btn_q", None) is not None:
            w.btn_q.setText("Quit")
            w.btn_q.setToolTip("Exit Hawkeye")

    def poll_key(self) -> int:
        if self.win is not None and self.win._keys:
            return int(self.win._keys.pop(0))
        return 255

    def poll_seek(self) -> int | None:
        """Latest timeline scrub frame index, if the user dragged the slider."""
        if self.win is None or not self.win._seeks:
            return None
        # Keep only the newest scrub position (drop intermediate drags)
        idx = int(self.win._seeks[-1])
        self.win._seeks.clear()
        return idx

    def poll_speed(self) -> float | None:
        """Latest speed preset from the Call window, if any."""
        if self.win is None or not self.win._speeds:
            return None
        spd = float(self.win._speeds[-1])
        self.win._speeds.clear()
        return spd

    def poll_mouse(self) -> list[MouseEvent]:
        if self.win is None:
            return []
        evs = list(self.win._mouse)
        self.win._mouse.clear()
        return evs

    def viewport_size(self) -> tuple[int, int]:
        if self.win is not None:
            return self.win.width(), self.win.height()
        return self.viewport_w, self.viewport_h
