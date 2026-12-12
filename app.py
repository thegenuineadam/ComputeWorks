"""Pay Per Pixel: desktop demo app (originally called Foveated Vision).

A layer that sits between your video and an AI vision model. Paste a YouTube link
(or open a video file). The app works out what the AI actually needs to see, and
plays the original video next to "what the AI receives", with the cost saving. You can pin an object so it stays in focus, and
jump between moments of activity on the timeline.

No AI model is called: everything runs locally. Costs are estimates.

Run:  python app.py
"""
from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import cv2
from PySide6.QtCore import QPoint, QRect, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QRubberBand, QSizePolicy,
                               QSlider, QSpinBox, QVBoxLayout, QWidget)

import foveate
import youtube

APP_DIR = Path(__file__).resolve().parent
DOWNLOADS = APP_DIR / "downloads"
OUTPUTS = APP_DIR / "outputs"
DEMO_URL = "https://www.youtube.com/watch?v=Mp6klx9oeZs"  # top-down static drone over a crossroads
DEMO_TITLE = "Demo: crossroads from a drone"
DEMO_DIR = "demo_crossroads"
DEMO_PRESET = "Drone / top-down (small targets)"
DAYS_PER_MONTH = 30
MODE_QCOLOURS = {"SKIP": QColor("#333333"), "GLANCE": QColor("#8a8a8a"),
                 "FOCUS": QColor("#e8a33c"), "FULL": QColor("#4caf50"), "PIN": QColor("#c050dc")}


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")[:60] or "video"


# --------------------------------------------------------------------------
# Background worker: downloads and analyses without freezing the window
# --------------------------------------------------------------------------
class Worker(QThread):
    progress = Signal(int, str)  # percent, message
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, source: str, is_url: bool, settings: foveate.Settings, title: str | None = None,
                 out_name: str | None = None):
        super().__init__()
        self.source, self.is_url, self.settings, self.title = source, is_url, settings, title
        self.out_name = out_name
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            if self.is_url:
                self.progress.emit(0, "Downloading from YouTube…")
                path, title = youtube.download(
                    self.source, DOWNLOADS, progress=lambda f, m: self.progress.emit(int(f * 25), m))
                title = self.title or title
                start, span = 25, 75
            else:
                path, title = Path(self.source), self.title or Path(self.source).stem
                start, span = 0, 100
            out_dir = OUTPUTS / (self.out_name or safe_name(title))
            result = foveate.process_video(
                path, out_dir, self.settings, title=title,
                progress=lambda f, m: self.progress.emit(start + int(f * span), m),
                should_cancel=lambda: self._cancel)
            self.done.emit(result)
        except foveate.Cancelled:
            self.failed.emit("Cancelled.")
        except Exception as e:  # show any problem in the window instead of crashing
            self.failed.emit(str(e))


# --------------------------------------------------------------------------
# A box that shows one video frame, scaled to fit. Optionally lets the user
# drag a rectangle on it (used to pin an object).
# --------------------------------------------------------------------------
class VideoPane(QLabel):
    box_drawn = Signal(int, int, int, int)  # x, y, w, h in video-frame pixels

    def __init__(self, placeholder: str):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#111; color:#888; border-radius:6px;")
        self._pixmap = None
        self._frame_size = (1, 1)
        self.selecting = False
        self._band = QRubberBand(QRubberBand.Rectangle, self)
        self._origin = QPoint()

    def show_frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._frame_size = (w, h)
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(image)
        self._rescale()

    def _rescale(self):
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self._rescale()
        super().resizeEvent(event)

    def _to_frame(self, p: QPoint):
        """Convert a point on this widget to a pixel position in the video frame."""
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        ox, oy = (self.width() - pm.width()) / 2, (self.height() - pm.height()) / 2
        fw, fh = self._frame_size
        x = (p.x() - ox) * fw / pm.width()
        y = (p.y() - oy) * fh / pm.height()
        return max(0, min(fw, int(x))), max(0, min(fh, int(y)))

    def mousePressEvent(self, e):
        if self.selecting and e.button() == Qt.LeftButton:
            self._origin = e.position().toPoint()
            self._band.setGeometry(QRect(self._origin, QSize()))
            self._band.show()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.selecting and self._band.isVisible():
            self._band.setGeometry(QRect(self._origin, e.position().toPoint()).normalized())
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self.selecting and self._band.isVisible():
            self._band.hide()
            a, b = self._to_frame(self._origin), self._to_frame(e.position().toPoint())
            if a and b:
                x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                w, h = abs(a[0] - b[0]), abs(a[1] - b[1])
                if w >= 8 and h >= 8:
                    self.box_drawn.emit(x0, y0, w, h)
        super().mouseReleaseEvent(e)


# --------------------------------------------------------------------------
# Activity timeline: one coloured strip per AI look; click to jump there
# --------------------------------------------------------------------------
class Timeline(QWidget):
    seek_requested = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(26)
        self.setMaximumHeight(26)
        self.setToolTip("Each strip is one moment the AI looks. Green = full frame, orange = focused crops, "
                        "purple = pinned object only, light grey = glance, dark = skipped. "
                        "White ticks mark the start of each event. Click to jump.")
        self.looks, self.events, self.n_frames, self.pos = [], [], 1, 0

    def set_data(self, looks, events, n_frames):
        self.looks, self.events, self.n_frames = looks, events, max(1, n_frames)
        self.update()

    def set_pos(self, frame):
        self.pos = frame
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#222"))
        for i, lk in enumerate(self.looks):
            end = self.looks[i + 1]["frame"] if i + 1 < len(self.looks) else self.n_frames
            x0, x1 = int(lk["frame"] / self.n_frames * w), int(end / self.n_frames * w)
            key = lk["mode"]
            if key == "FOCUS" and lk.get("n_pins") and not lk.get("n_motion"):
                key = "PIN"
            p.fillRect(x0, 4, max(1, x1 - x0), h - 8, MODE_QCOLOURS[key])
        p.setPen(QColor("white"))
        for e in self.events:
            x = int(e["start_frame"] / self.n_frames * w)
            p.drawLine(x, 0, x, 6)
        x = int(self.pos / self.n_frames * w)
        p.fillRect(x - 1, 0, 3, h, QColor("white"))
        p.end()

    def _seek(self, e):
        self.seek_requested.emit(int(e.position().x() / max(1, self.width()) * self.n_frames))

    def mousePressEvent(self, e):
        self._seek(e)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._seek(e)


# --------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pay Per Pixel: only pay for the pixels that matter")
        self.resize(1400, 900)
        self.worker = None
        self.result = None
        self.caps = (None, None)
        self.frame_idx = 0
        self.n_frames = 0
        self.fps = 25.0
        self.pins: list[dict] = []
        self._last = None

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)

        # --- input row ---
        row = QHBoxLayout()
        self.url = QLineEdit()
        self.url.setPlaceholderText("Paste a YouTube link, e.g. https://www.youtube.com/watch?v=…")
        self.url.returnPressed.connect(self.start_url)
        self.go_btn = QPushButton("Download && analyse")
        self.go_btn.clicked.connect(self.start_url)
        self.file_btn = QPushButton("Open video file…")
        self.file_btn.clicked.connect(self.start_file)
        self.prev_btn = QPushButton("Open saved result…")
        self.prev_btn.clicked.connect(self.open_saved)
        self.demo_btn = QPushButton("Run demo")
        self.demo_btn.setToolTip("The crossroads drone clip with the drone preset. The first time it downloads "
                                 "and analyses it; after that it opens the saved result instantly (no Wi-Fi needed).")
        self.demo_btn.clicked.connect(self.run_demo)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel)
        self.cancel_btn.setEnabled(False)
        row.addWidget(self.url, 1)
        for b in (self.go_btn, self.file_btn, self.prev_btn, self.demo_btn, self.cancel_btn):
            row.addWidget(b)
        layout.addLayout(row)

        # --- settings rows ---
        self.preset = QComboBox()
        self.preset.addItems(["Custom", *foveate.PRESETS])
        self.preset.setToolTip("Ready-made settings for common uses")
        self.preset.currentTextChanged.connect(self.apply_preset)
        self.content = QComboBox()
        self.content.addItems(foveate.CONTENT_TYPES)
        self.content.setToolTip("Camera: real-world footage. Screen recording: app or test recordings, "
                                "where only the parts that changed since the AI last looked are sent.")
        self.looks = self._dspin(0.25, 30, 2.0, 0.25, "How many times per second the AI looks at the video "
                                 "(up to 30, and never more often than the video's own frame rate)")
        self.target = QComboBox()
        self.target.addItems(list(foveate.TARGET_SIZES))
        self.target.setToolTip("Small: look for movement at twice the detail and keep nearby targets "
                               "separate. Best for drone and distant footage; noisier on grainy video.")
        self.max_s = QSpinBox()
        self.max_s.setRange(5, 4 * 3600)
        self.max_s.setValue(60)
        self.max_s.setSuffix(" s")
        self.max_s.setToolTip("Only analyse the first part of long videos")
        self.hold = self._dspin(0, 30, 3.0, 0.5, "Keep watching an area this long after it stops moving, if something is still there")
        self.heart = self._dspin(1, 600, 10.0, 1, "Send a blurry whole-scene glance at least this often, to catch slow changes")
        self.sens = QComboBox()
        self.sens.addItems(list(foveate.SENSITIVITY))
        self.sens.setCurrentText("Medium")
        self.routine_chk = QCheckBox("Ignore routine motion")
        self.routine_chk.setChecked(True)
        self.routine_chk.setToolTip("Learn areas that move all the time (fans, trees, flickering lights, spinners) "
                                    "and stop paying for them, unless they suddenly get much busier")
        self.model = QComboBox()
        self.model.addItems(list(foveate.MODELS))
        self.model.setToolTip("Which model's token rule and price drive the main figures. "
                              "All models are compared in the table at the bottom.")
        self.price = self._dspin(0.01, 100, foveate.MODELS[foveate.DEFAULT_MODEL][1], 0.05,
                                 "Price per million input tokens, in US dollars (list price for the chosen model)")
        self.price.setPrefix("$")
        self.model.currentTextChanged.connect(lambda m: self.price.setValue(foveate.MODELS[m][1]))
        self.price.valueChanged.connect(lambda _: self.refresh_stats())
        self.count_s = self._dspin(0, 120, 0.0, 1, "Counting mode: also send one sharp full frame when a visit starts and "
                                   "then every this many seconds, so the AI can count animals that are standing still. 0 = off.")
        self.count_s.setSpecialValueText("off")
        self.payload_chk = QCheckBox("Save images sent to AI")
        self.payload_chk.setChecked(True)
        self.payload_chk.setToolTip("Save every image the AI would receive into the output folder. "
                                    "Turn off at high look rates to save time and disk space.")

        self.payload_chk.setChecked(False)
        self.adv_btn = QPushButton("Advanced settings ▸")
        self.adv_btn.setCheckable(True)
        self.adv_btn.toggled.connect(self.toggle_advanced)

        main_row = QHBoxLayout()
        for label, w in [("Use case", self.preset), ("Model", self.model), ("Target size", self.target),
                         ("AI looks per second", self.looks)]:
            main_row.addWidget(QLabel(label))
            main_row.addWidget(w)
            main_row.addSpacing(10)
        main_row.addWidget(self.adv_btn)
        main_row.addStretch(1)
        layout.addLayout(main_row)

        self.advanced = QWidget()
        adv_row = QHBoxLayout(self.advanced)
        adv_row.setContentsMargins(0, 0, 0, 0)
        for label, w in [("Content", self.content), ("Analyse first", self.max_s),
                         ("Keep watching stopped things (s)", self.hold), ("Blurry check every (s)", self.heart),
                         ("Motion sensitivity", self.sens), (None, self.routine_chk),
                         ("Count frame every (s)", self.count_s), ("$ / M tokens", self.price),
                         (None, self.payload_chk)]:
            if label:
                adv_row.addWidget(QLabel(label))
            adv_row.addWidget(w)
            adv_row.addSpacing(8)
        adv_row.addStretch(1)
        self.advanced.setVisible(False)
        layout.addWidget(self.advanced)

        # --- progress ---
        prow = QHBoxLayout()
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.status = QLabel("Paste a YouTube link or open a video file to start.")
        prow.addWidget(self.bar, 1)
        prow.addWidget(self.status, 2)
        layout.addLayout(prow)

        # --- the two videos ---
        vgrid = QGridLayout()
        t1 = QLabel("<b>Original video</b>")
        t2 = QLabel("<b>What the AI receives</b> &nbsp;"
                    "<span style='color:#e8a33c'>■ moving</span> "
                    "<span style='color:#3caaff'>■ stopped</span> "
                    "<span style='color:#c050dc'>■ pinned</span> "
                    "<span style='color:#999'>□ ignored</span>")
        t2.setToolTip("Orange: moving. Blue: stopped but still there, so still watched. Purple: pinned by you. "
                      "Grey outline: routine motion we ignore (fans, trees). The dim background is the cheap "
                      "blurry overview. The picture only updates when the AI looks.")
        self.left = VideoPane("The original video will play here")
        self.left.box_drawn.connect(self.add_pin)
        self.right = VideoPane("What the AI receives will play here")
        vgrid.addWidget(t1, 0, 0)
        vgrid.addWidget(t2, 0, 1)
        vgrid.addWidget(self.left, 1, 0)
        vgrid.addWidget(self.right, 1, 1)
        layout.addLayout(vgrid, 1)

        # --- timeline + playback controls ---
        self.timeline = Timeline()
        self.timeline.seek_requested.connect(self.seek)
        layout.addWidget(self.timeline)

        crow = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_play)
        self.prev_ev_btn = QPushButton("Previous event")
        self.prev_ev_btn.clicked.connect(lambda: self.jump_event(-1))
        self.next_ev_btn = QPushButton("Next event")
        self.next_ev_btn.clicked.connect(lambda: self.jump_event(+1))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderMoved.connect(self.seek)
        self.slider.sliderPressed.connect(lambda: self.seek(self.slider.value()))
        self.time_lbl = QLabel("0.0 s")
        self.time_lbl.setMinimumWidth(120)
        self.boxes_chk = QCheckBox("Show areas on original")
        self.boxes_chk.stateChanged.connect(lambda _: self.show_current())
        self.open_btn = QPushButton("Open output folder")
        self.open_btn.clicked.connect(self.open_folder)
        self.visits_btn = QPushButton("Open visit log")
        self.visits_btn.setToolTip("A spreadsheet of every visit (something arrived, stayed and left), with a "
                                   "picture of each in the 'visits' folder. Useful for a wildlife census or reviewing footage.")
        self.visits_btn.clicked.connect(self.open_visits)
        self.story_btn = QPushButton("Make storyboard for chat")
        self.story_btn.setToolTip("Claude.ai can't watch video and ChatGPT only samples it. This turns the video into a "
                                  "few picture sheets (one tile per visit, with times) plus a prompt you can paste "
                                  "into any chatbot along with the pictures.")
        self.story_btn.clicked.connect(self.make_storyboard)
        for w in (self.play_btn, self.prev_ev_btn, self.next_ev_btn, self.slider, self.time_lbl,
                  self.boxes_chk, self.visits_btn, self.story_btn, self.open_btn):
            crow.addWidget(w, 1 if w is self.slider else 0)
        layout.addLayout(crow)

        # --- pin controls ---
        pinrow = QHBoxLayout()
        self.pin_btn = QPushButton("Pin an object…")
        self.pin_btn.setCheckable(True)
        self.pin_btn.setToolTip("Pause on a frame, then drag a box around something on the LEFT video. "
                                "It will be followed and kept in sharp focus for the rest of the clip.")
        self.pin_btn.toggled.connect(self.toggle_pin_mode)
        self.clear_pins_btn = QPushButton("Clear pins")
        self.clear_pins_btn.clicked.connect(self.clear_pins)
        self.reanalyse_btn = QPushButton("Re-analyse")
        self.reanalyse_btn.clicked.connect(self.reanalyse)
        self.pins_lbl = QLabel("No pinned objects.")
        for w in (self.pin_btn, self.clear_pins_btn, self.reanalyse_btn, self.pins_lbl):
            pinrow.addWidget(w)
        pinrow.addStretch(1)
        layout.addLayout(pinrow)
        self._set_player_enabled(False)

        # --- results panel ---
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Cameras:"))
        self.cameras = QSpinBox()
        self.cameras.setRange(1, 100000)
        self.cameras.setValue(20)
        self.cameras.setToolTip("How many cameras like this one a customer runs. The costs below scale with it.")
        self.cameras.valueChanged.connect(lambda _: self.refresh_stats())
        cam_row.addWidget(self.cameras)
        cam_row.addWidget(QLabel("<span style='color:#888'>Costs are per month (30 days), at the chosen look rate, "
                                 "using list prices. Change the Model or Cameras to compare instantly.</span>"))
        cam_row.addStretch(1)
        layout.addLayout(cam_row)
        self.stats = QLabel("")
        self.stats.setTextFormat(Qt.RichText)
        self.stats.setWordWrap(True)
        layout.addWidget(self.stats)
        self.model.currentTextChanged.connect(lambda _: self.refresh_stats())

        # sensible starting point for the demo
        self.model.setCurrentText(foveate.DEFAULT_MODEL)
        self.preset.setCurrentText(DEMO_PRESET)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

    # ---- helpers ----
    def _dspin(self, lo, hi, val, step, tip):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        s.setSingleStep(step)
        s.setToolTip(tip)
        return s

    def apply_preset(self, name: str):
        p = foveate.PRESETS.get(name)
        if not p:
            return
        self.content.setCurrentText(p["content_type"])
        self.looks.setValue(p["looks_per_second"])
        self.heart.setValue(p["heartbeat_seconds"])
        self.max_s.setValue(int(p["max_seconds"]))
        self.routine_chk.setChecked(p["routine_filter"])
        self.target.setCurrentText(p.get("target_size", foveate.DEFAULT_TARGET))
        self.count_s.setValue(p.get("count_frame_seconds", 0.0))

    def settings(self) -> foveate.Settings:
        return foveate.Settings(
            looks_per_second=self.looks.value(), max_seconds=self.max_s.value(),
            hold_seconds=self.hold.value(), heartbeat_seconds=self.heart.value(),
            sensitivity=self.sens.currentText(), model=self.model.currentText(),
            price_per_million=self.price.value(), content_type=self.content.currentText(),
            routine_filter=self.routine_chk.isChecked(), target_size=self.target.currentText(),
            save_payload=self.payload_chk.isChecked(), count_frame_seconds=self.count_s.value(),
            pins=[dict(p) for p in self.pins])

    def _busy(self, busy: bool):
        for w in (self.go_btn, self.file_btn, self.prev_btn, self.demo_btn, self.url, self.reanalyse_btn, self.pin_btn):
            w.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _set_player_enabled(self, on: bool):
        for w in (self.play_btn, self.slider, self.boxes_chk, self.open_btn, self.visits_btn, self.story_btn, self.prev_ev_btn,
                  self.next_ev_btn, self.pin_btn, self.clear_pins_btn, self.reanalyse_btn):
            w.setEnabled(on)

    # ---- starting work ----
    def start_url(self):
        url = self.url.text().strip()
        if not url:
            QMessageBox.information(self, "No link", "Paste a YouTube link first.")
            return
        self.clear_pins()
        self._start(url, True)

    def start_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video", str(Path.home()),
                                              "Videos (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All files (*)")
        if path:
            self.clear_pins()
            self._start(path, False)

    def open_saved(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a saved result (meta.json)", str(OUTPUTS), "meta.json (meta.json)")
        if path:
            try:
                self.load_result(foveate.load_result(Path(path)))
            except Exception as e:
                QMessageBox.warning(self, "Could not open result", str(e))

    def toggle_advanced(self, on: bool):
        self.advanced.setVisible(on)
        self.adv_btn.setText("Advanced settings ▾" if on else "Advanced settings ▸")

    def run_demo(self):
        """Open the saved demo result if there is one; otherwise download and analyse it."""
        saved = OUTPUTS / DEMO_DIR / "meta.json"
        if saved.exists():
            try:
                result = foveate.load_result(saved)
                if not result["is_outdated"]:
                    self.load_result(result)
                    self.status.setText("Demo loaded from the saved result (no download needed).")
                    return
                # made by an older version of the app: analyse it again with the current settings
            except Exception:
                pass  # damaged result: analyse again below
        self.preset.setCurrentText(DEMO_PRESET)
        self.clear_pins()
        self._start(DEMO_URL, True, title=DEMO_TITLE, out_name=DEMO_DIR)

    def reanalyse(self):
        if not self.result:
            return
        src = self.result["source"]
        if not Path(src).exists():
            QMessageBox.warning(self, "Source missing", f"The original video is no longer at:\n{src}")
            return
        self._start(src, False, title=self.result.get("title"), out_name=Path(self.result["out_dir"]).name)

    def _start(self, source: str, is_url: bool, title: str | None = None, out_name: str | None = None):
        self.stop_playback()
        self.pin_btn.setChecked(False)
        self._busy(True)
        self.bar.setValue(0)
        self.worker = Worker(source, is_url, self.settings(), title=title, out_name=out_name)
        self.worker.progress.connect(lambda p, m: (self.bar.setValue(p), self.status.setText(m)))
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def cancel(self):
        if self.worker:
            self.worker.cancel()
            self.status.setText("Cancelling…")

    def on_failed(self, msg: str):
        self._busy(False)
        self.status.setText(msg)
        if msg != "Cancelled.":
            QMessageBox.warning(self, "Something went wrong", msg)

    def on_done(self, result: dict):
        self._busy(False)
        self.bar.setValue(100)
        self.load_result(result)
        self.toggle_play()

    # ---- pins ----
    def toggle_pin_mode(self, on: bool):
        self.left.selecting = on
        self.left.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        if on:
            self.stop_playback()
            self.status.setText("Drag a box around the object on the LEFT video. Click 'Pin an object…' again when done.")

    def add_pin(self, x, y, w, h):
        self.pins.append({"frame": self.frame_idx, "box": [x, y, w, h]})
        self._update_pins_label()
        self.show_current()

    def clear_pins(self):
        self.pins = []
        self._update_pins_label()
        self.show_current()

    def _update_pins_label(self):
        if not self.pins:
            self.pins_lbl.setText("No pinned objects.")
        else:
            starts = ", ".join(f"{p['frame'] / self.fps:.1f} s" for p in self.pins)
            self.pins_lbl.setText(f"{len(self.pins)} pinned (from {starts}). Press 'Re-analyse' to apply.")

    # ---- showing a result ----
    def load_result(self, result: dict):
        self.stop_playback()
        for c in self.caps:
            if c:
                c.release()
        self.result = result
        self.caps = (cv2.VideoCapture(result["original_path"]), cv2.VideoCapture(result["ai_view_path"]))
        s = result["summary"]
        self.fps = s["fps"]
        self.n_frames = min(len(result["frames"]),
                            *(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) or len(result["frames"]) for c in self.caps))
        self.slider.setRange(0, max(0, self.n_frames - 1))
        self.timer.setInterval(max(1, int(1000 / self.fps)))
        self.timeline.set_data(result["looks"], result.get("events", []), self.n_frames)
        self._set_player_enabled(True)
        self.pins = [dict(p) for p in s["settings"].get("pins", [])]
        self._update_pins_label()
        if self.pins:
            self.pins_lbl.setText(f"{len(self.pins)} pinned object(s) in this result.")
        if result.get("is_outdated"):
            self.status.setText(f"Ready: {result.get('title')}. Made by an older version of the app: "
                                "press 'Re-analyse' to update it.")
        else:
            self.status.setText(f"Ready: {result.get('title')}")
        self.show_stats(s)
        self.seek(0)

    def show_stats(self, s: dict):
        self._summary = s
        self.refresh_stats()

    def refresh_stats(self):
        s = getattr(self, "_summary", None)
        if not s:
            return
        m = s["modes"]
        looks = max(s["looks"], 1)
        dur = s["duration_s"]
        lps = s.get("looks_per_second", s["settings"]["looks_per_second"])
        n_cams = self.cameras.value()
        model = self.model.currentText()
        costs = {c["model"]: c for c in s.get("model_costs", [])}

        def money(x):
            if x >= 100:
                return f"${x:,.0f}"
            if x >= 0.1 or x == 0:
                return f"${x:,.2f}"
            return f"${x:.4f}".rstrip("0")  # small amounts: keep enough digits to see the saving

        info = (f"{s['width']}×{s['height']}, {dur:.0f} s analysed, AI looking {lps:g}× a second. "
                f"Pixels sent: <b>{s['pixels_sent_pct']:.0f}%</b>. Looks: {m['FULL']} full · {m['FOCUS']} focused · "
                f"{m['GLANCE']} glance · <b>{m['SKIP']} skipped</b> ({100 * m['SKIP'] / looks:.0f}%). "
                f"Visits: {s.get('events', 0)}" + (f" (count frames every {s['settings']['count_frame_seconds']:g} s)"
                                                    if s["settings"].get("count_frame_seconds") else "") + ".")
        if model in costs:
            # Price for the chosen model follows the price box, others use list prices
            c = dict(costs[model])
            per_day = 86400 / dur if dur else 0
            pr = self.price.value() / 1e6
            base_m = c["baseline_tokens"] * pr * per_day * DAYS_PER_MONTH
            fov_m = c["foveated_tokens"] * pr * per_day * DAYS_PER_MONTH
            head = (f"<span style='font-size:22px'><b>{c['saved_pct']:.0f}% cheaper</b></span> on {model}"
                    f" &nbsp;·&nbsp; one camera: {money(base_m)} → <b>{money(fov_m)}</b> a month"
                    f" &nbsp;·&nbsp; {n_cams:,} cameras: {money(base_m * n_cams)} → <b>{money(fov_m * n_cams)}</b> a month"
                    f" (<b>saves {money((base_m - fov_m) * n_cams)}</b>)")
            rows = []
            for name, c2 in costs.items():
                p2 = self.price.value() if name == model else c2["price_per_million"]
                b = c2["baseline_tokens"] * p2 / 1e6 * per_day * DAYS_PER_MONTH
                f = c2["foveated_tokens"] * p2 / 1e6 * per_day * DAYS_PER_MONTH
                bold = ("<b>", "</b>") if name == model else ("", "")
                rows.append(f"<tr><td>{bold[0]}{name}{bold[1]}</td><td align='right'>${p2:.2f}</td>"
                            f"<td align='right'>{money(b)}</td><td align='right'><b>{money(f)}</b></td>"
                            f"<td align='right'>{c2['saved_pct']:.0f}%</td>"
                            f"<td align='right'>{money((b - f) * n_cams)}</td></tr>")
            table = ("<table cellspacing='0' cellpadding='2' style='margin-top:4px'>"
                     "<tr><th align='left'>Model</th><th>$ / M tokens</th><th>Every full frame<br>(1 camera / month)</th>"
                     "<th>Pay Per Pixel<br>(1 camera / month)</th><th>Saved</th>"
                     f"<th>Saving for {n_cams:,} cameras<br>(per month)</th></tr>{''.join(rows)}</table>")
            # What a 1, 5, 10 and 60 minute video would cost on the chosen model
            base_s = c["baseline_tokens"] * pr / dur if dur else 0
            fov_s = c["foveated_tokens"] * pr / dur if dur else 0
            gem = c["family"] == "gemini"
            mins = (1, 5, 10, 60)
            hdr = "".join(f"<th>{m} min</th>" for m in mins)
            def line(label, per_s, bold=False):
                cells = "".join(f"<td align='right'>{'<b>' if bold else ''}{money(per_s * 60 * m)}{'</b>' if bold else ''}</td>" for m in mins)
                return f"<tr><td>{label}</td>{cells}</tr>"
            lines = line("Every look as a full frame", base_s) + line("Pay Per Pixel", fov_s, True) + \
                line("Money saved", base_s - fov_s, True)
            if gem:
                for lvl, label in (("low", "Gemini's own video input, low detail"), ("high", "Gemini's own video input, high detail")):
                    toks = foveate.GEMINI_VIDEO_TOKENS_PER_FRAME[lvl] * lps
                    lines += line(f"<span style='color:#777'>{label} (reference)</span>", toks * pr)
            per_video = ("<table cellspacing='0' cellpadding='2' style='margin-top:6px'>"
                         f"<tr><th align='left'>Cost per video on {model} ({c['saved_pct']:.0f}% saved)</th>{hdr}</tr>{lines}</table>")
            if gem:
                per_video += ("<span style='color:#888'>Gemini's own video input is cheaper but low detail (66 tokens a frame; "
                              "258 at high detail, audio not counted). Pay Per Pixel keeps the moving parts at full resolution.</span><br>")
            self.stats.setText(f"{head}<br><span style='color:#555'>{info}</span>{per_video}{table}"
                               "<span style='color:#888'>Estimates only: no AI is called. Hover here for how costs are worked out.</span>")
        else:  # results saved by an older version of the app
            self.stats.setText(f"<span style='font-size:22px'><b>{s['saved_pct']:.0f}% fewer image tokens</b></span><br>{info}"
                               "<br><span style='color:#888'>Re-analyse this video to see the model comparison.</span>")
        self.stats.setToolTip(
            "Claude charges by image size (ceil(w/28) × ceil(h/28) tokens after resizing), so crops are sent as "
            f"separate images: {s.get('claude_full_frame_tokens', s['full_frame_tokens']):,} tokens a full frame here.\n"
            "Gemini charges a fixed amount per image (280 to 2,240 tokens by detail level), so each look's crops are "
            f"packed into one image: {s.get('gemini_full_frame_tokens', 1120):,} tokens a full frame at high detail, 280 minimum.\n"
            f"Gemini's own video input would be {s.get('gemini_native_video_tokens', 0):,} tokens (70 a frame) but at low detail.\n"
            "Counts the images plus a 100-token text instruction for every AI call made (skipped looks make no call). "
            "The AI's written answers are not counted. Prices checked 10 Dec 2026.")

    def _read_pair(self):
        ok1, f1 = self.caps[0].read()
        ok2, f2 = self.caps[1].read()
        return (f1, f2) if ok1 and ok2 else (None, None)

    def _display(self, f1, f2):
        f1 = f1.copy()
        thick = max(2, f1.shape[1] // 400)
        if self.boxes_chk.isChecked() and self.frame_idx < len(self.result["frames"]):
            fm = self.result["frames"][self.frame_idx]
            for x, y, w, h in fm.get("q", []):
                cv2.rectangle(f1, (x, y), (x + w - 1, y + h - 1), foveate.COLOUR_ROUTINE, 1)
            for x, y, w, h, st in fm["r"]:
                cv2.rectangle(f1, (x, y), (x + w - 1, y + h - 1), foveate.STATE_COLOURS.get(st, foveate.COLOUR_MOVING), thick)
        for p in self.pins:  # pins drawn on the frame where they were placed
            if p["frame"] == self.frame_idx:
                x, y, w, h = p["box"]
                cv2.rectangle(f1, (x, y), (x + w - 1, y + h - 1), foveate.COLOUR_PINNED, thick + 1)
        self.left.show_frame(f1)
        self.right.show_frame(f2)
        self.slider.blockSignals(True)
        self.slider.setValue(self.frame_idx)
        self.slider.blockSignals(False)
        self.timeline.set_pos(self.frame_idx)
        self.time_lbl.setText(f"{self.frame_idx / self.fps:.1f} / {self.n_frames / self.fps:.1f} s")

    def seek(self, idx: int):
        if not self.result:
            return
        self.frame_idx = max(0, min(int(idx), self.n_frames - 1))
        for c in self.caps:
            c.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
        f1, f2 = self._read_pair()
        if f1 is not None:
            self._last = (f1, f2)
            self._display(f1, f2)

    def show_current(self):
        if self.result and self._last:
            self._display(*self._last)

    def jump_event(self, direction: int):
        events = self.result.get("events", []) if self.result else []
        if not events:
            self.status.setText("No events found in this video.")
            return
        starts = [e["start_frame"] for e in events]
        if direction > 0:
            nxt = next((s for s in starts if s > self.frame_idx), None)
        else:
            nxt = next((s for s in reversed(starts) if s < self.frame_idx - 1), None)
        if nxt is None:
            self.status.setText("No more events in that direction.")
            return
        self.stop_playback()
        self.seek(nxt)
        n = starts.index(nxt) + 1
        e = events[n - 1]
        self.status.setText(f"Event {n} of {len(events)}: {e['start_t']:.1f}–{e['end_t']:.1f} s ({e['reason']})")

    def next_frame(self):
        if self.frame_idx + 1 >= self.n_frames:
            self.stop_playback()
            return
        f1, f2 = self._read_pair()
        if f1 is None:
            self.stop_playback()
            return
        self.frame_idx += 1
        self._last = (f1, f2)
        self._display(f1, f2)

    def toggle_play(self):
        if not self.result:
            return
        if self.timer.isActive():
            self.stop_playback()
        else:
            if self.frame_idx + 1 >= self.n_frames:
                self.seek(0)
            self.timer.start()
            self.play_btn.setText("Pause")

    def stop_playback(self):
        self.timer.stop()
        self.play_btn.setText("Play")

    def _open_path(self, path):
        path = str(path)
        if platform.system() == "Windows":
            os.startfile(path)  # noqa: S606 - opens it with the default program
        elif platform.system() == "Darwin":
            subprocess.run(["open", path], check=False)
        else:
            subprocess.run(["xdg-open", path], check=False)

    def open_folder(self):
        if self.result:
            self._open_path(self.result["out_dir"])

    def make_storyboard(self):
        if not self.result:
            return
        if not self.result.get("visits") and not (Path(self.result["out_dir"]) / "visits.csv").exists():
            QMessageBox.information(self, "Re-analyse first", "This result was made by an older version. "
                                    "Press Re-analyse, then try again.")
            return
        info = foveate.make_storyboard(self.result)
        saved = 100 * (1 - info["claude_tokens"] / max(1, info["every_frame_claude_tokens"]))
        self.status.setText(f"Storyboard: {len(info['sheets'])} picture(s), {info['tiles']} moments, about "
                            f"{info['claude_tokens']:,} Claude tokens ({saved:.1f}% less than every look as a full frame). "
                            "Attach the pictures and paste prompt.txt into Claude or ChatGPT.")
        self._open_path(info["folder"])

    def open_visits(self):
        if not self.result:
            return
        csv_path = Path(self.result["out_dir"]) / "visits.csv"
        if csv_path.exists():
            self._open_path(csv_path)
        else:
            QMessageBox.information(self, "No visit log", "This result was made by an older version. "
                                    "Press Re-analyse to create a visit log.")

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(3000)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
