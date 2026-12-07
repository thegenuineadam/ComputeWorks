"""Foveated Vision: desktop demo app.

Paste a YouTube link (or open a video file). The app works out what an AI vision
model actually needs to see, and plays the original video next to "what the AI
receives", with the cost saving.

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
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSlider,
                               QSpinBox, QVBoxLayout, QWidget)

import foveate
import youtube

APP_DIR = Path(__file__).resolve().parent
DOWNLOADS = APP_DIR / "downloads"
OUTPUTS = APP_DIR / "outputs"


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")[:60] or "video"


# --------------------------------------------------------------------------
# Background worker: downloads and analyses without freezing the window
# --------------------------------------------------------------------------
class Worker(QThread):
    progress = Signal(int, str)  # percent, message
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, source: str, is_url: bool, settings: foveate.Settings):
        super().__init__()
        self.source, self.is_url, self.settings = source, is_url, settings
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            if self.is_url:
                self.progress.emit(0, "Downloading from YouTube…")
                path, title = youtube.download(
                    self.source, DOWNLOADS, progress=lambda f, m: self.progress.emit(int(f * 25), m))
                start, span = 25, 75
            else:
                path, title = Path(self.source), Path(self.source).stem
                start, span = 0, 100
            out_dir = OUTPUTS / safe_name(title)
            result = foveate.process_video(
                path, out_dir, self.settings,
                progress=lambda f, m: self.progress.emit(start + int(f * span), m),
                should_cancel=lambda: self._cancel)
            result["title"] = title
            self.done.emit(result)
        except foveate.Cancelled:
            self.failed.emit("Cancelled.")
        except Exception as e:  # show any problem in the window instead of crashing
            self.failed.emit(str(e))


# --------------------------------------------------------------------------
# A box that shows one video frame, scaled to fit
# --------------------------------------------------------------------------
class VideoPane(QLabel):
    def __init__(self, placeholder: str):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#111; color:#888; border-radius:6px;")
        self._pixmap = None

    def show_frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(image)
        self._rescale()

    def _rescale(self):
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self._rescale()
        super().resizeEvent(event)


# --------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Foveated Vision: only show the AI what matters")
        self.resize(1400, 860)
        self.worker = None
        self.result = None
        self.caps = (None, None)
        self.frame_idx = 0
        self.n_frames = 0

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
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel)
        self.cancel_btn.setEnabled(False)
        row.addWidget(self.url, 1)
        for b in (self.go_btn, self.file_btn, self.prev_btn, self.cancel_btn):
            row.addWidget(b)
        layout.addLayout(row)

        # --- settings row ---
        srow = QHBoxLayout()
        self.looks = self._dspin(0.25, 10, 2.0, 0.25, "How many times per second the AI looks at the video")
        self.max_s = QSpinBox()
        self.max_s.setRange(5, 1800)
        self.max_s.setValue(60)
        self.max_s.setSuffix(" s")
        self.max_s.setToolTip("Only analyse the first part of long videos")
        self.hold = self._dspin(0, 30, 3.0, 0.5, "Keep watching an area this long after it stops moving, if something is still there")
        self.heart = self._dspin(1, 120, 10.0, 1, "Send a blurry whole-scene glance at least this often, to catch slow changes")
        self.sens = QComboBox()
        self.sens.addItems(list(foveate.SENSITIVITY))
        self.sens.setCurrentText("Medium")
        self.tier = QComboBox()
        self.tier.addItems(list(foveate.TOKEN_TIERS))
        self.price = self._dspin(0.01, 100, 4.0, 0.5, "Price per million input tokens, in US dollars (Claude Opus 5.5 = $4)")
        self.price.setPrefix("$")
        for label, w in [("AI looks per second", self.looks), ("Analyse first", self.max_s),
                         ("Stillness memory (s)", self.hold), ("Heartbeat (s)", self.heart),
                         ("Sensitivity", self.sens), ("Cost model", self.tier), ("$ / M tokens", self.price)]:
            srow.addWidget(QLabel(label))
            srow.addWidget(w)
            srow.addSpacing(8)
        srow.addStretch(1)
        layout.addLayout(srow)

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
        t2 = QLabel("<b>What the AI receives</b>  "
                    "<span style='color:#e8a33c'>■ moving</span>  "
                    "<span style='color:#3caaff'>■ stopped, still watched</span>  "
                    "<span style='color:#888'>dim = blurry low-res glance · updates only when the AI looks</span>")
        self.left = VideoPane("The original video will play here")
        self.right = VideoPane("What the AI receives will play here")
        vgrid.addWidget(t1, 0, 0)
        vgrid.addWidget(t2, 0, 1)
        vgrid.addWidget(self.left, 1, 0)
        vgrid.addWidget(self.right, 1, 1)
        layout.addLayout(vgrid, 1)

        # --- playback controls ---
        crow = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderMoved.connect(self.seek)
        self.slider.sliderPressed.connect(lambda: self.seek(self.slider.value()))
        self.time_lbl = QLabel("0.0 s")
        self.time_lbl.setMinimumWidth(110)
        self.boxes_chk = QCheckBox("Show detected areas on original")
        self.boxes_chk.stateChanged.connect(lambda _: self.show_current())
        self.open_btn = QPushButton("Open output folder")
        self.open_btn.clicked.connect(self.open_folder)
        for w in (self.play_btn, self.slider, self.time_lbl, self.boxes_chk, self.open_btn):
            crow.addWidget(w, 1 if w is self.slider else 0)
        layout.addLayout(crow)
        self._set_player_enabled(False)

        # --- results panel ---
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)
        self.stats = QLabel("")
        self.stats.setTextFormat(Qt.RichText)
        self.stats.setWordWrap(True)
        layout.addWidget(self.stats)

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

    def settings(self) -> foveate.Settings:
        return foveate.Settings(
            looks_per_second=self.looks.value(), max_seconds=self.max_s.value(),
            hold_seconds=self.hold.value(), heartbeat_seconds=self.heart.value(),
            sensitivity=self.sens.currentText(), token_tier=self.tier.currentText(),
            price_per_million=self.price.value())

    def _busy(self, busy: bool):
        for w in (self.go_btn, self.file_btn, self.prev_btn, self.url):
            w.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _set_player_enabled(self, on: bool):
        for w in (self.play_btn, self.slider, self.boxes_chk, self.open_btn):
            w.setEnabled(on)

    # ---- starting work ----
    def start_url(self):
        url = self.url.text().strip()
        if not url:
            QMessageBox.information(self, "No link", "Paste a YouTube link first.")
            return
        self._start(url, True)

    def start_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video", str(Path.home()),
                                              "Videos (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All files (*)")
        if path:
            self._start(path, False)

    def open_saved(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a saved result (meta.json)", str(OUTPUTS), "meta.json (meta.json)")
        if path:
            try:
                self.load_result(foveate.load_result(Path(path)))
            except Exception as e:
                QMessageBox.warning(self, "Could not open result", str(e))

    def _start(self, source: str, is_url: bool):
        self.stop_playback()
        self._busy(True)
        self.bar.setValue(0)
        self.worker = Worker(source, is_url, self.settings())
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
        self._set_player_enabled(True)
        self.status.setText(f"Ready: {result.get('title') or Path(result['source']).stem}")
        self.show_stats(s)
        self.seek(0)

    def show_stats(self, s: dict):
        m = s["modes"]
        looks = max(s["looks"], 1)
        self.stats.setText(
            f"<span style='font-size:20px'><b>{s['saved_pct']:.0f}% fewer image tokens</b></span>"
            f" &nbsp; ({s['baseline_tokens']:,} → {s['foveated_tokens']:,} for {s['duration_s']:.0f} s of video,"
            f" {s['width']}×{s['height']}, AI looking {s['settings']['looks_per_second']:g}× per second)<br>"
            f"Pixels sent to the AI: <b>{s['pixels_sent_pct']:.0f}%</b> of sending every full frame. &nbsp;"
            f"Looks: <b>{m['FULL']}</b> full frame · <b>{m['FOCUS']}</b> focused · <b>{m['GLANCE']}</b> glance · "
            f"<b>{m['SKIP']}</b> skipped ({100 * m['SKIP'] / looks:.0f}% of the time the AI wasn't called)<br>"
            f"Estimated cost for one camera running 24 hours at ${s['settings']['price_per_million']:g} per million tokens: "
            f"<b>${s['baseline_cost_per_day']:,.2f}</b> every-frame vs <b>${s['foveated_cost_per_day']:,.2f}</b> foveated. "
            f"<span style='color:#888'>(Token estimate uses Claude's published image rule, ceil(w/28)×ceil(h/28) after resizing; "
            f"{s['full_frame_tokens']:,} tokens per full frame.)</span>")

    def _read_pair(self):
        ok1, f1 = self.caps[0].read()
        ok2, f2 = self.caps[1].read()
        return (f1, f2) if ok1 and ok2 else (None, None)

    def _display(self, f1, f2):
        if self.boxes_chk.isChecked() and self.frame_idx < len(self.result["frames"]):
            f1 = f1.copy()
            thick = max(2, f1.shape[1] // 400)
            for x, y, w, h, moving in self.result["frames"][self.frame_idx]["r"]:
                cv2.rectangle(f1, (x, y), (x + w - 1, y + h - 1),
                              foveate.COLOUR_MOVING if moving else foveate.COLOUR_STILL, thick)
        self.left.show_frame(f1)
        self.right.show_frame(f2)
        self.slider.blockSignals(True)
        self.slider.setValue(self.frame_idx)
        self.slider.blockSignals(False)
        self.time_lbl.setText(f"{self.frame_idx / self.fps:.1f} / {self.n_frames / self.fps:.1f} s")

    def seek(self, idx: int):
        if not self.result:
            return
        self.frame_idx = max(0, min(int(idx), self.n_frames - 1))
        for c in self.caps:
            c.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
        f1, f2 = self._read_pair()
        if f1 is not None:
            self._display(f1, f2)
            self._last = (f1, f2)

    def show_current(self):
        if self.result and getattr(self, "_last", None):
            self._display(*self._last)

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

    def open_folder(self):
        if not self.result:
            return
        folder = self.result["out_dir"]
        if platform.system() == "Windows":
            os.startfile(folder)  # noqa: S606 - opens the folder in Explorer
        elif platform.system() == "Darwin":
            subprocess.run(["open", folder], check=False)
        else:
            subprocess.run(["xdg-open", folder], check=False)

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
