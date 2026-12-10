"""Receive tab: RF settings, live spectrum/time/constellation, packet decoding."""

from __future__ import annotations

import os
import time
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QPushButton, QScrollArea,
                               QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import limits as L
from .. import media
from ..dsp import framing as fr
from ..workers import RxSettings, RxWorker
from .common import (IssuesView, LevelMeter, ModemParamsWidget, debounce, labeled_check,
                     set_range_keep, spin, stat_label)

RECEIVED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "received")
BUFFER_SIZES = [1 << k for k in range(12, 21)]


class RxTab(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.worker: RxWorker | None = None
        self.issues: list[L.Issue] = []
        self._rows: dict[tuple, int] = {}
        self._player = None
        self._validate_later = debounce(self, 150, self._on_settings_changed)
        self._build()
        self.validate()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        left = QWidget()
        lv = QVBoxLayout(left)
        rf = QGroupBox("RF front-end (RX)")
        f = QFormLayout(rf)
        self.lo = spin(70, 6000, 433.92, 6, 0.1, "MHz", "RX local oscillator frequency")
        self.fs = spin(0.521, 61.44, 1.0, 6, 0.1, "MSPS", "Baseband sample rate (complex I/Q)")
        self.bw = spin(0.2, 56, 1.0, 3, 0.1, "MHz", "Analog anti-alias low-pass filter")
        self.bw_auto = labeled_check("Auto", True, "BW = fs (whole Nyquist band, no excess)")
        row = QHBoxLayout()
        row.addWidget(self.bw, 1)
        row.addWidget(self.bw_auto)
        self.gain_mode = QComboBox()
        self.gain_mode.addItems(["manual", "slow_attack", "fast_attack", "hybrid"])
        self.gain = spin(-3, 73, 40, 1, 1, "dB", "Manual RX gain")
        self.buf = QComboBox()
        self.buf.addItems([str(n) for n in BUFFER_SIZES])
        self.buf.setCurrentText(str(1 << 16))
        self.buf_info = stat_label()
        f.addRow("LO frequency", self.lo)
        f.addRow("Sample rate", self.fs)
        f.addRow("RF bandwidth", row)
        f.addRow("Gain control", self.gain_mode)
        f.addRow("Gain", self.gain)
        f.addRow("Buffer (samples)", self.buf)
        f.addRow("", self.buf_info)
        lv.addWidget(rf)

        self.demod_on = labeled_check("Decode packets", True)
        lv.addWidget(self.demod_on)
        self.modem = ModemParamsWidget("Packet demodulator", rx=True)
        lv.addWidget(self.modem)
        copy = QPushButton("Copy carrier / rate / modulation from TX tab")
        copy.clicked.connect(self.copy_from_tx)
        lv.addWidget(copy)

        self.issues_view = IssuesView()
        self.issues_view.applyFixes.connect(self.apply_fixes)
        lv.addWidget(self.issues_view)

        btns = QHBoxLayout()
        self.start_btn = QPushButton("▶  Start RX")
        self.stop_btn = QPushButton("■  Stop RX")
        self.start_btn.setStyleSheet("QPushButton:enabled { background: #1d5f8b; font-weight: bold; }")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        lv.addLayout(btns)
        rec = QHBoxLayout()
        self.rec_btn = QPushButton("⏺  Record IQ")
        self.rec_btn.setCheckable(True)
        self.rec_btn.toggled.connect(self.toggle_record)
        self.rec_label = QLabel("")
        rec.addWidget(self.rec_btn)
        rec.addWidget(self.rec_label, 1)
        lv.addLayout(rec)
        lv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(420)

        # status strip
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        strip = QGroupBox("Signal")
        g = QGridLayout(strip)
        self.meter = LevelMeter()
        self.s_peak, self.s_gain, self.s_rssi, self.s_tput = (stat_label() for _ in range(4))
        self.s_cfo, self.s_snr, self.s_frames, self.s_sync = (stat_label() for _ in range(4))
        self.s_fec, self.s_fixed, self.s_prog = (stat_label() for _ in range(3))
        g.addWidget(QLabel("RMS level"), 0, 0)
        g.addWidget(self.meter, 0, 1, 1, 7)
        for i, (name, w) in enumerate([("Peak", self.s_peak), ("Gain", self.s_gain),
                                       ("RSSI", self.s_rssi), ("USB stream", self.s_tput),
                                       ("Freq. offset", self.s_cfo), ("SNR", self.s_snr),
                                       ("Frames ok / CRC / hdr", self.s_frames),
                                       ("Sync corr.", self.s_sync)]):
            g.addWidget(QLabel(name), 1 + i // 4, (i % 4) * 2)
            g.addWidget(w, 1 + i // 4, (i % 4) * 2 + 1)
        g.addWidget(QLabel("FEC"), 3, 0)
        g.addWidget(self.s_fec, 3, 1, 1, 3)
        g.addWidget(QLabel("Bits fixed by FEC"), 3, 4)
        g.addWidget(self.s_fixed, 3, 5)
        g.addWidget(QLabel("Receiving"), 3, 6)
        g.addWidget(self.s_prog, 3, 7)
        rv.addWidget(strip)

        plots = QSplitter(Qt.Vertical)
        self.spec = pg.PlotWidget(title="Live spectrum")
        self.spec.setLabel("bottom", "Frequency", "Hz")
        self.spec.setLabel("left", "Power", "dBFS")
        self.spec.showGrid(x=True, y=True, alpha=0.25)
        self.spec.setYRange(-120, 0)
        self.spec_curve = self.spec.plot(pen=pg.mkPen("#4cc2ff", width=1.2))
        self.sig_region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(195, 232, 141, 25),
                                              pen=pg.mkPen("#c3e88d"))
        self.spec.addItem(self.sig_region)
        bottom = QSplitter(Qt.Horizontal)
        self.demod_plot = pg.PlotWidget(title="Demodulator")
        self.demod_plot.showGrid(x=True, y=True, alpha=0.25)
        self.const = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(76, 194, 255, 150))
        self.fsk_curve = pg.PlotDataItem(pen=pg.mkPen("#c3e88d"))
        self.fsk_marks = pg.ScatterPlotItem(size=6, pen=None, brush=pg.mkBrush("#ff6b6b"))
        for it in (self.const, self.fsk_curve, self.fsk_marks):
            self.demod_plot.addItem(it)
        self.time_plot = pg.PlotWidget(title="Time domain (I / Q)")
        self.time_plot.showGrid(x=True, y=True, alpha=0.25)
        self.ti = self.time_plot.plot(pen=pg.mkPen("#4cc2ff"))
        self.tq = self.time_plot.plot(pen=pg.mkPen("#f78c6c"))
        self.time_plot.enableAutoRange(axis="y")
        bottom.addWidget(self.demod_plot)
        bottom.addWidget(self.time_plot)
        plots.addWidget(self.spec)
        plots.addWidget(bottom)

        msgs = QWidget()
        mv = QVBoxLayout(msgs)
        mv.setContentsMargins(0, 0, 0, 0)
        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("<b>Received messages</b>"))
        hdr.addStretch(1)
        clear = QPushButton("Clear")
        opendir = QPushButton("Open received folder")
        clear.clicked.connect(self._clear_messages)
        opendir.clicked.connect(lambda: (os.makedirs(RECEIVED_DIR, exist_ok=True),
                                         QDesktopServices.openUrl(QUrl.fromLocalFile(RECEIVED_DIR))))
        hdr.addWidget(clear)
        hdr.addWidget(opendir)
        mv.addLayout(hdr)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Time", "Type", "ID", "Content", "Bytes",
                                              "Repeats", "SNR / offset"])
        hh = self.table.horizontalHeader()
        for col in range(7):
            hh.setSectionResizeMode(col, QHeaderView.Stretch if col == 3
                                    else QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setToolTip("Double-click a file to open it")
        self.table.cellDoubleClicked.connect(lambda r, _c: self._open_row(r))
        self.table.currentCellChanged.connect(lambda r, *_: self._preview_row(r))
        body = QSplitter(Qt.Horizontal)
        body.addWidget(self.table)
        pw = QWidget()
        pv = QVBoxLayout(pw)
        pv.setContentsMargins(0, 0, 0, 0)
        self.rx_img = QLabel("Received images\nare shown here")
        self.rx_img.setAlignment(Qt.AlignCenter)
        self.rx_img.setStyleSheet("background: #15171c; border: 1px solid #2f3542; "
                                  "color: #666b75")
        self.rx_img.setMinimumSize(200, 120)
        pv.addWidget(self.rx_img, 1)
        prow = QHBoxLayout()
        self.rx_play = QPushButton("▶  Play")
        self.rx_play.clicked.connect(self._play_row)
        self.rx_open = QPushButton("Open")
        self.rx_open.clicked.connect(lambda: self._open_row(self.table.currentRow()))
        prow.addWidget(self.rx_play)
        prow.addWidget(self.rx_open)
        pv.addLayout(prow)
        body.addWidget(pw)
        body.setSizes([700, 260])
        mv.addWidget(body)
        self._preview_row(-1)
        plots.addWidget(msgs)
        plots.setSizes([350, 300, 220])
        rv.addWidget(plots, 1)

        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setSizes([440, 950])
        root.addWidget(split)

        for w in (self.lo, self.fs, self.bw, self.gain):
            w.valueChanged.connect(lambda *_: self._validate_later.start())
        for w in (self.gain_mode, self.buf):
            w.currentIndexChanged.connect(lambda *_: self._validate_later.start())
        self.bw_auto.toggled.connect(lambda *_: self._validate_later.start())
        self.demod_on.toggled.connect(lambda *_: self._validate_later.start())
        self.modem.changed.connect(self._validate_later.start)
        self.gain_mode.currentTextChanged.connect(
            lambda m: self.gain.setEnabled(m == "manual"))
        self._set_running(False)

    # ------------------------------------------------------------- device
    def on_device_changed(self, radio) -> None:
        if radio is None:
            self.stop()
        else:
            lim = radio.limits
            set_range_keep(self.lo, lim.rx_lo_min / 1e6, lim.rx_lo_max / 1e6)
            set_range_keep(self.bw, lim.rx_bw_min / 1e6, lim.rx_bw_max / 1e6)
            set_range_keep(self.fs, lim.fs_min / 1e6, lim.fs_max / 1e6)
            set_range_keep(self.gain, lim.rx_gain_min, lim.rx_gain_max)
            self.gain_mode.blockSignals(True)
            cur = self.gain_mode.currentText()
            self.gain_mode.clear()
            self.gain_mode.addItems(list(lim.gain_modes))
            self.gain_mode.setCurrentText(cur if cur in lim.gain_modes else "manual")
            self.gain_mode.blockSignals(False)
        self.validate()

    def _set_running(self, on: bool) -> None:
        self.start_btn.setEnabled(not on and self.app.radio is not None
                                  and not L.has_errors(self.issues))
        self.stop_btn.setEnabled(on)
        self.rec_btn.setEnabled(on)

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def running_fs(self) -> float | None:
        return self.fs.value() * 1e6 if self.is_running() else None

    # ---------------------------------------------------------- settings
    def settings(self) -> RxSettings:
        return RxSettings(self.lo.value() * 1e6, self.fs.value() * 1e6, self.bw.value() * 1e6,
                          self.gain_mode.currentText(), self.gain.value(),
                          int(self.buf.currentText()))

    def validate(self) -> list[L.Issue]:
        lim = self.app.limits
        s = self.settings()
        if self.bw_auto.isChecked():
            auto = min(max(s.fs, lim.rx_bw_min), lim.rx_bw_max)
            if abs(auto - s.bw) > 1:
                self.bw.blockSignals(True)
                self.bw.setValue(auto / 1e6)
                self.bw.blockSignals(False)
                s.bw = auto
        self.buf_info.setText(f"{s.buffer_size / s.fs * 1e3:.2f} ms per buffer, "
                              f"FFT bin {L.fmt_hz(s.fs / 2048)}")
        issues = L.validate_rf("RX", s.lo, s.fs, s.bw, lim, streaming=True)
        issues += L.validate_rx_gain(s.gain_mode, s.gain, lim)
        radio = self.app.radio
        if radio is not None:
            issues += L.validate_shared_rate(s.fs, radio.tx_active, radio.tx_fs, "RX")
        if self.demod_on.isChecked():
            p = self.modem.params()
            self.modem.show_derived(s.fs)
            issues += L.validate_modem(p.modulation, p.symbol_rate, s.fs, s.bw, p.rolloff,
                                       p.mod_index, p.max_cfo, "RX")
            if s.fs > lim.usb_max_continuous:
                issues.append(L.Issue(L.ERROR, "Packet decoding needs a gap-free stream: keep "
                                               f"fs <= {L.fmt_sps(lim.usb_max_continuous)} "
                                               "(USB 2.0 limit).", "fs",
                                      {"fs": lim.usb_max_continuous}))
            frame_len = (len(fr.REFERENCE_BITS) + fr.MAX_CODED_BITS) * s.fs / p.bit_rate()
            if s.buffer_size < 2048:
                issues.append(L.Issue(L.WARNING, "Very small buffers increase USB overhead.",
                                      "buffer"))
            if frame_len > 4 * s.buffer_size:
                issues.append(L.Issue(L.INFO, f"A full frame spans {frame_len / s.buffer_size:.1f}"
                                              " buffers; it is reassembled across buffers.",
                                      "buffer"))
        self.issues = issues
        self.issues_view.set_issues(issues)
        self._set_running(self.is_running())
        return issues

    def _on_settings_changed(self) -> None:
        issues = self.validate()
        if self.is_running() and not L.has_errors(issues):
            self.worker.update(self.settings(), self._modem_or_none())
            self._update_region()

    def _modem_or_none(self):
        return self.modem.params() if self.demod_on.isChecked() else None

    def apply_fixes(self, fixes: dict) -> None:
        if fixes.get("fs"):
            self.fs.setValue(fixes["fs"] / 1e6)
        if fixes.get("bw"):
            self.bw_auto.setChecked(False)
            self.bw.setValue(min(fixes["bw"], self.app.limits.rx_bw_max) / 1e6)
        if "lo" in fixes:
            self.lo.setValue(fixes["lo"] / 1e6)
        if "gain" in fixes:
            self.gain.setValue(fixes["gain"])
        if "gain_mode" in fixes:
            self.gain_mode.setCurrentText(fixes["gain_mode"])
        for key, w, scale in (("symbol_rate", self.modem.rate, 1e-3),
                              ("rolloff", self.modem.rolloff, 1), ("mod_index", self.modem.h, 1),
                              ("max_cfo", self.modem.max_cfo, 1e-3)):
            if key in fixes:
                w.setValue(fixes[key] * scale)

    def copy_from_tx(self) -> None:
        t = self.app.tx_tab.tx_settings()
        self.lo.setValue(t["lo"] / 1e6)
        self.fs.setValue(t["fs"] / 1e6)
        p = t["modem"]
        p.max_cfo = self.modem.params().max_cfo
        p.threshold = self.modem.params().threshold
        self.modem.set_params(p)
        self.demod_on.setChecked(True)

    def _update_region(self) -> None:
        s = self.settings()
        if self.demod_on.isChecked():
            occ = self.modem.params().occupied_bw()
            self.sig_region.setRegion((s.lo - occ / 2, s.lo + occ / 2))
            self.sig_region.show()
        else:
            self.sig_region.hide()

    # ---------------------------------------------------------------- run
    def start(self) -> None:
        radio = self.app.radio
        if radio is None or L.has_errors(self.validate()):
            return
        self.app.claim_rx(self)
        self.worker = RxWorker(radio, self.settings(), self._modem_or_none())
        self.worker.display.connect(self._on_display)
        self.worker.message.connect(self._on_message)
        self.worker.error.connect(self._on_error)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()
        self._update_region()
        self._set_running(True)
        self.app.status(f"RX running at {L.fmt_hz(self.lo.value() * 1e6)}")
        self.app.tx_tab.validate()

    def stop(self) -> None:
        if self.worker is not None:
            self.rec_btn.setChecked(False)
            self.worker.stop()
            self.worker = None
        self._set_running(False)
        self.app.tx_tab.validate()

    def _on_finished(self) -> None:
        if self.worker is not None and not self.worker.isRunning():
            self.worker = None
        self._set_running(False)
        self.app.tx_tab.validate()

    def _on_error(self, msg: str) -> None:
        self.app.status(msg, error=True)

    def toggle_record(self, on: bool) -> None:
        if self.worker is None:
            return
        if on:
            os.makedirs(RECEIVED_DIR, exist_ok=True)
            s = self.settings()
            default = os.path.join(RECEIVED_DIR, datetime.now().strftime(
                f"iq_%Y%m%d_%H%M%S_{s.lo / 1e6:.3f}MHz_{s.fs / 1e6:.3f}MSPS.cf32"))
            path, _ = QFileDialog.getSaveFileName(self, "Record IQ (complex64)", default,
                                                  "Complex float32 (*.cf32 *.bin)")
            if not path:
                self.rec_btn.setChecked(False)
                return
            self.worker.start_recording(path)
            self.rec_label.setText(f"Recording to {os.path.basename(path)}")
        else:
            n = self.worker.stop_recording()
            fs = self.settings().fs
            self.rec_label.setText(f"Saved {n} samples ({n / fs:.2f} s)")

    # ------------------------------------------------------------ display
    def _on_display(self, d: dict) -> None:
        fs, lo = d["fs"], d["lo"]
        psd = d["psd"]
        f = lo + (np.arange(len(psd)) - len(psd) // 2) * fs / len(psd)
        self.spec_curve.setData(f, psd)
        self.spec.setXRange(lo - fs / 2, lo + fs / 2, padding=0)
        t = d["time"]
        self.ti.setData(t.real)
        self.tq.setData(t.imag)
        self.meter.set_level(d["rms_dbfs"], d["clipping"])
        self.s_peak.setText(f"{d['peak_dbfs']:.1f} dBFS" + ("  CLIP!" if d["clipping"] else ""))
        self.s_peak.setStyleSheet("color: #ff6b6b" if d["clipping"] else "")
        self.s_gain.setText("-" if d["gain"] is None else f"{d['gain']:.0f} dB")
        self.s_rssi.setText("-" if d["rssi"] is None else f"{d['rssi']:.2f} dB")
        tp = d["throughput"]
        self.s_tput.setText("-" if tp is None else f"{min(tp, 9.99):.0%} of fs")
        self.s_tput.setStyleSheet("color: #ff6b6b" if tp is not None and tp < 0.95 else "")
        st = d["stats"]
        if st:
            self.s_cfo.setText("-" if np.isnan(st["cfo"]) else f"{st['cfo']:+.0f} Hz")
            self.s_snr.setText("-" if np.isnan(st["snr"]) else f"{st['snr']:.1f} dB")
            self.s_frames.setText(f"{st['frames_ok']} / {st['crc_fail']} / {st['header_fail']}")
            self.s_sync.setText(f"{st['rho']:.2f}")
            self.s_fec.setText(st["fec"])
            self.s_fixed.setText(str(st["fec_fixed"]))
        part = d.get("partial")
        if part is not None:
            what = "message" if part.kind == fr.KIND_TEXT else "file"
            self.s_prog.setText(f"{what} #{part.msg_id}: {part.received}/{part.total} frames "
                                f"({part.received / part.total:.0%})")
        else:
            self.s_prog.setText("-")
        view = d["view"]
        if view.get("kind") == "psk":
            s = view["symbols"]
            self.const.setData(s.real, s.imag)
            self.fsk_curve.setData([], [])
            self.fsk_marks.setData([], [])
            self.demod_plot.setTitle("Constellation (last frame)")
            self.demod_plot.setXRange(-1.6, 1.6)
            self.demod_plot.setYRange(-1.6, 1.6)
        elif view.get("kind") == "fsk":
            tr, marks = view["trace"], view["marks"]
            self.const.setData([], [])
            self.fsk_curve.setData(tr)
            m = marks[marks < len(tr)]
            self.fsk_marks.setData(m, tr[m])
            self.demod_plot.setTitle("FM discriminator (last frame start, dots = symbol samples)")
            self.demod_plot.enableAutoRange()
        if d["recording"] is not None:
            self.rec_label.setText(f"Recording... {d['recording'] / fs:.1f} s")

    def _on_message(self, msg: fr.Message, repeat: bool) -> None:
        key = (msg.kind, msg.msg_id, msg.first_seen)
        if key in self._rows:
            row = self._rows[key]
            self.table.item(row, 5).setText(str(msg.repeats))
            return
        path, mtype = None, None
        if msg.kind == fr.KIND_FILE:
            try:
                dec = media.unpack(msg.data)
            except Exception as exc:
                dec = media.Decoded(media.MEDIA_FILE, "received.bin", msg.data,
                                    f"undecodable container ({exc}), saved raw")
            os.makedirs(RECEIVED_DIR, exist_ok=True)
            base, ext = os.path.splitext(os.path.basename(dec.name))
            path = os.path.join(RECEIVED_DIR, base + ext)
            i = 1
            while os.path.exists(path):
                path = os.path.join(RECEIVED_DIR, f"{base}_{i}{ext}")
                i += 1
            with open(path, "wb") as fh:
                fh.write(dec.data)
            mtype = dec.media_type
            typ = media.MEDIA_NAMES[mtype]
            content = f"{os.path.basename(path)} ({dec.description})"
            if dec.text is not None:
                content += ": " + dec.text[:200].replace("\n", " ")
        else:
            content, typ = msg.text, "Text"
        st = self.worker.receiver.stats if self.worker and self.worker.receiver else None
        q = "-" if st is None else f"{st.snr_db:.1f} dB / {st.cfo_hz:+.0f} Hz"
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, val in enumerate([time.strftime("%H:%M:%S"), typ, str(msg.msg_id), content,
                                   str(len(msg.data)), str(msg.repeats), q]):
            item = QTableWidgetItem(val)
            item.setToolTip(val if path is None else f"{path}\n(double-click to open)")
            item.setData(Qt.UserRole, (path, mtype))
            self.table.setItem(row, col, item)
        self._rows[key] = row
        self.table.scrollToBottom()
        if mtype in (media.MEDIA_IMAGE, media.MEDIA_AUDIO):
            self.table.setCurrentCell(row, 0)

    # ------------------------------------------------------- received files
    def _row_file(self, row: int) -> tuple[str | None, int | None]:
        item = self.table.item(row, 0) if row >= 0 else None
        return item.data(Qt.UserRole) if item is not None else (None, None)

    def _preview_row(self, row: int) -> None:
        path, mtype = self._row_file(row)
        self.rx_open.setEnabled(bool(path))
        self.rx_play.setEnabled(mtype == media.MEDIA_AUDIO)
        if mtype == media.MEDIA_IMAGE and path:
            pm = QPixmap(path)
            if not pm.isNull():
                box = self.rx_img.size()
                if pm.width() > box.width() or pm.height() > box.height():
                    pm = pm.scaled(box, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.rx_img.setPixmap(pm)
                return
        self.rx_img.setPixmap(QPixmap())
        self.rx_img.setText("Audio file: press Play" if mtype == media.MEDIA_AUDIO
                            else "Received images\nare shown here")

    def _open_row(self, row: int) -> None:
        path, _ = self._row_file(row)
        if path and os.path.exists(path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _play_row(self) -> None:
        path, mtype = self._row_file(self.table.currentRow())
        if mtype != media.MEDIA_AUDIO or not path:
            return
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        except ImportError:
            self._open_row(self.table.currentRow())
            return
        if self._player is None:
            self._audio_out = QAudioOutput(self)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_out)
        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(path))
        self._player.play()

    def _clear_messages(self) -> None:
        self.table.setRowCount(0)
        self._rows.clear()
        self._preview_row(-1)

    def shutdown(self) -> None:
        self.stop()
