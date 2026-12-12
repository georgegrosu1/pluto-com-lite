"""Receive tab: RF settings, live spectrum/time/constellation, packet decoding."""

from __future__ import annotations

import os
import tempfile
import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
                               QScrollArea, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .. import limits as L
from .. import media
from .. import recording as R
from ..dsp import framing as fr
from ..workers import FileDecodeWorker, RxSettings, RxWorker
from .channel_panel import ChannelStatus
from .common import (FolderRow, IssuesView, LevelMeter, ModemParamsWidget, debounce,
                     labeled_check, max_size_spin, set_range_keep, spin, stat_label,
                     with_actions)

DECODE_TIP = ("Demodulate and decode a saved recording (SigMF, or raw .cf32 at the Receive "
              "tab's sample rate) with the Receive tab's packet demodulator settings. Results go "
              "to its message list and are saved as selected in its Save to disk group.")
BUFFER_SIZES = [1 << k for k in range(12, 21)]
IQ_FILTER = ("IQ recordings (*.sigmf-data *.sigmf-meta *.cf32 *.bin);;"
             "SigMF (*.sigmf-data *.sigmf-meta);;Raw complex float32 (*.cf32 *.bin);;All files (*)")


def mod_name(p) -> str:
    if p.is_ofdm:
        return f"OFDM-{p.ofdm_nfft} {p.ofdm_mod}"
    return f"{p.modulation} {L.fmt_hz(p.symbol_rate)[:-2]}Bd"


class RxTab(QWidget):
    decoding_changed = Signal(bool)              # a recording is being decoded (File menu)

    PERSIST = ("lo", "fs", "bw_auto", "bw", "gain_mode", "gain", "buf", "demod_on", "modem",
               "save_decoded", "save_demod", "rec_max", "follow_tx")   # ui/persist.py, in restore order

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.worker: RxWorker | None = None
        self.file_worker: FileDecodeWorker | None = None
        self.issues: list[L.Issue] = []
        self._rows: dict[tuple, int] = {}
        self._blobs: dict[int, bytes] = {}      # row -> file content that was not saved
        self._last_q = "-"                       # SNR / CFO of the last frame
        self._player = None
        self._validate_later = debounce(self, 150, self._on_settings_changed)
        self._build()
        self.validate()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        left = QWidget()
        lv = QVBoxLayout(left)
        self.channel_status = ChannelStatus(self.app)
        lv.addWidget(self.channel_status)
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
        follow_row = QHBoxLayout()
        self.follow_tx = labeled_check(
            "Follow the Transmit tab", True,
            "Simulator mode: the carrier, sample rate and modulation always match the "
            "Transmit tab (they are locked here). Untick to set them by hand.")
        self.copy_btn = QPushButton("Copy carrier / rate / modulation from TX tab")
        self.copy_btn.clicked.connect(self.copy_from_tx)
        follow_row.addWidget(self.follow_tx)
        follow_row.addWidget(self.copy_btn, 1)
        lv.insertLayout(1, follow_row)            # at the top: it locks the fields below
        self.follow_tx.toggled.connect(lambda *_: self._apply_follow())
        self.app.tx_tab.settings_changed.connect(self._tx_changed)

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

        save = QGroupBox("Save to disk")
        sf = QFormLayout(save)
        self.out_dir = FolderRow(self.app.output)
        sf.addRow("Folder", self.out_dir)
        self.save_decoded = labeled_check(
            "Decoded messages and files", True,
            "Rebuilt files (images, sound, text, raw files) are saved under their own name; "
            "typed text messages are appended to messages.txt")
        self.save_demod = labeled_check(
            "Demodulated frames (symbols, payloads, CSV)", False,
            "Per RX run, a folder demod_<time> with every frame's symbols after "
            "synchronization (symbols.cf32), the decoded payloads (payloads.bin), a CSV index "
            "(frames.csv: CRC, header, SNR, CFO, ...) and the receiver settings (meta.json)")
        sf.addRow(self.save_decoded)
        sf.addRow(self.save_demod)
        self.rec_btn = QPushButton("⏺  Record raw IQ")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setStyleSheet("QPushButton:checked { background: #8b1d1d; color: white; "
                                   "font-weight: bold; }")
        self.rec_btn.setToolTip(
            "Record the received samples as SigMF (.sigmf-data + .sigmf-meta): sample rate, "
            "LO and decoded frames (as annotations) are stored with them.\n"
            "Press it before Start RX to record from the first sample.")
        self.rec_btn.toggled.connect(self.toggle_record)
        self.rec_max = max_size_spin()
        sf.addRow("Raw IQ max size", self.rec_max)
        btns.addWidget(self.rec_btn)
        self.rec_label = QLabel("")
        self.rec_label.setWordWrap(True)
        self.rec_label.setStyleSheet("color: #9aa3b2")
        self.save_demod.toggled.connect(self._toggle_demod)
        lv.addWidget(save)
        lv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(420)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # fit the column width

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
        opendir = QPushButton("Open output folder")
        clear.clicked.connect(self._clear_messages)
        opendir.clicked.connect(self.out_dir.open)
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
        split.addWidget(with_actions(scroll, btns, self.rec_label))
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
        self.channel_status.on_device_changed(radio)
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
        self._apply_follow()
        self.validate()

    def _set_running(self, on: bool) -> None:
        self.start_btn.setEnabled(not on and self.app.radio is not None
                                  and not L.has_errors(self.issues))
        self.stop_btn.setEnabled(on)
        self.rec_btn.setEnabled(on or self.app.radio is not None)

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
        if not self.is_running():                # idle: show the band that will be received
            self.spec.setXRange(s.lo - s.fs / 2, s.lo + s.fs / 2, padding=0)
        issues = L.validate_rf("RX", s.lo, s.fs, s.bw, lim, streaming=True)
        issues += L.validate_rx_gain(s.gain_mode, s.gain, lim)
        radio = self.app.radio
        if radio is not None:
            issues += L.validate_shared_rate(s.fs, radio.tx_active, radio.tx_fs, "RX")
        if self.demod_on.isChecked():
            p = self.modem.params()
            self.modem.show_derived(s.fs)
            issues += self.modem.validate(s.fs, s.bw, "RX")
            if s.fs > lim.usb_max_continuous:
                issues.append(L.Issue(L.ERROR, "Packet decoding needs a gap-free stream: keep "
                                               f"fs <= {L.fmt_sps(lim.usb_max_continuous)} "
                                               "(USB 2.0 limit).", "fs",
                                      {"fs": lim.usb_max_continuous}))
            frame_len = (len(fr.REFERENCE_BITS) + fr.MAX_CODED_BITS) * s.fs / p.bit_rate(s.fs)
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
        self.modem.apply_fixes(fixes)

    def following_tx(self) -> bool:
        """Simulator mode with 'Follow the Transmit tab' ticked."""
        radio = self.app.radio
        return (self.follow_tx.isChecked() and radio is not None
                and getattr(radio, "simulated", False))

    def _apply_follow(self) -> None:
        on = self.following_tx()
        radio = self.app.radio
        self.follow_tx.setVisible(radio is not None and getattr(radio, "simulated", False))
        self.copy_btn.setVisible(not on)
        why = "Set by the Transmit tab (untick 'Follow the Transmit tab' to change it here)"
        for w in (self.lo, self.fs):
            if not hasattr(w, "own_tip"):
                w.own_tip = w.toolTip()
            w.setEnabled(not on)
            w.setToolTip(why if on else w.own_tip)
        self.modem.lock_waveform(on, why)
        if on:
            self._sync_from_tx()

    def _tx_changed(self) -> None:
        if self.following_tx():
            self._sync_from_tx()

    def copy_from_tx(self) -> None:
        """Copy carrier, sample rate and modulation from the Transmit tab, decode packets."""
        self._sync_from_tx()
        self.demod_on.setChecked(True)

    def _sync_from_tx(self) -> None:
        t = self.app.tx_tab.tx_settings()
        self.lo.setValue(t["lo"] / 1e6)
        self.fs.setValue(t["fs"] / 1e6)
        p = t["modem"]
        p.max_cfo = self.modem.params().max_cfo
        p.threshold = self.modem.params().threshold
        if p != self.modem.params():
            self.modem.set_params(p)

    def _update_region(self) -> None:
        s = self.settings()
        if self.demod_on.isChecked():
            occ = self.modem.params().occupied_bw(s.fs)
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
        self.worker.frame.connect(self._on_frame)
        self.worker.message.connect(self._on_message)
        self.worker.error.connect(self._on_error)
        self.worker.rec_stopped.connect(self._on_rec_stopped)
        self.worker.finished.connect(self._on_finished)
        if self.rec_btn.isChecked():                 # armed before the start
            if not self._start_raw():
                self.rec_btn.setChecked(False)
        if self.save_demod.isChecked():
            self._start_demod()
        self.worker.start()
        self._update_region()
        self._set_running(True)
        self.app.status(f"RX running at {L.fmt_hz(self.lo.value() * 1e6)}")
        self.app.tx_tab.validate()

    def stop(self) -> None:
        if self.worker is not None:
            w, self.worker = self.worker, None
            w.stop()
            self._recordings_closed(w)
        self._set_running(False)
        self.app.tx_tab.validate()

    def _on_finished(self) -> None:
        if self.worker is not None and not self.worker.isRunning():
            w, self.worker = self.worker, None
            self._recordings_closed(w)
        self._set_running(False)
        self.app.tx_tab.validate()

    def _on_error(self, msg: str) -> None:
        self.app.status(msg, error=True)

    # ------------------------------------------------------------- saving
    def _hw_name(self) -> str:
        info = self.app.radio.info() if self.app.radio is not None else {}
        return " ".join(v for v in (info.get("Model", ""), info.get("Serial", "")) if v
                        and v != "-")

    def _start_raw(self) -> bool:
        s = self.settings()
        base = os.path.join(self.out_dir.path(), f"rx_{R.stamp()}_{s.lo / 1e6:.3f}MHz_"
                                                 f"{s.fs / 1e6:.3f}MSPS")
        p = self._modem_or_none()
        desc = (f"pluto-com-lite receive, LO {L.fmt_hz(s.lo)}, {L.fmt_sps(s.fs)}"
                + (f", demodulator {mod_name(p)}" if p else ""))
        try:
            rec = self.worker.start_recording(
                base, s.fs, desc, self._hw_name(),
                {"rf_bandwidth": s.bw, "gain_mode": s.gain_mode, "gain_db": s.gain,
                 "simulated": bool(self.app.sim_mode), **self._sim_channel()},
                self.rec_max.value() * 1024 ** 2)
        except OSError as exc:
            self.app.status(f"Cannot record: {exc}", error=True)
            return False
        self.rec_label.setText(f"Recording to {os.path.basename(rec.data_path)}")
        return True

    def toggle_record(self, on: bool) -> None:
        if self.worker is None:
            self.rec_label.setText("Armed: raw IQ is recorded from Start RX on." if on else "")
            return
        if on:
            if not self._start_raw():
                self.rec_btn.blockSignals(True)
                self.rec_btn.setChecked(False)
                self.rec_btn.blockSignals(False)
        else:
            self._raw_saved(self.worker.stop_recording())

    def _raw_saved(self, rec, reason: str = "") -> None:
        if rec is None:
            return
        ann = len(rec.annotations)
        self.rec_label.setText(
            (reason + "\n" if reason else "")
            + f"Saved {rec.seconds:.2f} s ({R.fmt_bytes(rec.nbytes)}) to "
              f"{os.path.basename(rec.data_path)} (+ .sigmf-meta)"
            + (f", {ann} frame(s) annotated" if ann else ""))

    def _on_rec_stopped(self, reason: str) -> None:
        w = self.worker
        self.rec_btn.blockSignals(True)
        self.rec_btn.setChecked(False)
        self.rec_btn.blockSignals(False)
        if w is not None:
            self._raw_saved(w._rec_done, reason)
        self.app.status(reason)

    def _sim_channel(self) -> dict:
        """Simulated channel settings, stored with recordings made in simulator mode."""
        radio = self.app.radio
        if radio is None or not getattr(radio, "simulated", False):
            return {}
        return {"sim_channel": R._jsonable(radio.channel),
                "sim_channel_summary": radio.channel.describe()}

    def _demod_meta(self, fs: float, lo: float | None, source: str) -> dict:
        p = self.modem.params()
        return {"source": source, "lo_hz": lo, "sample_rate": fs,
                "modulation": mod_name(p), "modem": p,
                "samples_per_symbol": None if p.is_ofdm else p.sps(fs),
                "simulated": bool(self.app.sim_mode),
                **(self._sim_channel() if source == "live RX" else {})}

    def _start_demod(self) -> None:
        if self.worker is None:
            return
        s = self.settings()
        folder = R.unique_path(os.path.join(self.out_dir.path(),
                                            f"demod_{R.stamp()}_{s.lo / 1e6:.3f}MHz"))
        try:
            self.worker.start_demod(folder, self._demod_meta(s.fs, s.lo, "live RX"))
        except OSError as exc:
            self.app.status(f"Cannot save demodulated frames: {exc}", error=True)

    def _toggle_demod(self, on: bool) -> None:
        if self.worker is None:
            return
        if on:
            self._start_demod()
        else:
            self._demod_saved(self.worker.stop_demod())

    def _demod_saved(self, d) -> None:
        if d is not None:
            self.app.status(f"Demodulated frames: {d.frames} ({d.ok} good) saved in "
                            f"{d.folder}", ms=15000)

    def _recordings_closed(self, w: RxWorker) -> None:
        """After the worker ended: report what its recorders saved."""
        if self.rec_btn.isChecked() or w._rec_done is not None:
            self.rec_btn.blockSignals(True)
            self.rec_btn.setChecked(False)
            self.rec_btn.blockSignals(False)
            self._raw_saved(w._rec_done)
        self._demod_saved(w.stop_demod())

    # ------------------------------------------------------ offline decode
    def is_decoding(self) -> bool:
        return self.file_worker is not None

    def stop_decoding(self) -> None:
        if self.file_worker is not None:
            self.file_worker.stop()

    def decode_recording(self, path: str | None = None) -> None:
        """File > Decode a recording: run a saved recording through the demodulator."""
        if self.file_worker is not None:
            self.stop_decoding()
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Decode a recording",
                                                  self.out_dir.path(), IQ_FILTER)
        if not path:
            return
        try:
            x, fs, meta = R.read_iq(path)
        except Exception as exc:
            QMessageBox.warning(self, "Decode a recording", f"Cannot read {path}:\n{exc}")
            return
        fs = fs or self.fs.value() * 1e6
        caps = meta.get("captures") or [{}]
        lo = caps[0].get("core:frequency")
        errors = [i.message for i in self.modem.validate(fs, fs, "RX") if i.is_error]
        if errors:
            QMessageBox.warning(self, "Decode a recording",
                                f"The demodulator settings do not fit the recording "
                                f"({L.fmt_sps(fs)}):\n\n" + "\n".join(errors))
            return
        demod = None
        if self.save_demod.isChecked():
            name = os.path.basename(R.sigmf_base(path))
            folder = R.unique_path(os.path.join(self.out_dir.path(), f"demod_{name}"))
            demod = R.DemodRecorder(folder, self._demod_meta(fs, lo, path))
        self.file_worker = FileDecodeWorker(path, self.modem.params(), fs, demod)
        self.file_worker.frame.connect(self._on_frame)
        self.file_worker.message.connect(self._on_message)
        name = os.path.basename(path)
        self.file_worker.progress.connect(
            lambda v: self.rec_label.setText(f"Decoding {name}... {v:.0%}  "
                                             f"(File > Stop decoding)"))
        self.file_worker.error.connect(lambda m: QMessageBox.warning(self, "Decode", m))
        self.file_worker.summary.connect(self._on_decode_summary)
        self.file_worker.finished.connect(self._on_decode_finished)
        self.file_worker.start()
        self.decoding_changed.emit(True)
        self.app.status(f"Decoding {os.path.basename(path)} ({len(x) / fs:.2f} s at "
                        f"{L.fmt_sps(fs)})")

    def _on_decode_summary(self, d: dict) -> None:
        demod = self.file_worker.demod if self.file_worker else None
        self.rec_label.setText(
            f"Recording decoded: {d['seconds']:.2f} s, {d['frames']} frame(s), {d['ok']} good, "
            f"{d['messages']} message(s)"
            + (f", {d['incomplete']} incomplete" if d["incomplete"] else "")
            + (f"\nDemodulated frames saved in {os.path.basename(demod.folder)}" if demod
               else ""))

    def _on_decode_finished(self) -> None:
        self.file_worker = None
        self.decoding_changed.emit(False)

    def _on_frame(self, f) -> None:
        self._last_q = f"{f.snr_db:.1f} dB / {f.cfo_hz:+.0f} Hz"
        if self.file_worker is not None and not self.is_running():
            sym = f.symbols                       # constellation of decoded recordings
            if sym is not None and np.iscomplexobj(sym) and len(sym):
                sym = sym[:: max(1, len(sym) // 3000)]
                self.const.setData(sym.real, sym.imag)
                self.demod_plot.setTitle("Constellation (recording)")
                self.demod_plot.setXRange(-1.6, 1.6)
                self.demod_plot.setYRange(-1.6, 1.6)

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
        rec, dem = d.get("recording"), d.get("demod")
        if rec is not None:
            secs, nbytes, ann = rec
            self.rec_label.setText(f"Recording raw IQ... {secs:.1f} s, {R.fmt_bytes(nbytes)}"
                                   + (f", {ann} frame(s) annotated" if ann else "")
                                   + (f"\nDemodulated frames: {dem[0]} ({dem[1]} good)"
                                      if dem else ""))
        elif dem is not None:
            self.rec_label.setText(f"Saving demodulated frames: {dem[0]} ({dem[1]} good)")

    def _on_message(self, msg: fr.Message, repeat: bool) -> None:
        key = (msg.kind, msg.msg_id, msg.first_seen)
        if key in self._rows:
            row = self._rows[key]
            self.table.item(row, 5).setText(str(msg.repeats))
            return
        save = self.save_decoded.isChecked()
        path, mtype, blob = None, None, None
        if msg.kind == fr.KIND_FILE:
            if save:
                try:
                    path, dec = R.save_message(self.out_dir.path(), msg)
                except OSError as exc:
                    self.app.status(f"Could not save the received file: {exc}", error=True)
                    save = False
            if not save:
                try:
                    dec = media.unpack(msg.data)
                except Exception as exc:
                    dec = media.Decoded(media.MEDIA_FILE, "received.bin", msg.data,
                                        f"undecodable container ({exc})")
                blob = dec.data
            mtype = dec.media_type
            typ = media.MEDIA_NAMES[mtype]
            content = (f"{os.path.basename(path) if path else dec.name + ' (not saved)'} "
                       f"({dec.description})")
            if dec.text is not None:
                content += ": " + dec.text[:200].replace("\n", " ")
        else:
            content, typ = msg.text, "Text"
            if save:
                try:
                    R.save_message(self.out_dir.path(), msg)
                except OSError as exc:
                    self.app.status(f"Could not save the message: {exc}", error=True)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, val in enumerate([time.strftime("%H:%M:%S"), typ, str(msg.msg_id), content,
                                   str(len(msg.data)), str(msg.repeats), self._last_q]):
            item = QTableWidgetItem(val)
            item.setToolTip(val if path is None else f"{path}\n(double-click to open)")
            item.setData(Qt.UserRole, (path, mtype))
            self.table.setItem(row, col, item)
        if blob is not None:
            self._blobs[row] = blob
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
        blob = self._blobs.get(row)
        self.rx_open.setEnabled(bool(path))
        self.rx_play.setEnabled(mtype == media.MEDIA_AUDIO)
        if mtype == media.MEDIA_IMAGE and (path or blob):
            pm = QPixmap(path) if path else QPixmap()
            if blob is not None:
                pm.loadFromData(blob)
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
        row = self.table.currentRow()
        path, mtype = self._row_file(row)
        if mtype != media.MEDIA_AUDIO:
            return
        if not path and row in self._blobs:            # not saved: play from a temp file
            path = os.path.join(tempfile.gettempdir(), "pluto_com_lite_rx_audio.wav")
            if self._player is not None:
                self._player.stop()
                self._player.setSource(QUrl())
            with open(path, "wb") as fh:
                fh.write(self._blobs[row])
        if not path:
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
        self._blobs.clear()
        self._preview_row(-1)

    def shutdown(self) -> None:
        if self.file_worker is not None:
            self.file_worker.stop()
            self.file_worker = None
        self.stop()
