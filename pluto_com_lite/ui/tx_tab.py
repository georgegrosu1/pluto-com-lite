"""Transmit tab: RF settings, signal generator / packet modem, live validation."""

from __future__ import annotations

import os
import random

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                               QRadioButton, QScrollArea, QSplitter, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import limits as L
from ..device import DeviceError
from ..dsp import framing as fr
from ..dsp import signals as sig
from ..dsp import spectrum as sp
from ..dsp.modem import Modulator
from ..workers import TxStreamWorker
from .common import (IssuesView, ModemParamsWidget, debounce, labeled_check, set_range_keep,
                     spin, stat_label)

SIGNALS = ("Data packets", "CW tone", "Two-tone", "Band-limited noise", "Linear chirp")
APPROX_FULL_SCALE_DBM = 5.0     # rough Pluto CW output at 0 dBFS / 0 dB attenuation


class TxTab(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.worker: TxStreamWorker | None = None
        self.waveform: sig.Waveform | None = None
        self.issues: list[L.Issue] = []
        self._build()
        self._regen = debounce(self, 250, self.regenerate)
        self._regen.start()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        lim = L.HwLimits()
        left = QWidget()
        lv = QVBoxLayout(left)

        rf = QGroupBox("RF front-end (TX)")
        f = QFormLayout(rf)
        self.lo = spin(lim.tx_lo_min / 1e6, lim.tx_lo_max / 1e6, 433.92, 6, 0.1, "MHz",
                       "TX local oscillator (carrier) frequency")
        self.fs = spin(0.521, 61.44, 1.0, 6, 0.1, "MSPS",
                       "Baseband sample rate (shared with RX on the AD936x)")
        self.bw = spin(0.2, 40, 1.0, 3, 0.1, "MHz", "Analog TX low-pass (reconstruction) filter")
        self.bw_auto = labeled_check("Auto", True, "BW = 1.25 x occupied bandwidth, <= fs")
        bw_row = QHBoxLayout()
        bw_row.addWidget(self.bw, 1)
        bw_row.addWidget(self.bw_auto)
        self.att = spin(-89.75, 0, -40, 2, 0.25, "dB",
                        "Hardware TX attenuation (0 = maximum output)")
        self.level = spin(-60, 6, -3, 1, 0.5, "dBFS",
                          "Digital peak level of the waveform (0 dBFS = DAC full scale)")
        f.addRow("Carrier (LO)", self.lo)
        f.addRow("Sample rate", self.fs)
        f.addRow("RF bandwidth", bw_row)
        f.addRow("Attenuation", self.att)
        f.addRow("Digital peak level", self.level)
        lv.addWidget(rf)

        sg = QGroupBox("Signal")
        sv = QVBoxLayout(sg)
        self.kind = QComboBox()
        self.kind.addItems(SIGNALS)
        sv.addWidget(self.kind)
        self.pages = QStackedWidget()
        sv.addWidget(self.pages)
        lv.addWidget(sg)

        # data page
        dp = QWidget()
        dv = QVBoxLayout(dp)
        dv.setContentsMargins(0, 0, 0, 0)
        self.modem = ModemParamsWidget("Packet modem", rx=False)
        dv.addWidget(self.modem)
        src = QHBoxLayout()
        self.src_text = QRadioButton("Text")
        self.src_file = QRadioButton("File")
        self.src_text.setChecked(True)
        src.addWidget(QLabel("Payload:"))
        src.addWidget(self.src_text)
        src.addWidget(self.src_file)
        src.addStretch(1)
        dv.addLayout(src)
        self.text = QPlainTextEdit("Hello from ADALM-PLUTO!")
        self.text.setMaximumHeight(80)
        dv.addWidget(self.text)
        frow = QHBoxLayout()
        self.file_path = QLineEdit()
        self.file_path.setPlaceholderText("Select a file (max ~61 kB)")
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        frow.addWidget(self.file_path, 1)
        frow.addWidget(browse)
        dv.addLayout(frow)
        mrow = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Repeat continuously (cyclic buffer)", "Send once (streamed)"])
        self.gap = spin(0.1, 1000, 5, 1, 1, "ms", "Silence between frames")
        mrow.addRow("Transmission", self.mode)
        mrow.addRow("Gap between frames", self.gap)
        dv.addLayout(mrow)
        self.pages.addWidget(dp)

        tp = QWidget()
        tf = QFormLayout(tp)
        self.tone_f = spin(-40000, 40000, 100, 3, 10, "kHz", "Tone offset from the carrier")
        tf.addRow("Offset", self.tone_f)
        self.pages.addWidget(tp)

        ttp = QWidget()
        ttf = QFormLayout(ttp)
        self.tt_f1 = spin(-40000, 40000, 100, 3, 10, "kHz")
        self.tt_f2 = spin(-40000, 40000, 150, 3, 10, "kHz")
        ttf.addRow("Tone 1 offset", self.tt_f1)
        ttf.addRow("Tone 2 offset", self.tt_f2)
        self.pages.addWidget(ttp)

        np_ = QWidget()
        nf = QFormLayout(np_)
        self.noise_bw = spin(1, 60000, 200, 1, 10, "kHz", "Two-sided noise bandwidth")
        nf.addRow("Bandwidth", self.noise_bw)
        self.pages.addWidget(np_)

        cp = QWidget()
        cf = QFormLayout(cp)
        self.chirp_bw = spin(1, 60000, 400, 1, 10, "kHz")
        self.chirp_T = spin(0.1, 1000, 10, 2, 1, "ms")
        cf.addRow("Sweep bandwidth", self.chirp_bw)
        cf.addRow("Period", self.chirp_T)
        self.pages.addWidget(cp)

        info = QGroupBox("Derived")
        inf = QFormLayout(info)
        self.i_occ = stat_label()
        self.i_papr = stat_label()
        self.i_buf = stat_label()
        self.i_pwr = stat_label()
        inf.addRow("Occupied bandwidth", self.i_occ)
        inf.addRow("PAPR / RMS level", self.i_papr)
        inf.addRow("Buffer", self.i_buf)
        inf.addRow("Output power", self.i_pwr)
        lv.addWidget(info)

        self.issues_view = IssuesView()
        self.issues_view.applyFixes.connect(self.apply_fixes)
        lv.addWidget(self.issues_view)

        btns = QHBoxLayout()
        self.start_btn = QPushButton("▶  Start TX")
        self.stop_btn = QPushButton("■  Stop TX")
        self.start_btn.setStyleSheet("QPushButton:enabled { background: #8b1d1d; font-weight: bold; }")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        lv.addLayout(btns)
        self.status = QLabel("TX idle")
        self.status.setWordWrap(True)
        lv.addWidget(self.status)
        lv.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(430)

        # preview plots
        right = QSplitter(Qt.Vertical)
        self.spec_plot = pg.PlotWidget(title="Baseband spectrum of the waveform (before DAC)")
        self.spec_plot.setLabel("bottom", "Offset from carrier", "Hz")
        self.spec_plot.setLabel("left", "Power", "dBFS")
        self.spec_plot.showGrid(x=True, y=True, alpha=0.25)
        self.spec_curve = self.spec_plot.plot(pen=pg.mkPen("#4cc2ff", width=1.2))
        self.nyq_lines = [pg.InfiniteLine(angle=90, pen=pg.mkPen("#ff6b6b", style=Qt.DashLine),
                                          label=t, labelOpts={"color": "#ff6b6b", "position": 0.9})
                          for t in ("-fs/2", "+fs/2")]
        self.bw_region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(255, 193, 69, 25),
                                             pen=pg.mkPen("#ffc145"))
        for it in self.nyq_lines + [self.bw_region]:
            self.spec_plot.addItem(it)
        self.time_plot = pg.PlotWidget(title="Waveform (I / Q / |x|)")
        self.time_plot.setLabel("bottom", "Time", "s")
        self.time_plot.addLegend()
        self.ti = self.time_plot.plot(pen=pg.mkPen("#4cc2ff"), name="I")
        self.tq = self.time_plot.plot(pen=pg.mkPen("#f78c6c"), name="Q")
        self.te = self.time_plot.plot(pen=pg.mkPen("#c3e88d", width=1.5), name="|x|")
        right.addWidget(self.spec_plot)
        right.addWidget(self.time_plot)
        right.setSizes([500, 300])

        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setSizes([460, 900])
        root.addWidget(split)

        self.kind.currentIndexChanged.connect(self.pages.setCurrentIndex)
        for w in (self.lo, self.fs, self.bw, self.att, self.level, self.tone_f, self.tt_f1,
                  self.tt_f2, self.noise_bw, self.chirp_bw, self.chirp_T, self.gap):
            w.valueChanged.connect(self._changed)
        for w in (self.kind, self.mode):
            w.currentIndexChanged.connect(self._changed)
        self.bw_auto.toggled.connect(self._changed)
        self.text.textChanged.connect(self._changed)
        self.file_path.textChanged.connect(self._changed)
        self.src_text.toggled.connect(self._changed)
        self.modem.changed.connect(self._changed)
        self._set_running(False)

    # ------------------------------------------------------------- device
    def on_device_changed(self, radio) -> None:
        if radio is None:
            self._set_running(False)
            self.start_btn.setEnabled(False)
            return
        lim = radio.limits
        set_range_keep(self.lo, lim.tx_lo_min / 1e6, lim.tx_lo_max / 1e6)
        set_range_keep(self.bw, lim.tx_bw_min / 1e6, lim.tx_bw_max / 1e6)
        set_range_keep(self.fs, lim.fs_min / 1e6, lim.fs_max / 1e6)
        self._set_running(False)
        self._changed()

    def _set_running(self, on: bool) -> None:
        radio = self.app.radio
        self.start_btn.setEnabled(not on and radio is not None and not L.has_errors(self.issues))
        self.stop_btn.setEnabled(on)
        for w in (self.lo, self.fs, self.bw, self.bw_auto, self.att, self.kind, self.pages,
                  self.mode):
            w.setEnabled(not on)

    # ---------------------------------------------------------- generation
    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "File to transmit")
        if path:
            self.file_path.setText(path)
            self.src_file.setChecked(True)

    def _changed(self) -> None:
        self._regen.start()

    def _payload(self) -> tuple[int, bytes]:
        if self.src_file.isChecked():
            path = self.file_path.text().strip()
            if not path or not os.path.isfile(path):
                raise ValueError("Select an existing file to send.")
            with open(path, "rb") as fh:
                data = fh.read()
            return fr.KIND_FILE, fr.encode_file_payload(os.path.basename(path), data)
        text = self.text.toPlainText()
        if not text:
            raise ValueError("Enter some text to send.")
        return fr.KIND_TEXT, text.encode("utf-8")

    def regenerate(self) -> None:
        fs = self.fs.value() * 1e6
        kind = self.kind.currentText()
        issues: list[L.Issue] = []
        self.waveform = None
        try:
            if kind == "Data packets":
                p = self.modem.params()
                self.modem.show_derived(fs)
                sps_err = abs(fs / p.symbol_rate - round(fs / p.symbol_rate)) > 1e-6
                if not sps_err and fs / p.symbol_rate >= 2:
                    k, data = self._payload()
                    frames = fr.fragment(k, data, random.randrange(256))
                    iq = Modulator(p, fs).transmission(frames, self.gap.value() * 1e-3)
                    secs = len(iq) / fs
                    self.waveform = sig.Waveform(
                        iq, p.occupied_bw(),
                        f"{p.modulation} {len(frames)} frame(s), {len(data)} bytes, "
                        f"{secs * 1e3:.1f} ms on air per pass")
            elif kind == "CW tone":
                self.waveform = sig.tones([self.tone_f.value() * 1e3], fs)
            elif kind == "Two-tone":
                self.waveform = sig.tones([self.tt_f1.value() * 1e3, self.tt_f2.value() * 1e3], fs)
            elif kind == "Band-limited noise":
                self.waveform = sig.band_noise(min(self.noise_bw.value() * 1e3, fs), fs)
            else:
                self.waveform = sig.chirp(self.chirp_bw.value() * 1e3,
                                          self.chirp_T.value() * 1e-3, fs)
        except ValueError as exc:
            issues.append(L.Issue(L.ERROR, str(exc), "payload"))

        occ = self.waveform.occupied_bw if self.waveform else (
            self.modem.params().occupied_bw() if kind == "Data packets" else 0)
        if self.bw_auto.isChecked():
            lim = self.app.limits
            auto = min(max(occ * 1.25, lim.tx_bw_min), lim.tx_bw_max, max(fs, lim.tx_bw_min))
            self.bw.blockSignals(True)
            self.bw.setValue(auto / 1e6)
            self.bw.blockSignals(False)
        self.validate(issues)
        self._update_preview()

    def validate(self, extra: list[L.Issue] | None = None) -> list[L.Issue]:
        lim = self.app.limits
        fs, bw, lo = self.fs.value() * 1e6, self.bw.value() * 1e6, self.lo.value() * 1e6
        issues = list(extra or [])
        issues += L.validate_rf("TX", lo, fs, bw, lim, streaming=False)
        issues += L.validate_tx_attenuation(self.att.value(), lim)
        issues += L.validate_shared_rate(fs, self.app.rx_running_fs() is not None,
                                         self.app.rx_running_fs(), "TX")
        kind = self.kind.currentText()
        if kind == "Data packets":
            p = self.modem.params()
            issues += L.validate_modem(p.modulation, p.symbol_rate, fs, bw, p.rolloff,
                                       p.mod_index, 0.0, "TX")
            once = self.mode.currentIndex() == 1
            if once and fs > lim.usb_max_continuous:
                issues.append(L.Issue(L.ERROR, "Streamed (send once) TX needs a continuous USB "
                                               f"stream: keep fs <= {L.fmt_sps(lim.usb_max_continuous)}.",
                                      "fs", {"fs": lim.usb_max_continuous}))
            if self.waveform is not None and not once and len(self.waveform.iq) > lim.max_cyclic_samples:
                issues.append(L.Issue(L.ERROR, "Waveform too long for a cyclic buffer; use "
                                               "'Send once'.", "mode"))
        elif self.waveform is not None:
            if kind in ("CW tone", "Two-tone"):
                req = ([self.tone_f.value()] if kind == "CW tone"
                       else [self.tt_f1.value(), self.tt_f2.value()])
                issues += L.validate_baseband_tone([f * 1e3 for f in req], fs, bw)
                for f_req, f_act in zip(req, self.waveform.actual_freqs):
                    if abs(f_req * 1e3 - f_act) > 0.5:
                        issues.append(L.Issue(
                            L.INFO, f"Tone moved from {L.fmt_hz(f_req * 1e3)} to "
                                    f"{L.fmt_hz(f_act)} so the cyclic buffer holds an integer "
                                    "number of cycles (no phase jump / spurs at the wrap).",
                            "tone"))
            else:
                issues += L.validate_occupied_bw(self.waveform.occupied_bw, fs, bw, "TX", kind)
        if self.waveform is not None:
            peak = self.level.value()
            issues += L.validate_digital_level(peak, self.waveform.papr_db)
        self.issues = issues
        self.issues_view.set_issues(issues)
        tx_on = self.app.radio is not None and self.app.radio.tx_active
        self.start_btn.setEnabled(self.app.radio is not None and not tx_on
                                  and not L.has_errors(issues) and self.waveform is not None)
        return issues

    def _update_preview(self) -> None:
        w = self.waveform
        fs = self.fs.value() * 1e6
        bw = self.bw.value() * 1e6
        for line, x in zip(self.nyq_lines, (-fs / 2, fs / 2)):
            line.setValue(x)
        self.bw_region.setRegion((-bw / 2, bw / 2))
        if w is None:
            self.spec_curve.setData([], [])
            for c in (self.ti, self.tq, self.te):
                c.setData([], [])
            for lbl in (self.i_occ, self.i_papr, self.i_buf, self.i_pwr):
                lbl.setText("-")
            return
        scale = 10 ** (self.level.value() / 20)
        x = w.iq * scale
        nfft = 4096
        p = sp.power_spectrum_db(x, nfft, "Blackman-Harris", max_segments=64)
        f = (np.arange(nfft) - nfft // 2) * fs / nfft
        self.spec_curve.setData(f, p)
        self.spec_plot.setXRange(-fs * 0.6, fs * 0.6, padding=0)
        n = min(len(x), 4000)
        t = np.arange(n) / fs
        self.ti.setData(t, x.real[:n])
        self.tq.setData(t, x.imag[:n])
        self.te.setData(t, np.abs(x[:n]))
        rms = 10 * np.log10(np.mean(np.abs(x) ** 2) + 1e-20)
        self.i_occ.setText(L.fmt_hz(w.occupied_bw))
        self.i_papr.setText(f"{w.papr_db:.1f} dB / {rms:.1f} dBFS")
        self.i_buf.setText(f"{len(x)} samples = {len(x) / fs * 1e3:.2f} ms   {w.description}")
        est = APPROX_FULL_SCALE_DBM + self.att.value() + rms
        self.i_pwr.setText(f"≈ {est:.1f} dBm average (rough, uncalibrated)")

    def apply_fixes(self, fixes: dict) -> None:
        if "fs" in fixes and fixes["fs"]:
            self.fs.setValue(fixes["fs"] / 1e6)
        if "bw" in fixes and fixes["bw"]:
            self.bw_auto.setChecked(False)
            self.bw.setValue(fixes["bw"] / 1e6)
        if "lo" in fixes:
            self.lo.setValue(fixes["lo"] / 1e6)
        if "att" in fixes:
            self.att.setValue(fixes["att"])
        if "level" in fixes:
            self.level.setValue(fixes["level"])
        if "symbol_rate" in fixes:
            self.modem.rate.setValue(fixes["symbol_rate"] / 1e3)
        if "rolloff" in fixes:
            self.modem.rolloff.setValue(fixes["rolloff"])
        if "mod_index" in fixes:
            self.modem.h.setValue(fixes["mod_index"])

    # ---------------------------------------------------------------- run
    def start(self) -> None:
        radio = self.app.radio
        if radio is None or self.waveform is None:
            return
        if L.has_errors(self.validate()):
            return
        lo, fs, bw = self.lo.value() * 1e6, self.fs.value() * 1e6, self.bw.value() * 1e6
        iq = (self.waveform.iq * 10 ** (self.level.value() / 20)).astype(np.complex64)
        cyclic = not (self.kind.currentText() == "Data packets" and self.mode.currentIndex() == 1)
        try:
            radio.configure_tx(lo, fs, bw, self.att.value())
            if cyclic:
                radio.tx_start(sig.ensure_min_length(iq), cyclic=True)
            else:
                radio.tx_start(None, cyclic=False)
                self.worker = TxStreamWorker(radio, iq)
                self.worker.progress.connect(lambda v: self.status.setText(
                    f"TX streaming at {L.fmt_hz(lo)}: {v:.0%}"))
                self.worker.error.connect(self._error)
                self.worker.done.connect(self.stop)
                self.worker.start()
        except (DeviceError, Exception) as exc:
            self._error(f"Could not start TX: {exc}")
            try:
                radio.tx_stop()
            except Exception:
                pass
            return
        self._set_running(True)
        self.status.setText(f"<b style='color:#ff6b6b'>TX ON</b> at {L.fmt_hz(lo)}, "
                            f"{L.fmt_sps(fs)}, attenuation {self.att.value():.2f} dB"
                            + ("" if cyclic else " (streaming once)"))
        self.app.tx_state_changed.emit()

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        radio = self.app.radio
        if radio is not None:
            try:
                radio.tx_stop()
            except Exception as exc:
                self._error(f"TX stop: {exc}")
        self._set_running(False)
        self.status.setText("TX idle (attenuation set to -89.75 dB, TX LO powered down)")
        self.validate()
        self.app.tx_state_changed.emit()

    def _error(self, msg: str) -> None:
        self.status.setText(f"<span style='color:#ff6b6b'>{msg}</span>")
        QMessageBox.warning(self, "Transmit", msg)

    def tx_settings(self) -> dict:
        return {"lo": self.lo.value() * 1e6, "fs": self.fs.value() * 1e6,
                "modem": self.modem.params()}

    def shutdown(self) -> None:
        if self.stop_btn.isEnabled():
            self.stop()
