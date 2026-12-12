"""Real-time spectrum analyzer tab with 2D (trace + waterfall) and 3D views."""

from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QProgressBar, QPushButton, QRadioButton, QScrollArea,
                               QSpinBox, QSplitter, QStackedWidget, QVBoxLayout, QWidget)

from .. import limits as L
from .. import recording as R
from ..dsp import spectrum as sp
from ..workers import SpectrumSettings, SpectrumWorker
from .channel_panel import ChannelStatus
from .common import (AdvancedRows, FolderRow, IssuesView, debounce, labeled_check,
                     max_size_spin, set_range_keep, spin, stat_label, with_actions)

PRESETS = {
    "Custom": None,
    "Full tuning range": "full",
    "FM broadcast 87.5-108 MHz": (87.5e6, 108e6),
    "Airband 118-137 MHz": (118e6, 137e6),
    "2 m / VHF 144-146 MHz": (144e6, 146e6),
    "433 MHz ISM/SRD 432-436 MHz": (432e6, 436e6),
    "868 MHz SRD 863-870 MHz": (863e6, 870e6),
    "GSM/LTE 900 DL 925-960 MHz": (925e6, 960e6),
    "LTE 1800 DL 1805-1880 MHz": (1805e6, 1880e6),
    "2.4 GHz ISM 2400-2500 MHz": (2400e6, 2500e6),
    "5.8 GHz ISM 5725-5875 MHz": (5725e6, 5875e6),
}
COLORMAPS = ("inferno", "viridis", "plasma", "magma", "CET-L4", "CET-R4")
GRID_2D = 4096
GRID_WF = 1024
GRID_3D = 220


def bin_to_grid(f: np.ndarray, p: np.ndarray, start: float, stop: float, n: int) -> np.ndarray:
    """Peak-detect a (possibly non-uniform, stitched) trace onto n uniform bins."""
    idx = np.clip(((f - start) / (stop - start) * n).astype(int), 0, n - 1)
    out = np.full(n, -np.inf)
    np.maximum.at(out, idx, p)
    bad = ~np.isfinite(out)
    if bad.any() and (~bad).any():
        good = np.flatnonzero(~bad)
        out[bad] = np.interp(np.flatnonzero(bad), good, out[good])
    elif bad.all():
        out[:] = -150
    return out


class SpectrumTab(QWidget):
    # Settings kept between sessions (ui/persist.py), in restore order.
    PERSIST = ("preset", "start_f", "stop_f", "mode_ss", "mode_cs", "fs_auto", "fs", "bw_auto",
               "bw", "nfft", "window", "averages", "usable", "gain_mode", "gain", "dc", "ref",
               "rng", "cmap", "history", "show_live", "show_avg", "show_max", "show_peak",
               "avg_n", "rec_max", "out_dir", "acq_more", "disp_more")

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.worker: SpectrumWorker | None = None
        self.issues: list[L.Issue] = []
        self._grid_key = None
        self._dirty = False
        self._gl_ok = None
        self.live = self.avg = self.maxh = None
        self.wf = None
        self.hist3d = None
        self._n_avg = 0
        self._last_info: dict = {}
        self._autoscale_pending = False
        self._validate_later = debounce(self, 150, self._on_settings_changed)
        self._build()
        self._redraw = QTimer(self)
        self._redraw.setInterval(33)
        self._redraw.timeout.connect(self._draw)
        self._redraw.start()
        self.validate()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        left = QWidget()
        lv = QVBoxLayout(left)
        self.channel_status = ChannelStatus(self.app)
        lv.addWidget(self.channel_status)

        rg = QGroupBox("Frequency range")
        rf = QFormLayout(rg)
        self.preset = QComboBox()
        self.preset.addItems(PRESETS.keys())
        self.mode_ss = QRadioButton("Start / Stop")
        self.mode_cs = QRadioButton("Center / Span")
        self.mode_ss.setChecked(True)
        mrow = QHBoxLayout()
        mrow.addWidget(self.mode_ss)
        mrow.addWidget(self.mode_cs)
        self.start_f = spin(10, 6100, 430, 6, 1, "MHz")
        self.stop_f = spin(10, 6100, 440, 6, 1, "MHz")
        self.center_f = spin(10, 6100, 435, 6, 1, "MHz")
        self.span_f = spin(0.01, 6100, 10, 6, 1, "MHz")
        rf.addRow("Preset", self.preset)
        rf.addRow(mrow)
        rf.addRow("Start", self.start_f)
        rf.addRow("Stop", self.stop_f)
        rf.addRow("Center", self.center_f)
        rf.addRow("Span", self.span_f)
        self.center_tx = QPushButton("Centre on TX carrier")
        self.center_tx.setToolTip("Centre = TX carrier, span = 75 % of the TX sample rate: one "
                                  "gap-free capture, so the waterfall shows how the transmitted "
                                  "signal evolves (fading, notches, bursts)")
        self.center_tx.clicked.connect(self.centre_on_tx)
        rf.addRow(self.center_tx)
        self._range_form = rf
        lv.addWidget(rg)

        ag = QGroupBox("Acquisition")
        af = QFormLayout(ag)
        self.fs = spin(0.521, 61.44, 20, 6, 1, "MSPS", "Sample rate = instantaneous bandwidth")
        self.fs_auto = labeled_check("Auto", True,
                                     "Single capture if the span fits, else 56 MSPS sweep steps")
        r = QHBoxLayout()
        r.addWidget(self.fs, 1)
        r.addWidget(self.fs_auto)
        self.bw = spin(0.2, 56, 20, 3, 1, "MHz", "Analog anti-alias filter (auto = fs)")
        self.bw_auto = labeled_check("Auto", True, "RF bandwidth = fs (anti-alias filter "
                                                   "matched to the Nyquist band)")
        bw_row = QHBoxLayout()
        bw_row.addWidget(self.bw, 1)
        bw_row.addWidget(self.bw_auto)
        self.nfft = QComboBox()
        self.nfft.addItems([str(n) for n in sp.FFT_SIZES])
        self.nfft.setCurrentText("4096")
        self.window = QComboBox()
        self.window.addItems(sp.WINDOWS)
        self.window.setToolTip("Blackman-Harris: low leakage (default). Flat-top: accurate "
                               "amplitudes. Hann: compromise. Rectangular: best resolution, "
                               "worst leakage.")
        self.averages = QSpinBox()
        self.averages.setRange(1, 64)
        self.averages.setValue(8)
        self.averages.setToolTip("FFT segments averaged per capture (Welch, 50 % overlap)")
        self.usable = spin(0.3, 0.95, 0.75, 2, 0.05, "",
                           "Fraction of fs used per sweep step (avoids filter roll-off)")
        self.gain_mode = QComboBox()
        self.gain_mode.addItems(["manual", "slow_attack", "fast_attack", "hybrid"])
        self.gain = spin(-3, 73, 30, 1, 1, "dB")
        self.dc = labeled_check("Suppress LO / DC spike", True,
                                "Interpolate over the center bins of every capture")
        self.rbw_lbl = stat_label()
        af.addRow("Sample rate", r)
        af.addRow("RF bandwidth", bw_row)
        af.addRow("FFT size", self.nfft)
        af.addRow("RBW", self.rbw_lbl)
        af.addRow("Gain control", self.gain_mode)
        af.addRow("Gain", self.gain)
        self.acq_adv = AdvancedRows(af, self._acq_summary, "Advanced")
        self.acq_adv.add("Window", self.window)
        self.acq_adv.add("Averages", self.averages)
        self.acq_adv.add("Usable fraction", self.usable)
        self.acq_adv.add(self.dc)
        self.acq_more = self.acq_adv.toggle
        lv.addWidget(ag)

        dg = QGroupBox("Display")
        df = QFormLayout(dg)
        self.v2d = QRadioButton("2D (trace + waterfall)")
        self.v3d = QRadioButton("3D (surface)")
        self.v2d.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.v2d)
        grp.addButton(self.v3d)
        vr = QHBoxLayout()
        vr.addWidget(self.v2d)
        vr.addWidget(self.v3d)
        df.addRow(vr)
        self.ref = spin(-150, 30, -10, 0, 5, "dBFS", "Top of the scale")
        self.rng = spin(20, 160, 110, 0, 10, "dB", "Displayed dynamic range")
        self.autoscale_btn = QPushButton("Auto scale")
        self.autoscale_btn.setToolTip("Fit the scale to the current peak and noise floor")
        self.autoscale_btn.clicked.connect(self.autoscale)
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        self.history = QSpinBox()
        self.history.setRange(10, 1000)
        self.history.setValue(200)
        self.show_live = labeled_check("Live", True)
        self.show_avg = labeled_check("Average", False)
        self.show_max = labeled_check("Max hold", False)
        self.show_peak = labeled_check("Peak marker", True)
        tr = QHBoxLayout()
        for w in (self.show_live, self.show_avg, self.show_max, self.show_peak):
            tr.addWidget(w)
        self.avg_n = QSpinBox()
        self.avg_n.setRange(2, 500)
        self.avg_n.setValue(10)
        reset = QPushButton("Reset traces")
        reset.clicked.connect(self.reset_traces)
        df.addRow("Reference level", self.ref)
        df.addRow("Range", self.rng)
        df.addRow(self.autoscale_btn)
        df.addRow(tr)
        df.addRow("Average over (sweeps)", self.avg_n)
        df.addRow(reset)
        self.disp_adv = AdvancedRows(df, self._disp_summary, "Waterfall")
        self.disp_adv.add("Colormap", self.cmap)
        self.disp_adv.add("History (sweeps)", self.history)
        self.disp_more = self.disp_adv.toggle
        lv.addWidget(dg)

        self.issues_view = IssuesView()
        self.issues_view.applyFixes.connect(self.apply_fixes)
        lv.addWidget(self.issues_view)
        btns = QHBoxLayout()
        self.run_btn = QPushButton("▶  Run")
        self.single_btn = QPushButton("Single sweep")
        self.stop_btn = QPushButton("■  Stop")
        self.run_btn.setStyleSheet("QPushButton:enabled { background: #1d5f8b; font-weight: bold; }")
        self.run_btn.clicked.connect(lambda: self.start(False))
        self.single_btn.clicked.connect(lambda: self.start(True))
        self.stop_btn.clicked.connect(self.stop)
        for b in (self.run_btn, self.single_btn, self.stop_btn):
            btns.addWidget(b)
        self.progress = QProgressBar()
        self.progress.setFormat("sweep %v / %m")
        self.info = QLabel("")
        self.info.setWordWrap(True)
        lv.addWidget(self.info)

        save = QGroupBox("Save to disk")
        sf = QFormLayout(save)
        self.out_dir = FolderRow(R.DEFAULT_DIR, "Where raw IQ recordings are saved")
        sf.addRow("Folder", self.out_dir)
        self.rec_btn = QPushButton("⏺  Record")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setStyleSheet("QPushButton:checked { background: #8b1d1d; color: white; "
                                   "font-weight: bold; }")
        self.rec_btn.setToolTip(
            "Record the raw samples of every capture as SigMF (.sigmf-data + .sigmf-meta). "
            "Each capture (sweep step) is a SigMF capture segment with its own centre "
            "frequency, sweep / step number and time.\nPress it before Run / Single sweep "
            "to record from the first capture (Single sweep: exactly one sweep).")
        self.rec_btn.toggled.connect(self.toggle_record)
        self.rec_max = max_size_spin()
        sf.addRow("Raw IQ max size", self.rec_max)
        btns.addWidget(self.rec_btn)
        self.rec_label = QLabel("")
        self.rec_label.setWordWrap(True)
        self.rec_label.setStyleSheet("color: #9aa3b2")
        lv.addWidget(save)
        lv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(400)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # fit the column width

        # ---------------- 2D view
        self.view2d = pg.GraphicsLayoutWidget()
        self.p_spec = self.view2d.addPlot(row=0, col=0)
        self.p_spec.setLabel("left", "Power", "dBFS")
        self.p_spec.setLabel("bottom", "Frequency", "Hz")
        self.p_spec.showGrid(x=True, y=True, alpha=0.25)
        self.c_live = self.p_spec.plot(pen=pg.mkPen("#ffd166", width=1.2), name="Live")
        self.c_avg = self.p_spec.plot(pen=pg.mkPen("#4cc2ff", width=1.4), name="Average")
        self.c_max = self.p_spec.plot(pen=pg.mkPen("#ff6b6b", width=1.0), name="Max hold")
        self.peak_pt = pg.ScatterPlotItem(size=10, symbol="t", brush=pg.mkBrush("#ffffff"))
        self.peak_txt = pg.TextItem(color="#ffffff", anchor=(0.5, 1.2))
        self.p_spec.addItem(self.peak_pt)
        self.p_spec.addItem(self.peak_txt)
        self.p_wf = self.view2d.addPlot(row=1, col=0)
        self.p_wf.setLabel("bottom", "Frequency", "Hz")
        self.p_wf.setLabel("left", "Sweeps ago")
        self.p_wf.setXLink(self.p_spec)
        self.wf_img = pg.ImageItem(axisOrder="row-major")
        self.p_wf.addItem(self.wf_img)
        self.p_wf.invertY(True)          # newest sweep on top
        self.view2d.ci.layout.setRowStretchFactor(0, 3)
        self.view2d.ci.layout.setRowStretchFactor(1, 2)

        # ---------------- 3D view (created lazily)
        self.view3d_holder = QWidget()
        QVBoxLayout(self.view3d_holder).setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.view2d)
        self.stack.addWidget(self.view3d_holder)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.readout = QLabel("")
        self.readout.setStyleSheet("font-family: Consolas, monospace; color: #c8ccd4")
        rv.addWidget(self.readout)
        rv.addWidget(self.stack, 1)

        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(with_actions(scroll, btns, self.progress, self.rec_label))
        split.addWidget(right)
        split.setSizes([420, 1000])
        root.addWidget(split)

        # wiring
        self.preset.currentTextChanged.connect(self._apply_preset)
        self.mode_ss.toggled.connect(self._mode_changed)
        self.start_f.valueChanged.connect(lambda *_: self._range_edited("ss"))
        self.stop_f.valueChanged.connect(lambda *_: self._range_edited("ss"))
        self.center_f.valueChanged.connect(lambda *_: self._range_edited("cs"))
        self.span_f.valueChanged.connect(lambda *_: self._range_edited("cs"))
        for w in (self.fs, self.bw, self.usable, self.gain):
            w.valueChanged.connect(lambda *_: self._validate_later.start())
        for w in (self.nfft, self.window, self.gain_mode):
            w.currentIndexChanged.connect(lambda *_: self._validate_later.start())
        self.averages.valueChanged.connect(lambda *_: self._validate_later.start())
        self.fs_auto.toggled.connect(lambda *_: self._validate_later.start())
        self.bw_auto.toggled.connect(lambda *_: self._validate_later.start())
        self.dc.toggled.connect(lambda *_: self._validate_later.start())
        self.v3d.toggled.connect(self._view_changed)
        self.cmap.currentTextChanged.connect(lambda *_: self._apply_cmap())
        for w in (self.ref, self.rng):
            w.valueChanged.connect(lambda *_: self._levels_changed())
        self.history.valueChanged.connect(lambda *_: self.reset_traces())
        self.gain_mode.currentTextChanged.connect(lambda m: self.gain.setEnabled(m == "manual"))
        self._mode_changed()
        self._apply_cmap()
        self._set_running(False)

    # ------------------------------------------------------------ range UI
    def _mode_changed(self) -> None:
        ss = self.mode_ss.isChecked()
        f = self._range_form
        f.setRowVisible(self.start_f, ss)
        f.setRowVisible(self.stop_f, ss)
        f.setRowVisible(self.center_f, not ss)
        f.setRowVisible(self.span_f, not ss)

    def _range_edited(self, which: str) -> None:
        widgets = (self.start_f, self.stop_f, self.center_f, self.span_f)
        for w in widgets:
            w.blockSignals(True)
        if which == "ss":
            a, b = self.start_f.value(), self.stop_f.value()
            self.center_f.setValue((a + b) / 2)
            self.span_f.setValue(max(b - a, 0.01))
        else:
            c, s = self.center_f.value(), self.span_f.value()
            self.start_f.setValue(c - s / 2)
            self.stop_f.setValue(c + s / 2)
        for w in widgets:
            w.blockSignals(False)
        if self.preset.currentText() != "Custom" and not getattr(self, "_in_preset", False):
            self.preset.blockSignals(True)
            self.preset.setCurrentText("Custom")
            self.preset.blockSignals(False)
        self._validate_later.start()

    def _apply_preset(self, name: str) -> None:
        val = PRESETS.get(name)
        if val is None:
            return
        lim = self.app.limits
        if val == "full":
            u = 0.75 * 56e6 / 2
            val = (lim.rx_lo_min - u + 1e6, lim.rx_lo_max + u - 1e6)
        self._in_preset = True
        self.mode_ss.setChecked(True)
        self.start_f.setValue(val[0] / 1e6)
        self.stop_f.setValue(val[1] / 1e6)
        self._in_preset = False

    def centre_on_tx(self) -> None:
        t = self.app.tx_tab.tx_settings()
        self.mode_cs.setChecked(True)
        self.span_f.setValue(0.75 * t["fs"] / 1e6)
        self.center_f.setValue(t["lo"] / 1e6)
        self.usable.setValue(max(self.usable.value(), 0.75))

    # ------------------------------------------------------------- device
    def on_device_changed(self, radio) -> None:
        self.channel_status.on_device_changed(radio)
        if radio is None:
            self.stop()
        else:
            lim = radio.limits
            set_range_keep(self.bw, lim.rx_bw_min / 1e6, lim.rx_bw_max / 1e6)
            set_range_keep(self.fs, lim.fs_min / 1e6, lim.fs_max / 1e6)
            set_range_keep(self.gain, lim.rx_gain_min, lim.rx_gain_max)
        self.validate()

    def _set_running(self, on: bool) -> None:
        ok = self.app.radio is not None and not L.has_errors(self.issues)
        self.run_btn.setEnabled(not on and ok)
        self.single_btn.setEnabled(not on and ok)
        self.stop_btn.setEnabled(on)
        self.rec_btn.setEnabled(on or self.app.radio is not None)
        self.progress.setVisible(on and getattr(self, "_multi_step", False))

    def _acq_summary(self) -> str:
        text = (f"{self.window.currentText()}, {self.averages.value()} avg, "
                f"{self.usable.value():.0%} of fs")
        return text if self.dc.isChecked() else text + ", DC spike kept"

    def _disp_summary(self) -> str:
        return f"{self.cmap.currentText()}, {self.history.value()} sweeps"

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def running_fs(self) -> float | None:
        return self.fs.value() * 1e6 if self.is_running() else None

    # ---------------------------------------------------------- settings
    def settings(self) -> SpectrumSettings:
        return SpectrumSettings(
            start=self.start_f.value() * 1e6, stop=self.stop_f.value() * 1e6,
            fs=self.fs.value() * 1e6, bw=self.bw.value() * 1e6, nfft=int(self.nfft.currentText()),
            window=self.window.currentText(), gain_mode=self.gain_mode.currentText(),
            gain=self.gain.value(), usable_fraction=self.usable.value(),
            averages=self.averages.value(), dc_suppress=self.dc.isChecked())

    def _auto_rates(self) -> None:
        lim = self.app.limits
        radio = self.app.radio
        span = (self.stop_f.value() - self.start_f.value()) * 1e6
        if radio is not None and radio.tx_active and radio.tx_fs:
            fs = radio.tx_fs                       # shared clock with the running TX
        elif self.fs_auto.isChecked():
            need = span / self.usable.value()
            fs = need if need <= lim.fs_max else 56e6
            fs = min(max(fs, 2.5e6 if span > 0.5e6 else lim.fs_min), lim.fs_max)
        else:
            fs = self.fs.value() * 1e6
        pairs = [(self.fs, fs / 1e6)]
        if self.bw_auto.isChecked():
            pairs.append((self.bw, min(max(fs, lim.rx_bw_min), lim.rx_bw_max) / 1e6))
        for w, v in pairs:
            if abs(w.value() - v) > 1e-6:
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)

    def validate(self) -> list[L.Issue]:
        lim = self.app.limits
        self._auto_rates()
        s = self.settings()
        plan = sp.SweepPlan.build(s.start, s.stop, s.fs, s.nfft, s.usable_fraction,
                                  lim.rx_lo_min, lim.rx_lo_max)
        issues = L.validate_spectrum(s.start, s.stop, s.fs, s.nfft, s.usable_fraction, lim,
                                     plan.n_steps)
        issues += L.validate_rf("RX", float(np.clip(plan.centers[0], lim.rx_lo_min,
                                                    lim.rx_lo_max)),
                                s.fs, s.bw, lim, streaming=False)
        issues += L.validate_rx_gain(s.gain_mode, s.gain, lim)
        radio = self.app.radio
        if radio is not None:
            issues += L.validate_shared_rate(s.fs, radio.tx_active, radio.tx_fs, "The analyzer")
        if plan.n_steps > 1 and s.gain_mode != "manual":
            issues.append(L.Issue(L.WARNING, "AGC changes the gain between sweep steps, so "
                                             "segment levels will not match. Use manual gain.",
                                  "gain_mode", {"gain_mode": "manual"}))
        rbw = sp.rbw(s.fs, s.nfft, s.window)
        self.rbw_lbl.setText(f"{L.fmt_hz(rbw)}  (bin {L.fmt_hz(s.fs / s.nfft)})")
        pts = int(round((s.stop - s.start) / (s.fs / s.nfft)))
        self.info.setText(f"{plan.n_steps} step(s) of {L.fmt_hz(plan.step_bw if not plan.single else s.fs)}"
                          f", {pts} frequency points, RBW {L.fmt_hz(rbw)}")
        self._multi_step = plan.n_steps > 1
        if self.live is None:                    # nothing measured yet: show the chosen band
            lo, hi = self._levels()
            self.p_spec.setXRange(s.start, s.stop, padding=0)
            self.p_spec.setYRange(lo, hi, padding=0)
            self.p_wf.setYRange(0, self.history.value(), padding=0)
        self.issues = issues
        self.issues_view.set_issues(issues)
        self._set_running(self.is_running())
        return issues

    def _on_settings_changed(self) -> None:
        issues = self.validate()
        if self.is_running() and not L.has_errors(issues):
            self.worker.update(self.settings())
            self.reset_traces()

    def apply_fixes(self, fixes: dict) -> None:
        if "start" in fixes:
            self.start_f.setValue(fixes["start"] / 1e6)
        if "stop" in fixes:
            self.stop_f.setValue(fixes["stop"] / 1e6)
        if fixes.get("fs"):
            self.fs_auto.setChecked(False)
            self.fs.setValue(fixes["fs"] / 1e6)
        if fixes.get("bw"):
            self.bw_auto.setChecked(False)
            self.bw.setValue(fixes["bw"] / 1e6)
        if "gain_mode" in fixes:
            self.gain_mode.setCurrentText(fixes["gain_mode"])
        if "gain" in fixes:
            self.gain.setValue(fixes["gain"])
        if "lo" in fixes:
            pass

    # ---------------------------------------------------------------- run
    def start(self, single: bool) -> None:
        radio = self.app.radio
        if radio is None or L.has_errors(self.validate()):
            return
        self.app.claim_rx(self)
        s = self.settings()
        s.single = single
        self.reset_traces()
        self._autoscale_pending = True
        self.worker = SpectrumWorker(radio, s, radio.limits)
        self.worker.trace.connect(self._on_trace)
        self.worker.progress.connect(lambda i, n: (self.progress.setMaximum(n),
                                                   self.progress.setValue(i)))
        self.worker.error.connect(lambda m: self.app.status(m, error=True))
        self.worker.rec_stopped.connect(self._on_rec_stopped)
        self.worker.finished.connect(self._on_finished)
        if self.rec_btn.isChecked() and not self._start_raw():     # armed before the start
            self._uncheck_rec()
        self.worker.start()
        self._set_running(True)
        self.app.tx_tab.validate()

    def stop(self) -> None:
        if self.worker is not None:
            w, self.worker = self.worker, None
            w.stop()
            self._recording_closed(w)
        self._set_running(False)
        self.app.tx_tab.validate()

    def _on_finished(self) -> None:
        if self.worker is not None and not self.worker.isRunning():
            w, self.worker = self.worker, None
            self._recording_closed(w)
        self._set_running(False)
        self.app.tx_tab.validate()

    # ------------------------------------------------------------ raw IQ
    def _start_raw(self) -> bool:
        s = self.settings()
        span = f"{s.start / 1e6:.3f}-{s.stop / 1e6:.3f}MHz"
        base = os.path.join(self.out_dir.path(), f"spectrum_{R.stamp()}_{span}_"
                                                 f"{s.fs / 1e6:.3f}MSPS")
        info = self.app.radio.info() if self.app.radio is not None else {}
        hw = " ".join(v for v in (info.get("Model", ""), info.get("Serial", "")) if v and v != "-")
        try:
            rec = self.worker.start_recording(
                base, s.fs,
                f"pluto-com-lite spectrum analyzer, {L.fmt_hz(s.start)} - {L.fmt_hz(s.stop)}, "
                f"{L.fmt_sps(s.fs)}; one capture segment per capture (sweep step)",
                hw, {"start_hz": s.start, "stop_hz": s.stop, "rf_bandwidth": s.bw,
                     "fft_size": s.nfft, "window": s.window, "gain_mode": s.gain_mode,
                     "gain_db": s.gain, "simulated": bool(self.app.sim_mode),
                     **self.app.rx_tab._sim_channel()},
                self.rec_max.value() * 1024 ** 2)
        except OSError as exc:
            self.app.status(f"Cannot record: {exc}", error=True)
            return False
        self.rec_label.setText(f"Recording to {os.path.basename(rec.data_path)}")
        return True

    def _uncheck_rec(self) -> None:
        self.rec_btn.blockSignals(True)
        self.rec_btn.setChecked(False)
        self.rec_btn.blockSignals(False)

    def toggle_record(self, on: bool) -> None:
        if self.worker is None:
            self.rec_label.setText("Armed: raw IQ is recorded from the next Run / Single sweep."
                                   if on else "")
            return
        if on:
            if not self._start_raw():
                self._uncheck_rec()
        else:
            self._raw_saved(self.worker.stop_recording())

    def _raw_saved(self, rec, reason: str = "") -> None:
        if rec is None:
            return
        self.rec_label.setText(
            (reason + "\n" if reason else "")
            + f"Saved {len(rec.captures)} capture(s), {rec.n} samples "
              f"({R.fmt_bytes(rec.nbytes)}) to {os.path.basename(rec.data_path)} "
              "(+ .sigmf-meta)")

    def _on_rec_stopped(self, reason: str) -> None:
        self._uncheck_rec()
        if self.worker is not None:
            self._raw_saved(self.worker._rec_done, reason)
        self.app.status(reason)

    def _recording_closed(self, w: SpectrumWorker) -> None:
        if self.rec_btn.isChecked() or w._rec_done is not None:
            self._uncheck_rec()
            self._raw_saved(w._rec_done)

    # ------------------------------------------------------------- traces
    def reset_traces(self) -> None:
        self._grid_key = None
        self.live = self.avg = self.maxh = None
        self.wf = None
        self.hist3d = None
        self._n_avg = 0

    def _on_trace(self, f: np.ndarray, p: np.ndarray, info: dict) -> None:
        start, stop = info["start"], info["stop"]
        n2d = int(min(GRID_2D, max(64, len(f))))
        key = (start, stop, n2d)
        if key != self._grid_key:
            self.reset_traces()
            self._grid_key = key
            self.freqs2d = start + (np.arange(n2d) + 0.5) * (stop - start) / n2d
        live = bin_to_grid(f, p, start, stop, n2d)
        self.live = live
        lin = 10 ** (live / 10)
        n = self.avg_n.value()
        self._n_avg = min(self._n_avg + 1, n)
        if self.avg is None:
            self._avg_lin = lin
        else:
            self._avg_lin += (lin - self._avg_lin) / self._n_avg
        self.avg = 10 * np.log10(self._avg_lin + 1e-30)
        self.maxh = live if self.maxh is None else np.maximum(self.maxh, live)
        hist = self.history.value()
        wf_row = bin_to_grid(f, p, start, stop, min(GRID_WF, n2d))
        if self.wf is None or self.wf.shape != (hist, len(wf_row)):
            self.wf = np.full((hist, len(wf_row)), -150.0, np.float32)
        self.wf = np.roll(self.wf, 1, axis=0)
        self.wf[0] = wf_row
        row3 = bin_to_grid(f, p, start, stop, min(GRID_3D, n2d))
        h3 = min(hist, 120)
        if self.hist3d is None or self.hist3d.shape != (len(row3), h3):
            self.hist3d = np.full((len(row3), h3), -150.0, np.float32)
        self.hist3d = np.roll(self.hist3d, 1, axis=1)
        self.hist3d[:, 0] = row3
        self._last_info = info
        self._dirty = True
        rec = info.get("recording")
        if rec is not None:
            secs, nbytes, caps = rec
            self.rec_label.setText(f"Recording raw IQ... {caps} capture(s), "
                                   f"{R.fmt_bytes(nbytes)}")
        if self._autoscale_pending:
            self._autoscale_pending = False
            self.autoscale()

    def autoscale(self) -> None:
        if self.live is None:
            return
        floor, peak = float(np.median(self.live)), float(np.max(self.live))
        top = min(30.0, 10 * np.ceil((peak + 5) / 10))
        bottom = 10 * np.floor((floor - 10) / 10)
        self.ref.setValue(top)
        self.rng.setValue(max(20.0, min(160.0, top - bottom)))

    def _levels(self) -> tuple[float, float]:
        top = self.ref.value()
        return top - self.rng.value(), top

    def _levels_changed(self) -> None:
        lo, hi = self._levels()
        self.p_spec.setYRange(lo, hi, padding=0)
        self._dirty = True

    def _apply_cmap(self) -> None:
        self.colormap = pg.colormap.get(self.cmap.currentText())
        self.wf_img.setColorMap(self.colormap)
        self._dirty = True

    def _draw(self) -> None:
        if not self._dirty or self.live is None:
            return
        self._dirty = False
        lo, hi = self._levels()
        f = self.freqs2d
        self.c_live.setData(f, self.live) if self.show_live.isChecked() else self.c_live.setData([], [])
        self.c_avg.setData(f, self.avg) if self.show_avg.isChecked() else self.c_avg.setData([], [])
        self.c_max.setData(f, self.maxh) if self.show_max.isChecked() else self.c_max.setData([], [])
        start, stop = self._grid_key[0], self._grid_key[1]
        self.p_spec.setXRange(start, stop, padding=0)
        self.p_spec.setYRange(lo, hi, padding=0)
        ref = self.avg if (self.show_avg.isChecked() and not self.show_live.isChecked()) else self.live
        k = int(np.argmax(ref))
        if self.show_peak.isChecked():
            self.peak_pt.setData([f[k]], [ref[k]])
            self.peak_txt.setText(f"{f[k] / 1e6:.4f} MHz\n{ref[k]:.1f} dBFS")
            self.peak_txt.setPos(f[k], ref[k])
        else:
            self.peak_pt.setData([], [])
            self.peak_txt.setText("")
        info = self._last_info
        self.readout.setText(
            f"Peak {f[k] / 1e6:.4f} MHz @ {ref[k]:.1f} dBFS   |   RBW {L.fmt_hz(info['rbw'])}   |   "
            f"{info['steps']} step(s), sweep {info['sweep_time'] * 1e3:.0f} ms   |   "
            f"noise floor (median) {np.median(self.live):.1f} dBFS"
            + ("" if info.get("gain") is None else f"   |   gain {info['gain']:.0f} dB"))
        if self.stack.currentIndex() == 0:
            self.wf_img.setImage(self.wf, autoLevels=False, levels=(lo, hi))
            self.wf_img.setRect(pg.QtCore.QRectF(start, 0, stop - start, self.wf.shape[0]))
        else:
            self._draw3d(lo, hi, start, stop)

    # ------------------------------------------------------------- 3D view
    def _view_changed(self) -> None:
        if self.v3d.isChecked():
            if self._gl_ok is None:
                self._init3d()
            self.stack.setCurrentIndex(1)
        else:
            self.stack.setCurrentIndex(0)
        self._dirty = True

    def _init3d(self) -> None:
        lay = self.view3d_holder.layout()
        try:
            import pyqtgraph.opengl as gl
            self.gl = gl
            self.glw = gl.GLViewWidget()
            self.glw.setBackgroundColor("#15171c")
            self.glw.setCameraPosition(distance=38, elevation=32, azimuth=-62)
            self.glw.opts["center"] = pg.Vector(10, 5, 1.5)
            grid = gl.GLGridItem()
            grid.setSize(20, 12, 0)
            grid.setSpacing(2, 2, 0)
            grid.translate(10, 6, 0)
            grid.setColor((80, 90, 110, 120))
            self.glw.addItem(grid)
            self.surface = gl.GLSurfacePlotItem(shader=None, computeNormals=False, smooth=False,
                                                glOptions="opaque")
            self.glw.addItem(self.surface)
            self.gl_labels = []
            lay.addWidget(self.glw, 1)
            hint = QLabel("Drag: rotate   Wheel: zoom   Ctrl/Middle-drag: pan    "
                          "x = frequency, y = time (front = newest), z = power")
            hint.setStyleSheet("color: #9aa3b2")
            lay.addWidget(hint)
            self._gl_ok = True
        except Exception as exc:  # OpenGL unavailable
            lay.addWidget(QLabel(f"3D view unavailable (OpenGL): {exc}"))
            self._gl_ok = False

    def _draw3d(self, lo: float, hi: float, start: float, stop: float) -> None:
        if not self._gl_ok or self.hist3d is None:
            return
        gl = self.gl
        nx, ny = self.hist3d.shape
        x = np.linspace(0, 20, nx)
        y = np.linspace(0, 12, ny)
        norm = np.clip((self.hist3d - lo) / (hi - lo), 0, 1)
        z = norm * 6.0
        # pyqtgraph 0.14 feeds colors straight to MeshData: one RGBA row per vertex
        colors = self.colormap.map(norm.ravel(), mode="float").reshape(nx * ny, 4)
        self.surface.setData(x=x, y=y, z=z, colors=colors)
        key = (start, stop, lo, hi)
        if getattr(self, "_gl_label_key", None) != key:
            for it in self.gl_labels:
                self.glw.removeItem(it)
            self.gl_labels = []
            if hasattr(gl, "GLTextItem"):
                for i in range(5):
                    fr_ = start + (stop - start) * i / 4
                    t = gl.GLTextItem(pos=(20 * i / 4, -2.2, 0), text=f"{fr_ / 1e6:.3f} MHz",
                                      color=(200, 204, 212, 255))
                    self.gl_labels.append(t)
                for i in range(3):
                    lv = lo + (hi - lo) * i / 2
                    t = gl.GLTextItem(pos=(-0.5, 12, 6 * i / 2), text=f"{lv:.0f} dBFS",
                                      color=(200, 204, 212, 255))
                    self.gl_labels.append(t)
                self.gl_labels.append(gl.GLTextItem(pos=(21, 0.3, 0), text="now",
                                                    color=(255, 209, 102, 255)))
                self.gl_labels.append(gl.GLTextItem(pos=(21, 12, 0), text=f"-{ny} sweeps",
                                                    color=(255, 209, 102, 255)))
                for t in self.gl_labels:
                    self.glw.addItem(t)
            self._gl_label_key = key

    def shutdown(self) -> None:
        self.stop()
