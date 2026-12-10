"""Reusable widgets: unit spin boxes, validation panel, modem parameter editor."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QProgressBar,
                               QPushButton, QVBoxLayout, QWidget)

from ..dsp.modem import LINEAR, MODULATIONS, ModemParams
from ..limits import ERROR, INFO, WARNING, Issue, fmt_hz

LEVEL_COLORS = {ERROR: "#ff6b6b", WARNING: "#ffc145", INFO: "#7fb7ff"}
LEVEL_ICONS = {ERROR: "✖", WARNING: "⚠", INFO: "ℹ"}

pg.setConfigOptions(antialias=True, background="#15171c", foreground="#c8ccd4")


def spin(minimum: float, maximum: float, value: float, decimals: int = 3, step: float = 1.0,
         suffix: str = "", tip: str = "") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setDecimals(decimals)
    s.setRange(minimum, maximum)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.setAccelerated(True)
    if suffix:
        s.setSuffix(" " + suffix)
    if tip:
        s.setToolTip(tip)
    return s


def set_range_keep(s: QDoubleSpinBox, minimum: float, maximum: float) -> None:
    v = s.value()
    s.blockSignals(True)
    s.setRange(minimum, maximum)
    s.setValue(min(max(v, minimum), maximum))
    s.blockSignals(False)


def debounce(parent: QWidget, ms: int, slot) -> QTimer:
    t = QTimer(parent)
    t.setSingleShot(True)
    t.setInterval(ms)
    t.timeout.connect(slot)
    return t


class IssuesView(QGroupBox):
    """Shows validation results and offers to apply the suggested fixes."""

    applyFixes = Signal(dict)

    def __init__(self, title: str = "Checks (sampling && transmission theory)"):
        super().__init__(title)
        lay = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setMinimumHeight(90)
        self.list.setAlternatingRowColors(False)
        lay.addWidget(self.list)
        row = QHBoxLayout()
        self.summary = QLabel()
        self.fix_btn = QPushButton("Apply suggested fixes")
        self.fix_btn.clicked.connect(self._apply)
        row.addWidget(self.summary, 1)
        row.addWidget(self.fix_btn)
        lay.addLayout(row)
        self._fixes: dict = {}
        self.set_issues([])

    def set_issues(self, issues: list[Issue]) -> None:
        self.list.clear()
        order = {ERROR: 0, WARNING: 1, INFO: 2}
        self._fixes = {}
        for i in sorted(issues, key=lambda i: order[i.level]):
            item = QListWidgetItem(f"{LEVEL_ICONS[i.level]}  {i.message}")
            item.setForeground(QColor(LEVEL_COLORS[i.level]))
            self.list.addItem(item)
            if i.level in (ERROR, WARNING):
                for k, v in i.fix.items():
                    if v is not None:
                        self._fixes.setdefault(k, v)
        n_err = sum(i.level == ERROR for i in issues)
        n_warn = sum(i.level == WARNING for i in issues)
        if not issues:
            self.list.addItem(QListWidgetItem("✔  Configuration is consistent."))
            self.list.item(0).setForeground(QColor("#6bd68a"))
        self.summary.setText(f"{n_err} error(s), {n_warn} warning(s)")
        self.summary.setStyleSheet(f"color: {LEVEL_COLORS[ERROR] if n_err else '#6bd68a'}")
        self.fix_btn.setEnabled(bool(self._fixes))

    def _apply(self) -> None:
        if self._fixes:
            self.applyFixes.emit(dict(self._fixes))


class ModemParamsWidget(QGroupBox):
    changed = Signal()

    def __init__(self, title: str = "Modulation", rx: bool = False):
        super().__init__(title)
        self.rx = rx
        form = QFormLayout(self)
        self.mod = QComboBox()
        self.mod.addItems(MODULATIONS)
        self.mod.setToolTip("2-FSK/GFSK: non-coherent, 1 bit/symbol, robust to frequency offset.\n"
                            "BPSK/QPSK/8PSK/16QAM: coherent, RRC pulse shaping, 1/2/3/4 bits per "
                            "symbol.\nMore bits per symbol = more throughput in the same "
                            "bandwidth, but a higher SNR is needed.")
        self.rate = spin(0.1, 10000, 50, 3, 5, "kBd", "Symbol rate. fs / Rs must be an integer.")
        self.rolloff = spin(0.05, 1.0, 0.35, 2, 0.05, "", "Root-raised-cosine roll-off (beta)")
        self.h = spin(0.1, 5.0, 1.0, 2, 0.1, "", "FSK modulation index h = 2*deviation/Rs")
        self.bt = spin(0.2, 1.0, 0.5, 2, 0.1, "", "Gaussian filter bandwidth-time product")
        form.addRow("Modulation", self.mod)
        form.addRow("Symbol rate", self.rate)
        form.addRow("RRC roll-off β", self.rolloff)
        form.addRow("Mod. index h", self.h)
        form.addRow("Gaussian BT", self.bt)
        self.max_cfo = spin(0, 500, 20, 1, 1, "kHz", "Largest carrier offset to acquire")
        self.thr = spin(0.3, 0.95, 0.6, 2, 0.05, "", "Normalized sync correlation threshold")
        if rx:
            form.addRow("Max freq. offset", self.max_cfo)
            form.addRow("Sync threshold", self.thr)
        self.derived = QLabel()
        self.derived.setWordWrap(True)
        self.derived.setStyleSheet("color: #9aa3b2")
        form.addRow(self.derived)
        for w in (self.rate, self.rolloff, self.h, self.bt, self.max_cfo, self.thr):
            w.valueChanged.connect(self._changed)
        self.mod.currentTextChanged.connect(self._changed)
        self._form = form
        self._update_visibility()

    def _update_visibility(self) -> None:
        psk = self.mod.currentText() in LINEAR
        self._form.setRowVisible(self.rolloff, psk)
        self._form.setRowVisible(self.h, not psk)
        self._form.setRowVisible(self.bt, self.mod.currentText() == "GFSK")

    def _changed(self) -> None:
        self._update_visibility()
        self.changed.emit()

    def params(self) -> ModemParams:
        return ModemParams(modulation=self.mod.currentText(), symbol_rate=self.rate.value() * 1e3,
                           rolloff=self.rolloff.value(), mod_index=self.h.value(),
                           bt=self.bt.value(), max_cfo=self.max_cfo.value() * 1e3,
                           threshold=self.thr.value())

    def set_params(self, p: ModemParams) -> None:
        widgets = (self.mod, self.rate, self.rolloff, self.h, self.bt)
        for w in widgets:
            w.blockSignals(True)
        self.mod.setCurrentText(p.modulation)
        self.rate.setValue(p.symbol_rate / 1e3)
        self.rolloff.setValue(p.rolloff)
        self.h.setValue(p.mod_index)
        self.bt.setValue(p.bt)
        for w in widgets:
            w.blockSignals(False)
        self._changed()

    def show_derived(self, fs: float) -> None:
        p = self.params()
        sps = fs / p.symbol_rate
        self.derived.setText(f"sps = fs/Rs = {sps:.3f}   bit rate = {fmt_hz(p.bit_rate())[:-2]}b/s"
                             f"\noccupied BW ≈ {fmt_hz(p.occupied_bw())}"
                             + ("" if p.is_psk else f"   deviation = ±{fmt_hz(p.deviation)}"))


class LevelMeter(QProgressBar):
    """dBFS meter (-90 ... 0) that turns red while the ADC clips."""

    def __init__(self):
        super().__init__()
        self.setRange(-90, 0)
        self.setTextVisible(True)
        self.setFormat("--- dBFS")
        self.set_level(-90, False)

    def set_level(self, dbfs: float, clipping: bool) -> None:
        self.setValue(int(max(-90, min(0, dbfs))))
        self.setFormat(f"{dbfs:6.1f} dBFS" + ("   CLIPPING" if clipping else ""))
        color = "#e5484d" if clipping else ("#f5a524" if dbfs > -6 else "#3fb950")
        self.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; }}")


def labeled_check(text: str, checked: bool = False, tip: str = "") -> QCheckBox:
    c = QCheckBox(text)
    c.setChecked(checked)
    if tip:
        c.setToolTip(tip)
    return c


def hline() -> QWidget:
    w = QWidget()
    w.setFixedHeight(1)
    w.setStyleSheet("background: #2a2f3a")
    return w


def stat_label(text: str = "-") -> QLabel:
    lbl = QLabel(text)
    lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
    lbl.setStyleSheet("font-family: Consolas, monospace;")
    return lbl
