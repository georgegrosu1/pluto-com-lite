"""Reusable widgets: unit spin boxes, validation panel, modem parameter editor."""

from __future__ import annotations

import pyqtgraph as pg
import os

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QFrame, QGroupBox, QHBoxLayout, QLabel, QLayout, QLineEdit,
                               QProgressBar, QPushButton, QSizePolicy, QSpinBox,
                               QToolButton, QVBoxLayout, QWidget)

from ..dsp.modem import (LINEAR, MODULATIONS, OFDM_CP_FRACTIONS, OFDM_FFT_SIZES,
                         OFDM_SUBCARRIER_MODS, ModemParams)
from ..limits import (ERROR, INFO, WARNING, Issue, fmt_hz, validate_modem,
                      validate_ofdm)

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


def with_actions(scroll: QWidget, *items) -> QWidget:
    """A settings column: `scroll` on top, `items` (widgets or layouts) pinned below it.

    The action bar stays on screen however long the settings get."""
    col = QWidget()
    v = QVBoxLayout(col)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(0)
    v.addWidget(scroll, 1)
    bar = QFrame()
    bar.setObjectName("actionBar")
    bar.setStyleSheet("#actionBar { border-top: 1px solid #3a3f4b; background: #1b1e24; }")
    bv = QVBoxLayout(bar)
    bv.setContentsMargins(8, 6, 8, 6)
    for it in items:
        (bv.addLayout if isinstance(it, QLayout) else bv.addWidget)(it)
    v.addWidget(bar)
    col.action_bar = bar
    return col


class AdvancedRows:
    """Rows of a QFormLayout behind a "More" toggle, closed by default.

    The rows stay in the same form, so their labels line up with the others. While closed,
    the toggle shows a summary of the hidden values (`summary()` returns it)."""

    def __init__(self, form: QFormLayout, summary=None, title: str = "More"):
        self.form = form
        self.title = title
        self.summary = summary
        self.toggle = QToolButton()
        self.toggle.setCheckable(True)
        self.toggle.setAutoRaise(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setStyleSheet("QToolButton { color: #9aa3b2; border: none; "
                                  "background: transparent; }")
        self.toggle.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # long summaries
        self.toggle.toggled.connect(self._show)
        form.addRow(self.toggle)
        self.rows: list = []
        self._show(False)

    def add(self, label, field=None) -> None:
        if field is None:
            self.form.addRow(label)
            self.rows.append(label)
        else:
            self.form.addRow(label, field)
            self.rows.append(field)
        self.form.setRowVisible(self.rows[-1], self.toggle.isChecked())
        w = self.rows[-1]
        for sig in ("currentTextChanged", "valueChanged", "toggled"):
            if hasattr(w, sig):                  # keep the summary in step with the value
                getattr(w, sig).connect(lambda *_: self.refresh())
                break

    def refresh(self) -> None:
        on = self.toggle.isChecked()
        text = self.title
        if not on and self.summary is not None:
            text += f":  {self.summary()}"
        self.toggle.setText(text)
        self.toggle.setToolTip("Hide these settings" if on else f"Show these settings\n{text}")

    def _show(self, on: bool) -> None:
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        for w in self.rows:
            self.form.setRowVisible(w, on)
        self.refresh()


def debounce(parent: QWidget, ms: int, slot) -> QTimer:
    t = QTimer(parent)
    t.setSingleShot(True)
    t.setInterval(ms)
    t.timeout.connect(slot)
    return t


class IssuesView(QGroupBox):
    """Validation results: a one-line summary that opens to the full list.

    It opens by itself when an error or warning appears and closes again when they are gone,
    unless the user opened it by hand. Notes (info) alone keep it closed."""

    applyFixes = Signal(dict)

    def __init__(self, title: str = "Checks (sampling && transmission theory)"):
        super().__init__(title)
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.toggle = QToolButton()
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setAutoRaise(True)
        self.toggle.setToolTip("Show or hide the details")
        self.toggle.clicked.connect(self._user_toggled)
        self.toggle.toggled.connect(self._show_details)
        self.summary = self.toggle                  # the summary is the toggle's text
        self.fix_btn = QPushButton("Apply suggested fixes")
        self.fix_btn.clicked.connect(self._apply)
        row.addWidget(self.toggle)
        row.addStretch(1)
        row.addWidget(self.fix_btn)
        lay.addLayout(row)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.RichText)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.details.setContentsMargins(4, 0, 4, 2)
        lay.addWidget(self.details)
        self._fixes: dict = {}
        self._severe = False
        self._user_open = False
        self.set_issues([])

    def is_expanded(self) -> bool:
        return self.toggle.isChecked()

    def set_issues(self, issues: list[Issue]) -> None:
        order = {ERROR: 0, WARNING: 1, INFO: 2}
        self._fixes = {}
        rows = []
        for i in sorted(issues, key=lambda i: order[i.level]):
            rows.append(f"<p style='margin:0 0 4px 0; color:{LEVEL_COLORS[i.level]}'>"
                        f"{LEVEL_ICONS[i.level]}&nbsp; {_html(i.message)}</p>")
            if i.level in (ERROR, WARNING):
                for k, v in i.fix.items():
                    if v is not None:
                        self._fixes.setdefault(k, v)
        n_err = sum(i.level == ERROR for i in issues)
        n_warn = sum(i.level == WARNING for i in issues)
        n_info = sum(i.level == INFO for i in issues)
        parts = []
        if n_err:
            parts.append(f"{LEVEL_ICONS[ERROR]} {n_err} error{'s' * (n_err != 1)}")
        if n_warn:
            parts.append(f"{LEVEL_ICONS[WARNING]} {n_warn} warning{'s' * (n_warn != 1)}")
        if not parts:
            parts.append("✔ Configuration is consistent")
        if n_info:
            parts.append(f"{n_info} note{'s' * (n_info != 1)}")
        self.toggle.setText("   ".join(parts))
        color = LEVEL_COLORS[ERROR] if n_err else LEVEL_COLORS[WARNING] if n_warn else "#6bd68a"
        self.toggle.setStyleSheet(f"QToolButton {{ color: {color}; font-weight: bold; border: none; "
                                  f"background: transparent; }}")
        self.toggle.setEnabled(bool(issues))
        self.details.setText("".join(rows))
        self.fix_btn.setVisible(bool(self._fixes))

        severe = bool(n_err or n_warn)
        if severe and not self._severe:            # a new problem: show it
            self.toggle.setChecked(True)
        elif not severe and not self._user_open:   # all clear: back to one line
            self.toggle.setChecked(False)
        if not issues:
            self.toggle.setChecked(False)
        self._severe = severe
        self._show_details(self.toggle.isChecked())

    def _user_toggled(self, on: bool) -> None:
        self._user_open = on

    def _show_details(self, on: bool) -> None:
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.details.setVisible(on and bool(self.details.text()))

    def _apply(self) -> None:
        if self._fixes:
            self.applyFixes.emit(dict(self._fixes))


def _html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class ModemParamsWidget(QGroupBox):
    changed = Signal()

    def __init__(self, title: str = "Modulation", rx: bool = False):
        super().__init__(title)
        self.rx = rx
        form = QFormLayout(self)
        self.mod = QComboBox()
        self.mod.addItems(MODULATIONS)
        self.mod.setToolTip("2-FSK/GFSK: non-coherent, 1 bit/symbol, robust to frequency offset.\n"
                            "BPSK/QPSK/8PSK: coherent PSK, 1/2/3 bits per symbol.\n"
                            "16/64/256QAM: 4/6/8 bits per symbol, need a clean, strong signal.\n"
                            "OFDM: many narrow subcarriers with a cyclic prefix; tolerates "
                            "echoes (multipath).\nMore bits per symbol = more throughput in the "
                            "same bandwidth, but a higher SNR is needed.")
        self.rate = spin(0.1, 10000, 50, 3, 5, "kBd", "Symbol rate. fs / Rs must be an integer.")
        self.rolloff = spin(0.05, 1.0, 0.35, 2, 0.05, "", "Root-raised-cosine roll-off (beta)")
        self.h = spin(0.1, 5.0, 1.0, 2, 0.1, "", "FSK modulation index h = 2*deviation/Rs")
        self.bt = spin(0.2, 1.0, 0.5, 2, 0.1, "", "Gaussian filter bandwidth-time product")
        # OFDM
        self.nfft = QComboBox()
        self.nfft.addItems([str(n) for n in OFDM_FFT_SIZES])
        self.nfft.setToolTip("FFT size N: subcarrier spacing = fs / N")
        self.cp = QComboBox()
        self.cp.addItems([f"1/{round(1 / c)}" for c in OFDM_CP_FRACTIONS])
        self.cp.setToolTip("Cyclic prefix length as a fraction of N: must outlast the echoes "
                           "(delay spread) of the channel")
        self.used = QSpinBox()
        self.used.setRange(8, 62)
        self.used.setSingleStep(2)
        self.used.setValue(48)
        self.used.setToolTip("Used subcarriers (data + pilots), the DC subcarrier stays empty.\n"
                             "Occupied bandwidth = (used + 1) x fs / N")
        self.pilot_sp = QSpinBox()
        self.pilot_sp.setRange(2, 64)
        self.pilot_sp.setValue(8)
        self.pilot_sp.setToolTip("One pilot every N used subcarriers (phase tracking)")
        self.sub_mod = QComboBox()
        self.sub_mod.addItems(OFDM_SUBCARRIER_MODS)
        self.sub_mod.setCurrentText("QPSK")
        self.sub_mod.setToolTip("Modulation of every data subcarrier (the header always uses "
                                "BPSK)")
        form.addRow("Modulation", self.mod)
        form.addRow("Symbol rate", self.rate)
        form.addRow("RRC roll-off β", self.rolloff)
        form.addRow("Mod. index h", self.h)
        form.addRow("Gaussian BT", self.bt)
        form.addRow("FFT size", self.nfft)
        form.addRow("Cyclic prefix", self.cp)
        form.addRow("Used subcarriers", self.used)
        form.addRow("Pilot every", self.pilot_sp)
        form.addRow("Subcarrier mod.", self.sub_mod)
        self.max_cfo = spin(0, 500, 20, 1, 1, "kHz", "Largest carrier offset to acquire")
        self.thr = spin(0.3, 0.95, 0.6, 2, 0.05, "", "Normalized sync correlation threshold")
        if rx:
            form.addRow("Max freq. offset", self.max_cfo)
            form.addRow("Sync threshold", self.thr)
        self.derived = QLabel()
        self.derived.setWordWrap(True)
        self.derived.setStyleSheet("color: #9aa3b2")
        form.addRow(self.derived)
        for w in (self.rate, self.rolloff, self.h, self.bt, self.max_cfo, self.thr, self.used,
                  self.pilot_sp):
            w.valueChanged.connect(self._changed)
        for w in (self.mod, self.cp, self.sub_mod):
            w.currentTextChanged.connect(self._changed)
        self.nfft.currentTextChanged.connect(self._nfft_changed)
        self._form = form
        self._update_visibility()

    def _nfft_changed(self) -> None:
        """Keep the same fraction of the band in use when N changes."""
        n = int(self.nfft.currentText())
        old_max = self.used.maximum() + 2
        frac = self.used.value() / old_max
        self.used.blockSignals(True)
        self.used.setRange(8, n - 2)
        self.used.setValue(max(8, int(round(frac * n / 2)) * 2))
        self.used.blockSignals(False)
        self._changed()

    def _update_visibility(self) -> None:
        mod = self.mod.currentText()
        ofdm = mod == "OFDM"
        psk = mod in LINEAR
        self._form.setRowVisible(self.rate, not ofdm)
        self._form.setRowVisible(self.rolloff, psk)
        self._form.setRowVisible(self.h, not psk and not ofdm)
        self._form.setRowVisible(self.bt, mod == "GFSK")
        for w in (self.nfft, self.cp, self.used, self.pilot_sp, self.sub_mod):
            self._form.setRowVisible(w, ofdm)

    def _changed(self) -> None:
        self._update_visibility()
        self.changed.emit()

    def lock_waveform(self, locked: bool, tip: str = "") -> None:
        """Lock the fields that describe the waveform (set by the transmitter); the
        receiver-only fields (max frequency offset, sync threshold) stay editable."""
        for w in (self.mod, self.rate, self.rolloff, self.h, self.bt, self.nfft, self.cp,
                  self.used, self.pilot_sp, self.sub_mod):
            w.setEnabled(not locked)
        self.setToolTip(tip if locked else "")

    def params(self) -> ModemParams:
        return ModemParams(modulation=self.mod.currentText(), symbol_rate=self.rate.value() * 1e3,
                           rolloff=self.rolloff.value(), mod_index=self.h.value(),
                           bt=self.bt.value(), max_cfo=self.max_cfo.value() * 1e3,
                           threshold=self.thr.value(), ofdm_nfft=int(self.nfft.currentText()),
                           ofdm_cp=OFDM_CP_FRACTIONS[self.cp.currentIndex()],
                           ofdm_used=self.used.value(), ofdm_pilot_spacing=self.pilot_sp.value(),
                           ofdm_mod=self.sub_mod.currentText())

    def set_params(self, p: ModemParams) -> None:
        widgets = (self.mod, self.rate, self.rolloff, self.h, self.bt, self.nfft, self.cp,
                   self.used, self.pilot_sp, self.sub_mod)
        for w in widgets:
            w.blockSignals(True)
        self.mod.setCurrentText(p.modulation)
        self.rate.setValue(p.symbol_rate / 1e3)
        self.rolloff.setValue(p.rolloff)
        self.h.setValue(p.mod_index)
        self.bt.setValue(p.bt)
        self.nfft.setCurrentText(str(p.ofdm_nfft))
        self.used.setRange(8, p.ofdm_nfft - 2)
        self.used.setValue(p.ofdm_used)
        cps = [abs(c - p.ofdm_cp) for c in OFDM_CP_FRACTIONS]
        self.cp.setCurrentIndex(cps.index(min(cps)))
        self.pilot_sp.setValue(p.ofdm_pilot_spacing)
        self.sub_mod.setCurrentText(p.ofdm_mod)
        for w in widgets:
            w.blockSignals(False)
        self._changed()

    def validate(self, fs: float, rf_bw: float, direction: str) -> list[Issue]:
        """Theory checks for the current settings (single carrier or OFDM)."""
        p = self.params()
        cfo = p.max_cfo if direction.upper() == "RX" else 0.0
        if p.is_ofdm:
            return validate_ofdm(p.ofdm_nfft, p.ofdm_cp, p.ofdm_used, p.ofdm_pilot_spacing,
                                 p.ofdm_mod, fs, rf_bw, cfo, direction)
        return validate_modem(p.modulation, p.symbol_rate, fs, rf_bw, p.rolloff, p.mod_index,
                              cfo, direction)

    def apply_fixes(self, fixes: dict) -> None:
        for key, w, scale in (("symbol_rate", self.rate, 1e-3), ("rolloff", self.rolloff, 1),
                              ("mod_index", self.h, 1), ("max_cfo", self.max_cfo, 1e-3),
                              ("ofdm_used", self.used, 1),
                              ("ofdm_pilot_spacing", self.pilot_sp, 1)):
            if key in fixes:
                w.setValue(type(w.value())(fixes[key] * scale))

    def rate_ok(self, fs: float) -> bool:
        """Can a waveform be generated (integer sps >= 2 for single carrier)?"""
        p = self.params()
        if p.is_ofdm:
            return 8 <= p.ofdm_used <= p.ofdm_nfft - 2 and p.ofdm_used % 2 == 0 and p.ofdm_data > 0
        sps = fs / p.symbol_rate
        return abs(sps - round(sps)) <= 1e-6 and sps >= 2

    def show_derived(self, fs: float) -> None:
        p = self.params()
        if p.is_ofdm:
            df = p.ofdm_spacing(fs)
            t_sym = (p.ofdm_nfft + p.ofdm_cp_len) / fs
            self.derived.setText(
                f"spacing {fmt_hz(df)}, symbol {t_sym * 1e6:.1f} us "
                f"(CP {p.ofdm_cp_len / fs * 1e6:.1f} us)\n"
                f"{p.ofdm_data} data + {p.ofdm_pilots} pilot subcarriers, "
                f"bit rate = {fmt_hz(p.bit_rate(fs))[:-2]}b/s\n"
                f"occupied BW ≈ {fmt_hz(p.occupied_bw(fs))}")
            return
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


class OutputFolder(QObject):
    """The one folder where every tab saves (recordings, demodulated frames, decoded files)."""

    changed = Signal(str)

    def __init__(self, default: str):
        super().__init__()
        self._path = default

    def path(self) -> str:
        return os.path.abspath(os.path.expanduser(self._path.strip() or "."))

    def text(self) -> str:
        return self._path

    def set(self, path: str) -> None:
        if path != self._path:
            self._path = path
            self.changed.emit(path)

    def browse(self, parent: QWidget | None = None) -> None:
        d = QFileDialog.getExistingDirectory(parent, "Output folder", self.path())
        if d:
            self.set(d)

    def open(self) -> None:
        os.makedirs(self.path(), exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.path()))


class FolderRow(QWidget):
    """Shows and edits the shared output folder: path, Browse... and Open."""

    def __init__(self, folder: OutputFolder,
                 tip: str = "Where recordings and decoded files are saved. "
                            "The same folder is used by every tab (also File > Output folder)."):
        super().__init__()
        self.folder = folder
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(folder.text())
        self.edit.setToolTip(tip)
        browse = QPushButton("Browse...")
        browse.clicked.connect(lambda: folder.browse(self))
        opn = QPushButton("Open")
        opn.setToolTip("Open the folder in the file explorer")
        opn.clicked.connect(self.open)
        lay.addWidget(self.edit, 1)
        lay.addWidget(browse)
        lay.addWidget(opn)
        self.edit.textEdited.connect(folder.set)
        folder.changed.connect(self._show)

    def _show(self, path: str) -> None:
        if self.edit.text() != path:
            self.edit.setText(path)

    def path(self) -> str:
        return self.folder.path()

    def open(self) -> None:
        self.folder.open()


def max_size_spin(default_mb: int = 2048) -> QSpinBox:
    s = QSpinBox()
    s.setRange(1, 1_000_000)
    s.setValue(default_mb)
    s.setSingleStep(256)
    s.setSuffix(" MB")
    s.setToolTip("A raw recording stops by itself at this size (8 bytes per complex sample: "
                 "1 MSPS = 8 MB/s)")
    return s
