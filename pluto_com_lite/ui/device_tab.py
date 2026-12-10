"""Device tab: identification, limits, loopback, XO correction, theory notes."""

from __future__ import annotations

from PySide6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QPushButton, QSpinBox, QTextBrowser, QVBoxLayout, QWidget)

from .common import stat_label

THEORY = """
<h3>How the checks work</h3>
<ul>
<li><b>Complex sampling / Nyquist.</b> With I/Q sampling at <i>f<sub>s</sub></i> the observed
band is <i>LO &plusmn; f<sub>s</sub>/2</i>. A baseband component at |f| &ge; f<sub>s</sub>/2
aliases. The AD936x half-band/FIR filters are flat over roughly 80&nbsp;% of f<sub>s</sub>,
so signals should stay inside that.</li>
<li><b>RF bandwidth = anti-alias / reconstruction filter.</b> It should be &le; f<sub>s</sub>
(otherwise out-of-band energy is only removed digitally) and &ge; the occupied bandwidth
of the signal (otherwise the signal itself is filtered).</li>
<li><b>Occupied bandwidth.</b> PSK with RRC shaping: R<sub>s</sub>(1+&beta;).
FSK (Carson's rule): 2(&Delta;f + R<sub>s</sub>/2) = R<sub>s</sub>(1+h).</li>
<li><b>Samples per symbol.</b> f<sub>s</sub>/R<sub>s</sub> must be an integer &ge; 2
(Nyquist for the pulse shape); &ge; 4 recommended for timing recovery.</li>
<li><b>Carrier offset.</b> Independent oscillators differ by a few ppm (e.g. 10&nbsp;ppm at
2.4&nbsp;GHz = 24&nbsp;kHz). The FSK discriminator range (deviation + offset &lt; f<sub>s</sub>/2)
and the M-th power PSK estimator range (&plusmn;f<sub>s</sub>/2M) are checked.</li>
<li><b>Shared clock.</b> RX and TX share one sample rate (one baseband PLL and FIR chain).</li>
<li><b>Levels.</b> The DAC clips above 0&nbsp;dBFS: peak level = RMS + PAPR. The RX meter flags
ADC clipping (reduce gain). Cyclic tones are moved to an integer number of cycles per buffer so
the loop has no phase discontinuity.</li>
<li><b>USB 2.0.</b> About 6-7&nbsp;MSPS can be streamed gap-free. Higher rates are fine for
spectrum snapshots but not for continuous demodulation.</li>
<li><b>Spectrum analyzer.</b> RBW = ENBW &middot; f<sub>s</sub>/N. Spans wider than the usable
instantaneous bandwidth are swept in LO steps (stale samples are flushed after every retune)
and stitched with a peak detector.</li>
</ul>
"""


class DeviceTab(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        lay = QHBoxLayout(self)
        left = QVBoxLayout()
        self.info_box = QGroupBox("Device")
        self.info_form = QFormLayout(self.info_box)
        left.addWidget(self.info_box)

        live = QGroupBox("Status")
        lf = QFormLayout(live)
        self.temp = stat_label()
        self.tx_state = stat_label()
        lf.addRow("AD936x temperature", self.temp)
        lf.addRow("Transmitter", self.tx_state)
        left.addWidget(live)

        cfg = QGroupBox("Advanced")
        cf = QFormLayout(cfg)
        self.loopback = QComboBox()
        self.loopback.addItems(["0 - Off (normal RF operation)",
                                "1 - Digital: TX samples -> RX (no RF needed)",
                                "2 - RF: RX samples -> TX"])
        self.loopback.setToolTip("BIST loopback inside the AD936x. Digital loopback is ideal to "
                                 "test the modem without radiating.")
        self.loopback.currentIndexChanged.connect(self._set_loopback)
        self.xo = QSpinBox()
        self.xo.setRange(39_900_000, 40_100_000)
        self.xo.setSuffix(" Hz")
        self.xo.setToolTip("Reference oscillator frequency used by the driver. Adjust to "
                           "calibrate frequency error (ppm) against a known reference.")
        xo_row = QHBoxLayout()
        xo_row.addWidget(self.xo, 1)
        apply_xo = QPushButton("Apply")
        apply_xo.clicked.connect(self._set_xo)
        xo_row.addWidget(apply_xo)
        cf.addRow("Loopback", self.loopback)
        cf.addRow("XO correction", xo_row)
        left.addWidget(cfg)
        left.addStretch(1)
        lay.addLayout(left, 1)

        theory = QTextBrowser()
        theory.setHtml(THEORY)
        lay.addWidget(theory, 1)
        self.on_device_changed(None)

    def on_device_changed(self, radio) -> None:
        while self.info_form.rowCount():
            self.info_form.removeRow(0)
        if radio is None:
            self.info_form.addRow(QLabel("Not connected."))
            self.setEnabled(True)
            for w in (self.loopback, self.xo):
                w.setEnabled(False)
            return
        for k, v in radio.info().items():
            lbl = stat_label(v)
            lbl.setWordWrap(True)
            self.info_form.addRow(k, lbl)
        for w in (self.loopback, self.xo):
            w.setEnabled(True)
        self.loopback.blockSignals(True)
        self.loopback.setCurrentIndex(max(0, min(2, radio.loopback)))
        self.loopback.blockSignals(False)
        xo = radio.xo_correction
        if xo:
            self.xo.setValue(xo)
        self.refresh()

    def refresh(self) -> None:
        radio = self.app.radio
        if radio is None:
            self.temp.setText("-")
            self.tx_state.setText("-")
            return
        t = radio.temperature()
        self.temp.setText("-" if t is None else f"{t:.1f} °C")
        if radio.tx_active:
            self.tx_state.setText(f"ON  at {radio.tx_lo / 1e6:.6f} MHz, "
                                  f"{radio.tx_fs / 1e6:.6g} MSPS")
            self.tx_state.setStyleSheet("color: #ff6b6b; font-weight: bold")
        else:
            self.tx_state.setText("off")
            self.tx_state.setStyleSheet("")

    def _set_loopback(self, idx: int) -> None:
        if self.app.radio is not None:
            try:
                self.app.radio.loopback = idx
                self.app.status(f"Loopback mode set to {idx}")
            except Exception as exc:
                self.app.status(f"Loopback: {exc}", error=True)

    def _set_xo(self) -> None:
        if self.app.radio is not None:
            try:
                self.app.radio.xo_correction = self.xo.value()
                self.app.status(f"XO correction set to {self.xo.value()} Hz")
            except Exception as exc:
                self.app.status(f"XO correction: {exc}", error=True)
