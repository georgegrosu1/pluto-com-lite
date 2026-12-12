"""Channel simulator settings (simulator mode only): fading, path loss, frequency offset.

One :class:`ChannelModel` (owned by the main window) holds the configuration and
feeds the :class:`~pluto_com_lite.device.SimulatedRadio`; every :class:`ChannelPanel`
(Spectrum analyzer and Receive tabs) edits and shows the same model.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QVBoxLayout)

from .. import limits as L
from ..dsp import fec as FEC
from ..dsp import framing as fr
from ..dsp.fading import (CUSTOM, FADING_NAMES, FADING_TYPES, PROFILES, ChannelConfig,
                          speed_kmh, with_new_seed)
from .common import LEVEL_COLORS, debounce, spin

NOISE_FIGURE_DB = 5.0
FULL_SCALE_DBM = 5.0


class ChannelModel(QObject):
    changed = Signal(object)          # ChannelConfig

    def __init__(self, cfg: ChannelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ChannelConfig()

    def set(self, cfg: ChannelConfig) -> None:
        if cfg != self.cfg:
            self.cfg = cfg
            self.changed.emit(cfg)


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(v) for v in text.replace(";", ",").split(",") if v.strip())


class ChannelPanel(QGroupBox):
    """Editor + live view of the simulated channel between the TX and RX antennas."""

    PLOT_PERIOD_MS = 100

    def __init__(self, app, compact: bool = False):
        super().__init__("Channel simulator (simulator mode)")
        self.app = app
        self.model: ChannelModel = app.channel
        self.setToolTip("Propagation applied to the transmitted signal before it reaches the "
                        "simulated receiver: Rayleigh / Rician fading (flat or frequency "
                        "selective, GMEDS sum of sinusoids), path loss and oscillator offset.")
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.fading = QComboBox()
        for t in FADING_TYPES:
            self.fading.addItem(FADING_NAMES[t], t)
        self.fading.setToolTip("Rayleigh: no direct path (NLOS). Rician: a direct path plus "
                               "scattered paths (K = direct / scattered power).")
        self.kind = QComboBox()
        self.kind.addItems(["Flat (one path)", "Frequency selective (multipath)"])
        self.kind.setToolTip("Flat: the whole band fades together. Frequency selective: "
                             "delayed paths make notches that move across the band.")
        self.profile = QComboBox()
        self.profile.addItems(list(PROFILES) + [CUSTOM])
        self.profile.setToolTip("Power-delay profile (path delays and average gains)")
        self.delays = QLineEdit()
        self.delays.setToolTip("Path delays in ns, comma separated")
        self.gains = QLineEdit()
        self.gains.setToolTip("Average path gains in dB, comma separated (normalized to a "
                              "total of 0 dB)")
        self.doppler = spin(0, 5000, 20, 2, 1, "Hz",
                            "Maximum Doppler shift f_d = v f_c / c (Jakes spectrum). Sets "
                            "how fast the channel changes: coherence time ~ 0.423 / f_d")
        self.speed = QLabel()
        self.speed.setStyleSheet("color: #9aa3b2")
        drow = QHBoxLayout()
        drow.addWidget(self.doppler, 1)
        drow.addWidget(self.speed)
        self._drow = drow
        self.k_factor = spin(0, 1000, 3, 2, 0.5, "", "Rician K factor (linear): power of the "
                                                     "direct path / scattered power. 0 = Rayleigh")
        self.los_doppler = spin(-5000, 5000, 0, 2, 1, "Hz", "Doppler shift of the direct path")
        self.path_loss = spin(0, 170, 45, 1, 1, "dB", "TX antenna -> RX antenna loss (sets "
                                                      "the SNR)")
        self.cfo = spin(-200, 200, 1.234, 3, 0.1, "kHz", "Carrier frequency offset between the "
                                                         "TX and RX oscillators")
        reroll = QPushButton("New channel realization")
        reroll.setToolTip("Draw new random Doppler phases (same statistics)")
        reroll.clicked.connect(lambda: self.model.set(with_new_seed(self.model.cfg)))
        f.addRow("Fading", self.fading)
        f.addRow("Type", self.kind)
        f.addRow("Delay profile", self.profile)
        f.addRow("Delays (ns)", self.delays)
        f.addRow("Gains (dB)", self.gains)
        f.addRow("Max Doppler", drow)
        f.addRow("Rician K", self.k_factor)
        f.addRow("Direct-path Doppler", self.los_doppler)
        f.addRow("Path loss", self.path_loss)
        f.addRow("Frequency offset", self.cfo)
        f.addRow(reroll)
        self.form = f
        lay.addLayout(f)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(pg.QtCore.Qt.RichText)
        lay.addWidget(self.info)
        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(120 if compact else 150)
        self.plot.setMaximumHeight(170 if compact else 220)
        self.plot.setLabel("left", "|H|", "dB")
        self.plot.setLabel("bottom", "Offset", "Hz")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setYRange(-30, 10)
        self.h_curve = self.plot.plot(pen=pg.mkPen("#ffd166", width=1.4))
        self.band = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(76, 194, 255, 30),
                                        pen=pg.mkPen("#4cc2ff"))
        self.plot.addItem(self.band)
        self.plot.setTitle("Channel frequency response (now)", size="9pt")
        lay.addWidget(self.plot)

        self._edit_later = debounce(self, 300, self._commit)
        for w in (self.fading, self.kind, self.profile):
            w.currentIndexChanged.connect(self._commit)
        for w in (self.doppler, self.k_factor, self.los_doppler, self.path_loss, self.cfo):
            w.valueChanged.connect(self._commit)
        for w in (self.delays, self.gains):
            w.textEdited.connect(lambda *_: self._edit_later.start())
        self.model.changed.connect(self.show_cfg)
        self._timer = QTimer(self)
        self._timer.setInterval(self.PLOT_PERIOD_MS)
        self._timer.timeout.connect(self._refresh_plot)
        self._timer.start()
        self.show_cfg(self.model.cfg)
        self.on_device_changed(None)

    # ------------------------------------------------------------ model <-> UI
    def show_cfg(self, c: ChannelConfig) -> None:
        widgets = (self.fading, self.kind, self.profile, self.doppler, self.k_factor,
                   self.los_doppler, self.path_loss, self.cfo, self.delays, self.gains)
        for w in widgets:
            w.blockSignals(True)
        self.fading.setCurrentIndex(FADING_TYPES.index(c.fading))
        self.kind.setCurrentIndex(int(c.selective))
        self.profile.setCurrentText(c.profile if c.profile in PROFILES else CUSTOM)
        self.doppler.setValue(c.doppler_hz)
        self.k_factor.setValue(c.k_factor)
        self.los_doppler.setValue(c.los_doppler_hz)
        self.path_loss.setValue(c.path_loss_db)
        self.cfo.setValue(c.cfo_hz / 1e3)
        if c.profile in PROFILES:
            d, g = PROFILES[c.profile]
        else:
            d, g = c.custom_delays_ns, c.custom_gains_db
        if not self.delays.hasFocus():
            self.delays.setText(", ".join(f"{v:g}" for v in d))
        if not self.gains.hasFocus():
            self.gains.setText(", ".join(f"{v:g}" for v in g))
        for w in widgets:
            w.blockSignals(False)
        self._update_rows(c)
        self.update_info()

    def _update_rows(self, c: ChannelConfig) -> None:
        f = self.form
        fades, sel = c.fades, c.fades and c.selective
        custom = c.profile not in PROFILES
        for w, vis in ((self.kind, fades), (self.profile, sel), (self.delays, sel),
                       (self.gains, sel), (self._drow, fades),
                       (self.k_factor, c.fading == "rician"),
                       (self.los_doppler, c.fading == "rician")):
            f.setRowVisible(w, vis)
        self.delays.setReadOnly(not custom)
        self.gains.setReadOnly(not custom)
        style = "" if custom else "color: #9aa3b2"
        self.delays.setStyleSheet(style)
        self.gains.setStyleSheet(style)
        self.plot.setVisible(fades)

    def _commit(self) -> None:
        c = self.model.cfg
        profile = self.profile.currentText()
        new = replace(c, fading=self.fading.currentData(), selective=self.kind.currentIndex() == 1,
                      profile=profile, doppler_hz=self.doppler.value(),
                      k_factor=self.k_factor.value(), los_doppler_hz=self.los_doppler.value(),
                      path_loss_db=self.path_loss.value(), cfo_hz=self.cfo.value() * 1e3)
        if profile == CUSTOM:
            try:
                d, g = _floats(self.delays.text()), _floats(self.gains.text())
            except ValueError:
                d, g = (), ()
            if d and len(d) == len(g) and min(d) >= 0:
                new = replace(new, custom_delays_ns=d, custom_gains_db=g)
                self.delays.setStyleSheet("")
            else:
                self.delays.setStyleSheet("color: #ff6b6b")
        self.model.set(new)
        self._update_rows(new)
        self.update_info()

    # ----------------------------------------------------------------- device
    def on_device_changed(self, radio) -> None:
        self.setVisible(radio is not None and getattr(radio, "simulated", False))
        self.update_info()

    # ------------------------------------------------------------------- info
    def _tx(self):
        tx = getattr(self.app, "tx_tab", None)
        if tx is None:
            return None
        return tx.tx_settings()

    def update_info(self) -> None:
        c = self.model.cfg
        t = self._tx()
        lines: list[tuple[str, str]] = []
        if t is not None:
            lo, fs = t["lo"], t["fs"]
            self.speed.setText(f"≈ {speed_kmh(c.doppler_hz, lo):.1f} km/h at {L.fmt_hz(lo)}")
        else:
            lo = fs = None
        if c.fades:
            tc = c.coherence_time()
            parts = [c.describe(), f"coherence time ≈ {_fmt_s(tc)}"]
            if c.selective:
                try:
                    tau, bc = c.rms_delay_spread(), c.coherence_bandwidth()
                    parts.append(f"rms delay spread {_fmt_s(tau)}, coherence BW ≈ {L.fmt_hz(bc)}")
                except ValueError as exc:
                    lines.append((L.ERROR, str(exc)))
            lines.insert(0, ("", "; ".join(parts)))
            if fs and c.doppler_hz >= 0.1 * fs:
                lines.append((L.ERROR, f"The Doppler shift is limited to fs/10 = "
                                       f"{L.fmt_hz(0.1 * fs)} (GMEDS model); it is clipped."))
        else:
            lines.append(("", "No fading: the signal arrives with path loss, frequency offset "
                              "and thermal noise only."))
        if t is not None and self.app.tx_tab.kind.currentText() == "Data packets":
            p = t["modem"]
            occ = p.occupied_bw(fs)
            code = FEC.FEC_BY_NAME[self.app.tx_tab.fec.currentText()]
            bits = (len(fr.REFERENCE_BITS) + fr.HEADER_CODED_BITS
                    + FEC.coded_len(code, (fr.MAX_PAYLOAD + fr.CRC_BYTES) * 8))
            t_frame = bits / p.bit_rate(fs)
            if c.fades and t_frame > 0.1 * c.coherence_time():
                lines.append((L.WARNING,
                              f"A full frame lasts {_fmt_s(t_frame)}, "
                              f"{t_frame / c.coherence_time():.1f}x the coherence time: the gain "
                              "and phase change within a frame. Expect CRC failures in fades "
                              "(a lower Doppler, a higher symbol rate or FEC help)."))
            if c.fades and c.selective:
                try:
                    bc, dmax = c.coherence_bandwidth(), float(c.paths()[0].max())
                except ValueError:
                    bc, dmax = float("inf"), 0.0
                if occ > bc:
                    msg = (f"Frequency selective for this signal: occupied BW "
                           f"{L.fmt_hz(occ)} > coherence BW {L.fmt_hz(bc)}.")
                    if p.is_ofdm:
                        cp = p.ofdm_cp_len / fs
                        msg += (f" OFDM equalizes it per subcarrier while the delay spread "
                                f"({_fmt_s(dmax)}) stays inside the cyclic prefix "
                                f"({_fmt_s(cp)})." if dmax <= cp else
                                f" The longest delay ({_fmt_s(dmax)}) exceeds the cyclic prefix "
                                f"({_fmt_s(cp)}): inter-symbol interference.")
                        lines.append((L.INFO if dmax <= cp else L.WARNING, msg))
                    else:
                        lines.append((L.WARNING, msg + " Single-carrier frames get inter-"
                                                       "symbol interference (no equalizer); "
                                                       "OFDM handles this channel."))
                else:
                    lines.append((L.INFO, f"Nearly flat for this signal (occupied BW "
                                          f"{L.fmt_hz(occ)} < coherence BW {L.fmt_hz(bc)})."))
                if dmax * fs < 0.5:
                    lines.append((L.INFO, "All delays are shorter than half a sample at this "
                                          "sample rate: the channel acts almost flat."))
            snr = self._snr_estimate(occ)
            if snr is not None:
                lines.append(("", f"Average SNR in the signal band ≈ <b>{snr:.1f} dB</b> "
                                  "(TX level, attenuation, path loss, thermal noise; before "
                                  "fading)"))
        html = []
        for lvl, text in lines:
            color = LEVEL_COLORS.get(lvl, "#9aa3b2")
            html.append(f"<span style='color:{color}'>{text}</span>")
        self.info.setText("<br>".join(html))

    def _snr_estimate(self, occ: float) -> float | None:
        tx = self.app.tx_tab
        w = tx.waveform
        if w is None or occ <= 0:
            return None
        x = w.iq
        act = np.abs(x) > 1e-6
        if not act.any():
            return None
        rms_dbfs = 10 * np.log10(np.mean(np.abs(x[act]) ** 2)) + tx.level.value()
        p_rx = FULL_SCALE_DBM + tx.att.value() + rms_dbfs - self.model.cfg.path_loss_db
        noise = -174 + NOISE_FIGURE_DB + 10 * np.log10(occ)
        return float(p_rx - noise)

    # ------------------------------------------------------------------- plot
    def _refresh_plot(self) -> None:
        if not self.isVisible() or not self.plot.isVisible():
            return
        radio = self.app.radio
        if radio is None or not getattr(radio, "simulated", False):
            return
        fs = radio.tx_fs or radio.sample_rate or 1e6
        fader = radio.fader(fs)
        if fader is None:
            return
        f, h = fader.frequency_response(radio.sample_time(), 256)
        db = 20 * np.log10(np.abs(h) + 1e-6)
        self.h_curve.setData(f, db)
        self.plot.setXRange(-fs / 2, fs / 2, padding=0)
        t = self._tx()
        if t is not None and self.app.tx_tab.kind.currentText() == "Data packets":
            occ = t["modem"].occupied_bw(fs)
            self.band.setRegion((-occ / 2, occ / 2))
            self.band.show()
        else:
            self.band.hide()
        self.plot.setTitle(f"Channel |H(f)| now: mean {10 * np.log10(np.mean(np.abs(h) ** 2)):+.1f}"
                           f" dB, spread {db.max() - db.min():.1f} dB", size="9pt")


def _fmt_s(t: float) -> str:
    if not np.isfinite(t):
        return "∞"
    if t >= 1:
        return f"{t:.2f} s"
    if t >= 1e-3:
        return f"{t * 1e3:.3g} ms"
    if t >= 1e-6:
        return f"{t * 1e6:.3g} µs"
    return f"{t * 1e9:.3g} ns"
