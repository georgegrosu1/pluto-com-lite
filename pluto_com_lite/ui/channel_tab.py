"""Channel tab (simulator mode): the propagation between the TX and RX antennas.

Left: the channel settings and the theory checks against the TX signal. Right: the
channel itself, live - |H(f)| now, the path gains at their delays, an |H(f, t)|
waterfall and the band-average gain over time.

The views use their own :class:`FadingChannel` built from the same configuration:
the path gains are a deterministic function of (seed, time), so it shows exactly the
channel the simulated receiver sees, without touching the receiver's filter state.
The view clock follows the simulated stream while something receives and runs on
wall-clock time otherwise, so the channel can be watched without starting RX.
"""

from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QLabel, QScrollArea, QSplitter, QVBoxLayout, QWidget

from ..dsp.fading import FadingChannel
from .channel_panel import ChannelPanel

NFFT = 256
HISTORY = 300                 # waterfall rows / gain points (one per refresh)
PERIOD_MS = 100
DB_RANGE = (-30.0, 10.0)
FLOOR_DB = -40.0


class ChannelTab(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self._ch: FadingChannel | None = None
        self._ch_key = None
        self._t = 0.0                     # view time, samples
        self._last_stream_t = None
        self._last_wall = time.perf_counter()
        self._wf = np.full((HISTORY, NFFT), FLOOR_DB, np.float32)
        self._gain = np.full(HISTORY, np.nan)
        self._build()
        app.channel.changed.connect(lambda *_: self.reset_views())
        self._timer = QTimer(self)
        self._timer.setInterval(PERIOD_MS)
        self._timer.timeout.connect(self.tick)
        self._timer.start()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        self.panel = ChannelPanel(self.app)
        left = QWidget()
        lv = QVBoxLayout(left)
        intro = QLabel("The transmitted signal reaches the simulated receiver through this "
                       "channel: fading (multipath, Doppler), path loss, then thermal noise. "
                       "Watch its effect in the Spectrum analyzer and Receive tabs.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #9aa3b2")
        lv.addWidget(intro)
        lv.addWidget(self.panel)
        lv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(420)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.p_h = pg.PlotWidget(title="Frequency response |H(f)| now")
        self.p_h.setLabel("bottom", "Offset from carrier", "Hz")
        self.p_h.setLabel("left", "|H|", "dB")
        self.p_h.showGrid(x=True, y=True, alpha=0.25)
        self.p_h.setYRange(*DB_RANGE)
        self.h_curve = self.p_h.plot(pen=pg.mkPen("#ffd166", width=1.5))
        self.band = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(76, 194, 255, 30),
                                        pen=pg.mkPen("#4cc2ff"))
        self.p_h.addItem(self.band)

        self.p_pdp = pg.PlotWidget(title="Paths: gain now (bars), average profile (dots)")
        self.p_pdp.setLabel("bottom", "Delay", "s")
        self.p_pdp.setLabel("left", "Gain", "dB")
        self.p_pdp.showGrid(x=True, y=True, alpha=0.25)
        self.p_pdp.setYRange(FLOOR_DB, 10)
        self.bars = pg.BarGraphItem(x=[0], height=[0], width=1e-8, y0=FLOOR_DB,
                                    brush=pg.mkBrush("#4cc2ff"))
        self.avg_pts = pg.ScatterPlotItem(size=7, brush=pg.mkBrush("#ff6b6b"), pen=None)
        self.p_pdp.addItem(self.bars)
        self.p_pdp.addItem(self.avg_pts)

        self.p_wf = pg.PlotWidget(title="|H(f, t)| over time (newest at the top)")
        self.p_wf.setLabel("bottom", "Offset from carrier", "Hz")
        self.p_wf.setLabel("left", "Seconds ago")
        self.wf_img = pg.ImageItem(axisOrder="row-major")
        self.wf_img.setColorMap(pg.colormap.get("inferno"))
        self.p_wf.addItem(self.wf_img)
        self.p_wf.invertY(True)
        bar = pg.ColorBarItem(values=DB_RANGE, colorMap=pg.colormap.get("inferno"),
                              label="dB", interactive=False, width=12)
        bar.setImageItem(self.wf_img, insert_in=self.p_wf.getPlotItem())

        self.p_gain = pg.PlotWidget(title="Band-average channel gain (fade depth)")
        self.p_gain.setLabel("bottom", "Seconds ago")
        self.p_gain.setLabel("left", "Gain", "dB")
        self.p_gain.showGrid(x=True, y=True, alpha=0.25)
        self.p_gain.setYRange(*DB_RANGE)
        self.p_gain.invertX(True)
        self.p_gain.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen("#666b75",
                                                                     style=Qt.DashLine)))
        self.gain_curve = self.p_gain.plot(pen=pg.mkPen("#c3e88d", width=1.4))

        self.hint = QLabel()
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setStyleSheet("color: #9aa3b2; font-size: 11pt")

        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.p_h)
        top.addWidget(self.p_pdp)
        top.setSizes([620, 380])
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.hint)
        right.addWidget(top)
        right.addWidget(self.p_wf)
        right.addWidget(self.p_gain)
        right.setSizes([30, 300, 330, 220])

        root = QSplitter(Qt.Horizontal)
        root.addWidget(scroll)
        root.addWidget(right)
        root.setSizes([440, 1000])
        lay = QVBoxLayout(self)
        lay.addWidget(root)

    # ------------------------------------------------------------- device
    def on_device_changed(self, radio) -> None:
        self.reset_views()

    def update_info(self) -> None:
        self.panel.update_info()

    # ------------------------------------------------------------- views
    def _fs(self) -> float:
        radio = self.app.radio
        if radio is not None and radio.tx_active and radio.tx_fs:
            return float(radio.tx_fs)
        return float(self.app.tx_tab.tx_settings()["fs"])

    def reset_views(self) -> None:
        self._wf[:] = FLOOR_DB
        self._gain[:] = np.nan

    def _channel(self, fs: float) -> FadingChannel | None:
        cfg = self.app.channel.cfg
        key = (cfg, fs)
        if key != self._ch_key:
            self._ch_key = key
            try:
                self._ch = FadingChannel(cfg, fs) if cfg.fades else None
            except ValueError:
                self._ch = None
            self.reset_views()
        return self._ch

    def _advance(self, fs: float) -> int:
        """View time: the simulated stream time while it advances, else wall clock."""
        now = time.perf_counter()
        dt, self._last_wall = now - self._last_wall, now
        radio = self.app.radio
        st = radio.sample_time() if radio is not None and hasattr(radio, "sample_time") else None
        if st is not None and st != self._last_stream_t:
            self._t = float(st)
        else:
            self._t += dt * fs
        self._last_stream_t = st
        return int(self._t)

    def tick(self) -> None:
        radio = self.app.radio
        if radio is None or not getattr(radio, "simulated", False):
            return
        fs = self._fs()
        ch = self._channel(fs)
        t = self._advance(fs)
        if ch is None:
            f = (np.arange(NFFT) - NFFT // 2) * fs / NFFT
            h = np.ones(NFFT, complex)
            delays, gains = np.zeros(1), np.ones(1, complex)
            avg_db = np.zeros(1)
        else:
            f, h = ch.frequency_response(t, NFFT)
            delays, gains = ch.impulse_response(t)
            avg_db = 10 * np.log10(ch.path_power)
        db = (20 * np.log10(np.abs(h) + 1e-6)).astype(np.float32)
        self._wf = np.roll(self._wf, 1, axis=0)
        self._wf[0] = np.maximum(db, FLOOR_DB)
        self._gain = np.roll(self._gain, 1)
        self._gain[0] = 10 * np.log10(np.mean(np.abs(h) ** 2) + 1e-12)
        if self.isVisible():
            self._draw(f, db, delays, gains, avg_db, fs)

    def _draw(self, f, db, delays, gains, avg_db, fs) -> None:
        cfg = self.app.channel.cfg
        self.hint.setText("" if cfg.fades else
                          "No fading selected: choose Rayleigh or Rician on the left.")
        self.hint.setVisible(not cfg.fades)
        self.h_curve.setData(f, db)
        self.p_h.setXRange(-fs / 2, fs / 2, padding=0)
        self.p_wf.setXRange(-fs / 2, fs / 2, padding=0)
        tx = self.app.tx_tab
        if tx.kind.currentText() == "Data packets":
            occ = tx.tx_settings()["modem"].occupied_bw(fs)
            self.band.setRegion((-occ / 2, occ / 2))
            self.band.show()
        else:
            self.band.hide()
        self.p_h.setTitle(f"Frequency response |H(f)| now: mean {self._gain[0]:+.1f} dB, "
                          f"spread {db.max() - db.min():.1f} dB")
        g_db = np.maximum(20 * np.log10(np.abs(gains) + 1e-9), FLOOR_DB)
        span = max(float(delays.max()), 1e-7)
        self.bars.setOpts(x=delays, height=g_db - FLOOR_DB, width=span / 60, y0=FLOOR_DB)
        self.avg_pts.setData(delays, avg_db)
        self.p_pdp.setXRange(-span * 0.05, span * 1.05, padding=0)
        secs = HISTORY * PERIOD_MS / 1000
        self.wf_img.setImage(self._wf, autoLevels=False, levels=DB_RANGE)
        self.wf_img.setRect(pg.QtCore.QRectF(-fs / 2, 0, fs, secs))
        ok = ~np.isnan(self._gain)
        ago = np.arange(HISTORY) * PERIOD_MS / 1000
        self.gain_curve.setData(ago[ok], self._gain[ok])
        self.p_gain.setXRange(0, secs, padding=0)
