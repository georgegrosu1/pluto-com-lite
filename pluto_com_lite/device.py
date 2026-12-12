"""Radio back-ends: the real ADALM-PLUTO (pyadi-iio / libiio 1.x) and a simulator.

Both expose the same API. Samples are exchanged normalized to full scale:
RX returns complex64 with |x| <= 1 (12-bit ADC full scale), TX takes complex
samples with peak <= 1 (= 0 dBFS = 2**14 DAC codes, ADI's recommended scale).

Threading: configuration calls are serialized by ``_cfg_lock``; ``rx()`` and
the TX push functions use their own locks so a streaming RX thread and a TX
thread never block each other.
"""

from __future__ import annotations

import re
import threading
import time

import numpy as np

from .dsp.fading import ChannelConfig, FadingChannel, make_channel
from .limits import HwLimits

ADC_SCALE = 2048.0          # 12-bit signed ADC
DAC_SCALE = 2.0 ** 14       # pyadi-iio / ADI recommended full scale for the Pluto
TX_ATT_OFF = -89.75


class DeviceError(RuntimeError):
    pass


def _parse_range(s: str) -> tuple[float, float, float] | None:
    m = re.match(r"\[\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\]", s or "")
    return (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None


class RadioBase:
    simulated = False

    def __init__(self) -> None:
        self.limits = HwLimits()
        self._cfg_lock = threading.RLock()
        self._rx_lock = threading.Lock()
        self._tx_lock = threading.Lock()
        self.tx_active = False
        self.tx_fs: float | None = None
        self.tx_lo: float | None = None
        self._fs: float | None = None

    # ------------------------------------------------------------ shared rate
    def _check_rate(self, fs: float, who: str) -> None:
        if self.tx_active and self.tx_fs is not None and abs(fs - self.tx_fs) > 1:
            raise DeviceError(f"{who}: TX is running at {self.tx_fs / 1e6:.6g} MSPS and the "
                              "AD936x shares one sample rate between RX and TX. Use the same "
                              "rate or stop TX first.")

    @property
    def sample_rate(self) -> float | None:
        return self._fs

    def close(self) -> None:
        try:
            self.tx_stop()
        except Exception:
            pass


# =========================================================================== #
# Real hardware
# =========================================================================== #
class PlutoRadio(RadioBase):
    def __init__(self, uri: str = "usb:") -> None:
        super().__init__()
        from .iio_loader import ensure_libiio, last_error
        if not ensure_libiio():
            raise DeviceError(last_error() or "libiio unavailable")
        import adi
        try:
            self._sdr = adi.Pluto(uri)
        except Exception as exc:
            raise DeviceError(f"Could not open Pluto at '{uri}': {exc}") from exc
        self.uri = uri
        self._phy = self._sdr._ctrl
        self._rx_lo = None
        self._kbufs = 4
        self._read_limits()
        self._fs = float(self._sdr.sample_rate)
        # TX idle: maximum attenuation and TX LO powered down (no LO leakage)
        self._sdr.tx_hardwaregain_chan0 = TX_ATT_OFF
        self._tx_lo_power(False)

    # ----------------------------------------------------------------- info
    def _phy_attr(self, chan: str, output: bool, attr: str) -> str | None:
        try:
            return self._phy.find_channel(chan, output).attrs[attr].value
        except Exception:
            return None

    def _read_limits(self) -> None:
        lim = self.limits
        for chan, out, attr, lo_name, hi_name in [
            ("altvoltage0", True, "frequency_available", "rx_lo_min", "rx_lo_max"),
            ("altvoltage1", True, "frequency_available", "tx_lo_min", "tx_lo_max"),
            ("voltage0", False, "sampling_frequency_available", None, "fs_max"),
            ("voltage0", False, "rf_bandwidth_available", "rx_bw_min", "rx_bw_max"),
            ("voltage0", True, "rf_bandwidth_available", "tx_bw_min", "tx_bw_max"),
            ("voltage0", False, "hardwaregain_available", "rx_gain_min", "rx_gain_max"),
            ("voltage0", True, "hardwaregain_available", "tx_att_min", "tx_att_max"),
        ]:
            r = _parse_range(self._phy_attr(chan, out, attr))
            if r:
                if lo_name:
                    setattr(lim, lo_name, r[0])
                setattr(lim, hi_name, r[2])
        modes = self._phy_attr("voltage0", False, "gain_control_mode_available")
        if modes:
            lim.gain_modes = tuple(modes.split())
        # sampling_frequency_available shrinks while a FIR is loaded; the AD936x
        # itself (and pyadi's automatic FIR selection) covers 0.521-61.44 MSPS.
        lim.fs_min, lim.fs_max = 521e3, 61.44e6

    def refresh_gain_range(self) -> None:
        r = _parse_range(self._phy_attr("voltage0", False, "hardwaregain_available"))
        if r:
            self.limits.rx_gain_min, self.limits.rx_gain_max = r[0], r[2]

    def info(self) -> dict[str, str]:
        a = self._sdr.ctx.attrs
        lim = self.limits
        return {
            "Model": a.get("hw_model", "?"),
            "Firmware": a.get("fw_version", "?"),
            "Serial": a.get("hw_serial", "?"),
            "Transceiver mode": a.get("ad9361-phy,model", "?"),
            "URI": a.get("uri", self.uri),
            "RX LO range": f"{lim.rx_lo_min / 1e6:.3f} - {lim.rx_lo_max / 1e6:.3f} MHz",
            "TX LO range": f"{lim.tx_lo_min / 1e6:.3f} - {lim.tx_lo_max / 1e6:.3f} MHz",
            "Sample rate": f"{lim.fs_min / 1e6:.3f} - {lim.fs_max / 1e6:.2f} MSPS",
            "RX RF bandwidth": f"{lim.rx_bw_min / 1e6:.2f} - {lim.rx_bw_max / 1e6:.2f} MHz",
            "TX RF bandwidth": f"{lim.tx_bw_min / 1e6:.2f} - {lim.tx_bw_max / 1e6:.2f} MHz",
        }

    def temperature(self) -> float | None:
        v = self._phy_attr("temp0", False, "input")
        return float(v) / 1000 if v else None

    def rssi(self) -> float | None:
        v = self._phy_attr("voltage0", False, "rssi")
        try:
            return float(v.split()[0]) if v else None
        except ValueError:
            return None

    def rx_gain_current(self) -> float | None:
        try:
            return float(self._sdr.rx_hardwaregain_chan0)
        except Exception:
            return None

    @property
    def loopback(self) -> int:
        try:
            return int(self._sdr.loopback)
        except Exception:
            return 0

    @loopback.setter
    def loopback(self, mode: int) -> None:
        with self._cfg_lock:
            self._sdr.loopback = int(mode)

    @property
    def xo_correction(self) -> int | None:
        try:
            return int(self._phy.attrs["xo_correction"].value)
        except Exception:
            return None

    @xo_correction.setter
    def xo_correction(self, hz: int) -> None:
        with self._cfg_lock:
            self._phy.attrs["xo_correction"].value = str(int(hz))

    # ------------------------------------------------------------- buffers
    # libiio 1.x needs an explicit order: stop the buffer stream (disables the
    # DMA on the Pluto), then destroy blocks/streams, then drop the buffer.
    # Just dropping the references (what pyadi's *_destroy_buffer does) leaves
    # the DMA enabled inside the Pluto and the next start fails with EBUSY.
    @staticmethod
    def _stop_stream_obj(obj) -> None:
        if obj is None:
            return
        bs = obj if hasattr(obj, "_owns_stream") else getattr(obj, "_buffer_stream", None)
        if bs is not None and getattr(bs, "_started", True):
            try:
                bs.started = False
            except Exception:
                pass

    def _rx_reset(self) -> None:
        s = self._sdr
        st = getattr(s, "_rx_stream", None)
        if st is not None:
            self._stop_stream_obj(st)
            s._rx_stream = None
        if getattr(s, "_rxbuf", None) is not None:
            s._rxbuf = None
        try:    # only allowed while no buffer exists (libiio 0.x)
            s._rxadc.set_kernel_buffers_count(self._kbufs)
        except Exception:
            pass

    def _tx_reset(self) -> None:
        s = self._sdr
        self._stop_stream_obj(getattr(s, "_tx_buf_stream", None))
        self._stop_stream_obj(getattr(s, "_tx_stream", None))
        for name in ("_tx_block", "_tx_buf_stream", "_tx_stream", "_txbuf"):
            if getattr(s, name, None) is not None:
                setattr(s, name, None)

    def _tx_lo_power(self, on: bool) -> None:
        try:
            self._phy.find_channel("altvoltage1", True).attrs["powerdown"].value = "0" if on else "1"
        except Exception:
            pass

    def _set_fs(self, fs: float) -> None:
        if self._fs is None or abs(self._fs - fs) > 1:
            self._sdr.sample_rate = int(round(fs))
            self._fs = float(self._sdr.sample_rate)
            self._rx_reset()

    # ------------------------------------------------------------------ RX
    def configure_rx(self, lo: float, fs: float, bw: float, gain_mode: str, gain: float,
                     buffer_size: int, kernel_buffers: int = 4) -> None:
        """kernel_buffers: DMA blocks queued in the Pluto. 4 gives a robust
        continuous stream; 2 makes LO sweeps faster (fewer stale blocks)."""
        self._check_rate(fs, "RX")
        with self._cfg_lock, self._rx_lock:
            self._kbufs = int(kernel_buffers)
            self._set_fs(fs)
            s = self._sdr
            s.rx_rf_bandwidth = int(bw)
            if self._rx_lo != int(lo):
                s.rx_lo = int(lo)
                self._rx_lo = int(lo)
                self.refresh_gain_range()
            s.gain_control_mode_chan0 = gain_mode
            if gain_mode == "manual":
                s.rx_hardwaregain_chan0 = float(np.clip(gain, self.limits.rx_gain_min,
                                                        self.limits.rx_gain_max))
            if s.rx_buffer_size != int(buffer_size):
                self._rx_reset()
                s.rx_buffer_size = int(buffer_size)
            self._rx_reset()

    def set_rx_gain(self, gain_mode: str, gain: float) -> None:
        with self._cfg_lock:
            self._sdr.gain_control_mode_chan0 = gain_mode
            if gain_mode == "manual":
                self._sdr.rx_hardwaregain_chan0 = float(gain)

    def set_rx_lo(self, lo: float, flush: bool = True) -> None:
        """Retune (used by the sweeping analyzer). flush drops the DMA blocks
        that were already queued (captured before the PLL moved): measured on
        the Pluto, exactly the queued kernel buffers are stale."""
        with self._cfg_lock, self._rx_lock:
            self._sdr.rx_lo = int(lo)
            self._rx_lo = int(lo)
            if flush:
                if getattr(self._sdr, "_rxbuf", None) is None:
                    return              # next rx() creates a fresh buffer anyway
                for _ in range(self._kbufs):
                    self._sdr.rx()

    def rx(self) -> np.ndarray:
        with self._rx_lock:
            x = self._sdr.rx()
        return (np.asarray(x) / ADC_SCALE).astype(np.complex64)

    def rx_stop(self) -> None:
        with self._rx_lock:
            self._rx_reset()

    # ------------------------------------------------------------------ TX
    def configure_tx(self, lo: float, fs: float, bw: float, att: float) -> None:
        if self.tx_active:
            raise DeviceError("Stop TX before changing its configuration.")
        with self._cfg_lock:
            self._set_fs(fs)
            s = self._sdr
            s.tx_rf_bandwidth = int(bw)
            s.tx_lo = int(lo)
            self.tx_lo = float(lo)
            self._tx_att = float(np.clip(round(att * 4) / 4, self.limits.tx_att_min,
                                         self.limits.tx_att_max))

    def tx_start(self, iq: np.ndarray | None, cyclic: bool = True) -> None:
        """cyclic: iq is repeated forever by the FPGA. Non-cyclic: call tx_push()
        with fixed-length chunks afterwards (iq is ignored)."""
        with self._cfg_lock, self._tx_lock:
            s = self._sdr
            self._tx_reset()
            s.tx_cyclic_buffer = bool(cyclic)
            self._tx_lo_power(True)
            s.tx_hardwaregain_chan0 = self._tx_att
            if cyclic:
                s.tx(self._to_dac(iq))
            self.tx_active = True
            self.tx_fs = self._fs

    def tx_push(self, chunk: np.ndarray) -> None:
        with self._tx_lock:
            if not self.tx_active:
                raise DeviceError("TX not started")
            self._sdr.tx(self._to_dac(chunk))

    def tx_stop(self) -> None:
        with self._cfg_lock, self._tx_lock:
            try:
                self._sdr.tx_hardwaregain_chan0 = TX_ATT_OFF
            finally:
                self._tx_reset()
                self._tx_lo_power(False)
                self.tx_active = False
                self.tx_fs = None

    @staticmethod
    def _to_dac(iq: np.ndarray) -> np.ndarray:
        x = np.asarray(iq, dtype=np.complex64) * DAC_SCALE
        lim = 32767.0
        return np.clip(x.real, -lim, lim) + 1j * np.clip(x.imag, -lim, lim)

    def close(self) -> None:
        super().close()
        self.rx_stop()
        try:
            self._sdr.loopback = 0
        except Exception:
            pass


# =========================================================================== #
# Simulator
# =========================================================================== #
_EMITTERS = [
    # center Hz, bandwidth Hz, level dBm, kind, duty
    (89.5e6, 180e3, -45, "noise", 1.0), (93.1e6, 180e3, -52, "noise", 1.0),
    (97.8e6, 180e3, -48, "noise", 1.0), (101.2e6, 180e3, -57, "noise", 1.0),
    (104.6e6, 180e3, -50, "noise", 1.0),
    (145.5e6, 0, -75, "tone", 1.0),
    (433.92e6, 20e3, -62, "noise", 0.3), (434.2e6, 0, -80, "tone", 1.0),
    (868.3e6, 50e3, -66, "noise", 0.5),
    (937.5e6, 5e6, -70, "noise", 1.0), (948.0e6, 200e3, -66, "noise", 1.0),
    (1815e6, 10e6, -68, "noise", 1.0), (1850e6, 20e6, -71, "noise", 1.0),
    (2140e6, 10e6, -73, "noise", 1.0),
    (2412e6, 20e6, -60, "noise", 0.25), (2437e6, 20e6, -63, "noise", 0.3),
    (2462e6, 20e6, -66, "noise", 0.2),
    (5180e6, 20e6, -72, "noise", 0.2),
]


class SimulatedRadio(RadioBase):
    """Pluto-like simulator: environment emitters, thermal noise, ADC clipping and
    quantization, AGC, and the TX waveform received through a simulated channel
    (fading, path loss, carrier frequency offset; see :mod:`dsp.fading`) when RX
    and TX are tuned close to each other."""

    simulated = True
    NOISE_FIGURE = 5.0
    DBFS_OFFSET = -10.0         # dBFS = dBm + gain + offset
    TX_FULL_SCALE_DBM = 5.0     # CW at 0 dBFS, 0 dB attenuation

    def __init__(self) -> None:
        super().__init__()
        lim = self.limits
        lim.rx_lo_min = lim.tx_lo_min = 70e6
        lim.rx_lo_max = lim.tx_lo_max = 6e9
        lim.rx_bw_max, lim.tx_bw_max = 56e6, 40e6
        self._fs = 1e6
        self._rx_lo = 433.92e6
        self._bw = 1e6
        self._gain_mode, self._gain = "manual", 40.0
        self._agc_gain = 40.0
        self._n = 1 << 16
        self._t = 0                  # absolute sample counter
        self._clock0 = None
        self._rng = np.random.default_rng()
        self._tx_iq: np.ndarray | None = None
        self._tx_cyclic = True
        self._tx_queue: list[np.ndarray] = []
        self._tx_att = TX_ATT_OFF
        self._loopback = 0
        self._xo = 40_000_000
        self.channel = ChannelConfig()
        self._fader: FadingChannel | None = None
        self._fader_key = None

    # -------------------------------------------------------------- channel
    def set_channel(self, cfg: ChannelConfig) -> None:
        """Propagation TX -> RX (thread-safe: picked up by the next rx())."""
        self.channel = cfg

    def fader(self, fs: float | None = None) -> FadingChannel | None:
        """The fading channel in use at this sample rate (None: no fading)."""
        cfg, fs = self.channel, float(fs or self._fs)
        key = (cfg, fs)
        if key != self._fader_key:
            try:
                self._fader = make_channel(cfg, fs)
            except ValueError:
                self._fader = None
            self._fader_key = key
        return self._fader

    def sample_time(self) -> int:
        """Absolute sample counter of the simulated stream."""
        return self._t

    def info(self) -> dict[str, str]:
        return {"Model": "Simulator (no hardware)", "Firmware": "-", "Serial": "-",
                "Transceiver mode": "ad9364 (simulated)", "URI": "sim:",
                "RX LO range": "70 - 6000 MHz", "TX LO range": "70 - 6000 MHz",
                "Sample rate": "0.521 - 61.44 MSPS", "RX RF bandwidth": "0.2 - 56 MHz",
                "TX RF bandwidth": "0.2 - 40 MHz"}

    def temperature(self):
        return 38.5 + self._rng.normal(0, 0.2)

    def rssi(self):
        return None

    def rx_gain_current(self):
        return self._agc_gain if self._gain_mode != "manual" else self._gain

    def refresh_gain_range(self):
        pass

    @property
    def loopback(self):
        return self._loopback

    @loopback.setter
    def loopback(self, mode):
        self._loopback = int(mode)

    @property
    def xo_correction(self):
        return self._xo

    @xo_correction.setter
    def xo_correction(self, hz):
        self._xo = int(hz)

    def configure_rx(self, lo, fs, bw, gain_mode, gain, buffer_size, kernel_buffers=4):
        self._check_rate(fs, "RX")
        with self._cfg_lock:
            self._fs, self._rx_lo, self._bw = float(fs), float(lo), float(bw)
            self._gain_mode, self._gain = gain_mode, float(gain)
            self._n = int(buffer_size)
            self._clock0 = None

    def set_rx_gain(self, gain_mode, gain):
        self._gain_mode, self._gain = gain_mode, float(gain)

    def set_rx_lo(self, lo, flush=True):
        with self._cfg_lock:
            self._rx_lo = float(lo)
        time.sleep(0.002)            # PLL settle + USB round trip

    def rx_stop(self):
        self._clock0 = None

    def configure_tx(self, lo, fs, bw, att):
        if self.tx_active:
            raise DeviceError("Stop TX before changing its configuration.")
        with self._cfg_lock:
            self._fs, self.tx_lo = float(fs), float(lo)
            self._tx_att = float(np.clip(round(att * 4) / 4, -89.75, 0))

    def tx_start(self, iq, cyclic=True):
        with self._cfg_lock, self._tx_lock:
            self._tx_cyclic = cyclic
            self._tx_iq = None if iq is None else np.asarray(iq, np.complex64)
            self._tx_queue = []
            self._tx_pos = 0
            self.tx_active, self.tx_fs = True, self._fs

    def tx_push(self, chunk):
        if not self.tx_active:
            raise DeviceError("TX not started")
        while len(self._tx_queue) > 4 and self.tx_active:      # DMA back-pressure
            time.sleep(len(chunk) / self._fs / 4)
        with self._tx_lock:
            self._tx_queue.append(np.asarray(chunk, np.complex64))
        if self._clock0 is None:   # nobody is receiving: pace the producer ourselves
            time.sleep(len(chunk) / self._fs)
            with self._tx_lock:
                if self._tx_queue:
                    self._tx_queue.pop(0)

    def tx_stop(self):
        with self._cfg_lock, self._tx_lock:
            self.tx_active, self.tx_fs = False, None
            self._tx_iq, self._tx_queue = None, []

    # ------------------------------------------------------------ synthesis
    def _tx_samples(self, n: int) -> np.ndarray | None:
        if not self.tx_active:
            return None
        with self._tx_lock:
            if self._tx_cyclic and self._tx_iq is not None:
                L = len(self._tx_iq)
                idx = (self._t + np.arange(n)) % L
                return self._tx_iq[idx]
            out = np.zeros(n, np.complex64)
            filled = 0
            while filled < n and self._tx_queue:
                c = self._tx_queue[0]
                take = min(n - filled, len(c) - self._tx_pos)
                out[filled:filled + take] = c[self._tx_pos:self._tx_pos + take]
                filled += take
                self._tx_pos += take
                if self._tx_pos >= len(c):
                    self._tx_queue.pop(0)
                    self._tx_pos = 0
            return out

    def rx(self) -> np.ndarray:
        with self._rx_lock:
            n, fs, lo = self._n, self._fs, self._rx_lo
            # real-time pacing
            now = time.perf_counter()
            if self._clock0 is None or now - (self._clock0 + self._t / fs) > 0.5:
                self._clock0 = now - self._t / fs
            wait = self._clock0 + (self._t + n) / fs - now
            if wait > 0:
                time.sleep(min(wait, 1.0))
            t = self._t + np.arange(n)
            tx = self._tx_samples(n)
            if self._loopback == 1:            # digital loopback: TX samples straight back
                x = np.zeros(n, np.complex64) if tx is None else tx * 0.5
                x = x + (self._rng.standard_normal(n) + 1j * self._rng.standard_normal(n)) * 1e-4
                self._t += n
                return x.astype(np.complex64)

            # environment at the antenna, in sqrt(mW)
            f = np.fft.fftfreq(n, 1 / fs)
            spec = np.zeros(n, np.complex128)
            x = np.zeros(n, np.complex128)
            for fc, bw, dbm, kind, duty in _EMITTERS:
                off = fc - lo
                if abs(off) - bw / 2 > fs / 2 or self._rng.random() > duty:
                    continue
                p = 10 ** (dbm / 10)
                if kind == "tone":
                    x += np.sqrt(p) * np.exp(2j * np.pi * off / fs * t)
                else:
                    m = (np.abs(f - off) <= bw / 2)
                    k = int(m.sum())
                    if k:
                        g = self._rng.standard_normal(k) + 1j * self._rng.standard_normal(k)
                        spec[m] += np.sqrt(p * n * n / k / 2) * g
            x += np.fft.ifft(spec)
            if tx is not None and self.tx_lo is not None:
                ch = self.channel
                off = self.tx_lo + ch.cfo_hz - lo
                if abs(off) < fs:
                    fader = self.fader(fs)
                    if fader is not None:              # multipath / Doppler fading
                        tx = fader.process(tx, self._t)
                    p_dbm = self.TX_FULL_SCALE_DBM + self._tx_att - ch.path_loss_db
                    x += np.sqrt(10 ** (p_dbm / 10)) * tx * np.exp(2j * np.pi * off / fs * t)
            noise_dbm = -174 + 10 * np.log10(fs) + self.NOISE_FIGURE
            x += np.sqrt(10 ** (noise_dbm / 10) / 2) * (self._rng.standard_normal(n)
                                                        + 1j * self._rng.standard_normal(n))
            # gain (+AGC)
            if self._gain_mode == "manual":
                gain = self._gain
            else:
                peak_dbm = 10 * np.log10(np.max(np.abs(x) ** 2) + 1e-30)
                target = -12 - self.DBFS_OFFSET - peak_dbm
                self._agc_gain += 0.5 * (np.clip(target, -3, 71) - self._agc_gain)
                gain = self._agc_gain
            x *= 10 ** ((gain + self.DBFS_OFFSET) / 20)
            # ADC: clip + 12-bit quantization
            xr = np.clip(np.round(x.real * ADC_SCALE), -ADC_SCALE, ADC_SCALE - 1)
            xi = np.clip(np.round(x.imag * ADC_SCALE), -ADC_SCALE, ADC_SCALE - 1)
            self._t += n
            return ((xr + 1j * xi) / ADC_SCALE).astype(np.complex64)


def is_sim_uri(uri: str) -> bool:
    return uri.strip().lower() in ("sim", "sim:", "simulator")


def open_radio(uri: str) -> RadioBase:
    if is_sim_uri(uri):
        return SimulatedRadio()
    return PlutoRadio(uri)


def scan_devices() -> list[tuple[str, str]]:
    """[(uri, description)] of attached IIO contexts."""
    from .iio_loader import ensure_libiio
    if not ensure_libiio():
        return []
    import iio
    try:
        if hasattr(iio, "scan_contexts"):
            return [(k, v) for k, v in iio.scan_contexts().items()]
        return [(c.uri, c.description) for c in iio.Scan()]
    except Exception:
        return []
