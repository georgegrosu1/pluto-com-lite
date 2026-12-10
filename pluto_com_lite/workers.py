"""Background threads: RX streaming + demodulation, spectrum sweeps, streamed TX."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QThread, Signal

from .device import DeviceError, RadioBase
from .dsp import framing as fr
from .dsp import spectrum as sp
from .dsp.modem import ModemParams, PacketReceiver, make_receiver


@dataclass
class RxSettings:
    lo: float
    fs: float
    bw: float
    gain_mode: str
    gain: float
    buffer_size: int


class _Worker(QThread):
    error = Signal(str)

    def __init__(self, radio: RadioBase):
        super().__init__()
        self.radio = radio
        self._running = True
        self._lock = threading.Lock()

    def stop(self, wait_ms: int = 3000) -> None:
        self._running = False
        self.wait(wait_ms)


# =========================================================================== #
class RxWorker(_Worker):
    display = Signal(dict)        # throttled UI update
    frame = Signal(object)        # DecodedFrame
    message = Signal(object, bool)  # Message, is_repeat

    UI_PERIOD = 0.05

    def __init__(self, radio: RadioBase, settings: RxSettings, modem: ModemParams | None):
        super().__init__(radio)
        self._pending: tuple[RxSettings, ModemParams | None] | None = (settings, modem)
        self.settings = settings
        self.receiver: PacketReceiver | None = None
        self.assembler = fr.Reassembler()
        self._rec_file = None
        self._rec_samples = 0

    def update(self, settings: RxSettings, modem: ModemParams | None) -> None:
        with self._lock:
            self._pending = (settings, modem)

    # ------------------------------------------------------------- recording
    def start_recording(self, path: str) -> None:
        with self._lock:
            self._rec_file = open(path, "wb")
            self._rec_samples = 0

    def stop_recording(self) -> int:
        with self._lock:
            n = self._rec_samples
            if self._rec_file:
                self._rec_file.close()
            self._rec_file = None
            return n

    # ------------------------------------------------------------------ loop
    def _apply_pending(self) -> bool:
        with self._lock:
            pend, self._pending = self._pending, None
        if pend is None:
            return True
        s, modem = pend
        old = self.settings
        try:
            if (old is not s and old.lo == s.lo and old.fs == s.fs and old.bw == s.bw
                    and old.buffer_size == s.buffer_size and self.receiver is not None):
                self.radio.set_rx_gain(s.gain_mode, s.gain)
            else:
                self.radio.configure_rx(s.lo, s.fs, s.bw, s.gain_mode, s.gain, s.buffer_size)
        except DeviceError as exc:
            self.error.emit(str(exc))
            return False
        except Exception as exc:  # hardware/libiio errors
            self.error.emit(f"RX configuration failed: {exc}")
            return False
        self.settings = s
        self.receiver = make_receiver(modem, s.fs) if modem else None
        self._t0, self._n = time.perf_counter(), 0
        return True

    def run(self) -> None:
        self.settings = self._pending[0]
        self.receiver = None
        self._t0, self._n = time.perf_counter(), 0
        last_ui, last_slow = 0.0, 0.0
        clip_hold = 0.0
        gain = rssi = None
        tput = None
        tp_t, tp_n = time.perf_counter(), 0
        try:
            while self._running:
                if not self._apply_pending():
                    break
                x = self.radio.rx()
                self._n += len(x)
                with self._lock:
                    if self._rec_file:
                        x.astype(np.complex64).tofile(self._rec_file)
                        self._rec_samples += len(x)
                frames = self.receiver.process(x) if self.receiver else []
                for f in frames:
                    self.frame.emit(f)
                    if f.ok:
                        msg, rep = self.assembler.add(f.header, f.payload)
                        if msg:
                            self.message.emit(msg, False)
                        elif rep:
                            self.message.emit(rep, True)
                now = time.perf_counter()
                peak = float(max(np.abs(x.real).max(), np.abs(x.imag).max()))
                if peak > 0.98:
                    clip_hold = now
                if now - last_slow > 0.5:
                    gain, rssi = self.radio.rx_gain_current(), self.radio.rssi()
                    last_slow = now
                if now - tp_t >= 1.0:          # sliding 1 s throughput (gap detector)
                    tput = (self._n - tp_n) / (now - tp_t) / self.settings.fs
                    tp_t, tp_n = now, self._n
                if now - last_ui < self.UI_PERIOD:
                    continue
                last_ui = now
                s = self.settings
                nfft = 2048 if len(x) >= 2048 else 1 << int(np.log2(len(x)))
                psd = sp.power_spectrum_db(x, nfft, "Blackman-Harris", max_segments=32)
                st = self.receiver.stats if self.receiver else None
                self.display.emit({
                    "fs": s.fs, "lo": s.lo, "psd": psd,
                    "time": x[:1024].copy(),
                    "rms_dbfs": float(10 * np.log10(np.mean(np.abs(x) ** 2) + 1e-20)),
                    "peak_dbfs": float(20 * np.log10(peak + 1e-12)),
                    "clipping": now - clip_hold < 1.0,
                    "gain": gain, "rssi": rssi,
                    "throughput": tput,
                    "stats": None if st is None else {
                        "frames_ok": st.frames_ok, "crc_fail": st.crc_fail,
                        "header_fail": st.header_fail, "cfo": st.cfo_hz, "snr": st.snr_db,
                        "rho": st.rho_max, "fec": st.fec_name,
                        "fec_fixed": st.fec_corrected},
                    "partial": next(iter(self.assembler.progress()), None),
                    "view": dict(st.view) if st else {},
                    "recording": self._rec_samples if self._rec_file else None,
                })
        except Exception as exc:
            self.error.emit(f"RX stopped: {exc}")
        finally:
            self.stop_recording()
            try:
                self.radio.rx_stop()
            except Exception:
                pass


# =========================================================================== #
@dataclass
class SpectrumSettings:
    start: float
    stop: float
    fs: float
    bw: float
    nfft: int
    window: str
    gain_mode: str
    gain: float
    usable_fraction: float
    averages: int          # FFT segments averaged per capture
    dc_suppress: bool
    single: bool = False   # one sweep then stop


class SpectrumWorker(_Worker):
    trace = Signal(object, object, dict)     # freqs, power dB, info
    progress = Signal(int, int)
    finished_single = Signal()

    def __init__(self, radio: RadioBase, settings: SpectrumSettings, lim):
        super().__init__(radio)
        self.lim = lim
        self._pending: SpectrumSettings | None = settings

    def update(self, settings: SpectrumSettings) -> None:
        with self._lock:
            self._pending = replace(settings, single=False)

    def _setup(self, s: SpectrumSettings) -> sp.SweepPlan:
        plan = sp.SweepPlan.build(s.start, s.stop, s.fs, s.nfft, s.usable_fraction,
                                  self.lim.rx_lo_min, self.lim.rx_lo_max)
        seg = max(1, s.averages)
        buf = int(min(1 << 20, max(4096, s.nfft * (seg + 1) // 2 + s.nfft)))
        buf = 1 << int(np.ceil(np.log2(buf)))
        self.radio.configure_rx(plan.centers[0], s.fs, s.bw, s.gain_mode, s.gain, buf,
                                kernel_buffers=4 if plan.single else 2)
        return plan

    def run(self) -> None:
        s = plan = None
        try:
            while self._running:
                with self._lock:
                    pend, self._pending = self._pending, None
                if pend is not None:
                    s = pend
                    plan = self._setup(s)
                t0 = time.perf_counter()
                _, _, enbw = sp.get_window(s.window, s.nfft)
                dc_hw = int(np.ceil(enbw)) + 1 if s.dc_suppress else 0
                fl, pl = [], []
                for i, c in enumerate(plan.centers):
                    if not self._running:
                        return
                    if not plan.single:
                        self.radio.set_rx_lo(c, flush=True)
                        self.progress.emit(i + 1, plan.n_steps)
                    x = self.radio.rx()
                    if not plan.single:
                        x = x[min(len(x) // 8, 1024):]      # skip settling transient
                    p = sp.power_spectrum_db(x, s.nfft, s.window, max_segments=s.averages)
                    p = sp.suppress_dc(p, dc_hw)
                    f, sl = plan.step_bins(c)
                    fl.append(f[sl])
                    pl.append(p[sl])
                    with self._lock:
                        if self._pending is not None:
                            break
                else:
                    f = np.concatenate(fl)
                    p = np.concatenate(pl)
                    self.trace.emit(f, p, {
                        "rbw": sp.rbw(s.fs, s.nfft, s.window), "steps": plan.n_steps,
                        "sweep_time": time.perf_counter() - t0, "start": s.start,
                        "stop": s.stop, "gain": self.radio.rx_gain_current()})
                    if s.single:
                        self.finished_single.emit()
                        return
        except Exception as exc:
            self.error.emit(f"Spectrum analyzer stopped: {exc}")
        finally:
            try:
                self.radio.rx_stop()
            except Exception:
                pass


# =========================================================================== #
class TxStreamWorker(_Worker):
    """Streams a long waveform once through non-cyclic TX buffers."""

    progress = Signal(float)
    done = Signal()

    CHUNK = 1 << 15

    def __init__(self, radio: RadioBase, iq: np.ndarray):
        super().__init__(radio)
        n = self.CHUNK
        pad = (-len(iq)) % n
        # trailing zero blocks flush the kernel/DMA queue before TX is stopped
        self.data = np.concatenate([iq, np.zeros(pad + 4 * n, np.complex64)])

    def run(self) -> None:
        n = self.CHUNK
        total = len(self.data)
        try:
            for i in range(0, total, n):
                if not self._running:
                    break
                self.radio.tx_push(self.data[i:i + n])
                self.progress.emit(min(1.0, (i + n) / total))
        except Exception as exc:
            self.error.emit(f"TX stream failed: {exc}")
        finally:
            self.done.emit()
