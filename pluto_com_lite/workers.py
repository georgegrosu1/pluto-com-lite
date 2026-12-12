"""Background threads: RX stream/demod, spectrum sweep, streamed TX, recording decoder."""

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
from .recording import DemodRecorder, SigMFRecorder, read_iq


@dataclass
class RxSettings:
    lo: float
    fs: float
    bw: float
    gain_mode: str
    gain: float
    buffer_size: int


def frame_label(f) -> str:
    """Short text for a decoded frame (SigMF annotation label)."""
    h = f.header
    if h is None:
        return "frame (no header)"
    what = "text" if h.kind == fr.KIND_TEXT else "file"
    return (f"{what} #{h.msg_id} {h.frag_idx + 1}/{h.frag_cnt} "
            + ("ok" if f.ok else "CRC fail"))


def frame_comment(f) -> str:
    return f"SNR {f.snr_db:.1f} dB, CFO {f.cfo_hz:+.0f} Hz, sync {f.rho:.2f}" + (
        f", FEC fixed {f.corrected} bits" if f.corrected else "")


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


class _RawRecording:
    """Owns a worker's raw IQ recorder (start / stop from the UI thread)."""

    rec_stopped = None              # Signal(str) of the worker; set by the subclass

    def _init_rec(self) -> None:
        self._rec: SigMFRecorder | None = None
        self._rec_done: SigMFRecorder | None = None

    def start_recording(self, base: str, fs: float, description: str, hw: str,
                        extra: dict, max_bytes: int | None) -> SigMFRecorder:
        with self._lock:
            self._close_rec_locked()
            self._rec = SigMFRecorder(base, fs, description, hw, extra, max_bytes)
            self._rec_started()
            return self._rec

    def stop_recording(self) -> SigMFRecorder | None:
        """Close the recording; returns it (None if nothing was recording)."""
        with self._lock:
            return self._close_rec_locked()

    def recorder(self) -> SigMFRecorder | None:
        return self._rec

    def _rec_started(self) -> None:
        pass

    def _close_rec_locked(self, reason: str | None = None) -> SigMFRecorder | None:
        rec, self._rec = self._rec, None
        if rec is not None:
            rec.close()
            self._rec_done = rec
            if reason:
                self.rec_stopped.emit(reason)
        return rec


# =========================================================================== #
class RxWorker(_Worker, _RawRecording):
    display = Signal(dict)        # throttled UI update
    frame = Signal(object)        # DecodedFrame
    message = Signal(object, bool)  # Message, is_repeat
    rec_stopped = Signal(str)     # raw recording ended by the worker (size limit, fs change)

    UI_PERIOD = 0.05

    def __init__(self, radio: RadioBase, settings: RxSettings, modem: ModemParams | None):
        super().__init__(radio)
        self._pending: tuple[RxSettings, ModemParams | None] | None = (settings, modem)
        self.settings = settings
        self.modem = modem
        self.receiver: PacketReceiver | None = None
        self.assembler = fr.Reassembler()
        self._init_rec()
        self._rx_count = 0            # samples fed to the current receiver
        self._rec_map: int | None = None   # recording index - receiver index
        self._demod: DemodRecorder | None = None

    def update(self, settings: RxSettings, modem: ModemParams | None) -> None:
        with self._lock:
            self._pending = (settings, modem)

    # ------------------------------------------------------------- recording
    def _rec_started(self) -> None:
        self._rec.capture(self.settings.lo, gain_mode=self.settings.gain_mode,
                          gain_db=self.settings.gain)
        self._rec_map = None          # fixed when the first block is written

    def start_demod(self, folder: str, meta: dict) -> DemodRecorder:
        with self._lock:
            if self._demod is not None:
                self._demod.close()
            self._demod = DemodRecorder(folder, meta)
            return self._demod

    def stop_demod(self) -> DemodRecorder | None:
        with self._lock:
            d, self._demod = self._demod, None
            if d is not None:
                d.close()
            return d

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
        self.modem = modem
        self.receiver = make_receiver(modem, s.fs) if modem else None
        self._occ = modem.occupied_bw(s.fs) if modem else s.fs
        self._t0, self._n = time.perf_counter(), 0
        with self._lock:
            self._rx_count = 0
            rec = self._rec
            if rec is not None:
                if abs(s.fs - rec.sample_rate) > 1:
                    self._close_rec_locked("Raw recording stopped: the sample rate changed "
                                           "(a SigMF file has one sample rate).")
                else:
                    # the stream restarts after a reconfiguration: new capture segment
                    rec.capture(s.lo, gain_mode=s.gain_mode, gain_db=s.gain)
                    self._rec_map = rec.n
        return True

    def _record(self, x: np.ndarray) -> None:
        with self._lock:
            rec = self._rec
            if rec is None:
                return
            if self._rec_map is None:
                self._rec_map = rec.n - self._rx_count
            if not rec.write(x):
                self._close_rec_locked(f"Raw recording stopped at the size limit "
                                       f"({rec.nbytes / 1024 ** 2:.0f} MB).")

    def _on_frames(self, frames: list) -> None:
        if not frames:
            return
        gd = getattr(self.receiver, "group_delay", 0)
        s = self.settings
        with self._lock:
            rec, demod, rmap = self._rec, self._demod, self._rec_map
            for f in frames:
                start = f.abs_index - gd
                if demod is not None:
                    demod.add(f, sample_index=start)
                if rec is not None and rmap is not None:
                    rec.annotate(start + rmap, f.n_samples, frame_label(f), frame_comment(f),
                                 s.lo - self._occ / 2, s.lo + self._occ / 2)
        for f in frames:
            self.frame.emit(f)
            if f.ok:
                msg, rep = self.assembler.add(f.header, f.payload)
                if msg:
                    self.message.emit(msg, False)
                elif rep:
                    self.message.emit(rep, True)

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
                self._record(x)
                frames = self.receiver.process(x) if self.receiver else []
                self._rx_count += len(x)
                self._on_frames(frames)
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
                rec, demod = self._rec, self._demod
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
                    "recording": None if rec is None else (rec.seconds, rec.nbytes,
                                                           len(rec.annotations)),
                    "demod": None if demod is None else (demod.frames, demod.ok),
                })
        except Exception as exc:
            self.error.emit(f"RX stopped: {exc}")
        finally:
            self.stop_recording()
            self.stop_demod()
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


class SpectrumWorker(_Worker, _RawRecording):
    trace = Signal(object, object, dict)     # freqs, power dB, info
    progress = Signal(int, int)
    finished_single = Signal()
    rec_stopped = Signal(str)

    def __init__(self, radio: RadioBase, settings: SpectrumSettings, lim):
        super().__init__(radio)
        self.lim = lim
        self._pending: SpectrumSettings | None = settings
        self.settings = settings
        self._init_rec()
        self._sweep = 0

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
        self.settings = s
        with self._lock:
            rec = self._rec
            if rec is not None and abs(s.fs - rec.sample_rate) > 1:
                self._close_rec_locked("Raw recording stopped: the sample rate changed "
                                       "(a SigMF file has one sample rate).")
        return plan

    def _record(self, x: np.ndarray, center: float, step: int, steps: int) -> None:
        """Every captured block is its own SigMF capture segment: blocks are not
        contiguous in time (retune / processing between them)."""
        with self._lock:
            rec = self._rec
            if rec is None:
                return
            s = self.settings
            rec.capture(center, sweep=self._sweep, step=step, steps=steps,
                        gain_mode=s.gain_mode, gain_db=s.gain)
            if not rec.write(x):
                self._close_rec_locked(f"Raw recording stopped at the size limit "
                                       f"({rec.nbytes / 1024 ** 2:.0f} MB).")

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
                    self._record(x, c, i, plan.n_steps)
                    p = sp.power_spectrum_db(x, s.nfft, s.window, max_segments=s.averages)
                    p = sp.suppress_dc(p, dc_hw)
                    f, sl = plan.step_bins(c)
                    fl.append(f[sl])
                    pl.append(p[sl])
                    with self._lock:
                        if self._pending is not None:
                            break
                else:
                    self._sweep += 1
                    f = np.concatenate(fl)
                    p = np.concatenate(pl)
                    rec = self._rec
                    self.trace.emit(f, p, {
                        "rbw": sp.rbw(s.fs, s.nfft, s.window), "steps": plan.n_steps,
                        "sweep_time": time.perf_counter() - t0, "start": s.start,
                        "stop": s.stop, "gain": self.radio.rx_gain_current(),
                        "recording": None if rec is None else (rec.seconds, rec.nbytes,
                                                               len(rec.captures))})
                    if s.single:
                        self.finished_single.emit()
                        return
        except Exception as exc:
            self.error.emit(f"Spectrum analyzer stopped: {exc}")
        finally:
            self.stop_recording()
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


# =========================================================================== #
class FileDecodeWorker(QThread):
    """Demodulates and decodes a saved recording (SigMF or raw .cf32) offline,
    with the same receiver as the live stream."""

    frame = Signal(object)
    message = Signal(object, bool)
    progress = Signal(float)
    error = Signal(str)
    summary = Signal(dict)

    CHUNK = 1 << 16

    def __init__(self, path: str, modem: ModemParams, fs: float | None,
                 demod: DemodRecorder | None = None):
        super().__init__()
        self.path, self.modem, self.fs = path, modem, fs
        self.demod = demod
        self._running = True

    def stop(self, wait_ms: int = 3000) -> None:
        self._running = False
        self.wait(wait_ms)

    def run(self) -> None:
        frames = ok = msgs = 0
        try:
            x, fs, meta = read_iq(self.path)
            fs = fs or self.fs
            if not fs:
                raise ValueError("The sample rate of the recording is unknown.")
            rx = make_receiver(self.modem, fs)
            asm = fr.Reassembler(timeout_s=1e9)
            gd = getattr(rx, "group_delay", 0)
            # a new capture segment = a discontinuity: restart the receiver there
            starts = sorted({int(c.get("core:sample_start", 0))
                             for c in meta.get("captures", [])} | {0, len(x)})
            n_total = max(1, len(x))
            for a, b in zip(starts[:-1], starts[1:]):
                rx.reset()
                for i in range(a, b, self.CHUNK):
                    if not self._running:
                        return
                    for f in rx.process(np.asarray(x[i:min(b, i + self.CHUNK)])):
                        frames += 1
                        idx = a + f.abs_index - gd
                        if self.demod is not None:
                            self.demod.add(f, sample_index=idx)
                        self.frame.emit(f)
                        if f.ok:
                            ok += 1
                            m, rep = asm.add(f.header, f.payload)
                            if m:
                                msgs += 1
                                self.message.emit(m, False)
                            elif rep:
                                self.message.emit(rep, True)
                    self.progress.emit(min(1.0, (i + self.CHUNK) / n_total))
            self.summary.emit({"frames": frames, "ok": ok, "messages": msgs,
                               "seconds": len(x) / fs, "fs": fs,
                               "incomplete": len(asm.progress())})
        except Exception as exc:
            self.error.emit(f"Decoding {self.path} failed: {exc}")
        finally:
            if self.demod is not None:
                self.demod.close()
