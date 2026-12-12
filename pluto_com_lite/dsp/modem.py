"""Burst packet modem: 2-FSK / GFSK (non-coherent) and BPSK / QPSK / 8PSK / 16QAM
(coherent, RRC).

Transmitter: frames from :mod:`framing` are mapped to symbols (Gray-coded
constellations) and shaped (RRC for the linear modulations, rectangular/Gaussian
frequency pulses for FSK). Lead-in, preamble and sync are always BPSK so the
receiver can acquire every linear modulation the same way.

Receiver (streaming, block based):

* **FSK**: channel low-pass -> FM discriminator -> integrate&dump (moving
  average over one symbol) -> normalized, DC-insensitive correlation with the
  preamble+sync pattern. The preamble mean gives the carrier offset (CFO).
* **PSK / QAM**: channel low-pass -> CFO estimate with the M-th power method
  (M = 2 BPSK, 4 QPSK/16QAM, 8 8PSK) -> de-rotation -> RRC matched filter ->
  normalized correlation with the BPSK preamble+sync -> data-aided phase,
  amplitude and residual-frequency estimate -> block-wise M-th power phase
  tracker -> max-log soft demapper (soft bits feed the FEC decoder).

Samples are kept across calls so frames straddling buffer boundaries decode.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import os

import numpy as np
from scipy import fft as sfft
from scipy import signal

from . import framing as fr

MODULATIONS = ("2FSK", "GFSK", "BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "256QAM", "OFDM")
LINEAR = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "256QAM")
QAM = ("16QAM", "64QAM", "256QAM")
BITS_PER_SYMBOL = {"2FSK": 1, "GFSK": 1, "BPSK": 1, "QPSK": 2, "8PSK": 3, "16QAM": 4,
                   "64QAM": 6, "256QAM": 8}
CARRIER_POWER = {"BPSK": 2, "QPSK": 4, "8PSK": 8, "16QAM": 4, "64QAM": 4,
                 "256QAM": 4}                                    # M of the M-th power estimator
# rough SNR (dB) for a bit error rate of ~1e-4 without FEC
REQUIRED_SNR_DB = {"BPSK": 9, "QPSK": 12, "8PSK": 17, "16QAM": 19, "64QAM": 25, "256QAM": 31}
OFDM_SUBCARRIER_MODS = ("BPSK", "QPSK", "16QAM", "64QAM", "256QAM")
OFDM_FFT_SIZES = (64, 128, 256, 512, 1024, 2048)
OFDM_CP_FRACTIONS = (1 / 4, 1 / 8, 1 / 16, 1 / 32)
_FFT_WORKERS = max(1, min(4, (os.cpu_count() or 2) // 2))


@dataclass
class ModemParams:
    modulation: str = "2FSK"
    symbol_rate: float = 50e3      # Bd
    rolloff: float = 0.35          # RRC beta (PSK)
    mod_index: float = 1.0         # h = 2*dev/Rs (FSK)
    bt: float = 0.5                # Gaussian BT (GFSK)
    max_cfo: float = 20e3          # RX acquisition range, Hz
    threshold: float = 0.6         # normalized sync correlation threshold
    # OFDM (subcarrier spacing = fs / ofdm_nfft)
    ofdm_nfft: int = 64            # FFT size
    ofdm_cp: float = 0.25          # cyclic prefix, fraction of the FFT size
    ofdm_used: int = 48            # used subcarriers (data + pilots), DC excluded
    ofdm_pilot_spacing: int = 8    # one pilot every N used subcarriers
    ofdm_mod: str = "QPSK"         # subcarrier modulation

    @property
    def is_psk(self) -> bool:
        """Linear (coherent, RRC-shaped) single-carrier modulation: PSK or QAM."""
        return self.modulation in LINEAR

    @property
    def is_ofdm(self) -> bool:
        return self.modulation == "OFDM"

    @property
    def bits_per_symbol(self) -> int:
        """Bits per symbol (per subcarrier for OFDM)."""
        return BITS_PER_SYMBOL[self.ofdm_mod if self.is_ofdm else self.modulation]

    @property
    def ofdm_cp_len(self) -> int:
        return max(1, int(round(self.ofdm_nfft * self.ofdm_cp)))

    @property
    def ofdm_pilots(self) -> int:
        sp = max(1, self.ofdm_pilot_spacing)
        return sum(1 for i in range(self.ofdm_used) if i % sp == sp // 2)

    @property
    def ofdm_data(self) -> int:
        return self.ofdm_used - self.ofdm_pilots

    def ofdm_spacing(self, fs: float) -> float:
        return fs / self.ofdm_nfft

    @property
    def deviation(self) -> float:
        return self.mod_index * self.symbol_rate / 2

    def sps(self, fs: float) -> int:
        return max(2, int(round(fs / self.symbol_rate)))

    def occupied_bw(self, fs: float | None = None) -> float:
        """Two-sided occupied bandwidth (OFDM needs ``fs``)."""
        if self.is_ofdm:
            return (self.ofdm_used + 1) * self.ofdm_spacing(self._fs(fs))
        if self.is_psk:
            return self.symbol_rate * (1 + self.rolloff)
        return self.symbol_rate * (1 + self.mod_index)       # Carson's rule

    def bit_rate(self, fs: float | None = None) -> float:
        """Raw (coded) bit rate on air while a frame is sent."""
        if self.is_ofdm:
            fs = self._fs(fs)
            return self.ofdm_data * self.bits_per_symbol * fs / (self.ofdm_nfft + self.ofdm_cp_len)
        return self.symbol_rate * self.bits_per_symbol

    @staticmethod
    def _fs(fs: float | None) -> float:
        if fs is None:
            raise ValueError("OFDM rates depend on the sample rate: pass fs")
        return fs


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
def rrc_taps(sps: int, beta: float, span: int = 10) -> np.ndarray:
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1 + beta * (4 / np.pi - 1)
        elif beta > 0 and abs(abs(4 * beta * ti) - 1) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            num = np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den
    return h / np.sqrt(np.sum(h ** 2))


def gaussian_taps(sps: int, bt: float, span: int = 4) -> np.ndarray:
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    h = np.sqrt(np.pi) / alpha * np.exp(-(np.pi * t / alpha) ** 2)
    return h / h.sum()


def lowpass_taps(cutoff: float, fs: float) -> np.ndarray | None:
    """Channel filter; None if the cutoff is so wide that filtering is pointless."""
    if cutoff >= 0.45 * fs:
        return None
    trans = max(cutoff * 0.5, fs * 0.01)
    n = int(np.clip(4 * fs / trans, 31, 511)) | 1
    return signal.firwin(n, cutoff, fs=fs).astype(np.float32)


# --------------------------------------------------------------------------- #
# Constellations (unit average power, Gray-coded)
# --------------------------------------------------------------------------- #
def constellation(modulation: str) -> tuple[np.ndarray, np.ndarray]:
    """``(points[M], labels[M, bits])``: point i carries bits ``labels[i]`` (MSB first)."""
    bps = BITS_PER_SYMBOL[modulation]
    m = 1 << bps
    labels = ((np.arange(m)[:, None] >> np.arange(bps - 1, -1, -1)) & 1).astype(np.uint8)
    if modulation == "BPSK":
        pts = 1.0 - 2.0 * labels[:, 0]
    elif modulation == "QPSK":
        pts = ((1 - 2.0 * labels[:, 0]) + 1j * (1 - 2.0 * labels[:, 1])) / np.sqrt(2)
    elif modulation == "8PSK":
        k = np.arange(8)
        gray = k ^ (k >> 1)                       # neighbours differ in one bit
        pts = np.empty(8, np.complex128)
        pts[gray] = np.exp(2j * np.pi * k / 8)
    elif modulation in QAM:
        # square QAM, Gray-coded per axis: first half of the bits -> I, second -> Q
        h = bps // 2
        n_lvl = 1 << h
        k = np.arange(n_lvl)
        amp = np.empty(n_lvl)
        amp[k ^ (k >> 1)] = 2 * k - (n_lvl - 1)          # Gray label -> amplitude
        w = 1 << np.arange(h - 1, -1, -1)
        i = amp[labels[:, :h] @ w]
        q = amp[labels[:, h:] @ w]
        pts = (i + 1j * q) / np.sqrt(2 * (n_lvl ** 2 - 1) / 3)
    else:
        raise ValueError(modulation)
    return np.asarray(pts, np.complex128), labels


def soft_demap(r: np.ndarray, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Max-log LLR per bit (> 0 = bit 1), flattened in transmission order."""
    d = np.abs(r[:, None] - points[None, :]) ** 2
    out = np.empty((len(r), labels.shape[1]))
    for b in range(labels.shape[1]):
        one = labels[:, b] == 1
        out[:, b] = d[:, ~one].min(axis=1) - d[:, one].min(axis=1)
    return out.ravel()


class Demapper:
    """Hard decisions and max-log soft bits for one constellation.

    Square QAM is separable: an I bit only depends on the real part, so its LLR
    uses the sqrt(M) amplitude levels of one axis instead of all M points
    (identical result, 16x less work for 256QAM)."""

    def __init__(self, modulation: str):
        self.points, self.labels = constellation(modulation)
        self.bps = self.labels.shape[1]
        self.qam = modulation in QAM
        if self.qam:
            h = self.bps // 2
            n_lvl = 1 << h
            k = np.arange(n_lvl)
            self.h, self.n_lvl = h, n_lvl
            self.scale = np.sqrt(2 * (n_lvl ** 2 - 1) / 3)
            self.levels = (2 * k - (n_lvl - 1)) / self.scale           # by position
            gray = k ^ (k >> 1)
            self.lvl_one = (((gray[:, None] >> np.arange(h - 1, -1, -1)) & 1) == 1)

    def nearest(self, r: np.ndarray) -> np.ndarray:
        if self.qam:
            def axis(v):
                i = np.clip(np.round((v * self.scale + (self.n_lvl - 1)) / 2), 0, self.n_lvl - 1)
                return self.levels[i.astype(np.int64)]
            return axis(r.real) + 1j * axis(r.imag)
        return self.points[np.argmin(np.abs(r[:, None] - self.points[None, :]), axis=1)]

    def soft(self, r: np.ndarray) -> np.ndarray:
        """LLR per bit (> 0 = bit 1), shape (len(r) * bps,) in transmission order."""
        if not self.qam:
            return soft_demap(r, self.points, self.labels)
        out = np.empty((len(r), self.bps))
        for half, v in ((0, r.real), (1, r.imag)):
            d = (v[:, None] - self.levels[None, :]) ** 2
            for b in range(self.h):
                one = self.lvl_one[:, b]
                out[:, half * self.h + b] = d[:, ~one].min(axis=1) - d[:, one].min(axis=1)
        return out.ravel()


# --------------------------------------------------------------------------- #
# Modulator
# --------------------------------------------------------------------------- #
class Modulator:
    def __init__(self, params: ModemParams, fs: float):
        self.p = params
        self.fs = fs
        self.sps = params.sps(fs)
        if params.is_psk:
            self.rrc = rrc_taps(self.sps, params.rolloff)
            pts, labels = constellation(params.modulation)
            weights = 1 << np.arange(labels.shape[1] - 1, -1, -1)
            self._by_value = np.empty(len(pts), np.complex128)
            self._by_value[labels @ weights] = pts
            self._weights = weights

    def _psk_symbols(self, bits: np.ndarray) -> np.ndarray:
        n_ref = fr.LEADIN_BITS + fr.PREAMBLE_BITS + fr.SYNC_BITS
        ref = 1.0 - 2.0 * bits[:n_ref]                        # BPSK lead-in/preamble/sync
        body = bits[n_ref:]
        bps = self.p.bits_per_symbol
        body = np.concatenate([body, np.zeros((-len(body)) % bps, np.uint8)])
        data = self._by_value[body.reshape(-1, bps) @ self._weights]
        tail = 1.0 - 2.0 * fr._alternating(4)
        return np.concatenate([ref, data, tail]).astype(np.complex128)

    def frame(self, header: fr.Header, payload: bytes) -> np.ndarray:
        bits = fr.frame_bits(header, payload)
        if self.p.is_psk:
            sym = self._psk_symbols(bits)
            return signal.upfirdn(self.rrc, sym, up=self.sps)
        # FSK: continuous-phase, constant envelope with raised-cosine ramps
        bits = np.concatenate([bits, fr._alternating(2)])
        nrz = np.repeat(2.0 * bits - 1.0, self.sps)
        if self.p.modulation == "GFSK":
            nrz = np.convolve(nrz, gaussian_taps(self.sps, self.p.bt), mode="same")
        phase = 2 * np.pi * self.p.deviation / self.fs * np.cumsum(nrz)
        x = np.exp(1j * phase)
        ramp_len = 2 * self.sps
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp_len) / ramp_len)
        x[:ramp_len] *= ramp
        x[-ramp_len:] *= ramp[::-1]
        return x

    def gap_samples(self, gap_s: float) -> int:
        return max(int(gap_s * self.fs), 32 * self.sps)

    def frame_samples(self, header: fr.Header) -> int:
        """Exact length of :meth:`frame` for this header (without the gap)."""
        nbits = fr.frame_len_bits(header)
        if self.p.is_psk:
            n_ref = fr.LEADIN_BITS + fr.PREAMBLE_BITS + fr.SYNC_BITS
            nsym = n_ref + -(-(nbits - n_ref) // self.p.bits_per_symbol) + 4
            return (nsym - 1) * self.sps + len(self.rrc)
        return (nbits + 2) * self.sps

    def transmission_samples(self, frames: list[tuple[fr.Header, bytes]], gap_s: float) -> int:
        gap = self.gap_samples(gap_s)
        return sum(self.frame_samples(h) + gap for h, _ in frames)

    def transmission(self, frames: list[tuple[fr.Header, bytes]], gap_s: float) -> np.ndarray:
        """All frames separated by gaps of silence, peak-normalized to 1 (complex64)."""
        gap = self.gap_samples(gap_s)
        out = np.zeros(self.transmission_samples(frames, gap_s), dtype=np.complex64)
        pos = 0
        for hdr, payload in frames:
            f = self.frame(hdr, payload)
            out[pos:pos + len(f)] = f
            pos += len(f) + gap
        peak = float(np.max(np.abs(out))) if len(out) else 0.0
        if peak > 0:
            out /= peak
        return out


# --------------------------------------------------------------------------- #
# Receiver
# --------------------------------------------------------------------------- #
@dataclass
class DecodedFrame:
    header: fr.Header | None
    payload: bytes
    ok: bool
    cfo_hz: float
    snr_db: float
    rho: float
    abs_index: int
    corrected: int = 0          # bit errors fixed by the FEC
    # demodulated symbols of the frame (header + body) after synchronization and
    # equalization: complex constellation points (PSK / QAM / OFDM subcarriers) or
    # real FM-discriminator values (FSK, +-1 nominal)
    symbols: np.ndarray | None = None
    n_samples: int = 0          # length of the frame on air (from the preamble start)


@dataclass
class RxStats:
    frames_ok: int = 0
    crc_fail: int = 0
    header_fail: int = 0
    cfo_hz: float = float("nan")
    snr_db: float = float("nan")
    rho_max: float = 0.0
    fec_corrected: int = 0      # cumulative bit errors fixed by the FEC
    fec_name: str = "-"         # FEC of the last good frame
    view: dict = field(default_factory=dict)   # data for the demodulator plot


class PacketReceiver:
    HDR_BITS = fr.HEADER_CODED_BITS

    def __init__(self, params: ModemParams, fs: float):
        self.p = params
        self.fs = fs
        self.sps = params.sps(fs)
        self.K = len(fr.REFERENCE_BITS)
        self.ref_bits = fr.REFERENCE_BITS.astype(np.float64)
        span = (self.K - 1) * self.sps + 1
        self._ones_kernel = np.zeros(span)
        self._ones_kernel[:: self.sps] = 1.0
        if params.is_psk:
            self.ref = 1.0 - 2.0 * self.ref_bits                    # BPSK +-1
            self.rrc = rrc_taps(self.sps, params.rolloff)
            self.mf_delay = (len(self.rrc) - 1) // 2
            self.M = CARRIER_POWER[params.modulation]
            self.demap = Demapper(params.modulation)
            cutoff = params.occupied_bw() / 2 + params.max_cfo
        else:
            ref = 2.0 * self.ref_bits - 1.0
            self.ref = ref - ref.mean()                             # DC-free reference
            self.mf_delay = 0
            cutoff = params.occupied_bw() / 2 + params.max_cfo
        self.ref_norm = float(np.sqrt(np.sum(np.abs(self.ref) ** 2)))
        kern = np.zeros(span, dtype=np.complex128 if params.is_psk else np.float64)
        kern[:: self.sps] = np.conj(self.ref) if params.is_psk else self.ref
        self._corr_kernel = kern[::-1].copy()
        self._ones_rev = self._ones_kernel[::-1].copy()
        self.lp = lowpass_taps(cutoff, fs)
        self.reset()

    @property
    def group_delay(self) -> int:
        """Samples by which frame positions (``abs_index``) lag the input stream."""
        return 0 if self.lp is None else (len(self.lp) - 1) // 2

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        dtype = np.complex64 if self.p.is_psk else np.float32
        self._buf = np.zeros(0, dtype=dtype)
        self._abs0 = 0                     # absolute sample index of _buf[0]
        self._last_end = -1
        self._lp_zi = None if self.lp is None else np.zeros(len(self.lp) - 1, np.complex128)
        self._last = np.complex64(0)
        self._ma_zi = np.zeros(self.sps - 1)
        self._cfo = 0.0
        self.stats = RxStats()

    # --------------------------------------------------------------- frontend
    def _frontend(self, x: np.ndarray) -> np.ndarray:
        if self.lp is not None:
            x, self._lp_zi = signal.lfilter(self.lp, 1.0, x, zi=self._lp_zi)
        if self.p.is_psk:
            return x.astype(np.complex64)
        prev = np.concatenate([[self._last], x[:-1]])
        self._last = x[-1]
        d = np.angle(x * np.conj(prev)) * self.fs / (2 * np.pi * self.p.deviation)
        ma = np.ones(self.sps) / self.sps
        d, self._ma_zi = signal.lfilter(ma, 1.0, d, zi=self._ma_zi)
        return d.astype(np.float32)

    def process(self, x: np.ndarray) -> list[DecodedFrame]:
        if len(x) == 0:
            return []
        self._buf = np.concatenate([self._buf, self._frontend(np.asarray(x))])
        span = len(self._ones_kernel)
        guard = self.mf_delay + 2 * self.sps
        if len(self._buf) < span + guard + self.HDR_BITS * self.sps:
            return []
        with sfft.set_workers(_FFT_WORKERS):
            frames, defer = (self._process_psk() if self.p.is_psk else self._process_fsk())
        L = len(self._buf)
        keep_from = L - (span + guard + self.HDR_BITS * self.sps)
        if defer is not None:
            keep_from = min(keep_from, defer - guard)
        keep_from = max(0, keep_from)
        self._buf = self._buf[keep_from:]
        self._abs0 += keep_from
        return frames

    # ---------------------------------------------------------------- helpers
    def _correlate(self, y: np.ndarray) -> np.ndarray:
        # FFT round-off makes c and e tiny-but-nonzero in exactly silent regions
        # (e.g. digital loopback); floor the energy relative to the buffer peak
        # so 0/0 cannot produce spurious detections, and clip to the valid range.
        c = signal.fftconvolve(y, self._corr_kernel, mode="valid")
        if self.p.is_psk:
            e = signal.fftconvolve(np.abs(y) ** 2, self._ones_rev, mode="valid")
            floor = max(float(e.max()) * 1e-4, 1e-20) if len(e) else 1e-20
            rho = np.abs(c) / np.sqrt(self.K * np.maximum(e, floor))
        else:
            s1 = signal.fftconvolve(y, self._ones_rev, mode="valid")
            s2 = signal.fftconvolve(y.astype(np.float64) ** 2, self._ones_rev, mode="valid")
            var = s2 - s1 ** 2 / self.K
            floor = max(float(var.max()) * 1e-4, 1e-20) if len(var) else 1e-20
            rho = c / (self.ref_norm * np.sqrt(np.maximum(var, floor)))
        return np.clip(np.nan_to_num(rho), -1.0, 1.0)

    def _peaks(self, rho: np.ndarray) -> np.ndarray:
        self.stats.rho_max = float(rho.max()) if len(rho) else 0.0
        pk, _ = signal.find_peaks(rho, height=self.p.threshold,
                                  distance=max(1, (self.K * self.sps) // 2))
        return pk

    # -------------------------------------------------------------------- FSK
    def _process_fsk(self):
        d = self._buf.astype(np.float64)
        L, sps, K = len(d), self.sps, self.K
        rho = self._correlate(d)
        frames, defer = [], None
        for p in self._peaks(rho):
            if self._abs0 + p <= self._last_end:
                continue
            idx = lambda k0, n: p + (k0 + np.arange(n)) * sps   # noqa: E731
            if idx(K, self.HDR_BITS)[-1] >= L:
                defer = p
                break
            # balanced, transition-rich part of the preamble (the last symbols
            # border the sync word and would bias the DC / CFO estimate)
            pre = d[idx(0, fr.PREAMBLE_BITS - 2)]
            mu = pre.mean()
            amp = np.mean(np.abs(pre - mu)) or 1.0
            hdr = fr.parse_header((d[idx(K, self.HDR_BITS)] - mu) / amp)
            cfo = mu * self.p.deviation
            if hdr is None:
                self.stats.header_fail += 1
                self._last_end = self._abs0 + p + K * sps
                continue
            nb = self.HDR_BITS + fr.body_coded_bits(hdr)
            pos = idx(K, nb)
            if pos[-1] >= L:
                defer = p
                break
            soft = (d[pos] - mu) / amp
            res = fr.parse_body(hdr, soft[self.HDR_BITS:])
            mag = np.abs(soft)
            snr = 10 * np.log10(np.mean(mag) ** 2 / max(np.var(mag), 1e-12))
            frames.append(self._finish(res, hdr, cfo, snr, rho[p], p, K + nb,
                                       soft.astype(np.float32)))
            seg = slice(p, min(L, p + (K + 48) * sps))
            self.stats.view = {"kind": "fsk", "trace": ((d[seg] - mu) / amp).astype(np.float32),
                               "marks": (np.arange(0, seg.stop - seg.start, sps))}
        return frames, defer

    # -------------------------------------------------------------------- PSK
    def _estimate_cfo(self, w: np.ndarray) -> None:
        z = (w / np.float32(np.abs(w).max() + 1e-12)).astype(np.complex64) ** self.M
        nfft = sfft.next_fast_len(len(z))
        Z = np.abs(sfft.fft(z, nfft)) ** 2
        f = sfft.fftfreq(nfft, 1 / self.fs)
        sel = np.abs(f) <= min(self.M * self.p.max_cfo, self.fs / 2 * 0.98)
        Zs, fs_ = Z[sel], f[sel]
        k = int(np.argmax(Zs))
        if Zs[k] < 12 * np.mean(Zs):           # no clear spectral line -> keep old estimate
            return
        kk = np.flatnonzero(sel)[k]
        a, b, c = Z[(kk - 1) % nfft], Z[kk], Z[(kk + 1) % nfft]
        den = a - 2 * b + c
        delta = 0.5 * (a - c) / den if den != 0 else 0.0
        self._cfo = (fs_[k] + delta * self.fs / nfft) / self.M

    def _process_psk(self):
        w = self._buf
        L, sps, K = len(w), self.sps, self.K
        self._estimate_cfo(w)
        ph = (-2 * np.pi * self._cfo / self.fs) * (np.arange(L) + (self._abs0 % 10_000_000))
        w = (w * np.exp(1j * ph).astype(np.complex64)).astype(np.complex64)
        y = signal.fftconvolve(w, self.rrc.astype(np.float32))[self.mf_delay:self.mf_delay + L]
        valid = L - self.mf_delay                   # MF output beyond this is incomplete
        rho = self._correlate(y)
        frames, defer = [], None
        bps = self.p.bits_per_symbol
        hdr_syms = int(np.ceil(self.HDR_BITS / bps))
        for p in self._peaks(rho):
            if self._abs0 + p <= self._last_end:
                continue
            if p + (K + hdr_syms) * sps >= valid:
                defer = p
                break
            z = y[p + np.arange(K) * sps] * self.ref
            omega = np.angle(np.sum(z[1:] * np.conj(z[:-1])))
            kk = np.arange(K)
            phi0 = np.angle(np.sum(z * np.exp(-1j * omega * kk)))
            amp = np.mean(np.abs(z)) or 1.0

            def symbols(n_sym: int) -> np.ndarray:
                k = K + np.arange(n_sym)
                return y[p + k * sps] * np.exp(-1j * (phi0 + omega * k)) / amp

            hsoft, _, _ = self._dd_demod(symbols(hdr_syms))
            hdr = fr.parse_header(hsoft)
            cfo = self._cfo + omega * self.p.symbol_rate / (2 * np.pi)
            if hdr is None:
                self.stats.header_fail += 1
                self._last_end = self._abs0 + p + K * sps
                continue
            nsym = -(-(self.HDR_BITS + fr.body_coded_bits(hdr)) // bps)
            if p + (K + nsym) * sps >= valid:
                defer = p
                break
            soft, r, dec = self._dd_demod(symbols(nsym))
            res = fr.parse_body(hdr, soft[self.HDR_BITS:])
            err = np.mean(np.abs(r - dec) ** 2)
            snr = 10 * np.log10(1.0 / max(err, 1e-12))
            frames.append(self._finish(res, hdr, cfo, snr, rho[p], p, K + nsym,
                                       r.astype(np.complex64)))
            self.stats.view = {"kind": "psk", "symbols": r.astype(np.complex64)}
        return frames, defer

    PHASE_BLOCK = 32

    def _dd_demod(self, s: np.ndarray):
        """Residual phase tracking + decisions.

        Returns (soft bits, corrected symbols, hard decisions).

        * PSK: vectorized non-data-aided tracker. Per block of PHASE_BLOCK
          symbols the M-th power removes the modulation (BPSK s^2 = 1,
          QPSK -s^4 = 1, 8PSK s^8 = 1); the block phases are unwrapped
          (continuity from the preamble-corrected start) and interpolated across
          symbols. Equivalent to a slow PLL, ~50x faster than a per-symbol loop.
        * QAM: the 4th power has too much self-noise for dense constellations,
          so a decision-directed tracker is used instead: starting from the
          preamble phase, each block is rotated by the prediction, sliced to the
          nearest points and the phase error against the decisions is fed back
          (first-order loop + frequency integrator). A decision-directed gain
          estimate then fixes the amplitude scale (inner/outer rings)."""
        mod = self.p.modulation
        n = len(s)
        b = self.PHASE_BLOCK
        nb = max(1, int(np.ceil(n / b)))
        centers = np.minimum((np.arange(nb) + 0.5) * b, n - 0.5)
        if mod in QAM:
            ph = np.empty(nb)
            phase = freq = 0.0
            for i in range(nb):
                seg = s[i * b:(i + 1) * b]
                pred = phase + freq
                r = seg * np.exp(-1j * pred)
                err = float(np.angle(np.vdot(self.demap.nearest(r), r)))
                phase = pred + err
                freq += 0.25 * err
                ph[i] = phase
        else:
            m = self.M
            pad = np.zeros(nb * b, dtype=np.complex128)
            pad[:n] = s
            v = pad.reshape(nb, b) ** m
            if mod == "QPSK":
                v = -v
            ph = np.unwrap(np.concatenate([[0.0], np.angle(v.sum(axis=1))]))[1:] / m
        phase = np.interp(np.arange(n), centers, ph) if nb > 1 else np.full(n, ph[0])
        r = s * np.exp(-1j * phase)
        if mod in QAM:
            for _ in range(2):                     # decision-directed gain
                dec = self.demap.nearest(r)
                g = float(np.real(np.vdot(dec, r))) / max(float(np.vdot(dec, dec).real), 1e-12)
                if g > 0:
                    r = r / g
        dec = self.demap.nearest(r)
        return self.demap.soft(r), r, dec

    # ---------------------------------------------------------------- common
    def _finish(self, res, hdr, cfo, snr, rho, p, n_sym, symbols=None) -> DecodedFrame:
        st = self.stats
        st.cfo_hz, st.snr_db = float(cfo), float(snr)
        n_samples = n_sym * self.sps
        if res is None:
            st.crc_fail += 1
            self._last_end = self._abs0 + p + self.K * self.sps
            return DecodedFrame(hdr, b"", False, cfo, snr, float(rho), self._abs0 + p,
                                symbols=symbols, n_samples=n_samples)
        st.frames_ok += 1
        self._last_end = self._abs0 + p + n_sym * self.sps
        payload, corrected = res
        st.fec_corrected += corrected
        st.fec_name = fr.F.FEC_NAMES.get(hdr.fec, "?") + (" + interleaver" if hdr.interleave else "")
        return DecodedFrame(hdr, payload, True, cfo, snr, float(rho), self._abs0 + p, corrected,
                            symbols=symbols, n_samples=n_samples)


# --------------------------------------------------------------------------- #
# Factories (single carrier or OFDM)
# --------------------------------------------------------------------------- #
def make_modulator(params: ModemParams, fs: float):
    if params.is_ofdm:
        from .ofdm import OfdmModulator
        return OfdmModulator(params, fs)
    return Modulator(params, fs)


def make_receiver(params: ModemParams, fs: float):
    if params.is_ofdm:
        from .ofdm import OfdmReceiver
        return OfdmReceiver(params, fs)
    return PacketReceiver(params, fs)
