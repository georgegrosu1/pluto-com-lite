"""TX test-signal generators. All return complex64 with peak |x| = 1 plus metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

MIN_CYCLIC = 4096


@dataclass
class Waveform:
    iq: np.ndarray                # complex64, peak 1
    occupied_bw: float            # Hz (two-sided)
    description: str
    actual_freqs: tuple = ()      # tones after coherent adjustment
    cyclic_ok: bool = True        # seamless when repeated

    @property
    def papr_db(self) -> float:
        p = np.abs(self.iq) ** 2
        return float(10 * np.log10(p.max() / max(p.mean(), 1e-20)))


def coherent_length(fs: float, base: int = 1 << 14) -> int:
    return max(MIN_CYCLIC, base)


def coherent_freq(f: float, fs: float, n: int) -> float:
    """Nearest frequency with an integer number of cycles in n samples: the cyclic
    buffer then wraps without a phase jump (no discontinuity spurs)."""
    return round(f * n / fs) * fs / n


def tones(freqs: list[float], fs: float, n: int | None = None) -> Waveform:
    n = n or coherent_length(fs)
    t = np.arange(n) / fs
    actual = tuple(coherent_freq(f, fs, n) for f in freqs)
    x = sum(np.exp(2j * np.pi * f * t) for f in actual)
    x = x / np.max(np.abs(x))
    occ = (max(actual) - min(actual)) if len(actual) > 1 else 0.0
    occ = max(occ, fs / n)
    desc = " + ".join(f"{f / 1e3:.3f} kHz" for f in actual)
    return Waveform(x.astype(np.complex64), occ, f"Tone(s): {desc}", actual)


def band_noise(bw: float, fs: float, n: int = 1 << 16, seed: int = 0) -> Waveform:
    """Gaussian noise shaped in the frequency domain to a flat band of width bw.
    Built as a circular (FFT) signal so the cyclic buffer wraps seamlessly."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n, 1 / fs)
    spec = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (np.abs(f) <= bw / 2)
    x = np.fft.ifft(spec)
    x = np.clip(x / (np.std(x) * 4), -1, 1)   # clip at ~4 sigma -> PAPR ~ 12 dB
    x = x / np.max(np.abs(x))
    return Waveform(x.astype(np.complex64), bw, f"Band-limited noise {bw / 1e3:.1f} kHz")


def chirp(bw: float, period_s: float, fs: float) -> Waveform:
    n = max(MIN_CYCLIC, int(round(period_s * fs)))
    t = np.arange(n) / fs
    T = n / fs
    k = bw / T
    phase = 2 * np.pi * (-bw / 2 * t + 0.5 * k * t ** 2)
    x = np.exp(1j * phase)
    # end phase is continuous only if bw*T/... ; window the wrap with a short ramp
    ramp = max(8, n // 200)
    win = np.ones(n)
    win[:ramp] = signal.windows.hann(2 * ramp)[:ramp]
    win[-ramp:] = signal.windows.hann(2 * ramp)[ramp:]
    return Waveform((x * win).astype(np.complex64), bw,
                    f"Linear chirp {bw / 1e3:.1f} kHz / {T * 1e3:.2f} ms")


def ensure_min_length(iq: np.ndarray, n_min: int = MIN_CYCLIC) -> np.ndarray:
    if len(iq) >= n_min:
        return iq
    reps = int(np.ceil(n_min / len(iq)))
    return np.tile(iq, reps)
