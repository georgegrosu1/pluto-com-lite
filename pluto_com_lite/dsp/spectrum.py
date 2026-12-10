"""Spectrum estimation, sweep planning and trace stitching.

Power normalization: a full-scale complex tone (|x| = 1) reads 0 dBFS; noise
reads as power within one resolution bandwidth (RBW = ENBW * fs / N), as on a
conventional swept spectrum analyzer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

WINDOWS = ("Blackman-Harris", "Hann", "Flat-top", "Rectangular")
FFT_SIZES = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)

_window_cache: dict[tuple[str, int], tuple[np.ndarray, float, float]] = {}


def get_window(name: str, n: int) -> tuple[np.ndarray, float, float]:
    """Returns (window, coherent gain sum, ENBW in bins)."""
    key = (name, n)
    if key not in _window_cache:
        w = {
            "Hann": lambda: signal.windows.hann(n, sym=False),
            "Blackman-Harris": lambda: signal.windows.blackmanharris(n, sym=False),
            "Flat-top": lambda: signal.windows.flattop(n, sym=False),
            "Rectangular": lambda: np.ones(n),
        }[name]().astype(np.float32)
        s1, s2 = float(w.sum()), float((w.astype(np.float64) ** 2).sum())
        _window_cache[key] = (w, s1, n * s2 / s1 ** 2)
    return _window_cache[key]


def rbw(fs: float, nfft: int, window: str) -> float:
    return get_window(window, nfft)[2] * fs / nfft


def power_spectrum_db(x: np.ndarray, nfft: int, window: str, max_segments: int = 64,
                      overlap: float = 0.5) -> np.ndarray:
    """Welch-averaged power spectrum (fftshifted, dBFS per RBW)."""
    w, s1, _ = get_window(window, nfft)
    if len(x) < nfft:
        x = np.concatenate([x, np.zeros(nfft - len(x), dtype=x.dtype)])
    step = max(1, int(nfft * (1 - overlap)))
    n_seg = min(max_segments, 1 + (len(x) - nfft) // step)
    idx = np.arange(n_seg)[:, None] * step + np.arange(nfft)[None, :]
    seg = x[idx] * w
    p = np.mean(np.abs(np.fft.fft(seg, axis=1)) ** 2, axis=0) / s1 ** 2
    return 10 * np.log10(np.fft.fftshift(p) + 1e-20)


def suppress_dc(p_db: np.ndarray, half_width: int) -> np.ndarray:
    """Replace the LO-leakage / DC-offset spike in the middle bins by the neighbours."""
    if half_width <= 0:
        return p_db
    c = len(p_db) // 2
    lo, hi = max(0, c - half_width), min(len(p_db), c + half_width + 1)
    ref = np.concatenate([p_db[max(0, lo - 4 * half_width):lo], p_db[hi:hi + 4 * half_width]])
    if len(ref):
        p_db = p_db.copy()
        p_db[lo:hi] = np.median(ref)
    return p_db


def peak_decimate(f: np.ndarray, p: np.ndarray, max_points: int,
                  detector: str = "Peak") -> tuple[np.ndarray, np.ndarray]:
    """Reduce a trace to <= max_points keeping narrow signals visible (peak detector)."""
    n = len(p)
    if n <= max_points:
        return f, p
    k = int(np.ceil(n / max_points))
    m = n // k
    pp = p[: m * k].reshape(m, k)
    ff = f[: m * k].reshape(m, k).mean(axis=1)
    if detector == "Peak":
        return ff, pp.max(axis=1)
    if detector == "Min":
        return ff, pp.min(axis=1)
    return ff, 10 * np.log10(np.mean(10 ** (pp / 10), axis=1))     # power average


@dataclass
class SweepPlan:
    start: float
    stop: float
    fs: float
    nfft: int
    usable_fraction: float
    centers: np.ndarray

    @property
    def n_steps(self) -> int:
        return len(self.centers)

    @property
    def step_bw(self) -> float:
        return self.fs * self.usable_fraction

    @property
    def single(self) -> bool:
        return self.n_steps == 1

    @classmethod
    def build(cls, start: float, stop: float, fs: float, nfft: int, usable_fraction: float,
              lo_min: float, lo_max: float) -> "SweepPlan":
        span = stop - start
        usable = fs * usable_fraction
        if span <= usable * (1 + 1e-9):
            centers = np.array([np.clip((start + stop) / 2, lo_min, lo_max)])
        else:
            n = int(np.ceil(span / usable))
            centers = start + usable / 2 + np.arange(n) * usable
            centers = np.clip(centers, lo_min, lo_max)
        return cls(start, stop, fs, nfft, usable_fraction, np.round(centers))

    def step_bins(self, center: float) -> tuple[np.ndarray, slice]:
        """Absolute frequencies of one capture and the slice of bins to keep."""
        f = center + (np.arange(self.nfft) - self.nfft // 2) * self.fs / self.nfft
        half = self.step_bw / 2 if not self.single else self.fs / 2
        lo = max(center - half, self.start)
        hi = min(center + half, self.stop)
        i0 = int(np.searchsorted(f, lo, side="left"))
        i1 = int(np.searchsorted(f, hi, side="left"))
        if self.single:
            i1 = int(np.searchsorted(f, hi, side="right"))
        return f, slice(i0, max(i0 + 1, i1))
