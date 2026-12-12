"""Rayleigh / Rician fading channel, flat or frequency selective, for the simulator.

Port of the fading engine of *cognitive-aether*
(https://github.com/georgegrosu1/cognitive-aether,
``src/communications_module/channels/fading_channel.py``), itself a soft
reimplementation of MATLAB's ``comm.RayleighChannel`` / ``comm.RicianChannel``:

* every path k is a complex Gaussian process z_k(t) = mu_1,k(t) + j mu_2,k(t) made
  with the *Generalized Method of Exact Doppler Spread* (GMEDS1, Paetzold): a sum of
  N_i sinusoids with Doppler frequencies
  f_i,k,n = f_d cos(pi/(2 N_i) (n - 1/2) + alpha_i,k), alpha_i,k = (-1)^(i-1) pi/(4 N_i)
  k/(K+2), n = 1..N_i, and random phases. This gives the Jakes (classical U-shaped)
  Doppler spectrum with mutually uncorrelated paths and I / Q components;
* Rician paths add a line-of-sight component:
  z = z_scatter / sqrt(K+1) + sqrt(K/(K+1)) exp(j(2 pi f_LOS t + theta_LOS));
* path delays that are not a multiple of the sample period are made with
  band-limited (sinc) interpolation taps, so the channel impulse response at time t
  is g[m](t) = sum_k a_k(t) sinc(tau_k fs - m).

Differences from the original, so it runs live inside the simulator:

* **streaming**: state (filter memory, absolute time) is kept between blocks, so a
  continuous signal sees a continuous channel;
* **vectorized**: the Doppler processes are evaluated on a coarse time grid (>= 32
  points per Doppler period) and interpolated, and each path is one FIR filter
  (FFT-based for long filters) instead of a per-sample double loop;
* **exact normalization**: each component has variance 1/2 by construction
  (sqrt(1/N_i) instead of an empirical rescale), path gains are normalized to a
  total average power of 1 (MATLAB's ``NormalizePathGains``);
* fixed: the Rician line-of-sight term, sinusoid indices starting at 1 (as in
  GMEDS1), and the sinc taps cover the whole delay spread (no truncation of long
  delays).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import os

import numpy as np
from scipy import fft as sfft
from scipy import signal

FADING_TYPES = ("none", "rayleigh", "rician")
FADING_NAMES = {"none": "None (AWGN only)", "rayleigh": "Rayleigh", "rician": "Rician"}

# Power-delay profiles: (delays in ns, average path gains in dB)
PROFILES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "3GPP EPA (pedestrian, 410 ns)": ((0, 30, 70, 90, 110, 190, 410),
                                       (0.0, -1.0, -2.0, -3.0, -8.0, -17.2, -20.8)),
    "3GPP EVA (vehicular, 2.51 us)": ((0, 30, 150, 310, 370, 710, 1090, 1730, 2510),
                                       (0.0, -1.5, -1.4, -3.6, -0.6, -9.1, -7.0, -12.0, -16.9)),
    "3GPP ETU (urban, 5 us)": ((0, 50, 120, 200, 230, 500, 1600, 2300, 5000),
                                (-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -3.0, -5.0, -7.0)),
    "ITU Pedestrian A": ((0, 110, 190, 410), (0.0, -9.7, -19.2, -22.8)),
    "ITU Pedestrian B": ((0, 200, 800, 1200, 2300, 3700),
                         (0.0, -0.9, -4.9, -8.0, -7.8, -23.9)),
    "ITU Vehicular A": ((0, 310, 710, 1090, 1730, 2510),
                        (0.0, -1.0, -9.0, -10.0, -15.0, -20.0)),
    "ITU Vehicular B": ((0, 300, 8900, 12900, 17100, 20000),
                        (-2.5, 0.0, -12.8, -10.0, -25.2, -16.0)),
    "Two-ray (0 / 1 us, equal)": ((0, 1000), (0.0, 0.0)),
}
CUSTOM = "Custom"
SPEED_OF_LIGHT = 299_792_458.0
_WORKERS = max(1, min(4, (os.cpu_count() or 2) // 2))


@dataclass(frozen=True)
class ChannelConfig:
    """Simulated propagation between the TX and RX antennas."""

    fading: str = "none"               # "none" | "rayleigh" | "rician"
    selective: bool = False            # False: flat (one path); True: multipath profile
    profile: str = "3GPP EVA (vehicular, 2.51 us)"
    custom_delays_ns: tuple[float, ...] = (0.0, 500.0, 1500.0)
    custom_gains_db: tuple[float, ...] = (0.0, -3.0, -8.0)
    doppler_hz: float = 20.0           # maximum Doppler shift f_d = v f_c / c
    k_factor: float = 3.0              # Rician K (linear), first path
    los_doppler_hz: float = 0.0        # Doppler shift of the direct path (Rician)
    num_sinusoids: int = 48            # GMEDS sinusoids per component (MATLAB default)
    path_loss_db: float = 45.0         # TX antenna -> RX antenna
    cfo_hz: float = 1234.0             # oscillator mismatch TX -> RX
    seed: int = 1

    @property
    def fades(self) -> bool:
        return self.fading in ("rayleigh", "rician")

    def paths(self) -> tuple[np.ndarray, np.ndarray]:
        """(delays in s, average gains in dB) of the active paths."""
        if not self.selective:
            return np.zeros(1), np.zeros(1)
        if self.profile == CUSTOM or self.profile not in PROFILES:
            d, g = self.custom_delays_ns, self.custom_gains_db
        else:
            d, g = PROFILES[self.profile]
        d = np.asarray(d, float) * 1e-9
        g = np.asarray(g, float)
        if len(d) == 0 or len(d) != len(g):
            raise ValueError("The path delays and gains must have the same, non-zero length.")
        if np.any(d < 0):
            raise ValueError("Path delays must be >= 0.")
        return d, g

    def rms_delay_spread(self) -> float:
        d, g = self.paths()
        p = 10 ** (g / 10)
        p = p / p.sum()
        mean = np.sum(p * d)
        return float(np.sqrt(max(np.sum(p * d ** 2) - mean ** 2, 0.0)))

    def coherence_time(self) -> float:
        """Time over which the channel stays correlated (0.423 / f_d, Rappaport)."""
        return float("inf") if self.doppler_hz <= 0 else 0.423 / self.doppler_hz

    def coherence_bandwidth(self) -> float:
        """Bandwidth over which the channel is roughly flat (1 / (5 tau_rms))."""
        t = self.rms_delay_spread()
        return float("inf") if t <= 0 else 1.0 / (5.0 * t)

    def describe(self) -> str:
        if not self.fades:
            return "AWGN only (no fading)"
        what = FADING_NAMES[self.fading] + (" frequency selective" if self.selective
                                            else " flat")
        prof = f", {self.profile}" if self.selective else ""
        k = f", K = {self.k_factor:g}" if self.fading == "rician" else ""
        return f"{what}{prof}, f_d = {self.doppler_hz:g} Hz{k}"


def speed_kmh(doppler_hz: float, carrier_hz: float) -> float:
    return doppler_hz * SPEED_OF_LIGHT / max(carrier_hz, 1.0) * 3.6


def doppler_hz(speed_kmh_: float, carrier_hz: float) -> float:
    return speed_kmh_ / 3.6 * carrier_hz / SPEED_OF_LIGHT


@dataclass
class _Gmeds:
    """Doppler frequencies and phases of the sum-of-sinusoids processes."""

    freqs: list = field(default_factory=list)      # per path: (f1[N1], f2[N2])
    phases: list = field(default_factory=list)


class FadingChannel:
    """Time-varying multipath channel applied block by block (``process``)."""

    SINC_SIDE = 12              # interpolation taps before / after the delay spread
    GRID_PER_PERIOD = 32        # Doppler-process evaluations per shortest Doppler period
    FFT_FILTER_TAPS = 48        # longer per-path FIRs are applied with FFT convolution

    def __init__(self, cfg: ChannelConfig, fs: float):
        self.cfg = cfg
        self.fs = float(fs)
        rng = np.random.default_rng(cfg.seed)
        delays, gains_db = cfg.paths()
        p = 10 ** (gains_db / 10)
        self.path_power = p / p.sum()                  # normalized: total average power 1
        self.delays = delays
        self.K = len(delays)
        fd = float(cfg.doppler_hz) if cfg.fades else 0.0
        self.fd = min(max(fd, 0.0), 0.1 * self.fs)     # GMEDS: f_d < fs / 10
        self.fd_los = float(cfg.los_doppler_hz) if cfg.fading == "rician" else 0.0
        self.k_factor = max(float(cfg.k_factor), 0.0) if cfg.fading == "rician" else 0.0
        self.los_phase = 0.0                           # MATLAB DirectPathInitialPhase
        n1 = max(1, int(cfg.num_sinusoids))
        self._g = _Gmeds()
        for k in range(1, self.K + 1):
            fk, ph = [], []
            for i, n_i in ((1, n1), (2, n1 + 1)):
                alpha = (-1) ** (i - 1) * np.pi / (4 * n_i) * k / (self.K + 2)
                n = np.arange(1, n_i + 1)
                fk.append(self.fd * np.cos(np.pi / (2 * n_i) * (n - 0.5) + alpha))
                ph.append(rng.uniform(0, 2 * np.pi, n_i))
            self._g.freqs.append(fk)
            self._g.phases.append(ph)
        # fractional-delay (sinc) filters, one per path, all the same length
        if cfg.fades and cfg.selective and np.any(delays > 0):
            d = delays * self.fs
            span = int(np.ceil(d.max()))
            m = np.arange(span + 2 * self.SINC_SIDE + 1) - self.SINC_SIDE
            self.taps = np.sinc(d[:, None] - m[None, :])          # (K, M)
            self.delay_samples = self.SINC_SIDE                   # bulk delay added
        else:
            self.taps = None
            self.delay_samples = 0
        self._tail = None if self.taps is None else np.zeros(
            (self.taps.shape[1] - 1,), np.complex64)

    # ------------------------------------------------------------ processes
    def _z(self, t: np.ndarray) -> np.ndarray:
        """Unit-power complex fading processes of all paths at times t (s): (K, len(t))."""
        out = np.empty((self.K, len(t)), np.complex128)
        two_pi_t = 2 * np.pi * t
        for k in range(self.K):
            (f1, f2), (p1, p2) = self._g.freqs[k], self._g.phases[k]
            mu1 = np.cos(np.outer(f1, two_pi_t) + p1[:, None]).sum(axis=0) / np.sqrt(len(f1))
            mu2 = np.cos(np.outer(f2, two_pi_t) + p2[:, None]).sum(axis=0) / np.sqrt(len(f2))
            out[k] = mu1 + 1j * mu2
        if self.cfg.fading == "rician":
            kf = self.k_factor
            los = np.exp(1j * (2 * np.pi * self.fd_los * t + self.los_phase))
            out[0] = out[0] / np.sqrt(kf + 1) + np.sqrt(kf / (kf + 1)) * los
        return out

    @property
    def step(self) -> int:
        """Spacing (samples) of the time grid the Doppler processes are evaluated on."""
        fmax = max(self.fd, abs(self.fd_los)) if self.cfg.fades else 0.0
        if fmax <= 0:
            return 1 << 62                                  # static: one point is enough
        return max(1, int(self.fs / (fmax * self.GRID_PER_PERIOD)))

    def _grid(self, t0: int, n: int) -> tuple[int, int, np.ndarray]:
        """(step, first grid sample g0 <= t0, path gains on the grid (K, J+1)), with the
        grid aligned to absolute multiples of step so consecutive blocks join exactly."""
        step = self.step
        amp = np.sqrt(self.path_power)[:, None]
        if not self.cfg.fades:
            return step, t0, np.repeat(amp.astype(np.complex128), 2, axis=1)
        if step >= 1 << 62:
            zg = self._z(np.array([0.0]))
            return step, t0, np.repeat(amp * zg, 2, axis=1)
        g0 = (t0 // step) * step
        grid = g0 + step * np.arange((t0 + n - 1 - g0) // step + 2)
        return step, g0, amp * self._z(grid / self.fs)

    def coefficients(self, t0: int, n: int) -> np.ndarray:
        """Complex path gains a_k for the samples t0 .. t0+n-1: (K, n), E|a_k|^2 = Omega_k.
        Linear interpolation between the grid points."""
        step, g0, ag = self._grid(t0, n)
        if step >= 1 << 62:
            return np.broadcast_to(ag[:, :1], (self.K, n))
        rel = t0 - g0 + np.arange(n)
        j, lam = rel // step, (rel % step) / step
        return ag[:, j] * (1 - lam) + ag[:, j + 1] * lam

    # ------------------------------------------------------------------ apply
    def process(self, x: np.ndarray, t0: int) -> np.ndarray:
        """Pass the block x (starting at absolute sample t0) through the channel."""
        x = np.asarray(x, np.complex64)
        n = len(x)
        if n == 0:
            return x
        if self.taps is None:                                   # flat: one complex gain
            return (self.coefficients(t0, n)[0] * x).astype(np.complex64)
        xx = np.concatenate([self._tail, x])
        self._tail = xx[len(xx) - len(self._tail):].copy()
        m = self.taps.shape[1]
        step = self.step
        if step >= max(64, m) and step < 1 << 62:
            return self._process_crossfade(xx, t0, n)
        # short grid spacing (fast fading vs fs) or static channel: one filter per path
        a = self.coefficients(t0, n)
        y = np.zeros(n, np.complex128)
        long_ = m > self.FFT_FILTER_TAPS
        for k in range(self.K):
            h = self.taps[k]
            yk = (signal.oaconvolve(xx, h, mode="valid") if long_
                  else np.convolve(xx, h, mode="valid"))
            y += a[k] * yk
        return y.astype(np.complex64)

    def _process_crossfade(self, xx: np.ndarray, t0: int, n: int) -> np.ndarray:
        """Between grid points t_j and t_j+1 the path gains are linear in time, so
        sum_k a_k(t) (h_k * x)(t) = (1 - lam) (G_j * x)(t) + lam (G_j+1 * x)(t) with the
        combined impulse responses G_j = sum_k a_k(t_j) h_k. Every grid interval is
        filtered at once with batched FFTs (3 FFTs per block, whatever the path count)."""
        step, g0, ag = self._grid(t0, n)
        m = self.taps.shape[1]
        off = t0 - g0
        n_j = ag.shape[1] - 1
        need = n_j * step + m - 1
        xp = np.zeros(need, np.complex64)
        xp[off:off + len(xx)] = xx[: need - off]
        seg = np.lib.stride_tricks.sliding_window_view(xp, step + m - 1)[::step][:n_j]
        nfft = sfft.next_fast_len(step + m - 1)
        X = sfft.fft(seg, nfft, axis=1, workers=_WORKERS)
        hk = sfft.fft(self.taps, nfft, axis=1)                        # (K, nfft)
        G = (ag.T @ hk).astype(np.complex64)                          # (J+1, nfft)
        y0 = sfft.ifft(X * G[:-1], axis=1, workers=_WORKERS)[:, m - 1:m - 1 + step]
        y1 = sfft.ifft(X * G[1:], axis=1, workers=_WORKERS)[:, m - 1:m - 1 + step]
        lam = (np.arange(step) / step).astype(np.float32)
        y = (y0 * (1 - lam) + y1 * lam).ravel()
        return y[off:off + n].astype(np.complex64)

    def reset(self) -> None:
        if self._tail is not None:
            self._tail[:] = 0

    # ---------------------------------------------------------------- display
    def frequency_response(self, t0: int, nfft: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """(frequency offsets in Hz, H(f) complex) at sample time t0, fftshifted."""
        a = self.coefficients(t0, 1)[:, 0]
        f = (np.arange(nfft) - nfft // 2) * self.fs / nfft
        if self.taps is None:
            return f, np.full(nfft, a.sum())
        hk = np.fft.fftshift(np.fft.fft(self.taps, nfft, axis=1), axes=1)       # (K, nfft)
        # remove the bulk delay's linear phase (display only)
        lin = np.exp(2j * np.pi * f * self.delay_samples / self.fs)
        return f, (a[:, None] * hk).sum(axis=0) * lin

    def impulse_response(self, t0: int) -> tuple[np.ndarray, np.ndarray]:
        """(path delays in s, complex path gains) at sample time t0."""
        return self.delays.copy(), self.coefficients(t0, 1)[:, 0].copy()


def make_channel(cfg: ChannelConfig | None, fs: float) -> FadingChannel | None:
    """A fading channel, or None when there is nothing to apply (no fading)."""
    if cfg is None or not cfg.fades:
        return None
    return FadingChannel(cfg, fs)


def with_new_seed(cfg: ChannelConfig) -> ChannelConfig:
    return replace(cfg, seed=int(np.random.default_rng().integers(1, 2 ** 31)))
