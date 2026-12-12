"""Burst OFDM modem for the packet link.

Burst layout (each symbol = cyclic prefix + N samples, subcarrier spacing fs/N)::

    | STS | LTS | LTS | header symbols (BPSK) | data symbols (subcarrier modulation) |

* **STS** (short training symbol): only every 4th subcarrier is loaded, so the
  symbol repeats four times. The Schmidl-Cox metric (delayed autocorrelation,
  lag N/4) detects the burst and gives a coarse carrier offset that is
  unambiguous within +/-2 subcarrier spacings.
* **2 x LTS** (long training symbols, known BPSK on every used subcarrier):
  exact timing (cross-correlation), fine carrier offset (phase drift between
  the two copies), per-subcarrier channel estimate and noise variance.
* **Header**: the 144 Golay-coded header bits of :mod:`framing`, BPSK on the
  data subcarriers (robust, so the length/FEC fields survive weak signals).
* **Data**: the FEC-coded body with the chosen subcarrier modulation.

Every header/data symbol carries BPSK pilots (one every ``pilot_spacing`` used
subcarriers, polarity scrambled per symbol). The receiver equalizes each
subcarrier (zero forcing with the LTS channel estimate), then removes the
common phase error and the phase slope across subcarriers estimated from the
pilots (residual CFO, phase noise, sampling-clock drift). Soft bits are scaled
by the subcarrier SNR |H|^2 / sigma^2 before FEC decoding, so faded subcarriers
count less. The DC subcarrier is never used (LO leakage, DC offset).
"""

from __future__ import annotations

import numpy as np

from . import framing as fr
from .modem import DecodedFrame, Demapper, ModemParams, Modulator, RxStats, constellation

STS_PERIOD = 4                      # STS repeats every N/4 samples
_RNG_SEED = 0x0FD3                  # training / pilot sequences known to both ends


def _pilot_polarity() -> np.ndarray:
    """+/-1 per symbol from the x^7 + x^4 + 1 m-sequence (period 127, as 802.11).

    The pilots repeat with this period, so each pilot is a comb of spectral lines;
    an m-sequence has a flat periodic spectrum, so no line of the comb stands out
    (a merely random sequence has lines 7+ dB above their neighbours, which look
    like a carrier to the line canceller of the receiver).
    """
    state = [1] * 7
    out = np.empty(127)
    for i in range(127):
        b = state[6] ^ state[3]
        out[i] = 1.0 - 2.0 * b
        state = [b] + state[:6]
    return out


class OfdmLayout:
    """Subcarrier allocation and the known training / pilot sequences."""

    def __init__(self, p: ModemParams):
        n, used = int(p.ofdm_nfft), int(p.ofdm_used)
        if used % 2 or used < 8 or used > n - 2:
            raise ValueError(f"OFDM: used subcarriers must be even, 8 ... {n - 2}")
        self.n = n
        self.cp = p.ofdm_cp_len
        self.sym = n + self.cp
        k = np.concatenate([np.arange(-used // 2, 0), np.arange(1, used // 2 + 1)])
        sp = max(1, int(p.ofdm_pilot_spacing))
        pilot = (np.arange(used) % sp) == sp // 2
        self.used_k = k
        self.pilot_k, self.data_k = k[pilot], k[~pilot]
        self.used_bins, self.pilot_bins, self.data_bins = k % n, self.pilot_k % n, self.data_k % n
        self.n_data, self.n_pilot = len(self.data_k), len(self.pilot_k)
        # positions of pilots / data inside the "used" vector
        self.pilot_pos = np.flatnonzero(pilot)
        self.data_pos = np.flatnonzero(~pilot)
        rng = np.random.default_rng(_RNG_SEED)
        self.lts = (1.0 - 2.0 * rng.integers(0, 2, used)).astype(np.complex128)
        self.pilots = (1.0 - 2.0 * rng.integers(0, 2, used))[pilot].astype(np.complex128)
        rng.integers(0, 2, 127)                 # (keeps the later draws unchanged)
        self.polarity = _pilot_polarity()
        sts_sel = (k % STS_PERIOD) == 0
        self.sts = np.zeros(used, np.complex128)
        self.sts[sts_sel] = ((1.0 - 2.0 * rng.integers(0, 2, used))[sts_sel]
                             * np.sqrt(used / max(1, sts_sel.sum())))
        self.scale = n / np.sqrt(used)            # unit average power per sample

    def time_symbol(self, used_values: np.ndarray, with_cp: bool = True) -> np.ndarray:
        x_f = np.zeros(self.n, np.complex128)
        x_f[self.used_bins] = used_values
        x = np.fft.ifft(x_f) * self.scale
        return np.concatenate([x[-self.cp:], x]) if with_cp else x

    def payload_symbol(self, data_values: np.ndarray, index: int) -> np.ndarray:
        v = np.zeros(len(self.used_k), np.complex128)
        v[self.data_pos] = data_values
        v[self.pilot_pos] = self.pilots * self.polarity[index % len(self.polarity)]
        return self.time_symbol(v)

    def header_symbols(self) -> int:
        return -(-fr.HEADER_CODED_BITS // self.n_data)

    def data_symbols(self, coded_bits: int, bps: int) -> int:
        return -(-coded_bits // (self.n_data * bps))


# --------------------------------------------------------------------------- #
# Transmitter
# --------------------------------------------------------------------------- #
_PAD_BITS = np.random.default_rng(_RNG_SEED + 1).integers(0, 2, 8191).astype(np.uint8)


class OfdmModulator(Modulator):
    def __init__(self, params: ModemParams, fs: float):          # noqa: D107 (no super)
        self.p = params
        self.fs = fs
        self.lay = OfdmLayout(params)
        pts, labels = constellation(params.ofdm_mod)
        w = 1 << np.arange(labels.shape[1] - 1, -1, -1)
        self._by_value = np.empty(len(pts), np.complex128)
        self._by_value[labels @ w] = pts
        self._weights = w
        lay = self.lay
        self._preamble = np.concatenate([lay.time_symbol(lay.sts), lay.time_symbol(lay.lts),
                                         lay.time_symbol(lay.lts)])
        self.ramp = min(lay.cp, 8)

    def gap_samples(self, gap_s: float) -> int:
        return max(int(gap_s * self.fs), 2 * self.lay.sym)

    @staticmethod
    def _pad(bits: np.ndarray, total: int) -> np.ndarray:
        out = _PAD_BITS[np.arange(total) % len(_PAD_BITS)].copy()
        out[: len(bits)] = bits
        return out

    def frame_samples(self, header: fr.Header) -> int:
        lay = self.lay
        n_data = lay.data_symbols(fr.body_coded_bits(header), self.p.bits_per_symbol)
        return (3 + lay.header_symbols() + n_data) * lay.sym + self.ramp

    def frame(self, header: fr.Header, payload: bytes) -> np.ndarray:
        lay, bps = self.lay, self.p.bits_per_symbol
        bits = fr.coded_bits(header, payload)
        hbits, bbits = bits[: fr.HEADER_CODED_BITS], bits[fr.HEADER_CODED_BITS:]
        n_hdr = lay.header_symbols()
        # pad the last header / data symbol with random bits (ignored by the
        # receiver): constant padding puts hundreds of subcarriers in phase, one
        # huge peak that would set the peak normalization (up to 28 dB crest
        # factor for N=1024 instead of ~12 dB)
        hb = self._pad(hbits, n_hdr * lay.n_data)
        parts = [self._preamble]
        for j in range(n_hdr):
            parts.append(lay.payload_symbol(1.0 - 2.0 * hb[j * lay.n_data:(j + 1) * lay.n_data],
                                            j))
        n_data = lay.data_symbols(len(bbits), bps)
        db = self._pad(bbits, n_data * lay.n_data * bps)
        vals = self._by_value[db.reshape(-1, bps) @ self._weights].reshape(n_data, lay.n_data)
        for j in range(n_data):
            parts.append(lay.payload_symbol(vals[j], n_hdr + j))
        # soft burst edges: the ramp-up lies in the STS cyclic prefix; the ramp-down
        # is a tapered cyclic postfix (continuation of the last symbol), so no
        # symbol body is distorted
        parts.append(parts[-1][lay.cp:lay.cp + self.ramp].copy())
        x = np.concatenate(parts)
        r = 0.5 - 0.5 * np.cos(np.pi * np.arange(self.ramp) / self.ramp)
        x[: self.ramp] *= r
        x[-self.ramp:] *= r[::-1]
        return x


# --------------------------------------------------------------------------- #
# Receiver
# --------------------------------------------------------------------------- #
TRACK_T = 2                 # channel tracking window: +/- symbols
TRACK_F = 1                 # ... and +/- subcarriers
TRACK_ITER = 2
TRACK_MU = 0.5              # causal pass: channel update per symbol
TRACK_STALE = 1.5           # track if the errors of the last third exceed the first's
LINE_MAX = 4                # spectral lines removed per chunk
LINE_PROMINENCE = 10.0      # 10 dB above the median spectrum on both sides,
LINE_ISOLATION = 5.0        # 7 dB above the strongest few bins nearby (no comb),
LINE_SEGMENTS = 4           # ... in the average of the chunk's quarters,
LINE_GAP_AGREE = 40.0       # gap fit kept unless 16 dB off the chunk-wide fit
LINE_BLOCK = 64             # ... and in the quietest of these blocks (not a burst)


def cancel_lines(x: np.ndarray, max_lines: int = LINE_MAX) -> np.ndarray:
    """Subtract up to ``max_lines`` stationary sinusoids (CW carriers, spurs, DC).

    A line is a bin that stands LINE_PROMINENCE above the median spectrum on *both*
    sides (so the edges of a wideband signal never qualify) and LINE_ISOLATION
    above the strongest few bins near it, in the average periodogram of
    LINE_SEGMENTS parts of the chunk. A carrier is there all the time and gains
    the segment length in one bin: one 30 dB below a 1024-subcarrier signal is
    still ~12 dB clear, yet as strong as the subcarrier it lands on. The random
    peaks of a data spectrum (up to ~27 dB in a single periodogram at high SNR)
    average down over the segments. A short frame sent cyclically is periodic,
    which makes it a comb of lines: those have strong neighbours, and none of them
    is there in the silent gaps between frames, where a carrier still is. Each line's frequency is then refined from the
    phase drift between segments and the least-squares sinusoid over the whole
    chunk is subtracted: no filtering, so no inter-symbol/-carrier interference.
    """
    L = len(x)
    K = LINE_SEGMENTS if L >= 4096 * LINE_SEGMENTS else 1
    seg = L // K
    if seg < 512:
        return x
    nfft = 1 << int(np.ceil(np.log2(2 * seg)))
    X = np.abs(np.fft.fft(x[:K * seg].reshape(K, seg), nfft, axis=1)) ** 2
    off = np.arange(8, 128)
    # Welch average of the segments: a carrier keeps its level, the random peaks
    # of noise / data average down. Prominence against the median of both
    # neighbourhoods
    Xw = X.mean(axis=0)
    top = np.argpartition(Xw, -16 * max_lines)[-16 * max_lines:]
    lo = Xw[(top[:, None] - off[None, :]) % nfft]
    hi = Xw[(top[:, None] + off[None, :]) % nfft]
    floor = LINE_PROMINENCE * np.maximum(np.median(lo, axis=1), np.median(hi, axis=1))
    # a comb of lines (periodic signal) has several comparable neighbours within
    # +/-128 bins, so the 97th percentile sits at line level; a few random data
    # peaks do not lift it
    near = LINE_ISOLATION * np.percentile(np.concatenate([lo, hi], axis=1), 97, axis=1)
    score = Xw[top] / np.maximum(np.maximum(floor, near), 1e-30)
    order = np.argsort(score)[::-1]
    lines: list[int] = []
    for i in order:
        if score[i] < 1 or len(lines) >= max_lines:
            break
        k = int(top[i])
        if any(min(abs(k - j), nfft - abs(k - j)) < 16 for j in lines):
            continue
        lines.append(k)
    if not lines:
        return x
    n = np.arange(L)
    nb = L // LINE_BLOCK
    x = x.copy()

    def refine(w: float, v: np.ndarray) -> float:
        # coarse-to-fine: the ambiguity of a phase step over s samples is pi / s
        for s_len in sorted({seg, L // 2}):
            m = L // s_len * s_len
            for _ in range(2):
                z = (v[:m] * np.exp(-1j * w * n[:m])).reshape(-1, s_len).sum(axis=1)
                w += float(np.angle(np.sum(np.conj(z[:-1]) * z[1:]))) / s_len
        return w

    def blocks(v: np.ndarray) -> np.ndarray:
        return v[:nb * LINE_BLOCK].reshape(nb, LINE_BLOCK).mean(axis=1)

    for k in lines:
        w = refine(2 * np.pi * k / nfft, x)
        ph = np.exp(1j * w * n)
        a = np.vdot(ph, x) / L
        # a carrier is on all the time; a line of a periodic transmission (a short
        # frame sent cyclically is a comb of lines, some standing out) vanishes in
        # the silent gaps between frames (>= 2 OFDM symbols): require the line in
        # the quietest blocks too (block power measured without the line itself)
        pw = blocks(np.abs(x - a * ph) ** 2)
        quiet = pw <= np.percentile(pw, 10)
        blk = blocks(x * np.conj(ph))
        if np.mean(np.abs(blk[quiet]) ** 2) < 0.25 * abs(a) ** 2:
            continue
        # Over the whole chunk the fit also picks up the projection of the signal
        # onto the line (~ -19 dB re the one subcarrier under it for N=1024: enough
        # to break 64/256QAM there). Between bursts there is no signal, so when the
        # chunk has silent gaps the line is fitted on those.
        gaps = pw < 4 * np.mean(pw[quiet])
        if np.mean(pw[quiet]) < 0.1 * np.median(pw) and gaps.sum() >= 8:
            # the chunk-wide frequency is far better than half a cycle over the
            # chunk, so the phase of the gap blocks unwraps safely: fit a line to
            # it at the blocks' true times (gaps are not evenly spread)
            tb = (np.flatnonzero(gaps) + 0.5) * LINE_BLOCK
            wg = w
            for _ in range(2):
                bg = blocks(x * np.exp(-1j * wg * n))[gaps]
                wg += float(np.polyfit(tb, np.unwrap(np.angle(bg)), 1, w=np.abs(bg))[0])
            # the gap frequency is clean either way; compare amplitudes at it
            ph = np.exp(1j * wg * n)
            ag = blocks(x * np.conj(ph))[gaps].mean()
            a = np.vdot(ph, x) / L
            leak = np.mean(np.abs(x - a * ph) ** 2) / L          # E|projection|^2
            # Chunk-wide fits deviate from the gap fit by the signal's projection
            # plus quantization effects (a carrier only a few LSB strong is
            # dithered by the signal in bursts only), seen at up to ~20x the
            # expected projection power. Far beyond (measured: ~80x for a carrier
            # quantized under a signal of ~2 LSB) the carrier really differs
            # between gaps and bursts, and the chunk-wide fit matches the bursts.
            if abs(ag - a) ** 2 < LINE_GAP_AGREE * leak:
                a = ag
        x -= a * ph
    return x


class OfdmReceiver:
    """Streaming burst receiver, same interface as :class:`modem.PacketReceiver`."""

    def __init__(self, params: ModemParams, fs: float):
        self.p = params
        self.fs = fs
        self.lay = lay = OfdmLayout(params)
        self.demap = Demapper(params.ofdm_mod)
        self.demap_hdr = Demapper("BPSK")
        self.lag = lay.n // STS_PERIOD                  # autocorrelation lag
        self.win = lay.n // 2                           # autocorrelation window
        self.lts_t = lay.time_symbol(lay.lts, with_cp=False)
        self.backoff = min(lay.cp // 4, 8)              # FFT window starts inside the CP
        self.search = lay.cp + 16                       # timing search half-width
        self.n_hdr = lay.header_symbols()
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(0, np.complex64)
        self._abs0 = 0
        self._last_end = -1
        self.stats = RxStats()

    # No channel filter / DC blocker in the signal path: any filter whose impulse
    # response is longer than the cyclic prefix causes inter-carrier interference
    # (an error floor for 64/256QAM). The FFT itself rejects out-of-band noise,
    # and the DC subcarrier is unused. Narrowband carriers (spurs, CW, a nearby
    # unmodulated transmitter) are subtracted instead: a tone is periodic at every
    # lag, so it would pin the Schmidl-Cox metric at 1 and hide every preamble.
    def _frontend(self, x: np.ndarray) -> np.ndarray:
        return cancel_lines(np.asarray(x, np.complex128)).astype(np.complex64)

    def _hdr_span(self) -> int:
        """Samples from the STS start to the end of the header symbols (+ margin)."""
        return (3 + self.n_hdr) * self.lay.sym + self.search + self.lay.cp

    def process(self, x: np.ndarray) -> list[DecodedFrame]:
        if len(x) == 0:
            return []
        self._buf = np.concatenate([self._buf, self._frontend(np.asarray(x))])
        need = self._hdr_span() + self.lag + self.win
        if len(self._buf) < need:
            return []
        frames, defer = self._scan()
        L = len(self._buf)
        keep_from = L - need
        if defer is not None:
            keep_from = min(keep_from, defer - self.search)
        keep_from = max(0, keep_from)
        self._buf = self._buf[keep_from:]
        self._abs0 += keep_from
        return frames

    # -------------------------------------------------------------- detection
    def _metric(self, r: np.ndarray):
        """Schmidl-Cox: P(d) = sum conj(r[d+m]) r[d+m+lag], M = |P|^2 / (E1 E2)."""
        lag, w = self.lag, self.win
        # remove DC (LO leakage) for detection only: a constant looks periodic
        r = r.astype(np.complex128)
        r = r - r.mean()
        prod = np.conj(r[:-lag]) * r[lag:]
        c = np.concatenate([[0], np.cumsum(prod)])
        p = c[w:] - c[:-w]                                   # len = len(r) - lag - w + 1
        e = np.concatenate([[0], np.cumsum(np.abs(r) ** 2)])
        n = len(p)
        e1 = e[w:w + n] - e[:n]
        e2 = e[lag + w:lag + w + n] - e[lag:lag + n]
        den = e1 * e2
        floor = max(float(den.max()) * 1e-8, 1e-30) if n else 1e-30
        m = np.abs(p) ** 2 / np.maximum(den, floor)
        return np.clip(m, 0.0, 1.0), p

    def _scan(self):
        lay = self.lay
        r = self._buf
        L = len(r)
        m, pp = self._metric(r)
        self.stats.rho_max = float(np.sqrt(m.max())) if len(m) else 0.0
        above = m > self.p.threshold ** 2
        holding = m > 0.5 * self.p.threshold ** 2        # hysteresis: plateau end
        edges = np.flatnonzero(np.diff(above.astype(np.int8)) == 1) + 1
        if len(above) and above[0]:
            edges = np.concatenate([[0], edges])
        frames, defer = [], None
        # ideal plateau: cp + N/4 + 1 samples, up to ~cp + N with the partial-window
        # rise (silence before the burst) and decay; a longer one is a periodic
        # interferer (CW tone, residual DC), not a preamble
        plateau_max = lay.cp + lay.n + 8
        for e in edges:
            if self._abs0 + e <= self._last_end:
                continue
            if e + self._hdr_span() + plateau_max >= L:
                defer = e
                break
            falls = np.flatnonzero(~holding[e:e + plateau_max + 1])
            if len(falls) == 0:
                self._last_end = self._abs0 + e + plateau_max
                continue
            stop = e + int(falls[0])
            if stop - e < max(2, lay.cp // 4):            # noise blip, not a plateau
                continue
            res = self._demod(r, e, stop, pp, m)
            if res == "defer":
                defer = e
                break
            if res is not None:
                frames.append(res)
        return frames, defer

    # ------------------------------------------------------------ demodulation
    def _demod(self, r: np.ndarray, e: int, stop: int, pp: np.ndarray, m: np.ndarray):
        lay, fs, st = self.lay, self.fs, self.stats
        n, cp, sym = lay.n, lay.cp, lay.sym
        L = len(r)
        # coarse CFO from the plateau (range +/- fs / (2 lag) = +/- 2 subcarriers)
        cfo = float(np.angle(np.sum(pp[e:stop]))) * fs / (2 * np.pi * self.lag)
        # the plateau ends when the window reaches the (random) LTS, at
        # STS start + cp + N/4 + 1. Past that point k of the W products are
        # uncorrelated, so M decays as Mp ((W - k) / W)^2: the hysteresis level
        # is crossed k = W (1 - sqrt(level / Mp)) samples late (~0.28 N, more
        # than the search window for large N), so step back by that much.
        level = 0.5 * self.p.threshold ** 2
        mp = max(float(np.percentile(m[e:stop], 75)), level)
        late = int(round(self.win * (1 - np.sqrt(level / mp))))
        expect = stop - late - (cp + n // STS_PERIOD + 1) + sym + cp
        a = max(0, expect - self.search)
        b = expect + self.search + n
        if b + sym + n > L:
            return "defer"
        idx = np.arange(a, b + sym + n)
        seg = r[a:b + sym + n] * np.exp(-2j * np.pi * cfo / fs * idx)
        c = np.abs(np.correlate(seg[: b - a + 1], self.lts_t, mode="valid"))
        en = np.convolve(np.abs(seg[: b - a + 1]) ** 2, np.ones(n), mode="valid")
        rho = c / np.sqrt(np.maximum(en, 1e-30) * np.sum(np.abs(self.lts_t) ** 2))
        j = int(np.argmax(rho))
        if rho[j] < 0.5:
            self._last_end = self._abs0 + stop                  # not an OFDM preamble
            return None
        t0 = a + j                                              # LTS1 body start
        if t0 < self.backoff:
            self._last_end = self._abs0 + stop
            return None
        # fine CFO from the two LTS copies (+/- fs / (2 sym))
        l1 = seg[j:j + n]
        l2 = seg[j + sym:j + sym + n]
        cfo += float(np.angle(np.vdot(l1, l2))) * fs / (2 * np.pi * sym)

        def fft_at(start_abs: int, count: int) -> np.ndarray:
            """FFTs of ``count`` consecutive symbols whose body starts at start_abs."""
            starts = start_abs - self.backoff + np.arange(count) * sym
            ii = starts[:, None] + np.arange(n)[None, :]
            y = r[ii] * np.exp(-2j * np.pi * cfo / fs * ii)
            return np.fft.fft(y, axis=1)[:, lay.used_bins] / lay.scale

        lts = fft_at(t0, 2)
        h = (lts[0] + lts[1]) / 2 / lay.lts
        noise = max(float(np.mean(np.abs(lts[0] - lts[1]) ** 2)) / 2, 1e-12)
        h_mag2 = np.maximum(np.abs(h) ** 2, 1e-12)

        # header
        first = t0 + 2 * sym
        if first - self.backoff + self.n_hdr * sym > L:
            return "defer"
        z_h = self._equalize(fft_at(first, self.n_hdr), h, 0)
        w_h = (h_mag2[lay.data_pos] / noise)
        soft_h = self._soft(z_h, w_h, self.demap_hdr)
        hdr = fr.parse_header(soft_h)
        if hdr is None:
            st.header_fail += 1
            self._last_end = self._abs0 + stop       # a later candidate may still be it
            return None
        nb = fr.body_coded_bits(hdr)
        n_data = lay.data_symbols(nb, self.p.bits_per_symbol)
        end = first + (self.n_hdr + n_data) * sym
        if end - self.backoff + n > L:
            return "defer"
        y = fft_at(first, self.n_hdr + n_data)
        z = self._equalize(y, h, 0)[self.n_hdr:]
        soft = self._soft(z, w_h, self.demap)
        res = fr.parse_body(hdr, soft)
        if res is None and n_data >= 3 and self._stale(z):
            # the channel changed during the frame (Doppler fading): decision-
            # directed re-estimation, only tried when the CRC fails (frames that
            # decode are never touched) and the errors grow along the frame
            for zt, wt in self._track(y, h, lts, hdr, z, noise):
                res = fr.parse_body(hdr, self._soft(zt, wt, self.demap))
                if res is not None:
                    z = zt
                    break
        zf = z.ravel()
        dec = self.demap.nearest(zf)
        snr = 10 * np.log10(1.0 / max(float(np.mean(np.abs(zf - dec) ** 2)), 1e-12))
        st.cfo_hz, st.snr_db = cfo, snr
        st.view = {"kind": "psk", "symbols": zf[:: max(1, len(zf) // 3000)].astype(np.complex64)}
        start_abs = self._abs0 + e
        self._last_end = self._abs0 + end
        # BPSK header subcarriers, then the data subcarriers of the body
        symbols = np.concatenate([z_h.ravel(), zf]).astype(np.complex64)
        n_samples = end - e
        if res is None:
            st.crc_fail += 1
            return DecodedFrame(hdr, b"", False, cfo, snr, float(rho[j]), start_abs,
                                symbols=symbols, n_samples=n_samples)
        payload, corrected = res
        st.frames_ok += 1
        st.fec_corrected += corrected
        st.fec_name = fr.F.FEC_NAMES.get(hdr.fec, "?") + (" + interleaver" if hdr.interleave
                                                         else "")
        return DecodedFrame(hdr, payload, True, cfo, snr, float(rho[j]), start_abs, corrected,
                            symbols=symbols, n_samples=n_samples)

    def _equalize(self, y: np.ndarray, h: np.ndarray, first_index: int) -> np.ndarray:
        """Zero-forcing equalizer + pilot-based phase correction. Returns the data
        subcarriers.

        Per symbol, the weighted pilot phase gives the common phase error (residual
        CFO, phase noise). The phase *slope* across subcarriers (timing drift from
        the sampling-clock offset) is estimated per symbol too, but those
        estimates are noisy with few pilots, and the drift is linear in time, so
        a straight line fitted over all symbols of the frame is used instead."""
        lay = self.lay
        z = y / h
        k = lay.pilot_k.astype(np.float64)
        wgt = np.abs(h[lay.pilot_pos]) ** 2
        pol = lay.polarity[(first_index + np.arange(len(z))) % len(lay.polarity)]
        zp = z[:, lay.pilot_pos] * np.conj(lay.pilots)[None, :] * pol[:, None]
        cpe = np.angle(np.sum(zp * wgt[None, :], axis=1))           # common phase error
        k_ref = np.average(k, weights=wgt) if lay.n_pilot else 0.0
        slope = np.zeros(len(z))
        if lay.n_pilot >= 2:
            kc = k - k_ref
            resid = np.angle(zp * np.exp(-1j * cpe)[:, None])
            raw = (resid * (wgt * kc)[None, :]).sum(1) / max(np.sum(wgt * kc ** 2), 1e-12)
            if len(z) >= 3:
                j = np.arange(len(z))
                a, b = np.polyfit(j, raw, 1)
                slope = a * j + b
            else:
                slope = np.full(len(z), raw.mean())
        kd = lay.data_k.astype(np.float64)
        phase = cpe[:, None] + slope[:, None] * (kd[None, :] - k_ref)
        return z[:, lay.data_pos] * np.exp(-1j * phase)

    def _stale(self, z: np.ndarray) -> bool:
        """True if the decision errors grow along the frame: the channel estimate
        of the training symbols went stale. Noise alone (or a static channel)
        gives the same error level throughout: tracking would not help."""
        err = np.mean(np.abs(z - self.demap.nearest(z.ravel()).reshape(z.shape)) ** 2, axis=1)
        third = max(1, len(err) // 3)
        return float(err[-third:].mean()) > TRACK_STALE * float(err[:third].mean()) + 1e-12

    def _track(self, y: np.ndarray, h: np.ndarray, lts: np.ndarray, hdr: fr.Header,
               z_data: np.ndarray, noise: float):
        """Decision-directed channel tracking for time-varying channels.

        Reference symbols: the two LTS, the header symbols (known exactly once the
        header has decoded), the pilots, and the decisions on the data. A causal
        pass first decides symbol by symbol with the channel tracked so far; then
        the channel of every cell is the least-squares fit sum(conj(s) y) /
        sum(|s|^2) over a small time x frequency window around it (following a
        fading channel while averaging the noise of the window's cells), and the
        frame is equalized again with a per-symbol common phase correction and
        per-cell soft weights |H|^2 / noise. Yields (z, weights) per attempt."""
        lay = self.lay
        n_sym = y.shape[0]
        pol = lay.polarity[np.arange(n_sym) % len(lay.polarity)]
        ref = np.zeros_like(y)
        ref[:, lay.pilot_pos] = lay.pilots[None, :] * pol[:, None]
        hb = 1.0 - 2.0 * OfdmModulator._pad(fr.header_coded_bits(hdr),
                                            self.n_hdr * lay.n_data).astype(np.float64)
        ref[: self.n_hdr, lay.data_pos] = hb.reshape(self.n_hdr, lay.n_data)
        kt = np.ones(2 * TRACK_T + 1)
        kf = np.ones(2 * TRACK_F + 1)

        def fsmooth(v: np.ndarray) -> np.ndarray:
            return np.convolve(v, kf, mode="same")

        # 1) causal pass: each symbol is decided with the channel tracked up to the
        #    previous one (decisions with the stale LTS estimate go wrong as soon
        #    as the channel has moved), then the channel is updated from it
        hk = h.copy()
        dec = np.empty_like(z_data)
        zs = np.empty((n_sym, lay.n_data), np.complex128)
        ws = np.empty((n_sym, lay.n_data))
        for j in range(n_sym):
            zj = y[j] / np.where(np.abs(hk) > 1e-9, hk, 1e-9)
            zp = zj[lay.pilot_pos] * np.conj(ref[j, lay.pilot_pos])
            zj = zj * np.exp(-1j * np.angle(np.sum(zp * np.abs(hk[lay.pilot_pos]) ** 2)))
            zs[j] = zj[lay.data_pos]
            ws[j] = np.abs(hk[lay.data_pos]) ** 2 / noise
            if j >= self.n_hdr:
                dec[j - self.n_hdr] = zs[j]
                ref[j, lay.data_pos] = self.demap.nearest(zs[j])
            sj = ref[j]
            obs = fsmooth(np.conj(sj) * y[j]) / np.maximum(fsmooth(np.abs(sj) ** 2), 1e-12)
            hk = (1 - TRACK_MU) * hk + TRACK_MU * obs
        yield zs[self.n_hdr:], ws[self.n_hdr:]

        # 2) non-causal refinement: least squares over a time x frequency window
        #    around every cell, with the decisions of the previous pass
        yy = np.concatenate([lts, y])                          # LTS rows first
        for _ in range(TRACK_ITER):
            # the decisions were made after equalization with h and the CPE:
            # re-apply the channel to get the symbol as transmitted
            ref[self.n_hdr:, lay.data_pos] = self.demap.nearest(dec.ravel()).reshape(dec.shape)
            ss = np.concatenate([np.repeat(lay.lts[None, :], 2, axis=0), ref])
            num = np.conj(ss) * yy
            den = np.abs(ss) ** 2
            for ker, ax in ((kt, 0), (kf, 1)):
                num = np.apply_along_axis(np.convolve, ax, num, ker, mode="same")
                den = np.apply_along_axis(np.convolve, ax, den, ker, mode="same")
            hh = (num / np.maximum(den, 1e-12))[2:]
            zt = y / np.where(np.abs(hh) > 1e-9, hh, 1e-9)
            zp = zt[:, lay.pilot_pos] * np.conj(lay.pilots)[None, :] * pol[:, None]
            wp = np.abs(hh[:, lay.pilot_pos]) ** 2
            cpe = np.angle(np.sum(zp * wp, axis=1))
            zt = (zt * np.exp(-1j * cpe)[:, None])[:, lay.data_pos]
            wt = np.abs(hh[:, lay.data_pos]) ** 2 / noise
            dec = zt[self.n_hdr:]
            yield dec, wt[self.n_hdr:]

    @staticmethod
    def _soft(z: np.ndarray, w: np.ndarray, demap: Demapper) -> np.ndarray:
        """Max-log LLRs weighted by the per-subcarrier (or per-cell) SNR."""
        llr = demap.soft(z.ravel()).reshape(z.shape[0], z.shape[1], demap.bps)
        w = w if w.ndim == 2 else w[None, :]
        return (llr * w[:, :, None]).ravel()
