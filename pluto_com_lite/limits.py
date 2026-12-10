"""Hardware limits of the ADALM-PLUTO and validation rules derived from
sampling / transmission theory.

Every check returns :class:`Issue` objects instead of raising, so the UI can
show *why* a configuration is rejected and offer an automatic fix.

Theory recap used by the checks
-------------------------------
* Complex (I/Q) baseband sampling at ``fs`` observes the band
  ``[LO - fs/2, LO + fs/2)``: the Nyquist band is ``fs`` wide (not fs/2 as for
  real sampling). Any baseband frequency ``|f| >= fs/2`` aliases.
* The AD936x digital half-band / FIR decimators roll off near the band edges,
  so only ~80 % of ``fs`` is flat and alias-free in practice.
* The analog RF low-pass filter (``rf_bandwidth``) is the anti-alias filter: it
  should not be (much) wider than ``fs``, and it must be at least as wide as
  the occupied bandwidth of the signal or it will distort it.
* Pulse-shaped digital signals need an integer number of samples per symbol
  ``sps = fs / Rs`` (>= 2 by Nyquist, >= 4 for reliable timing recovery) and
  an occupied bandwidth ``Rs (1 + beta)`` (PSK, RRC) or ``Rs (1 + h)``
  (FSK, Carson's rule) that fits inside both ``fs`` and the RF filter.
* RX and TX on the AD936x share one baseband clock: they must run at the same
  sample rate when both are active.
* The 12-bit DAC/ADC clip at full scale: the digital peak must stay below
  0 dBFS (mind the PAPR of the waveform).
* OFDM splits the band into N subcarriers spaced fs/N. The cyclic prefix must
  outlast the channel's delay spread (echoes), the carrier offset must stay
  within the training symbol's estimation range, the occupied bandwidth
  (used + 1) fs/N must fit the filters, and the pilots must be dense enough
  to track the phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Any

ERROR = "error"
WARNING = "warning"
INFO = "info"


@dataclass
class Issue:
    level: str
    message: str
    field: str | None = None
    fix: dict[str, Any] = dc_field(default_factory=dict)

    @property
    def is_error(self) -> bool:
        return self.level == ERROR


def has_errors(issues: list[Issue]) -> bool:
    return any(i.is_error for i in issues)


@dataclass
class HwLimits:
    """Limits of the connected device (defaults = stock AD9363 Pluto)."""

    rx_lo_min: float = 325e6
    rx_lo_max: float = 3.8e9
    tx_lo_min: float = 325e6
    tx_lo_max: float = 3.8e9
    fs_min: float = 521e3            # pyadi-iio loads a x4 FIR below 2.083 MSPS
    fs_fir_threshold: float = 2_083_333.0
    fs_max: float = 61.44e6
    rx_bw_min: float = 200e3
    rx_bw_max: float = 20e6
    tx_bw_min: float = 200e3
    tx_bw_max: float = 20e6
    rx_gain_min: float = -3.0
    rx_gain_max: float = 71.0
    tx_att_min: float = -89.75
    tx_att_max: float = 0.0
    tx_att_step: float = 0.25
    usb_max_continuous: float = 6.0e6  # measured ~7 MSPS on USB 2.0, keep margin
    spec_lo_min: float = 325e6         # AD9363 datasheet range (chip fitted on the Pluto)
    spec_lo_max: float = 3.8e9
    usable_fraction: float = 0.8       # flat part of the digital filter passband
    max_cyclic_samples: int = 1 << 22  # keep cyclic TX buffers in a safe size
    gain_modes: tuple[str, ...] = ("manual", "slow_attack", "fast_attack", "hybrid")

    @property
    def lo_min(self) -> float:
        return max(self.rx_lo_min, self.tx_lo_min)

    @property
    def lo_max(self) -> float:
        return min(self.rx_lo_max, self.tx_lo_max)


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def fmt_hz(f: float) -> str:
    a = abs(f)
    if a >= 1e9:
        return f"{f / 1e9:.6g} GHz"
    if a >= 1e6:
        return f"{f / 1e6:.6g} MHz"
    if a >= 1e3:
        return f"{f / 1e3:.6g} kHz"
    return f"{f:.4g} Hz"


def fmt_sps(fs: float) -> str:
    return f"{fs / 1e6:.6g} MSPS"


# --------------------------------------------------------------------------- #
# RF front-end checks
# --------------------------------------------------------------------------- #
def validate_rf(direction: str, lo: float, fs: float, bw: float, lim: HwLimits,
                streaming: bool = True) -> list[Issue]:
    """Checks common to RX and TX: LO range, sample rate, RF filter."""
    issues: list[Issue] = []
    d = direction.upper()
    lo_min = lim.rx_lo_min if d == "RX" else lim.tx_lo_min
    lo_max = lim.rx_lo_max if d == "RX" else lim.tx_lo_max
    bw_min = lim.rx_bw_min if d == "RX" else lim.tx_bw_min
    bw_max = lim.rx_bw_max if d == "RX" else lim.tx_bw_max

    if not lo_min <= lo <= lo_max:
        issues.append(Issue(ERROR, f"{d} LO {fmt_hz(lo)} is outside the device range "
                                   f"{fmt_hz(lo_min)} - {fmt_hz(lo_max)}.", "lo",
                            {"lo": min(max(lo, lo_min), lo_max)}))

    if not lim.fs_min <= fs <= lim.fs_max:
        issues.append(Issue(ERROR, f"Sample rate {fmt_sps(fs)} is outside "
                                   f"{fmt_sps(lim.fs_min)} - {fmt_sps(lim.fs_max)}.", "fs",
                            {"fs": min(max(fs, lim.fs_min), lim.fs_max)}))
        return issues
    if fs < lim.fs_fir_threshold:
        issues.append(Issue(INFO, f"Below {fmt_sps(lim.fs_fir_threshold)} the AD936x needs a "
                                  "x4 decimating/interpolating FIR; it is loaded automatically "
                                  "(and is shared by RX and TX).", "fs"))
    if streaming and fs > lim.usb_max_continuous:
        issues.append(Issue(WARNING, f"{fmt_sps(fs)} exceeds what USB 2.0 can stream continuously "
                                     f"(~{fmt_sps(lim.usb_max_continuous)}): there will be gaps "
                                     "between buffers. Fine for spectrum snapshots, not for "
                                     "continuous demodulation.", "fs"))

    if not bw_min <= bw <= bw_max:
        issues.append(Issue(ERROR, f"{d} RF bandwidth {fmt_hz(bw)} is outside "
                                   f"{fmt_hz(bw_min)} - {fmt_hz(bw_max)}.", "bw",
                            {"bw": min(max(bw, bw_min), bw_max, fs)}))
    elif bw > fs * 1.001:
        issues.append(Issue(WARNING, f"RF filter ({fmt_hz(bw)}) is wider than the sampled band "
                                     f"({fmt_hz(fs)}): energy between fs/2 and BW/2 is only "
                                     "rejected by the digital filters and may alias. "
                                     "Recommended: BW <= fs.", "bw",
                            {"bw": max(bw_min, min(fs, bw_max))}))

    if lo_min <= lo <= lo_max and not lim.spec_lo_min <= lo <= lim.spec_lo_max:
        issues.append(Issue(INFO, f"{fmt_hz(lo)} is outside the AD9363 datasheet range "
                                  f"({fmt_hz(lim.spec_lo_min)} - {fmt_hz(lim.spec_lo_max)}) that "
                                  "the Pluto's chip is specified for (AD9364 mode): sensitivity, "
                                  "noise and spurs are not guaranteed there.", "lo"))
    if d == "RX" and lo < 600e6:
        issues.append(Issue(INFO, "Below ~600 MHz the AD936x mixer also responds at 3x and 5x "
                                  "the LO and the Pluto has no preselector: strong signals there "
                                  "can show up as spurious responses that move with the LO. Use "
                                  "an external band-pass filter for accurate measurements.", "lo"))
    edge_lo, edge_hi = lo - fs / 2, lo + fs / 2
    if lo_min <= lo <= lo_max and (edge_lo < lo_min or edge_hi > lo_max):
        issues.append(Issue(INFO, "Part of the observed band lies outside the tuning range; "
                                  "performance there is unspecified.", "lo"))
    return issues


def validate_rx_gain(mode: str, gain: float, lim: HwLimits) -> list[Issue]:
    issues: list[Issue] = []
    if mode not in lim.gain_modes:
        issues.append(Issue(ERROR, f"Unknown gain mode '{mode}'.", "gain_mode",
                            {"gain_mode": "manual"}))
    if mode == "manual" and not lim.rx_gain_min <= gain <= lim.rx_gain_max:
        issues.append(Issue(ERROR, f"RX gain {gain:.1f} dB outside {lim.rx_gain_min:.0f} - "
                                   f"{lim.rx_gain_max:.0f} dB at this LO.", "gain",
                            {"gain": min(max(gain, lim.rx_gain_min), lim.rx_gain_max)}))
    return issues


def validate_tx_attenuation(att: float, lim: HwLimits) -> list[Issue]:
    issues: list[Issue] = []
    if not lim.tx_att_min <= att <= lim.tx_att_max:
        issues.append(Issue(ERROR, f"TX attenuation must be within {lim.tx_att_min} - "
                                   f"{lim.tx_att_max} dB (hardware gain is <= 0).", "att",
                            {"att": min(max(att, lim.tx_att_min), lim.tx_att_max)}))
    elif abs(att / lim.tx_att_step - round(att / lim.tx_att_step)) > 1e-6:
        issues.append(Issue(INFO, f"TX attenuation is set in {lim.tx_att_step} dB steps; "
                                  "the value will be rounded.", "att",
                            {"att": round(att / lim.tx_att_step) * lim.tx_att_step}))
    return issues


def validate_shared_rate(fs: float, tx_active: bool, tx_fs: float | None,
                         who: str = "RX") -> list[Issue]:
    """RX and TX share the AD936x baseband PLL / FIR chain."""
    if tx_active and tx_fs is not None and abs(fs - tx_fs) > 1.0:
        return [Issue(ERROR, f"TX is running at {fmt_sps(tx_fs)}. RX and TX share one baseband "
                             f"clock on the AD936x, so {who} must use the same sample rate "
                             "(or stop TX first).", "fs", {"fs": tx_fs})]
    return []


# --------------------------------------------------------------------------- #
# Signal checks (TX waveform and modem)
# --------------------------------------------------------------------------- #
def validate_baseband_tone(freqs: list[float], fs: float, bw: float) -> list[Issue]:
    issues: list[Issue] = []
    for f in freqs:
        if abs(f) >= fs / 2:
            issues.append(Issue(ERROR, f"Tone offset {fmt_hz(f)} violates Nyquist: |f| must be "
                                       f"< fs/2 = {fmt_hz(fs / 2)}; it would alias to "
                                       f"{fmt_hz(((f + fs / 2) % fs) - fs / 2)}.", "tone"))
        elif abs(f) > bw / 2:
            issues.append(Issue(ERROR, f"Tone offset {fmt_hz(f)} is outside the TX RF filter "
                                       f"(+/-{fmt_hz(bw / 2)}): it will be attenuated.", "tone",
                                {"bw": None}))
        elif abs(f) > 0.4 * fs:
            issues.append(Issue(WARNING, f"Tone offset {fmt_hz(f)} is near the band edge; the "
                                         "interpolation filters attenuate above ~0.4 fs.", "tone"))
        if abs(f) < 1e3:
            issues.append(Issue(WARNING, "Tone within 1 kHz of the LO: it overlaps the LO "
                                         "leakage / DC-offset spur at the carrier.", "tone"))
    if freqs and all(abs(f) < fs / 2 for f in freqs) and any(abs(f) >= 1e3 for f in freqs):
        issues.append(Issue(INFO, "Quadrature (IQ) imbalance creates a weak image at -f "
                                  "(typically 40-50 dB below the tone).", "tone"))
    return issues


def validate_occupied_bw(occ_bw: float, fs: float, rf_bw: float, direction: str,
                         label: str = "Signal") -> list[Issue]:
    issues: list[Issue] = []
    if occ_bw > fs:
        issues.append(Issue(ERROR, f"{label} occupies {fmt_hz(occ_bw)} but complex sampling at "
                                   f"{fmt_sps(fs)} only covers {fmt_hz(fs)} (Nyquist): it would "
                                   "alias onto itself.", "fs", {"fs": occ_bw / 0.8}))
    elif occ_bw > 0.8 * fs:
        issues.append(Issue(WARNING, f"{label} occupies {occ_bw / fs:.0%} of fs; the digital "
                                     "filters roll off beyond ~80 %, the band edges will be "
                                     "attenuated.", "fs", {"fs": occ_bw / 0.8}))
    if occ_bw > rf_bw * 1.0001:
        level = ERROR if direction.upper() == "TX" else WARNING
        issues.append(Issue(level, f"{label} occupies {fmt_hz(occ_bw)} but the {direction} RF "
                                   f"filter is only {fmt_hz(rf_bw)} wide.", "bw",
                            {"bw": occ_bw * 1.1}))
    return issues


def validate_digital_level(peak_dbfs: float, papr_db: float) -> list[Issue]:
    issues: list[Issue] = []
    if peak_dbfs > 0.0:
        issues.append(Issue(ERROR, f"Digital peak {peak_dbfs:+.1f} dBFS: the DAC would clip "
                                   f"(waveform PAPR is {papr_db:.1f} dB). Reduce the level.",
                            "level", {"level": -1.0}))
    elif peak_dbfs > -0.5:
        issues.append(Issue(WARNING, "Digital peak within 0.5 dB of full scale; interpolation "
                                     "filter overshoot may clip.", "level", {"level": -1.0}))
    return issues


LINEAR_MODS = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "256QAM")
CARRIER_M = {"BPSK": 2, "QPSK": 4, "8PSK": 8, "16QAM": 4, "64QAM": 4, "256QAM": 4}
REQUIRED_SNR_DB = {"BPSK": 9, "QPSK": 12, "8PSK": 17, "16QAM": 19, "64QAM": 25, "256QAM": 31}


def _snr_note(modulation: str) -> list[Issue]:
    if REQUIRED_SNR_DB.get(modulation, 0) <= REQUIRED_SNR_DB["QPSK"]:
        return []
    return [Issue(INFO, f"{modulation} packs more bits per symbol but needs about "
                        f"{REQUIRED_SNR_DB[modulation]} dB SNR for a bit error rate of 1e-4 "
                        f"(QPSK: ~{REQUIRED_SNR_DB['QPSK']} dB); combine it with FEC on weak "
                        "links.", "modulation")]


def validate_ofdm(nfft: int, cp_fraction: float, used: int, pilot_spacing: int,
                  sub_mod: str, fs: float, rf_bw: float, max_cfo: float,
                  direction: str) -> list[Issue]:
    issues: list[Issue] = []
    df = fs / nfft
    cp = max(1, int(round(nfft * cp_fraction)))
    if used % 2 or used < 8 or used > nfft - 2:
        fix = int(min(max(8, used), nfft - 2)) // 2 * 2
        issues.append(Issue(ERROR, f"Used subcarriers must be even and within 8 - {nfft - 2} "
                                   f"for a {nfft}-point FFT.", "ofdm_used", {"ofdm_used": fix}))
        return issues
    sp = max(1, pilot_spacing)
    pilots = sum(1 for i in range(used) if i % sp == sp // 2)
    data = used - pilots
    if pilots < 2:
        issues.append(Issue(ERROR, f"Only {pilots} pilot(s): at least 2 are needed to track the "
                                   "phase (common error and slope across subcarriers).",
                            "ofdm_pilot_spacing", {"ofdm_pilot_spacing": max(2, used // 4)}))
    elif sp > 16:
        issues.append(Issue(WARNING, f"One pilot every {sp} subcarriers: phase tracking gets "
                                     "noisy; 4-12 is typical.", "ofdm_pilot_spacing",
                            {"ofdm_pilot_spacing": 8}))
    if data < 4:
        issues.append(Issue(ERROR, "Fewer than 4 data subcarriers.", "ofdm_pilot_spacing"))
    occ = (used + 1) * df
    issues += validate_occupied_bw(occ, fs, rf_bw, direction, "OFDM signal")
    cp_s = cp / fs
    if cp < 4:
        issues.append(Issue(WARNING, f"Cyclic prefix of {cp} samples ({cp_s * 1e6:.2f} us) "
                                     "barely covers the AD936x filter impulse response; echoes "
                                     "will cause inter-symbol interference.", "ofdm_cp"))
    else:
        issues.append(Issue(INFO, f"OFDM: {used} subcarriers spaced {fmt_hz(df)} "
                                  f"({data} data, {pilots} pilots), symbol "
                                  f"{(nfft + cp) / fs * 1e6:.1f} us; the cyclic prefix absorbs "
                                  f"echoes up to {cp_s * 1e6:.2f} us (~{cp_s * 3e8:.0f} m path "
                                  "difference).", "ofdm"))
    if direction.upper() == "RX" and max_cfo >= 1.8 * df:
        issues.append(Issue(ERROR, f"Max frequency offset {fmt_hz(max_cfo)}: the OFDM training "
                                   f"symbol only resolves +/-{fmt_hz(2 * df)} (2 subcarrier "
                                   "spacings). Lower the offset range, use a smaller FFT or a "
                                   "higher sample rate.", "max_cfo", {"max_cfo": 1.5 * df}))
    if df < 2e3:
        issues.append(Issue(WARNING, f"Subcarrier spacing {fmt_hz(df)} is narrow: LO phase noise "
                                     "and residual frequency offset cause inter-carrier "
                                     "interference. Prefer >= 2 kHz.", "ofdm_nfft"))
    issues += _snr_note(sub_mod)
    issues.append(Issue(INFO, "OFDM has a high peak-to-average ratio (~10 dB): for the same "
                              "digital peak the average power is lower than single carrier.",
                        "level"))
    return issues


def validate_modem(modulation: str, symbol_rate: float, fs: float, rf_bw: float,
                   rolloff: float, mod_index: float, max_cfo: float,
                   direction: str) -> list[Issue]:
    issues: list[Issue] = []
    if symbol_rate <= 0:
        return [Issue(ERROR, "Symbol rate must be positive.", "symbol_rate")]
    sps = fs / symbol_rate
    sps_int = max(2, round(sps))
    if abs(sps - round(sps)) > 1e-6:
        issues.append(Issue(ERROR, f"fs / Rs = {sps:.4f} is not an integer number of samples "
                                   f"per symbol. Nearest valid symbol rate: "
                                   f"{fs / sps_int:.6g} Bd ({sps_int} sps).", "symbol_rate",
                            {"symbol_rate": fs / sps_int}))
    if sps < 2:
        issues.append(Issue(ERROR, f"Only {sps:.2f} samples/symbol: pulse shaping needs >= 2 "
                                   "(Nyquist).", "symbol_rate", {"symbol_rate": fs / 4}))
    elif sps < 4:
        issues.append(Issue(WARNING, f"{sps:.0f} samples/symbol: timing recovery is much more "
                                     "reliable with >= 4.", "symbol_rate",
                            {"symbol_rate": fs / 4}))
    elif sps > 64:
        issues.append(Issue(WARNING, f"{sps:.0f} samples/symbol is very oversampled; frames "
                                     "become long and processing slow. Consider a lower fs.",
                            "symbol_rate"))

    if modulation in LINEAR_MODS:
        if not 0.1 <= rolloff <= 1.0:
            issues.append(Issue(ERROR, "RRC roll-off must be within 0.1 - 1.0.", "rolloff",
                                {"rolloff": 0.35}))
        occ = symbol_rate * (1 + rolloff)
        m = CARRIER_M[modulation]
        issues += _snr_note(modulation)
        if modulation in ("64QAM", "256QAM") and 2 <= sps < 8:
            issues.append(Issue(WARNING, f"{modulation} with {sps:.0f} samples/symbol: symbol "
                                         "timing is only resolved to one sample (up to 1/"
                                         f"{2 * sps:.0f} symbol off), and the resulting ISI "
                                         "limits the SNR. Use >= 8 samples/symbol.",
                                "symbol_rate", {"symbol_rate": fs / 8}))
        if max_cfo * m >= fs / 2:
            issues.append(Issue(ERROR, f"Max frequency offset {fmt_hz(max_cfo)}: the {m}th-power "
                                       f"carrier estimator only covers +/-{fmt_hz(fs / (2 * m))} "
                                       "at this sample rate.", "max_cfo",
                                {"max_cfo": fs / (2 * m) * 0.9}))
    else:
        if not 0.3 <= mod_index <= 5:
            issues.append(Issue(ERROR, "FSK modulation index should be within 0.3 - 5.",
                                "mod_index", {"mod_index": 1.0}))
        elif mod_index < 0.5:
            issues.append(Issue(WARNING, "Modulation index < 0.5: tones are not orthogonal, "
                                         "non-coherent detection loses sensitivity.",
                                "mod_index", {"mod_index": 1.0}))
        occ = symbol_rate * (1 + mod_index)        # Carson: 2*(dev + Rs/2)
        dev = mod_index * symbol_rate / 2
        if dev + max_cfo >= fs / 2:
            issues.append(Issue(ERROR, f"Deviation {fmt_hz(dev)} + max offset {fmt_hz(max_cfo)} "
                                       f"exceeds fs/2: the FM discriminator would wrap.",
                                "max_cfo", {"max_cfo": max(0.0, fs / 2 * 0.8 - dev)}))
    issues += validate_occupied_bw(occ, fs, rf_bw, direction, f"{modulation} signal")
    if direction.upper() == "RX" and occ + 2 * max_cfo > rf_bw * 1.0001:
        issues.append(Issue(WARNING, f"Signal + max frequency offset ({fmt_hz(occ + 2 * max_cfo)}) "
                                     "is wider than the RX RF filter.", "bw",
                            {"bw": (occ + 2 * max_cfo) * 1.1}))
    return issues


# --------------------------------------------------------------------------- #
# Spectrum analyzer checks
# --------------------------------------------------------------------------- #
def validate_spectrum(start: float, stop: float, fs: float, nfft: int, usable_fraction: float,
                      lim: HwLimits, n_steps: int) -> list[Issue]:
    issues: list[Issue] = []
    if stop <= start:
        issues.append(Issue(ERROR, "Stop frequency must be above start frequency.", "span"))
        return issues
    lo_min = lim.rx_lo_min - fs * usable_fraction / 2
    lo_max = lim.rx_lo_max + fs * usable_fraction / 2
    if start < lo_min or stop > lo_max:
        issues.append(Issue(ERROR, f"Range must lie within {fmt_hz(lo_min)} - {fmt_hz(lo_max)} "
                                   "(tuning range +/- half the usable bandwidth).", "span",
                            {"start": max(start, lo_min), "stop": min(stop, lo_max)}))
    if not lim.fs_min <= fs <= lim.fs_max:
        issues.append(Issue(ERROR, f"Sample rate must be within {fmt_sps(lim.fs_min)} - "
                                   f"{fmt_sps(lim.fs_max)}.", "fs"))
    if nfft & (nfft - 1):
        issues.append(Issue(WARNING, "FFT size is not a power of two (slower FFT).", "nfft"))
    if not 0.3 <= usable_fraction <= 0.95:
        issues.append(Issue(ERROR, "Usable fraction of fs must be within 0.3 - 0.95.",
                            "usable"))
    elif usable_fraction > 0.85:
        issues.append(Issue(WARNING, "Using >85 % of fs includes the filter roll-off region; "
                                     "levels near each segment edge will droop.", "usable"))
    if n_steps > 1:
        issues.append(Issue(INFO, f"Span exceeds the usable instantaneous bandwidth "
                                  f"({fmt_hz(fs * usable_fraction)}): sweeping {n_steps} LO steps.",
                            "span"))
    if n_steps > 400:
        issues.append(Issue(WARNING, f"{n_steps} steps per sweep will be slow; increase fs or "
                                     "narrow the span.", "span"))
    return issues
