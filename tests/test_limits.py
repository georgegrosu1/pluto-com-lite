"""Theory-based validation rules and spectrum planning."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pluto_com_lite import limits as L  # noqa: E402
from pluto_com_lite.dsp import signals as sig  # noqa: E402
from pluto_com_lite.dsp import spectrum as sp  # noqa: E402

LIM = L.HwLimits(rx_lo_min=70e6, rx_lo_max=6e9, tx_lo_min=70e6, tx_lo_max=6e9,
                 rx_bw_max=56e6, tx_bw_max=40e6)


def levels(issues):
    return [i.level for i in issues]


def test_valid_rf_has_no_errors():
    assert not L.has_errors(L.validate_rf("RX", 433.92e6, 1e6, 1e6, LIM))


def test_lo_out_of_range_error_with_fix():
    iss = L.validate_rf("TX", 10e6, 1e6, 1e6, LIM)
    assert L.has_errors(iss) and iss[0].fix["lo"] == LIM.tx_lo_min


def test_bw_wider_than_fs_warns():
    iss = L.validate_rf("RX", 433e6, 2e6, 10e6, LIM)
    assert L.WARNING in levels(iss) and any(i.fix.get("bw") == 2e6 for i in iss)


def test_usb_limit_warning_and_fir_info():
    assert any("USB" in i.message for i in L.validate_rf("RX", 1e9, 20e6, 20e6, LIM))
    assert any("FIR" in i.message for i in L.validate_rf("RX", 1e9, 1e6, 1e6, LIM))


def test_tone_nyquist():
    assert L.has_errors(L.validate_baseband_tone([600e3], 1e6, 1e6))      # > fs/2
    assert L.has_errors(L.validate_baseband_tone([300e3], 1e6, 400e3))    # outside RF filter
    assert not L.has_errors(L.validate_baseband_tone([100e3], 1e6, 1e6))


def test_modem_sps_integer_and_minimum():
    iss = L.validate_modem("QPSK", 300e3, 1e6, 1e6, 0.35, 1, 1e3, "TX")   # 3.33 sps
    err = [i for i in iss if i.is_error]
    assert err and abs(1e6 / err[0].fix["symbol_rate"] - round(1e6 / err[0].fix["symbol_rate"])) < 1e-9
    assert L.has_errors(L.validate_modem("BPSK", 1e6, 1e6, 1e6, 0.35, 1, 1e3, "TX"))  # 1 sps


def test_modem_occupied_bandwidth_vs_fs_and_filter():
    # FSK h=1 at 250 kBd: Carson BW = 500 kHz -> fits 1 MSPS but not a 300 kHz TX filter
    iss = L.validate_modem("2FSK", 250e3, 1e6, 300e3, 0.35, 1.0, 1e3, "TX")
    assert any(i.is_error and i.field == "bw" for i in iss)
    # discriminator wrap: dev + cfo >= fs/2
    iss = L.validate_modem("2FSK", 250e3, 1e6, 1e6, 0.35, 3.0, 200e3, "RX")
    assert any(i.is_error and i.field == "max_cfo" for i in iss)


def test_psk_cfo_estimator_range():
    iss = L.validate_modem("QPSK", 125e3, 1e6, 1e6, 0.35, 1, 130e3, "RX")   # > fs/8
    assert any(i.is_error and i.field == "max_cfo" for i in iss)


def test_shared_sample_rate():
    assert L.has_errors(L.validate_shared_rate(2e6, True, 1e6))
    assert not L.has_errors(L.validate_shared_rate(1e6, True, 1e6))
    assert not L.has_errors(L.validate_shared_rate(2e6, False, 1e6))


def test_digital_clipping():
    assert L.has_errors(L.validate_digital_level(0.5, 3.0))
    assert not L.has_errors(L.validate_digital_level(-3, 3.0))


def test_spec_range_note():
    assert any("datasheet" in i.message for i in L.validate_rf("RX", 100e6, 2e6, 2e6, LIM))
    assert not any("datasheet" in i.message for i in L.validate_rf("RX", 900e6, 2e6, 2e6, LIM))


def test_coherent_tone():
    w = sig.tones([100e3], 1e6)
    n = len(w.iq)
    f = w.actual_freqs[0]
    assert abs(f * n / 1e6 - round(f * n / 1e6)) < 1e-9
    # wrap-around is phase continuous: last->first sample step equals the normal step
    step = np.angle(w.iq[1] / w.iq[0])
    wrap = np.angle(w.iq[0] / w.iq[-1])
    assert abs(step - wrap) < 1e-4


def test_sweep_plan_covers_span():
    plan = sp.SweepPlan.build(87.5e6, 108e6, 5e6, 4096, 0.8, 70e6, 6e9)
    assert plan.n_steps == 6
    covered = []
    for c in plan.centers:
        f, sl = plan.step_bins(c)
        covered.append((f[sl][0], f[sl][-1]))
    assert covered[0][0] <= 87.5e6 + 5e6 / 4096 and covered[-1][1] >= 108e6 - 5e6 / 4096
    for (a0, a1), (b0, b1) in zip(covered, covered[1:]):
        assert b0 - a1 <= 2 * 5e6 / 4096          # no gaps between steps
    single = sp.SweepPlan.build(430e6, 440e6, 12.5e6, 4096, 0.8, 70e6, 6e9)
    assert single.single


def test_power_normalization():
    n = 1 << 14
    x = np.exp(2j * np.pi * 0.1 * np.arange(n)).astype(np.complex64)   # full-scale tone
    p = sp.power_spectrum_db(x, 4096, "Flat-top")
    assert abs(p.max()) < 0.1                                             # reads 0 dBFS


def test_ofdm_checks():
    ok = L.validate_ofdm(64, 0.25, 48, 8, "QPSK", 1e6, 1e6, 20e3, "RX")
    assert not L.has_errors(ok)
    # carrier offset beyond the +/-2 subcarrier range of the training symbol
    iss = L.validate_ofdm(1024, 0.25, 800, 8, "QPSK", 1e6, 1e6, 20e3, "RX")
    err = [i for i in iss if i.level == L.ERROR and i.field == "max_cfo"]
    assert err and err[0].fix["max_cfo"] < 2 * 1e6 / 1024
    # odd / too many used subcarriers, too few pilots, wider than fs
    assert L.has_errors(L.validate_ofdm(64, 0.25, 63, 8, "QPSK", 1e6, 1e6, 0, "TX"))
    assert any(i.field == "ofdm_pilot_spacing" and i.level == L.ERROR
               for i in L.validate_ofdm(64, 0.25, 16, 64, "QPSK", 1e6, 1e6, 0, "TX"))
    assert any(i.field == "bw" for i in L.validate_ofdm(64, 0.25, 48, 8, "QPSK", 1e6, 0.5e6, 0,
                                                        "TX"))


def test_high_order_qam_needs_oversampling():
    iss = L.validate_modem("256QAM", 250e3, 1e6, 1e6, 0.35, 1, 1e3, "TX")     # 4 sps
    assert any(i.level == L.WARNING and i.field == "symbol_rate" for i in iss)
    assert not any(i.field == "symbol_rate" and i.level == L.WARNING
                   for i in L.validate_modem("256QAM", 50e3, 1e6, 1e6, 0.35, 1, 1e3, "TX"))
