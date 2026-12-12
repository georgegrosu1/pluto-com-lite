"""Fading channel (GMEDS port of cognitive-aether): statistics against theory, streaming,
frequency response, the simulator integration and links through fading."""

import time

import numpy as np
import pytest
from conftest import dispose_window
from scipy import special
from scipy.optimize import brentq

from pluto_com_lite.dsp import fec as F
from pluto_com_lite.dsp import framing as fr
from pluto_com_lite.dsp.fading import (CUSTOM, PROFILES, ChannelConfig, FadingChannel,
                                       doppler_hz, make_channel, speed_kmh, with_new_seed)
from pluto_com_lite.dsp.modem import ModemParams, make_modulator, make_receiver


def _k_from_moments(p):
    """Rician K from the envelope power moments: E[p^2]/E[p]^2 = (K^2+4K+2)/(K+1)^2."""
    g = np.mean(p ** 2) / np.mean(p) ** 2
    return 0.0 if g >= 2 else brentq(lambda k: (k * k + 4 * k + 2) / (k + 1) ** 2 - g, 0, 1e3)


# ------------------------------------------------------------------ statistics
def test_rayleigh_statistics_and_jakes_autocorrelation():
    fs, fd = 20e3, 20.0
    a = FadingChannel(ChannelConfig("rayleigh", doppler_hz=fd, seed=5), fs).coefficients(
        0, int(fs * 600))[0]
    p = np.abs(a) ** 2
    assert abs(p.mean() - 1) < 0.08                         # unit average power
    assert abs(np.mean(p ** 2) / p.mean() ** 2 - 2) < 0.15  # exponential power = Rayleigh
    assert abs(np.mean(a.real * a.imag)) < 0.05             # I / Q uncorrelated
    assert abs(np.mean(a.real ** 2) - np.mean(a.imag ** 2)) < 0.08
    # deep fades: P(p < -10 dB) = 1 - exp(-0.1) = 9.5 % for Rayleigh
    assert 0.07 < np.mean(p < 0.1) < 0.12
    # autocorrelation = J0(2 pi fd tau) (Clarke / Jakes)
    for tau in (0.005, 0.01, 0.02, 0.04):
        lag = int(tau * fs)
        r = np.mean(a[lag:] * np.conj(a[:-lag])).real / np.mean(p)
        assert abs(r - special.j0(2 * np.pi * fd * tau)) < 0.08, tau
    # the Doppler spectrum stays inside +-fd
    s = np.abs(np.fft.fft(a)) ** 2
    f = np.fft.fftfreq(len(a), 1 / fs)
    assert s[np.abs(f) > 1.05 * fd].sum() / s.sum() < 1e-3


@pytest.mark.parametrize("k", [1.0, 4.0, 10.0])
def test_rician_k_factor(k):
    fs = 10e3
    a = FadingChannel(ChannelConfig("rician", doppler_hz=10, k_factor=k, seed=2), fs
                      ).coefficients(0, int(fs * 400))[0]
    p = np.abs(a) ** 2
    assert abs(p.mean() - 1) < 0.06
    assert abs(_k_from_moments(p) - k) < 0.2 * k
    # the direct path (static, f_LOS = 0) is the mean
    assert abs(abs(a.mean()) - np.sqrt(k / (k + 1))) < 0.05


def test_rician_direct_path_doppler_shifts_the_line():
    fs = 2e3
    a = FadingChannel(ChannelConfig("rician", doppler_hz=5, k_factor=20, los_doppler_hz=50),
                      fs).coefficients(0, int(fs * 20))[0]
    s = np.abs(np.fft.fft(a)) ** 2
    f = np.fft.fftfreq(len(a), 1 / fs)
    assert abs(f[np.argmax(s)] - 50) < 0.2


def test_multipath_average_power_is_normalized():
    cfg = ChannelConfig("rayleigh", selective=True, profile="3GPP ETU (urban, 5 us)",
                        doppler_hz=100)
    ch = FadingChannel(cfg, 1e6)
    a = ch.coefficients(0, 2_000_000)
    assert np.allclose(ch.path_power.sum(), 1)
    assert abs(np.mean(np.sum(np.abs(a) ** 2, axis=0)) - 1) < 0.12
    d, g = PROFILES[cfg.profile]
    assert ch.K == len(d) and ch.delays.max() == pytest.approx(5e-6)
    # every path fades independently: correlation between paths is small
    c = np.corrcoef(np.abs(a[0]) ** 2, np.abs(a[1]) ** 2)[0, 1]
    assert abs(c) < 0.15


# ------------------------------------------------------------------- streaming
@pytest.mark.parametrize("cfg,fs", [
    (ChannelConfig("rayleigh", doppler_hz=80), 1e6),                                # flat
    (ChannelConfig("rician", selective=True, doppler_hz=100), 1e6),                 # crossfade
    (ChannelConfig("rayleigh", selective=True, profile="3GPP ETU (urban, 5 us)",
                   doppler_hz=300), 20e6),                                          # long FIR
    (ChannelConfig("rayleigh", selective=True, doppler_hz=3000), 1e6),              # fast fading
    (ChannelConfig("rayleigh", selective=True, doppler_hz=0), 1e6),                 # static
])
def test_block_processing_equals_reference(cfg, fs):
    """Any block split gives the same output as the direct formula
    y[t] = sum_k a_k(t) (h_k * x)[t]."""
    rng = np.random.default_rng(0)
    n = 250_000
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    ref_ch = FadingChannel(cfg, fs)
    a = ref_ch.coefficients(0, n)
    if ref_ch.taps is None:
        ref = a[0] * x
    else:
        m = ref_ch.taps.shape[1]
        xx = np.concatenate([np.zeros(m - 1, np.complex64), x])
        ref = sum(a[k] * np.convolve(xx, ref_ch.taps[k], mode="valid") for k in range(ref_ch.K))
    ch = FadingChannel(cfg, fs)
    parts, t = [], 0
    for size in (1, 999, 65536, 7, 100_000, n):
        parts.append(ch.process(x[t:t + size], t))
        t += size
        if t >= n:
            break
    y = np.concatenate(parts)[:n]
    assert np.max(np.abs(y - ref)) < 1e-4 * np.max(np.abs(ref))


def test_static_two_ray_is_exact_and_has_the_expected_notch():
    cfg = ChannelConfig("rayleigh", selective=True, profile=CUSTOM, custom_delays_ns=(0, 4000),
                        custom_gains_db=(0, 0), doppler_hz=0)
    fs = 1e6
    ch = FadingChannel(cfg, fs)
    a0, a1 = ch.coefficients(0, 1)[:, 0]
    x = np.random.default_rng(1).standard_normal(5000).astype(np.complex64)
    y = ch.process(x, 0)
    d = ch.delay_samples
    ref = a0 * x + a1 * np.concatenate([np.zeros(4), x[:-4]])
    assert np.max(np.abs(y[d:] - ref[:-d])) < 1e-5
    f, h = ch.frequency_response(0, 1000)
    expect = a0 + a1 * np.exp(-2j * np.pi * f * 4e-6)
    assert np.max(np.abs(np.abs(h) - np.abs(expect))) < 1e-6


def test_no_fading_means_no_channel():
    assert make_channel(ChannelConfig("none"), 1e6) is None
    assert make_channel(None, 1e6) is None
    assert isinstance(make_channel(ChannelConfig("rayleigh"), 1e6), FadingChannel)


def test_doppler_is_limited_to_a_tenth_of_fs():
    ch = FadingChannel(ChannelConfig("rayleigh", doppler_hz=50e3), 100e3)
    assert ch.fd == pytest.approx(10e3)


# ---------------------------------------------------------------------- config
def test_config_helpers():
    c = ChannelConfig("rayleigh", selective=True, profile="ITU Pedestrian A", doppler_hz=10)
    d, g = c.paths()
    assert list(d * 1e9) == pytest.approx([0, 110, 190, 410])
    assert c.coherence_time() == pytest.approx(0.0423)
    tau = c.rms_delay_spread()
    assert 30e-9 < tau < 60e-9 and c.coherence_bandwidth() == pytest.approx(1 / (5 * tau))
    assert ChannelConfig().paths()[0].tolist() == [0.0]           # flat: one path
    assert ChannelConfig(doppler_hz=0).coherence_time() == float("inf")
    with pytest.raises(ValueError):
        ChannelConfig(selective=True, profile=CUSTOM, custom_delays_ns=(0, 1),
                      custom_gains_db=(0,)).paths()
    with pytest.raises(ValueError):
        ChannelConfig(selective=True, profile=CUSTOM, custom_delays_ns=(-1,),
                      custom_gains_db=(0,)).paths()
    assert speed_kmh(doppler_hz(50, 433.92e6), 433.92e6) == pytest.approx(50)
    assert speed_kmh(100, 1e9) == pytest.approx(107.9, abs=0.1)
    assert {with_new_seed(c).seed for _ in range(5)} != {c.seed}
    assert "Rayleigh frequency selective" in c.describe()
    assert ChannelConfig().describe().startswith("AWGN")


# ------------------------------------------------------------------- simulator
def _tx_block_powers(cfg, n_blocks=40):
    from pluto_com_lite.device import SimulatedRadio
    r = SimulatedRadio()
    r.set_channel(cfg)
    r.configure_rx(433.92e6, 1e6, 1e6, "manual", 30, 1 << 14)
    r.configure_tx(433.92e6, 1e6, 1e6, 0)
    t = np.arange(1 << 14)
    r.tx_start(np.exp(2j * np.pi * 0.05 * t).astype(np.complex64) * 0.5)   # CW 50 kHz
    p = []
    for _ in range(n_blocks):
        r._clock0 = None
        x = r.rx()
        X = np.abs(np.fft.fft(x)) ** 2
        k = int(round((0.05e6 + cfg.cfo_hz) / 1e6 * len(x)))
        p.append(10 * np.log10(X[k - 2:k + 3].sum()))
    r.tx_stop()
    return np.array(p)


def test_simulator_applies_fading_and_path_loss():
    base = _tx_block_powers(ChannelConfig())
    assert np.ptp(base) < 1.0                              # no fading: steady level
    faded = _tx_block_powers(ChannelConfig("rayleigh", doppler_hz=30, seed=3))
    assert np.ptp(faded) > 8.0                             # Rayleigh: deep, varying fades
    lossy = _tx_block_powers(ChannelConfig(path_loss_db=65))
    assert np.median(base) - np.median(lossy) == pytest.approx(20, abs=1.0)


def test_simulator_reuses_the_channel_until_it_changes():
    from pluto_com_lite.device import SimulatedRadio
    r = SimulatedRadio()
    assert r.fader(1e6) is None
    r.set_channel(ChannelConfig("rayleigh"))
    f1 = r.fader(1e6)
    assert f1 is r.fader(1e6) and f1 is not r.fader(2e6)
    r.set_channel(ChannelConfig("rayleigh", selective=True, profile=CUSTOM,
                                custom_delays_ns=(0, 1), custom_gains_db=(0,)))
    assert r.fader(1e6) is None                            # invalid custom profile: ignored


# ------------------------------------------------------------------------ links
def _link(params, cfg, fs=1e6, reps=12, snr_db=30, seed=4, code=F.FEC_NONE, inter=False):
    frames = fr.fragment(fr.KIND_TEXT, b"fading link test " * 12, 1, code, inter)
    mod = make_modulator(params, fs)
    tx = mod.transmission(frames * reps, gap_s=0.003).astype(np.complex64)
    ch = make_channel(cfg, fs)
    y = ch.process(tx, 0) if ch else tx
    rng = np.random.default_rng(seed)
    noise = np.sqrt(0.5 * np.mean(np.abs(tx) ** 2) / 10 ** (snr_db / 10))
    y = (y + noise * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))
         ).astype(np.complex64)
    rx = make_receiver(params, fs)
    ok = 0
    for i in range(0, len(y), 50000):
        ok += sum(f.ok for f in rx.process(y[i:i + 50000]))
    return ok, len(frames) * reps


def test_slow_rician_flat_fading_keeps_the_link():
    ok, n = _link(ModemParams("QPSK", 125e3),
                  ChannelConfig("rician", doppler_hz=2, k_factor=10, seed=7))
    assert ok >= 0.9 * n


def test_ofdm_beats_single_carrier_in_frequency_selective_fading():
    """ETU (5 us) at 1 MSPS is strongly frequency selective for a ~770 kHz signal: with
    FEC + interleaving the OFDM equalizer copes, the single-carrier receiver (no
    equalizer) suffers inter-symbol interference."""
    ok_o = ok_s = n_o = n_s = 0
    for seed in (11, 13):                                  # two channel realizations
        cfg = ChannelConfig("rayleigh", selective=True, profile="3GPP ETU (urban, 5 us)",
                            doppler_hz=1, seed=seed)
        o, no = _link(ModemParams("OFDM", ofdm_mod="QPSK"), cfg, code=F.FEC_GOLAY24, inter=True)
        sc, ns = _link(ModemParams("QPSK", 500e3), cfg, code=F.FEC_GOLAY24, inter=True)
        ok_o, n_o, ok_s, n_s = ok_o + o, n_o + no, ok_s + sc, n_s + ns
    assert ok_o / n_o >= 0.9
    assert ok_s / n_s < 0.5


# ---------------------------------------------------------------------- the UI
def test_channel_tab_and_status_lines(qt_app, monkeypatch):
    from pluto_com_lite.ui import main_window as mw
    monkeypatch.setattr(mw, "scan_devices", lambda: [])
    win = mw.MainWindow(initial_uri="sim:")
    try:
        tabs, ct = win.tabs, win.channel_tab
        idx = tabs.indexOf(ct)
        assert idx == 1 and not tabs.isTabVisible(idx)              # not connected: hidden
        win._auto_connect("sim:")
        assert tabs.isTabVisible(idx)                                # simulator: shown
        statuses = (win.rx_tab.channel_status, win.spectrum_tab.channel_status)
        assert all(not st.isHidden() for st in statuses)
        panel = ct.panel
        panel.fading.setCurrentIndex(1)                              # Rayleigh
        panel.kind.setCurrentIndex(1)                                # selective
        panel.doppler.setValue(42)
        cfg = win.channel.cfg
        assert cfg.fading == "rayleigh" and cfg.selective and cfg.doppler_hz == 42
        assert win.radio.channel == cfg                              # applied to the radio
        assert all("Rayleigh frequency selective" in st.label.text() for st in statuses)
        panel.profile.setCurrentText(CUSTOM)
        panel.delays.setText("0, 2000")
        panel.gains.setText("0, -3")
        panel._commit()
        assert win.radio.channel.paths()[1].tolist() == [0.0, -3.0]
        # Edit... opens the Channel tab
        win.rx_tab.channel_status.findChildren(mw.QPushButton)[0].click()
        assert tabs.currentWidget() is ct
        # the views evolve on wall-clock time while nothing receives
        ct.reset_views()
        for _ in range(6):
            ct.tick()
            time.sleep(0.03)
        rows = ct._wf[:6]
        assert np.ptp(rows, axis=0).max() > 0.01                     # |H(f, t)| changes
        assert np.isfinite(ct._gain[:6]).all()
        assert "Frequency selective" in panel.info.text() or "flat" in panel.info.text()
        win.disconnect_device()
        assert not tabs.isTabVisible(idx)
        assert all(st.isHidden() for st in statuses)
    finally:
        dispose_window(win)
