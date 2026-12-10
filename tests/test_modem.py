"""Offline modem tests: TX -> impaired channel -> streaming RX (no hardware)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pluto_com_lite import media  # noqa: E402
from pluto_com_lite.dsp import fec as F  # noqa: E402
from pluto_com_lite.dsp import framing as fr  # noqa: E402
from pluto_com_lite.dsp.modem import (Demapper, ModemParams,  # noqa: E402
                                      constellation, make_modulator, make_receiver,
                                      soft_demap)

FS = 1_000_000


def channel(x, fs, cfo, snr_db, rng, lead=12345, tail=20000, taps=None):
    x = np.concatenate([np.zeros(lead), x, np.zeros(tail)]).astype(np.complex128)
    if taps is not None:
        x = np.convolve(x, taps)[:len(x)]
    n = np.arange(len(x))
    x = x * np.exp(1j * (2 * np.pi * cfo / fs * n + rng.uniform(0, 2 * np.pi))) * 0.3
    sig_p = np.mean(np.abs(x[x != 0]) ** 2)
    noise_p = sig_p / 10 ** (snr_db / 10)
    x += np.sqrt(noise_p / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x.astype(np.complex64)


def run_link(params, data, cfo, snr_db, seed=1, kind=fr.KIND_TEXT, repeats=1,
             code=F.FEC_NONE, interleave=False, taps=None):
    rng = np.random.default_rng(seed)
    frames = fr.fragment(kind, data, msg_id=42, fec=code, interleave=interleave)
    mod = make_modulator(params, FS)
    tx = mod.transmission(frames * repeats, gap_s=0.002)
    assert len(tx) == mod.transmission_samples(frames * repeats, 0.002)
    rx_sig = channel(tx, FS, cfo, snr_db, rng, taps=taps)
    rx = make_receiver(params, FS)
    asm = fr.Reassembler()
    msgs, decoded = [], []
    pos = 0
    while pos < len(rx_sig):
        n = int(rng.integers(5000, 70000))
        for f in rx.process(rx_sig[pos:pos + n]):
            decoded.append(f)
            if f.ok:
                m, _ = asm.add(f.header, f.payload)
                if m:
                    msgs.append(m)
        pos += n
    return msgs, decoded, rx


@pytest.mark.parametrize("mod,rate,cfo", [
    ("2FSK", 50e3, 7e3), ("GFSK", 50e3, -9e3), ("BPSK", 125e3, 11e3), ("QPSK", 125e3, -6e3),
    ("BPSK", 250e3, 3e3), ("QPSK", 62.5e3, 2.5e3), ("8PSK", 125e3, 2e3), ("16QAM", 125e3, -2e3),
    ("64QAM", 50e3, 1.5e3), ("256QAM", 50e3, -1e3),
])
def test_text_link(mod, rate, cfo):
    p = ModemParams(modulation=mod, symbol_rate=rate, max_cfo=20e3)
    text = ("Hello Pluto! " * 40).encode()          # 520 bytes -> 3 fragments
    msgs, decoded, rx = run_link(p, text, cfo, snr_db={"8PSK": 20, "16QAM": 24, "64QAM": 34,
                                                       "256QAM": 42}.get(mod, 15))
    assert len(msgs) == 1, (decoded, rx.stats)
    assert msgs[0].data == text
    assert rx.stats.crc_fail == 0
    assert abs(rx.stats.cfo_hz - cfo) < 500


def test_file_and_repeats():
    p = ModemParams(modulation="QPSK", symbol_rate=125e3)
    payload = media.pack(media.MEDIA_FILE, 0, "test.bin", b"", bytes(range(256)) * 3)
    msgs, decoded, _ = run_link(p, payload, 1e3, 18, kind=fr.KIND_FILE, repeats=3)
    assert len(msgs) == 1 and msgs[0].repeats == 3
    dec = media.unpack(msgs[0].data)
    assert dec.name == "test.bin" and dec.data == bytes(range(256)) * 3
    assert sum(d.ok for d in decoded) == 4 * 3


@pytest.mark.parametrize("code", sorted(F.FEC_NAMES))
@pytest.mark.parametrize("mod", ["2FSK", "QPSK", "16QAM"])
def test_fec_link(mod, code):
    p = ModemParams(modulation=mod, symbol_rate=50e3 if mod == "2FSK" else 125e3)
    data = bytes(np.random.default_rng(5).integers(0, 256, 700, dtype=np.uint8))
    msgs, decoded, rx = run_link(p, data, 3e3, {"16QAM": 24}.get(mod, 15),
                                 kind=fr.KIND_FILE, code=code, interleave=code != F.FEC_NONE)
    assert len(msgs) == 1 and msgs[0].data == data
    assert all(d.header.fec == code for d in decoded if d.ok)


def test_fec_helps_at_low_snr():
    """QPSK near the noise floor: Golay must recover clearly more frames than no FEC."""
    p = ModemParams(modulation="QPSK", symbol_rate=125e3)
    data = bytes(np.random.default_rng(6).integers(0, 256, 4800, dtype=np.uint8))
    ok = {}
    for code in (F.FEC_NONE, F.FEC_GOLAY24):
        _, decoded, rx = run_link(p, data, 2e3, 1.5, seed=4, kind=fr.KIND_FILE, code=code,
                                  interleave=code != F.FEC_NONE)
        ok[code] = rx.stats.frames_ok
    assert ok[F.FEC_GOLAY24] >= 15 and ok[F.FEC_GOLAY24] >= ok[F.FEC_NONE] + 8, ok


def test_noise_only_no_false_frames():
    for mod in ("2FSK", "BPSK", "QPSK", "8PSK", "16QAM", "256QAM", "OFDM"):
        p = ModemParams(modulation=mod, symbol_rate=125e3)
        rx = make_receiver(p, FS)
        rng = np.random.default_rng(3)
        for _ in range(20):
            x = (rng.standard_normal(65536) + 1j * rng.standard_normal(65536)).astype(np.complex64)
            assert not [f for f in rx.process(x) if f.ok]


# ------------------------------------------------------------------ QAM / OFDM
@pytest.mark.parametrize("mod", ["16QAM", "64QAM", "256QAM"])
def test_qam_constellation_and_fast_demapper(mod):
    pts, labels = constellation(mod)
    assert abs(np.mean(np.abs(pts) ** 2) - 1) < 1e-9 and len(set(np.round(pts, 9))) == len(pts)
    d = np.abs(pts[:, None] - pts[None, :])
    np.fill_diagonal(d, 9)
    nn = np.isclose(d, d.min())
    assert ((labels[:, None, :] != labels[None, :, :]).sum(-1)[nn] == 1).all()   # Gray
    assert np.mean(pts ** 4).real < 0                    # 4th-power carrier recovery works
    r = np.random.default_rng(0).standard_normal(400) * 0.7 + 0.7j * np.random.default_rng(1) \
        .standard_normal(400)
    dm = Demapper(mod)
    assert np.allclose(dm.soft(r), soft_demap(r, pts, labels))
    assert np.allclose(dm.nearest(r), pts[np.argmin(np.abs(r[:, None] - pts[None, :]), axis=1)])


@pytest.mark.parametrize("nfft,used,sub,snr", [
    (64, 48, "BPSK", 10), (64, 48, "QPSK", 15), (128, 100, "16QAM", 22), (256, 200, "64QAM", 30),
    (512, 400, "256QAM", 38), (1024, 800, "QPSK", 15),
])
def test_ofdm_link(nfft, used, sub, snr):
    p = ModemParams(modulation="OFDM", ofdm_nfft=nfft, ofdm_used=used, ofdm_mod=sub,
                    max_cfo=1e3)
    data = bytes(np.random.default_rng(nfft).integers(0, 256, 1500, dtype=np.uint8))
    cfo = 0.7 * FS / nfft                                # within +/- 2 subcarrier spacings
    msgs, decoded, rx = run_link(p, data, cfo, snr, kind=fr.KIND_FILE)
    assert len(msgs) == 1 and msgs[0].data == data, rx.stats
    assert rx.stats.crc_fail == 0 and rx.stats.header_fail == 0
    assert abs(rx.stats.cfo_hz - cfo) < 0.02 * FS / nfft


def test_ofdm_survives_multipath_single_carrier_does_not():
    taps = np.array([1.0, 0, 0, 0.5j, 0, 0, -0.3])         # echoes within the 16-sample CP
    data = bytes(np.random.default_rng(8).integers(0, 256, 2000, dtype=np.uint8))
    p = ModemParams(modulation="OFDM", ofdm_mod="16QAM", max_cfo=1e3)
    msgs, _, rx = run_link(p, data, 3e3, 28, kind=fr.KIND_FILE, taps=taps)
    assert len(msgs) == 1 and msgs[0].data == data and rx.stats.crc_fail == 0
    echoes = np.zeros(61, complex)
    echoes[[0, 30, 60]] = [1, 0.5j, -0.3]                 # same echoes, 1.5 and 3 symbols late
    sc = ModemParams(modulation="QPSK", symbol_rate=50e3)
    msgs, _, _ = run_link(sc, data, 3e3, 28, kind=fr.KIND_FILE, taps=echoes)
    assert not msgs


def test_ofdm_fec_gain():
    p = ModemParams(modulation="OFDM", ofdm_mod="16QAM", max_cfo=1e3)
    data = bytes(np.random.default_rng(9).integers(0, 256, 4800, dtype=np.uint8))
    ok = {}
    for code in (F.FEC_NONE, F.FEC_GOLAY24):
        _, _, rx = run_link(p, data, 2e3, 15, seed=3, kind=fr.KIND_FILE, code=code,
                            interleave=code != F.FEC_NONE)
        ok[code] = rx.stats.frames_ok
    assert ok[F.FEC_GOLAY24] >= 18 and ok[F.FEC_GOLAY24] >= ok[F.FEC_NONE] + 10, ok


@pytest.mark.parametrize("interferer", ["tone", "dc"])
def test_ofdm_no_false_frames_on_periodic_interference(interferer):
    rx = make_receiver(ModemParams(modulation="OFDM"), FS)
    rng = np.random.default_rng(5)
    n = np.arange(65536)
    for _ in range(20):
        x = rng.standard_normal(65536) + 1j * rng.standard_normal(65536)
        x += 10 * np.exp(2j * np.pi * 0.07 * n) if interferer == "tone" else 5
        assert not [f for f in rx.process(x.astype(np.complex64)) if f.ok]


@pytest.mark.parametrize("nfft,used,sir_db", [(64, 48, 0), (64, 48, -20), (1024, 800, 20),
                                              (1024, 800, -20)])
def test_ofdm_with_cw_interferer_in_band(nfft, used, sir_db):
    """A carrier is periodic at every lag (it pins the Schmidl-Cox metric at 1):
    the receiver must cancel it, even when it is stronger than the signal."""
    p = ModemParams(modulation="OFDM", ofdm_nfft=nfft, ofdm_used=used, max_cfo=1e3)
    frames = fr.fragment(fr.KIND_FILE, bytes(range(256)) * 4, msg_id=1)
    sig = channel(make_modulator(p, FS).transmission(frames, 0.002), FS, 0.6 * FS / nfft, 25,
                  np.random.default_rng(3))
    a = np.sqrt(np.mean(np.abs(sig) ** 2) * 10 ** (-sir_db / 10))
    sig = sig + (a * np.exp(2j * np.pi * -0.29 * np.arange(len(sig)))).astype(np.complex64)
    rx = make_receiver(p, FS)
    ok = sum(f.ok for i in range(0, len(sig), 65536) for f in rx.process(sig[i:i + 65536]))
    assert ok == len(frames), rx.stats


def test_ofdm_line_canceller_leaves_signals_alone():
    from pluto_com_lite.dsp.ofdm import cancel_lines
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(65536) + 1j * rng.standard_normal(65536)
    assert np.array_equal(cancel_lines(noise), noise)
    # high-SNR 1024-OFDM has ~27 dB random spectral peaks; a short frame sent
    # cyclically is a comb of lines: neither may be touched
    for nfft, used, data in [(1024, 800, bytes(3000)), (64, 48, b"hi")]:
        p = ModemParams(modulation="OFDM", ofdm_nfft=nfft, ofdm_used=used, ofdm_mod="256QAM")
        w = make_modulator(p, FS).transmission(fr.fragment(fr.KIND_TEXT, data, msg_id=1), 5e-4)
        x = np.tile(w, 65536 // len(w) + 2)[:65536].astype(np.complex128)
        x *= np.exp(2j * np.pi * 3e3 / FS * np.arange(len(x)))
        x += 1e-3 * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
        assert np.array_equal(cancel_lines(x), x)
    n = np.arange(65536)
    tone = 30 * np.exp(2j * np.pi * 0.1234567 * n + 1)
    assert np.mean(np.abs(cancel_lines(noise + tone) - noise) ** 2) < 1e-3


@pytest.mark.parametrize("nfft,used", [(64, 48), (1024, 800), (2048, 1600)])
def test_ofdm_crest_factor(nfft, used):
    """Padding must not put subcarriers in phase: the waveform is peak-normalized,
    so one large peak would cost the whole transmission its power."""
    p = ModemParams(modulation="OFDM", ofdm_nfft=nfft, ofdm_used=used)
    for data in (b"hi", bytes(3000)):
        w = make_modulator(p, FS).transmission(fr.fragment(fr.KIND_FILE, data, msg_id=3), 0.002)
        on = np.abs(w) > 1e-6
        assert -10 * np.log10(np.mean(np.abs(w[on]) ** 2)) < 13
