"""Offline modem tests: TX -> impaired channel -> streaming RX (no hardware)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pluto_com_lite import media  # noqa: E402
from pluto_com_lite.dsp import fec as F  # noqa: E402
from pluto_com_lite.dsp import framing as fr  # noqa: E402
from pluto_com_lite.dsp.modem import Modulator, ModemParams, PacketReceiver  # noqa: E402

FS = 1_000_000


def channel(x, fs, cfo, snr_db, rng, lead=12345, tail=20000):
    x = np.concatenate([np.zeros(lead), x, np.zeros(tail)]).astype(np.complex128)
    n = np.arange(len(x))
    x = x * np.exp(1j * (2 * np.pi * cfo / fs * n + rng.uniform(0, 2 * np.pi))) * 0.3
    sig_p = np.mean(np.abs(x[x != 0]) ** 2)
    noise_p = sig_p / 10 ** (snr_db / 10)
    x += np.sqrt(noise_p / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x.astype(np.complex64)


def run_link(params, data, cfo, snr_db, seed=1, kind=fr.KIND_TEXT, repeats=1,
             code=F.FEC_NONE, interleave=False):
    rng = np.random.default_rng(seed)
    frames = fr.fragment(kind, data, msg_id=42, fec=code, interleave=interleave)
    tx = Modulator(params, FS).transmission(frames * repeats, gap_s=0.002)
    rx_sig = channel(tx, FS, cfo, snr_db, rng)
    rx = PacketReceiver(params, FS)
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
])
def test_text_link(mod, rate, cfo):
    p = ModemParams(modulation=mod, symbol_rate=rate, max_cfo=20e3)
    text = ("Hello Pluto! " * 40).encode()          # 520 bytes -> 3 fragments
    msgs, decoded, rx = run_link(p, text, cfo, snr_db={"8PSK": 20, "16QAM": 24}.get(mod, 15))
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
    for mod in ("2FSK", "BPSK", "QPSK", "8PSK", "16QAM"):
        p = ModemParams(modulation=mod, symbol_rate=125e3)
        rx = PacketReceiver(p, FS)
        rng = np.random.default_rng(3)
        for _ in range(20):
            x = (rng.standard_normal(65536) + 1j * rng.standard_normal(65536)).astype(np.complex64)
            assert not [f for f in rx.process(x) if f.ok]
