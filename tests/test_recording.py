"""Saving to disk: SigMF raw IQ, demodulated frames, decoded messages, offline decoding of a
recording, and the RX / spectrum workers recording from the simulator."""

import csv
import json
import os
import time

import numpy as np
import pytest

from pluto_com_lite import recording as R
from pluto_com_lite.dsp import fec as F
from pluto_com_lite.dsp import framing as fr
from pluto_com_lite.dsp.modem import ModemParams, make_modulator, make_receiver

FS = 1_000_000
PARAMS = {
    "2FSK": ModemParams("2FSK", 50e3),
    "QPSK": ModemParams("QPSK", 125e3),
    "16QAM": ModemParams("16QAM", 125e3),
    "OFDM": ModemParams("OFDM", ofdm_mod="QPSK"),
}


def waveform(params, data=b"recording test " * 30, kind=fr.KIND_TEXT, code=F.FEC_GOLAY24):
    frames = fr.fragment(kind, data, msg_id=7, fec=code, interleave=True)
    return frames, make_modulator(params, FS).transmission(frames, gap_s=0.002)


def noisy(x, snr_db=25, lead=5000, seed=3):
    rng = np.random.default_rng(seed)
    x = np.concatenate([np.zeros(lead), x * 0.3, np.zeros(8000)])
    p = 0.09 / 10 ** (snr_db / 10)
    x = x + np.sqrt(p / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x.astype(np.complex64)


# --------------------------------------------------------------------------- SigMF
def test_sigmf_roundtrip_captures_annotations(tmp_path):
    base = str(tmp_path / "rec")
    rec = R.SigMFRecorder(base + ".sigmf-data", 2e6, "test", "Fake Pluto 123",
                          {"gain_db": 40, "core:author": "x"})
    rng = np.random.default_rng(0)
    a = (rng.standard_normal(1000) + 1j * rng.standard_normal(1000)).astype(np.complex64)
    b = (rng.standard_normal(500) + 1j * rng.standard_normal(500)).astype(np.complex64)
    rec.capture(433.92e6, step=0)
    rec.write(a)
    rec.capture(435e6, step=1)
    rec.write(b)
    rec.annotate(100, 200, "text #1 1/1 ok", "SNR 20 dB", 433.8e6, 434.0e6)
    assert rec.close() == 1500

    meta = json.load(open(base + ".sigmf-meta"))
    g = meta["global"]
    assert g["core:datatype"] == "cf32_le" and g["core:sample_rate"] == 2e6
    assert g["core:version"] == R.SIGMF_VERSION and g["core:hw"] == "Fake Pluto 123"
    assert g["pluto:gain_db"] == 40 and g["core:author"] == "x"
    assert any(e["name"] == "pluto" for e in g["core:extensions"])
    caps = meta["captures"]
    assert [c["core:sample_start"] for c in caps] == [0, 1000]
    assert [c["core:frequency"] for c in caps] == [433.92e6, 435e6]
    assert caps[1]["pluto:step"] == 1 and caps[0]["core:datetime"].endswith("Z")
    (ann,) = meta["annotations"]
    assert ann["core:sample_start"] == 100 and ann["core:sample_count"] == 200
    assert ann["core:freq_lower_edge"] < ann["core:freq_upper_edge"]

    for p in (base + ".sigmf-data", base + ".sigmf-meta", base):
        x, fs, m = R.read_iq(p, mmap=False)
        assert fs == 2e6 and np.array_equal(x, np.concatenate([a, b]))
    # raw .cf32 without metadata
    a.tofile(tmp_path / "raw.cf32")
    x, fs, m = R.read_iq(str(tmp_path / "raw.cf32"))
    assert fs is None and m == {} and np.array_equal(x, a)


def test_sigmf_size_limit_and_empty_capture_replaced(tmp_path):
    rec = R.SigMFRecorder(str(tmp_path / "lim"), 1e6, max_bytes=8 * 1500)
    rec.capture(100e6)
    rec.capture(200e6)                     # nothing written yet: replaces the first one
    assert rec.write(np.ones(1000, np.complex64))
    assert not rec.write(np.ones(1000, np.complex64))     # limit reached: truncated
    assert rec.full and rec.n == 1500
    assert not rec.write(np.ones(10, np.complex64))
    rec.close()
    assert os.path.getsize(rec.data_path) == 1500 * 8
    meta = json.load(open(rec.meta_path))
    assert [c["core:frequency"] for c in meta["captures"]] == [200e6]


def test_unique_and_safe_names(tmp_path):
    p = str(tmp_path / "a.txt")
    open(p, "w").close()
    assert R.unique_path(p).endswith("a_1.txt")
    assert R.safe_name("..\\..\\evil:name?.png") == "evil_name_.png"
    assert R.safe_name("") == "received.bin"
    assert R.sigmf_base("x/y.sigmf-meta") == "x/y"


# ------------------------------------------------------------ demodulated frames
@pytest.mark.parametrize("mod", list(PARAMS))
def test_demod_recorder_symbols_and_payloads(tmp_path, mod):
    p = PARAMS[mod]
    data = bytes(range(256)) * 2
    frames, tx = waveform(p, data, kind=fr.KIND_FILE)
    rx = make_receiver(p, FS)
    x = noisy(tx)
    got = []
    for i in range(0, len(x), 30000):
        got += rx.process(x[i:i + 30000])
    assert sum(f.ok for f in got) == len(frames)
    for f in got:
        assert f.symbols is not None and len(f.symbols) > 0 and f.n_samples > 0
    folder = tmp_path / "demod"
    d = R.DemodRecorder(str(folder), {"modem": p, "sample_rate": FS})
    for f in got:
        d.add(f)
    d.close()
    rows = list(csv.DictReader(open(folder / "frames.csv", encoding="utf-8")))
    assert len(rows) == len(got) and all(r["ok"] == "1" for r in rows)
    assert rows[0]["fec"] == F.FEC_NAMES[F.FEC_GOLAY24] and rows[0]["interleave"] == "1"
    sym = np.fromfile(folder / "symbols.cf32", np.complex64)
    assert len(sym) == sum(int(r["symbol_count"]) for r in rows) == d.symbols
    payloads = (folder / "payloads.bin").read_bytes()
    assert payloads == data                             # fragments in order
    for r, f in zip(rows, got):
        off, n = int(r["payload_offset"]), int(r["payload_bytes"])
        assert payloads[off:off + n] == f.payload
    meta = json.load(open(folder / "meta.json"))
    assert meta["modem"]["modulation"] == mod and meta["sample_rate"] == FS
    if mod in ("QPSK", "16QAM", "OFDM"):                 # constellation points near unit power
        assert 0.6 < np.mean(np.abs(sym) ** 2) < 1.6


# ---------------------------------------------------------------- decoded saves
def test_save_message_text_and_files(tmp_path):
    from pluto_com_lite import media
    folder = str(tmp_path / "out")
    msg = fr.Message(fr.KIND_TEXT, 5, "héllo\nworld".encode())
    path, dec = R.save_message(folder, msg)
    assert dec is None and "#5: héllo" in open(path, encoding="utf-8").read()
    R.save_message(folder, fr.Message(fr.KIND_TEXT, 6, b"second"))
    assert open(path, encoding="utf-8").read().count("\n") == 3

    blob = media.pack(media.MEDIA_FILE, 0, "../../data.bin", b"", b"\x00\x01binary" * 50, True)
    m = fr.Message(fr.KIND_FILE, 9, blob)
    p1, d1 = R.save_message(folder, m)
    p2, _ = R.save_message(folder, m)
    assert os.path.dirname(p1) == folder and os.path.basename(p1) == "data.bin"
    assert p2.endswith("data_1.bin")
    assert open(p1, "rb").read() == b"\x00\x01binary" * 50
    p3, d3 = R.save_message(folder, fr.Message(fr.KIND_FILE, 10, b"not a container"))
    assert open(p3, "rb").read() == b"not a container" and "undecodable" in d3.description


# ------------------------------------------------------------ offline decoding
@pytest.mark.parametrize("mod", ["QPSK", "OFDM"])
def test_decode_recording_file(qt_app, tmp_path, mod):
    from pluto_com_lite.workers import FileDecodeWorker
    p = PARAMS[mod]
    text = "decoded from a SigMF recording ".encode() * 20
    _, tx = waveform(p, text)
    x = noisy(tx)
    rec = R.SigMFRecorder(str(tmp_path / "rec"), FS)
    rec.capture(433.92e6)
    half = len(x) // 2
    rec.write(x[:half])            # split in two contiguous writes (same capture segment)
    rec.write(x[half:])
    rec.close()
    demod = R.DemodRecorder(str(tmp_path / "demod"), {"modem": p})
    w = FileDecodeWorker(rec.data_path, p, None, demod)
    msgs, summary, errors = [], [], []
    w.message.connect(lambda m, rep: msgs.append(m))
    w.summary.connect(summary.append)
    w.error.connect(errors.append)
    w.run()                        # synchronously, in this thread
    assert not errors
    assert [m.data for m in msgs] == [text]
    assert summary[0]["ok"] == summary[0]["frames"] > 0 and summary[0]["fs"] == FS
    assert demod.closed and demod.frames == summary[0]["frames"]
    # raw .cf32: the sample rate has to be given
    x.tofile(tmp_path / "raw.cf32")
    msgs.clear()
    w = FileDecodeWorker(str(tmp_path / "raw.cf32"), p, FS)
    w.message.connect(lambda m, rep: msgs.append(m))
    w.run()
    assert [m.data for m in msgs] == [text]


# ------------------------------------------------------------- live workers
def _wait(cond, timeout=8.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        time.sleep(0.05)
    return cond()


def test_rx_worker_records_raw_and_demod_from_simulator(qt_app, tmp_path):
    from pluto_com_lite.device import SimulatedRadio
    from pluto_com_lite.workers import RxSettings, RxWorker
    p = PARAMS["QPSK"]
    radio = SimulatedRadio()
    radio.loopback = 1                         # TX samples straight back (no channel)
    _, tx = waveform(p, b"loopback " * 40)
    radio.configure_tx(433.92e6, FS, 1e6, -10)
    radio.tx_start(np.concatenate([tx, np.zeros(20000)]).astype(np.complex64) * 0.7)
    w = RxWorker(radio, RxSettings(433.92e6, FS, 1e6, "manual", 40, 1 << 15), p)
    rec = w.start_recording(str(tmp_path / "rx"), FS, "test", "sim", {}, None)
    w.start_demod(str(tmp_path / "demod"), {"modem": p})
    w.start()
    try:
        assert _wait(lambda: rec.n > 0 and len(rec.annotations) >= 4)
    finally:
        w.stop()
        radio.tx_stop()
    assert rec.closed and w.recorder() is None and w._rec_done is rec
    x, fs, meta = R.read_iq(rec.data_path, mmap=False)
    assert fs == FS and len(x) == rec.n
    assert meta["captures"][0]["core:frequency"] == 433.92e6
    anns = meta["annotations"]
    assert all(a["core:label"].endswith("ok") for a in anns)
    # the annotations point at the frames inside the recording: decoding the
    # annotated span alone gives a frame again
    a = anns[1]
    seg = x[a["core:sample_start"] - 200:a["core:sample_start"] + a["core:sample_count"] + 400]
    got = make_receiver(p, FS).process(np.concatenate([seg, np.zeros(4000, np.complex64)]))
    assert any(f.ok for f in got)
    rows = list(csv.DictReader(open(tmp_path / "demod" / "frames.csv", encoding="utf-8")))
    assert len(rows) >= len(anns) - 1 and all(r["ok"] == "1" for r in rows)


def test_spectrum_worker_records_one_capture_per_sweep_step(qt_app, tmp_path):
    from pluto_com_lite.device import SimulatedRadio
    from pluto_com_lite.workers import SpectrumSettings, SpectrumWorker
    radio = SimulatedRadio()
    s = SpectrumSettings(start=430e6, stop=436e6, fs=2e6, bw=2e6, nfft=1024,
                         window="Blackman-Harris", gain_mode="manual", gain=30,
                         usable_fraction=0.75, averages=2, dc_suppress=True, single=True)
    w = SpectrumWorker(radio, s, radio.limits)
    rec = w.start_recording(str(tmp_path / "sweep"), s.fs, "test", "sim", {}, None)
    w.run()                                    # single sweep, synchronously
    assert rec.closed
    meta = json.load(open(rec.meta_path))
    caps = meta["captures"]
    freqs = [c["core:frequency"] for c in caps]
    assert len(caps) >= 4 and freqs == sorted(freqs)
    assert freqs[0] < 431e6 and freqs[-1] > 435e6
    assert [c["pluto:step"] for c in caps] == list(range(len(caps)))
    assert all(c["pluto:steps"] == len(caps) for c in caps)
    starts = [c["core:sample_start"] for c in caps]
    assert starts[0] == 0 and all(b > a for a, b in zip(starts, starts[1:]))
    assert os.path.getsize(rec.data_path) == rec.n * 8


# ------------------------------------------------------------------ the tabs
def _pump(qt_app, cond, timeout=10.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        qt_app.processEvents()
        time.sleep(0.02)
    return cond()


@pytest.fixture
def sim_window(qt_app, monkeypatch, tmp_path):
    from pluto_com_lite.ui import main_window as mw
    monkeypatch.setattr(mw, "scan_devices", lambda: [])
    win = mw.MainWindow(initial_uri="sim:")
    win._auto_connect("sim:")
    for tab in (win.rx_tab, win.spectrum_tab):
        tab.out_dir.edit.setText(str(tmp_path))
    yield win
    win.disconnect_device()
    win.deleteLater()


def test_rx_tab_saves_raw_demod_and_decoded(qt_app, sim_window, tmp_path):
    win = sim_window
    tx, rx = win.tx_tab, win.rx_tab
    win.device_tab.loopback.setCurrentIndex(1)           # digital loopback
    tx.text.setPlainText("saved by the receive tab")
    tx.modem.set_params(ModemParams("QPSK", 125e3))
    tx.mode.setCurrentIndex(0)
    tx.regenerate()
    tx.start()
    assert win.radio.tx_active
    rx.copy_from_tx()
    rx.validate()
    rx.rec_btn.setChecked(True)                           # armed before the start
    assert "Armed" in rx.rec_label.text()
    rx.save_demod.setChecked(True)
    rx.start()
    try:
        assert _pump(qt_app, lambda: rx.table.rowCount() > 0)
        assert _pump(qt_app, lambda: "annotated" in rx.rec_label.text())
    finally:
        rx.stop()
        tx.stop()
    assert not rx.rec_btn.isChecked() and "Saved" in rx.rec_label.text()
    files = os.listdir(tmp_path)
    data = [f for f in files if f.startswith("rx_") and f.endswith(".sigmf-data")]
    assert len(data) == 1 and data[0][:-4] + "meta" in files
    assert "saved by the receive tab" in open(tmp_path / "messages.txt", encoding="utf-8").read()
    (demod,) = [f for f in files if f.startswith("demod_")]
    rows = list(csv.DictReader(open(tmp_path / demod / "frames.csv", encoding="utf-8")))
    assert rows and all(r["ok"] == "1" for r in rows)


def test_spectrum_tab_records_single_sweep(qt_app, sim_window, tmp_path):
    sp_tab = sim_window.spectrum_tab
    sp_tab.start_f.setValue(430)
    sp_tab.stop_f.setValue(440)
    sp_tab.validate()
    sp_tab.rec_btn.setChecked(True)
    sp_tab.start(True)
    assert _pump(qt_app, lambda: not sp_tab.is_running() and sp_tab.worker is None)
    assert not sp_tab.rec_btn.isChecked() and "Saved" in sp_tab.rec_label.text()
    (meta,) = [f for f in os.listdir(tmp_path) if f.endswith(".sigmf-meta")]
    m = json.load(open(tmp_path / meta))
    caps = m["captures"]
    assert len(caps) == caps[0]["pluto:steps"] >= 1
    # simulator recordings carry the simulated channel
    assert m["global"]["pluto:simulated"] is True
    assert m["global"]["pluto:sim_channel"]["fading"] == "none"
