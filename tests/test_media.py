"""FEC codes, frame headers and media source coding (no hardware)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pluto_com_lite import media  # noqa: E402
from pluto_com_lite.dsp import fec as F  # noqa: E402
from pluto_com_lite.dsp import framing as fr  # noqa: E402


# ------------------------------------------------------------------- FEC
def test_golay_minimum_distance():
    d = ((np.arange(4096)[:, None] >> np.arange(11, -1, -1)) & 1).astype(np.uint8)
    w = F.encode(F.FEC_GOLAY24, d.ravel()).reshape(-1, 24).sum(axis=1)
    assert w[1:].min() == 8


@pytest.mark.parametrize("code,t", [(F.FEC_REP3, 1), (F.FEC_HAMMING74, 1), (F.FEC_GOLAY24, 3)])
def test_fec_corrects_t_errors_per_codeword(code, t):
    rng = np.random.default_rng(code)
    bits = rng.integers(0, 2, 999).astype(np.uint8)
    soft = 2.0 * F.encode(code, bits) - 1.0
    n = F.block(code)[1]
    words = soft.reshape(-1, n)
    for row in words:
        row[rng.choice(n, t, replace=False)] *= -1
    out, corrected, ok = F.decode(code, F.deinterleave(F.interleave(words.ravel(), n), n),
                                  len(bits))
    assert np.array_equal(out, bits) and ok
    assert corrected == t * len(words)


def test_header_roundtrip_and_crc():
    h = fr.Header(fr.KIND_FILE, 200, 1234, 4321, 240, F.FEC_HAMMING74, True)
    bits = fr.coded_bits(h, bytes(240))
    soft = 2.0 * bits[: fr.HEADER_CODED_BITS] - 1.0
    soft[[3, 50, 100]] *= -1                       # Golay fixes scattered errors
    assert fr.parse_header(soft) == h
    assert fr.parse_body(h, 2.0 * bits[fr.HEADER_CODED_BITS:] - 1.0) == (bytes(240), 0)
    assert fr.parse_header(np.ones(fr.HEADER_CODED_BITS)) is None


# ----------------------------------------------------------------- media
@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtGui import QGuiApplication
    return QGuiApplication.instance() or QGuiApplication([])


@pytest.mark.parametrize("fmt", media.IMAGE_FORMATS)
def test_image_roundtrip(tmp_path, qt_app, fmt):
    from PySide6.QtGui import QColor, QImage
    img = QImage(1000, 500, QImage.Format_RGB32)
    img.fill(QColor(200, 80, 30))
    path = str(tmp_path / "pic.bmp")
    img.save(path)
    s = media.EncodeSettings(img_max_dim=200, img_format=fmt, img_quality=50)
    enc = media.encode_file(path, media.detect_type(path), s)
    dec = media.unpack(enc.container)
    assert dec.media_type == media.MEDIA_IMAGE and dec.description.startswith("200x100")
    back = QImage.fromData(dec.data)
    assert (back.width(), back.height()) == (200, 100)
    assert dec.name == "pic" + {"JPEG": ".jpg", "WebP": ".webp", "PNG": ".png"}[fmt]


@pytest.mark.parametrize("codec,min_snr", [("PCM 16-bit", 80), ("PCM 8-bit", 35),
                                           ("mu-law 8-bit", 30), ("IMA ADPCM 4-bit", 20)])
def test_audio_codecs(tmp_path, codec, min_snr):
    rate = 22050
    t = np.arange(2 * rate) / rate
    x = (0.6 * np.sin(2 * np.pi * 300 * t) + 0.2 * np.sin(2 * np.pi * 1100 * t))
    path = str(tmp_path / "voice.wav")
    with open(path, "wb") as fh:
        fh.write(media.wav_bytes((x * 20000).astype(np.int16), rate))
    s = media.EncodeSettings(audio_rate=8000, audio_codec=codec, audio_max_s=1.5)
    enc = media.encode_file(path, media.MEDIA_AUDIO, s)
    dec = media.unpack(enc.container)
    assert dec.name == "voice.wav" and "1.5 s" in dec.description
    import wave
    import io
    with wave.open(io.BytesIO(dec.data)) as w:
        assert w.getframerate() == 8000 and w.getnframes() == 12000
        y = np.frombuffer(w.readframes(12000), "<i2") / 32767
    ref = media.resample(x[: int(1.5 * rate)].astype(np.float32), rate, 8000)
    ref = ref * (0.98 / np.abs(ref).max())
    snr = 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - y) ** 2))
    assert snr > min_snr, snr


def test_text_file_zlib(tmp_path):
    path = str(tmp_path / "notes.txt")
    text = "Salut din București! ADALM-PLUTO\n" * 100
    open(path, "w", encoding="utf-8", newline="").write(text)
    enc = media.encode_file(path, media.MEDIA_TEXT, media.EncodeSettings(compress=True))
    assert len(enc.container) < len(text.encode()) / 5
    dec = media.unpack(enc.container)
    assert dec.text == text and dec.name == "notes.txt"


def test_raw_file_and_long_name(tmp_path):
    name = "ă" * 80 + ".bin"                     # 160 UTF-8 bytes: cut on a character boundary
    path = str(tmp_path / name)
    data = os.urandom(3000)
    open(path, "wb").write(data)
    dec = media.unpack(media.encode_file(path, media.MEDIA_FILE, media.EncodeSettings()).container)
    assert dec.data == data and dec.name.startswith("ă" * 50)
