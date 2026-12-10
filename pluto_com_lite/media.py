"""Source encoding of text files, images and sound for the packet link.

Every file is sent inside a small self-describing container, so the receiver
knows how to rebuild it without any settings of its own::

    magic "PCL1" | media type | codec | flags | name len | name | meta len | meta | data

* **Text**   - UTF-8 (input decoded as UTF-8, else Latin-1), optional zlib.
* **Image**  - scaled to a maximum size, colour or grayscale, re-encoded as
  JPEG / WebP (quality) or PNG (lossless). Qt's image codecs, no extra deps.
* **Audio**  - downmixed to mono, resampled, peak-normalized, then coded as
  PCM 16-bit, PCM 8-bit, mu-law 8-bit (logarithmic companding, G.711 style) or
  IMA ADPCM 4-bit. The receiver rebuilds a 16-bit WAV file.
* **File**   - raw bytes (any type), optional zlib.

Image *encoding* needs Qt (QImage); decoding never does (the receiver saves
the JPEG/PNG/WebP bytes as they are).
"""

from __future__ import annotations

import io
import os
import struct
import wave
import zlib
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"PCL1"
MEDIA_TEXT, MEDIA_IMAGE, MEDIA_AUDIO, MEDIA_FILE = range(4)
MEDIA_NAMES = {MEDIA_TEXT: "Text", MEDIA_IMAGE: "Image", MEDIA_AUDIO: "Audio",
               MEDIA_FILE: "File"}
FLAG_ZLIB = 1

IMAGE_FORMATS = ("JPEG", "WebP", "PNG")                 # codec ids 0, 1, 2
_IMG_EXT = {"JPEG": ".jpg", "WebP": ".webp", "PNG": ".png"}
AUDIO_CODECS = ("IMA ADPCM 4-bit", "mu-law 8-bit", "PCM 8-bit", "PCM 16-bit")
AUDIO_BITS = {"IMA ADPCM 4-bit": 4, "mu-law 8-bit": 8, "PCM 8-bit": 8, "PCM 16-bit": 16}
AUDIO_RATES = (8000, 11025, 16000, 22050, 32000, 44100)

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".log", ".xml", ".html", ".htm", ".py", ".ini",
            ".cfg", ".yaml", ".yml", ".srt", ".tex", ".rtf"}
IMAGE_EXT = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff",
             ".ppm", ".pgm", ".pbm", ".tga", ".ico", ".svg"}
AUDIO_EXT = {".wav", ".flac", ".ogg", ".oga", ".mp3", ".aif", ".aiff", ".au", ".snd", ".w64",
             ".caf"}


def detect_type(path: str) -> int:
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXT:
        return MEDIA_TEXT
    if ext in IMAGE_EXT:
        return MEDIA_IMAGE
    if ext in AUDIO_EXT:
        return MEDIA_AUDIO
    return MEDIA_FILE


@dataclass
class EncodeSettings:
    compress: bool = True              # zlib for text / raw files
    img_max_dim: int = 320             # longest side, px
    img_gray: bool = False
    img_format: str = "JPEG"
    img_quality: int = 60              # JPEG / WebP quality 1-100
    audio_rate: int = 8000
    audio_codec: str = "IMA ADPCM 4-bit"
    audio_max_s: float = 10.0
    audio_normalize: bool = True

    def key(self, media_type: int) -> tuple:
        if media_type == MEDIA_IMAGE:
            return (self.img_max_dim, self.img_gray, self.img_format, self.img_quality)
        if media_type == MEDIA_AUDIO:
            return (self.audio_rate, self.audio_codec, self.audio_max_s, self.audio_normalize)
        return (self.compress,)


@dataclass
class Encoded:
    media_type: int
    container: bytes
    original_size: int
    summary: str                                       # one-line description
    preview: dict = field(default_factory=dict)        # image bytes / audio samples / text


# --------------------------------------------------------------------------- #
# Container
# --------------------------------------------------------------------------- #
def pack(media_type: int, codec: int, name: str, meta: bytes, data: bytes,
         compress: bool = False) -> bytes:
    flags = 0
    if compress:
        z = zlib.compress(data, 9)
        if len(z) < len(data):
            data, flags = z, FLAG_ZLIB
    nb = name.encode("utf-8")[:100]
    while nb:
        try:
            nb.decode("utf-8")
            break
        except UnicodeDecodeError:          # do not cut a multi-byte character
            nb = nb[:-1]
    return (MAGIC + bytes([media_type, codec, flags, len(nb)]) + nb + bytes([len(meta)])
            + meta + data)


@dataclass
class Decoded:
    media_type: int
    name: str              # suggested file name for saving
    data: bytes            # file content to save
    description: str
    text: str | None = None


def unpack(blob: bytes) -> Decoded:
    """Rebuild the file from a container (raises ValueError if malformed)."""
    if len(blob) < 9 or blob[:4] != MAGIC:
        raise ValueError("not a pluto-com-lite media container")
    mtype, codec, flags, nlen = blob[4], blob[5], blob[6], blob[7]
    pos = 8
    name = blob[pos:pos + nlen].decode("utf-8", errors="replace")
    pos += nlen
    mlen = blob[pos]
    meta = blob[pos + 1:pos + 1 + mlen]
    data = blob[pos + 1 + mlen:]
    if flags & FLAG_ZLIB:
        data = zlib.decompress(data)
    name = os.path.basename(name) or "received"
    stem = os.path.splitext(name)[0] or "received"
    if mtype == MEDIA_TEXT:
        text = data.decode("utf-8", errors="replace")
        lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
        out_name = name if os.path.splitext(name)[1] else stem + ".txt"
        return Decoded(mtype, out_name, data, f"{len(text)} characters, {lines} lines", text)
    if mtype == MEDIA_IMAGE:
        fmt = IMAGE_FORMATS[codec] if codec < len(IMAGE_FORMATS) else "JPEG"
        w, h = struct.unpack(">HH", meta[:4]) if len(meta) >= 4 else (0, 0)
        return Decoded(mtype, stem + _IMG_EXT[fmt], data, f"{w}x{h} {fmt}")
    if mtype == MEDIA_AUDIO:
        rate, n = struct.unpack(">II", meta[:8])
        codec_name = AUDIO_CODECS[codec]
        pcm = decode_audio(data, codec_name, n)
        return Decoded(mtype, stem + ".wav", wav_bytes(pcm, rate),
                       f"{n / rate:.1f} s, {rate} Hz, {codec_name}")
    return Decoded(MEDIA_FILE, name, data, f"{len(data)} bytes")


# --------------------------------------------------------------------------- #
# Text / raw files
# --------------------------------------------------------------------------- #
def encode_text(path: str, s: EncodeSettings) -> Encoded:
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    data = text.encode("utf-8")
    c = pack(MEDIA_TEXT, 0, os.path.basename(path), b"", data, s.compress)
    z = " + zlib" if c[6] & FLAG_ZLIB else ""
    return Encoded(MEDIA_TEXT, c, len(raw), f"UTF-8{z}: {len(text)} characters",
                   {"text": text})


def encode_raw(path: str, s: EncodeSettings) -> Encoded:
    raw = open(path, "rb").read()
    c = pack(MEDIA_FILE, 0, os.path.basename(path), b"", raw, s.compress)
    z = "zlib-compressed" if c[6] & FLAG_ZLIB else "raw bytes"
    return Encoded(MEDIA_FILE, c, len(raw), f"{z}")


# --------------------------------------------------------------------------- #
# Images (Qt)
# --------------------------------------------------------------------------- #
def encode_image(path: str, s: EncodeSettings) -> Encoded:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
    from PySide6.QtGui import QImage

    img = QImage(path)
    if img.isNull():
        raise ValueError(f"Cannot read the image {os.path.basename(path)}.")
    w0, h0 = img.width(), img.height()
    if max(w0, h0) > s.img_max_dim:
        img = img.scaled(s.img_max_dim, s.img_max_dim, Qt.KeepAspectRatio,
                         Qt.SmoothTransformation)
    if s.img_gray:
        img = img.convertToFormat(QImage.Format_Grayscale8)
    elif img.hasAlphaChannel() and s.img_format == "JPEG":
        img = img.convertToFormat(QImage.Format_RGB888)
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.WriteOnly)
    quality = 0 if s.img_format == "PNG" else int(s.img_quality)   # PNG: 0 = max compression
    if not img.save(buf, s.img_format.lower().replace("jpeg", "jpg"), quality):
        raise ValueError(f"Qt cannot write {s.img_format} images.")
    buf.close()
    data = bytes(ba.data())
    meta = struct.pack(">HH", img.width(), img.height())
    c = pack(MEDIA_IMAGE, IMAGE_FORMATS.index(s.img_format), os.path.basename(path), meta, data)
    q = "" if s.img_format == "PNG" else f" q{s.img_quality}"
    return Encoded(MEDIA_IMAGE, c, os.path.getsize(path),
                   f"{w0}x{h0} -> {img.width()}x{img.height()} "
                   f"{'gray ' if s.img_gray else ''}{s.img_format}{q}",
                   {"image": data})


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #
def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Mono float32 in [-1, 1] and the sample rate."""
    try:
        import soundfile as sf
        x, rate = sf.read(path, dtype="float32", always_2d=True)
    except ImportError:
        from scipy.io import wavfile
        rate, x = wavfile.read(path)
        if x.dtype.kind == "i":
            x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
        elif x.dtype.kind == "u":
            x = (x.astype(np.float32) - 128) / 128
        x = np.asarray(x, np.float32).reshape(len(x), -1)
    except Exception as exc:
        raise ValueError(f"Cannot read the audio file: {exc}") from exc
    if len(x) == 0:
        raise ValueError("The audio file is empty.")
    return x.mean(axis=1).astype(np.float32), int(rate)


def resample(x: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    if rate_in == rate_out:
        return x
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(rate_in, rate_out)
    return resample_poly(x, rate_out // g, rate_in // g).astype(np.float32)


_MU = 255.0


def mulaw_encode(x: np.ndarray) -> bytes:
    y = np.sign(x) * np.log1p(_MU * np.abs(x)) / np.log1p(_MU)
    return np.clip(np.round(y * 127), -127, 127).astype(np.int8).tobytes()


def mulaw_decode(b: bytes) -> np.ndarray:
    y = np.frombuffer(b, np.int8).astype(np.float32) / 127
    return np.sign(y) * np.expm1(np.abs(y) * np.log1p(_MU)) / _MU


_IMA_STEP = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50,
             55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279,
             307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282,
             1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428,
             4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
             15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767]
_IMA_INDEX = [-1, -1, -1, -1, 2, 4, 6, 8]


def adpcm_encode(pcm: np.ndarray) -> bytes:
    """IMA ADPCM, 4 bits/sample, two samples per byte (low nibble first)."""
    pred, idx = 0, 0
    codes = bytearray(len(pcm))
    step_t, idx_t = _IMA_STEP, _IMA_INDEX
    for i, s in enumerate(pcm.tolist()):
        step = step_t[idx]
        diff = s - pred
        code = 0
        if diff < 0:
            code, diff = 8, -diff
        delta = step >> 3
        if diff >= step:
            code |= 4
            diff -= step
            delta += step
        if diff >= step >> 1:
            code |= 2
            diff -= step >> 1
            delta += step >> 1
        if diff >= step >> 2:
            code |= 1
            delta += step >> 2
        pred = pred - delta if code & 8 else pred + delta
        pred = -32768 if pred < -32768 else (32767 if pred > 32767 else pred)
        idx += idx_t[code & 7]
        idx = 0 if idx < 0 else (88 if idx > 88 else idx)
        codes[i] = code
    c = np.frombuffer(bytes(codes), np.uint8)
    if len(c) % 2:
        c = np.append(c, 0)
    return (c[0::2] | (c[1::2] << 4)).astype(np.uint8).tobytes()


def adpcm_decode(b: bytes, n: int) -> np.ndarray:
    packed = np.frombuffer(b, np.uint8)
    codes = np.empty(len(packed) * 2, np.uint8)
    codes[0::2], codes[1::2] = packed & 15, packed >> 4
    out = np.empty(n, np.int16)
    pred, idx = 0, 0
    step_t, idx_t = _IMA_STEP, _IMA_INDEX
    for i, code in enumerate(codes[:n].tolist()):
        step = step_t[idx]
        delta = step >> 3
        if code & 4:
            delta += step
        if code & 2:
            delta += step >> 1
        if code & 1:
            delta += step >> 2
        pred = pred - delta if code & 8 else pred + delta
        pred = -32768 if pred < -32768 else (32767 if pred > 32767 else pred)
        idx += idx_t[code & 7]
        idx = 0 if idx < 0 else (88 if idx > 88 else idx)
        out[i] = pred
    return out


def encode_audio_samples(x: np.ndarray, codec: str) -> bytes:
    """``x``: float32 in [-1, 1]."""
    pcm16 = np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)
    if codec == "PCM 16-bit":
        return pcm16.astype("<i2").tobytes()
    if codec == "PCM 8-bit":
        return np.clip(np.round(x * 127) + 128, 0, 255).astype(np.uint8).tobytes()
    if codec == "mu-law 8-bit":
        return mulaw_encode(x)
    return adpcm_encode(pcm16)


def decode_audio(data: bytes, codec: str, n: int) -> np.ndarray:
    """Back to int16 PCM."""
    if codec == "PCM 16-bit":
        return np.frombuffer(data, "<i2")[:n].astype(np.int16)
    if codec == "PCM 8-bit":
        return ((np.frombuffer(data, np.uint8)[:n].astype(np.int16) - 128) * 256).astype(np.int16)
    if codec == "mu-law 8-bit":
        return np.clip(np.round(mulaw_decode(data[:n]) * 32767), -32768, 32767).astype(np.int16)
    return adpcm_decode(data, n)


def wav_bytes(pcm16: np.ndarray, rate: int) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(np.asarray(pcm16, "<i2").tobytes())
    return bio.getvalue()


def encode_audio(path: str, s: EncodeSettings) -> Encoded:
    x, rate0 = load_audio(path)
    dur0 = len(x) / rate0
    x = x[: int(s.audio_max_s * rate0)]
    x = resample(x, rate0, s.audio_rate)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if s.audio_normalize and peak > 1e-6:
        x = x * (0.98 / peak)
    x = np.clip(x, -1.0, 1.0)
    data = encode_audio_samples(x, s.audio_codec)
    meta = struct.pack(">II", s.audio_rate, len(x))
    c = pack(MEDIA_AUDIO, AUDIO_CODECS.index(s.audio_codec), os.path.basename(path), meta, data)
    heard = decode_audio(data, s.audio_codec, len(x))
    kbps = s.audio_rate * AUDIO_BITS[s.audio_codec] / 1e3
    cut = f" (cut from {dur0:.1f} s)" if dur0 > s.audio_max_s + 1e-6 else ""
    return Encoded(MEDIA_AUDIO, c, os.path.getsize(path),
                   f"{rate0} Hz -> {s.audio_rate} Hz mono, {s.audio_codec} ({kbps:g} kb/s), "
                   f"{len(x) / s.audio_rate:.1f} s{cut}",
                   {"pcm": heard, "rate": s.audio_rate})


def encode_file(path: str, media_type: int, s: EncodeSettings) -> Encoded:
    if not os.path.isfile(path):
        raise ValueError("Select an existing file to send.")
    if media_type == MEDIA_TEXT:
        return encode_text(path, s)
    if media_type == MEDIA_IMAGE:
        return encode_image(path, s)
    if media_type == MEDIA_AUDIO:
        return encode_audio(path, s)
    return encode_raw(path, s)
