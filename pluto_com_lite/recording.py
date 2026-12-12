"""Saving signals to disk.

* :class:`SigMFRecorder` - raw complex IQ as a `SigMF <https://sigmf.org>`_ recording:
  ``<name>.sigmf-data`` holds the samples (``cf32_le``: interleaved float32 I/Q,
  normalized to ADC full scale) and ``<name>.sigmf-meta`` (JSON) the sample rate and
  one *capture segment* per tuning / discontinuity (centre frequency, start sample,
  UTC time). Decoded frames are added as *annotations*. SigMF files open in
  GNU Radio, inspectrum, SigDigger, URH, MATLAB, ... and ``read_iq`` reads them back.
* :class:`DemodRecorder` - the demodulated and decoded frames of a receive session,
  in a folder (see the class docstring for the files).
* :func:`save_message` - a decoded message (file or text) in an output folder.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np

from . import __version__

SIGMF_VERSION = "1.0.0"
DATA_EXT, META_EXT = ".sigmf-data", ".sigmf-meta"
EXTENSION = "pluto"               # namespace of the non-core SigMF fields written here
DEFAULT_MAX_BYTES = 2 * 1024 ** 3
# default output folder: <project>/received (git-ignored)
DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "received")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def sigmf_base(path: str) -> str:
    """Path without a SigMF / raw IQ extension."""
    for ext in (DATA_EXT, META_EXT, ".sigmf", ".cf32", ".bin"):
        if path.lower().endswith(ext):
            return path[: -len(ext)]
    return path


def unique_path(path: str) -> str:
    """``path`` or ``path`` with ``_1``, ``_2``, ... before the extension, whichever is free."""
    base, ext = os.path.splitext(path)
    i = 1
    while os.path.exists(path):
        path = f"{base}_{i}{ext}"
        i += 1
    return path


def safe_name(name: str) -> str:
    """A file name without path separators or characters Windows rejects."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", os.path.basename(name)).strip(" .")
    return name or "received.bin"


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def fmt_bytes(n: float) -> str:
    if n < 1024:
        return f"{n:.0f} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} kB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} MB"
    return f"{n / 1024 ** 3:.2f} GB"


# =========================================================================== #
# Raw IQ
# =========================================================================== #
class SigMFRecorder:
    """Streams complex64 samples to ``<base>.sigmf-data`` and keeps the metadata.

    Call :meth:`capture` whenever the centre frequency changes or the stream has
    a gap (a new capture segment starts at the next sample written), :meth:`write`
    for the samples and :meth:`close` at the end. The ``.sigmf-meta`` file is
    written at the start and rewritten on close (and at most every few seconds
    while recording), so a crash leaves a readable recording.
    """

    META_PERIOD_S = 5.0

    def __init__(self, base: str, sample_rate: float, description: str = "",
                 hw: str = "", extra: dict | None = None,
                 max_bytes: int | None = DEFAULT_MAX_BYTES) -> None:
        base = sigmf_base(base)
        os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
        self.base = base
        self.data_path, self.meta_path = base + DATA_EXT, base + META_EXT
        self.sample_rate = float(sample_rate)
        self.max_samples = None if not max_bytes else int(max_bytes) // 8
        self.n = 0                              # samples written
        self.full = False                       # stopped at max_bytes
        g = {"core:datatype": "cf32_le", "core:sample_rate": self.sample_rate,
             "core:version": SIGMF_VERSION, "core:num_channels": 1,
             "core:recorder": f"pluto-com-lite {__version__}",
             "core:extensions": [{"name": EXTENSION, "version": "1.0.0", "optional": True}]}
        if description:
            g["core:description"] = description
        if hw:
            g["core:hw"] = hw
        for k, v in (extra or {}).items():
            g[k if ":" in k else f"{EXTENSION}:{k}"] = v
        self.global_ = g
        self.captures: list[dict] = []
        self.annotations: list[dict] = []
        self._fh = open(self.data_path, "wb")
        self._meta_t = 0.0
        self._write_meta()

    # ------------------------------------------------------------------ API
    @property
    def nbytes(self) -> int:
        return self.n * 8

    @property
    def seconds(self) -> float:
        return self.n / self.sample_rate

    @property
    def closed(self) -> bool:
        return self._fh is None

    def capture(self, frequency: float, **extra) -> None:
        """Start a capture segment at the next sample (replaces an empty one)."""
        c = {"core:sample_start": self.n, "core:frequency": float(frequency),
             "core:datetime": utc_now()}
        for k, v in extra.items():
            c[k if ":" in k else f"{EXTENSION}:{k}"] = v
        if self.captures and self.captures[-1]["core:sample_start"] == self.n:
            self.captures[-1] = c
        else:
            self.captures.append(c)

    def write(self, x: np.ndarray) -> bool:
        """Append samples. Returns False once the size limit is reached (nothing
        more is written)."""
        if self._fh is None or self.full:
            return False
        x = np.asarray(x, np.complex64)
        if self.max_samples is not None and self.n + len(x) > self.max_samples:
            x = x[: max(0, self.max_samples - self.n)]
            self.full = True
        if not self.captures:
            self.capture(0.0)
        x.tofile(self._fh)
        self.n += len(x)
        now = time.monotonic()
        if now - self._meta_t > self.META_PERIOD_S:
            self._fh.flush()
            self._write_meta()
        return not self.full

    def annotate(self, sample_start: int, sample_count: int, label: str, comment: str = "",
                 freq_lower: float | None = None, freq_upper: float | None = None,
                 **extra) -> None:
        if sample_start < 0 or sample_count <= 0:
            return
        a = {"core:sample_start": int(sample_start), "core:sample_count": int(sample_count),
             "core:label": label}
        if comment:
            a["core:comment"] = comment
        if freq_lower is not None and freq_upper is not None:
            a["core:freq_lower_edge"] = float(freq_lower)
            a["core:freq_upper_edge"] = float(freq_upper)
        for k, v in extra.items():
            a[k if ":" in k else f"{EXTENSION}:{k}"] = v
        self.annotations.append(a)

    def close(self) -> int:
        """Close the files; returns the number of samples written."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._write_meta()
        return self.n

    # -------------------------------------------------------------- helpers
    def metadata(self) -> dict:
        caps = self.captures or [{"core:sample_start": 0, "core:frequency": 0.0}]
        ann = sorted(self.annotations, key=lambda a: a["core:sample_start"])
        return {"global": self.global_, "captures": caps, "annotations": ann}

    def _write_meta(self) -> None:
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.metadata(), fh, indent=1)
        os.replace(tmp, self.meta_path)
        self._meta_t = time.monotonic()


def read_iq(path: str, mmap: bool = True) -> tuple[np.ndarray, float | None, dict]:
    """Read a recording: SigMF (either file of the pair) or a raw ``.cf32`` file.

    Returns ``(samples complex64, sample_rate or None, metadata dict or {})``.
    """
    base = sigmf_base(path)
    meta: dict = {}
    data_path = path
    if os.path.exists(base + META_EXT):
        with open(base + META_EXT, encoding="utf-8") as fh:
            meta = json.load(fh)
        data_path = base + DATA_EXT
        dt = meta.get("global", {}).get("core:datatype", "cf32_le")
        if dt != "cf32_le":
            raise ValueError(f"Unsupported SigMF datatype '{dt}' (cf32_le expected).")
    elif path.lower().endswith(META_EXT):
        raise FileNotFoundError(base + META_EXT)
    if os.path.getsize(data_path) < 8:
        x = np.zeros(0, np.complex64)
    elif mmap:
        x = np.memmap(data_path, dtype=np.complex64, mode="r")
    else:
        x = np.fromfile(data_path, dtype=np.complex64)
    fs = meta.get("global", {}).get("core:sample_rate")
    return x, (float(fs) if fs else None), meta


# =========================================================================== #
# Demodulated / decoded frames
# =========================================================================== #
FRAME_FIELDS = ["frame", "time_utc", "sample_index", "samples", "ok", "kind", "msg_id",
                "fragment", "fragments", "payload_len", "fec", "interleave", "fec_corrected",
                "cfo_hz", "snr_db", "sync_corr", "symbol_offset", "symbol_count",
                "payload_offset", "payload_bytes"]


class DemodRecorder:
    """Demodulated and decoded frames of a receive session, in a folder:

    ``frames.csv``
        one row per detected frame: time, sample index (in the receive stream), CRC
        result, header fields (kind, message id, fragment i / n, FEC, interleaver),
        bits fixed by the FEC, carrier offset, SNR, sync correlation, and where its
        symbols and payload are in the two files below
    ``symbols.cf32``
        the frames' symbols after synchronization, carrier / phase recovery and (OFDM)
        equalization, complex64, one frame after the other (header symbols first).
        FSK frames hold the FM-discriminator value in the real part (+-1 nominal)
    ``payloads.bin``
        the decoded payload bytes (FEC corrected, CRC checked) of the good frames
    ``meta.json``
        receiver settings: LO, sample rate, modem parameters
    """

    def __init__(self, folder: str, meta: dict) -> None:
        os.makedirs(folder, exist_ok=True)
        self.folder = folder
        self._sym = open(os.path.join(folder, "symbols.cf32"), "wb")
        self._pay = open(os.path.join(folder, "payloads.bin"), "wb")
        self._csv_fh = open(os.path.join(folder, "frames.csv"), "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_fh)
        self._csv.writerow(FRAME_FIELDS)
        self.frames = self.ok = 0
        self.symbols = self.payload_bytes = 0
        with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"recorder": f"pluto-com-lite {__version__}", "started_utc": utc_now(),
                       "symbols_file": "symbols.cf32 (complex64, little endian)",
                       **_jsonable(meta)}, fh, indent=1)

    @property
    def closed(self) -> bool:
        return self._sym is None

    def add(self, frame, sample_index: int | None = None) -> None:
        """``frame``: a :class:`modem.DecodedFrame`."""
        if self._sym is None:
            return
        from .dsp import fec as F
        h = frame.header
        sym = frame.symbols
        n_sym = 0
        if sym is not None and len(sym):
            np.asarray(sym).astype(np.complex64).tofile(self._sym)
            n_sym = len(sym)
        pay_off = self.payload_bytes
        if frame.ok and frame.payload:
            self._pay.write(frame.payload)
            self.payload_bytes += len(frame.payload)
        self._csv.writerow([
            self.frames, utc_now(), frame.abs_index if sample_index is None else sample_index,
            frame.n_samples, int(frame.ok),
            "" if h is None else h.kind, "" if h is None else h.msg_id,
            "" if h is None else h.frag_idx, "" if h is None else h.frag_cnt,
            "" if h is None else h.length,
            "" if h is None else F.FEC_NAMES.get(h.fec, h.fec),
            "" if h is None else int(h.interleave), frame.corrected,
            f"{frame.cfo_hz:.1f}", f"{frame.snr_db:.2f}", f"{frame.rho:.3f}",
            self.symbols, n_sym, pay_off if frame.ok else "",
            len(frame.payload) if frame.ok else 0])
        self.symbols += n_sym
        self.frames += 1
        self.ok += int(frame.ok)
        if self.frames % 20 == 0:
            self._csv_fh.flush()

    def close(self) -> None:
        if self._sym is None:
            return
        for fh in (self._sym, self._pay, self._csv_fh):
            fh.close()
        self._sym = None


def _jsonable(obj):
    if hasattr(obj, "__dataclass_fields__"):
        return _jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# =========================================================================== #
# Decoded messages
# =========================================================================== #
def save_message(folder: str, msg, when: float | None = None):
    """Save a reassembled :class:`framing.Message` in ``folder``.

    Files are unpacked from their container (images, sound, text, raw) and saved
    under their own name; typed text messages are appended to ``messages.txt``.
    Returns ``(path, media.Decoded or None)``.
    """
    from . import media
    from .dsp import framing as fr
    os.makedirs(folder, exist_ok=True)
    if msg.kind != fr.KIND_FILE:
        path = os.path.join(folder, "messages.txt")
        t = datetime.fromtimestamp(when or msg.first_seen).strftime("%Y-%m-%d %H:%M:%S")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"[{t}] #{msg.msg_id}: {msg.text}\n")
        return path, None
    try:
        dec = media.unpack(msg.data)
    except Exception as exc:
        dec = media.Decoded(media.MEDIA_FILE, "received.bin", msg.data,
                            f"undecodable container ({exc}), saved raw")
    path = unique_path(os.path.join(folder, safe_name(dec.name)))
    with open(path, "wb") as fh:
        fh.write(dec.data)
    return path, dec
