"""Packet framing: preamble + sync word + FEC-protected header and body.

Frame layout (bits on air, MSB first)::

    | lead-in | preamble 32b 0101.. | sync 0x1ACFFC1D | coded header | coded body |
                                                      |<--------- whitened ------->|

* **Header** (8 bytes, always Golay (24,12) + interleaved = 144 bits on air)::

      byte 0   kind (bits 7-5) | FEC code (bits 4-2) | interleaved (bit 1)
      byte 1   message id
      byte 2-3 fragment index (big endian)
      byte 4-5 fragment count
      byte 6   payload length (1 ... MAX_PAYLOAD)
      byte 7   CRC-8 of bytes 0-6

  The header says which FEC protects the body, so the receiver needs no FEC
  setting of its own.
* **Body**: payload + CRC-32 (over header bytes 0-6 and payload), encoded with
  the selected FEC and optionally block-interleaved.

All coded bits are XOR-ed with a PN9 sequence (x^9 + x^5 + 1) to break long runs
of identical bits (keeps FSK DC-free and gives PSK timing transitions).
Messages longer than ``MAX_PAYLOAD`` are fragmented (up to 65535 fragments) and
reassembled.
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import fec as F

LEADIN_BITS = 16                 # extra alternating bits for ramp-up / AGC settle
PREAMBLE_BITS = 32
SYNC_WORD = 0x1ACFFC1D           # CCSDS attached sync marker, good autocorrelation
SYNC_BITS = 32
HEADER_BYTES = 8
CRC_BYTES = 4
MAX_PAYLOAD = 240
MAX_FRAGMENTS = 65535
HEADER_FEC = F.FEC_GOLAY24
HEADER_CODED_BITS = F.coded_len(HEADER_FEC, HEADER_BYTES * 8)          # 144

KIND_TEXT = 0        # typed message, UTF-8
KIND_FILE = 1        # media container (see pluto_com_lite.media)
KINDS = (KIND_TEXT, KIND_FILE)


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


def _alternating(n: int) -> np.ndarray:
    return (np.arange(n) % 2 == 0).astype(np.uint8)  # 1,0,1,0,...


PREAMBLE = _alternating(PREAMBLE_BITS)
SYNC = np.array([(SYNC_WORD >> (31 - i)) & 1 for i in range(SYNC_BITS)], dtype=np.uint8)
REFERENCE_BITS = np.concatenate([PREAMBLE, SYNC])          # what the receiver correlates on
LEADIN = _alternating(LEADIN_BITS)


def _pn9(n: int) -> np.ndarray:
    state, out = 0x1FF, np.empty(n, dtype=np.uint8)
    for i in range(n):
        out[i] = state & 0xFF
        for _ in range(8):
            fb = (state ^ (state >> 5)) & 1
            state = (state >> 1) | (fb << 8)
    return out


MAX_CODED_BITS = HEADER_CODED_BITS + F.coded_len(F.FEC_REP3, (MAX_PAYLOAD + CRC_BYTES) * 8)
_WHITEN_BITS = np.unpackbits(_pn9(MAX_CODED_BITS // 8 + 8))
_WHITEN_SIGN = 1.0 - 2.0 * _WHITEN_BITS                     # for soft values


def _crc8(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


@dataclass
class Header:
    kind: int
    msg_id: int
    frag_idx: int
    frag_cnt: int
    length: int
    fec: int = F.FEC_NONE
    interleave: bool = False

    def fields(self) -> bytes:
        b0 = ((self.kind & 7) << 5) | ((self.fec & 7) << 2) | (int(self.interleave) << 1)
        return (bytes([b0, self.msg_id & 0xFF]) + self.frag_idx.to_bytes(2, "big")
                + self.frag_cnt.to_bytes(2, "big") + bytes([self.length]))

    def pack(self) -> bytes:
        f = self.fields()
        return f + bytes([_crc8(f)])

    @classmethod
    def unpack(cls, b: bytes) -> "Header | None":
        """None if the header CRC fails."""
        if len(b) < HEADER_BYTES or _crc8(b[:7]) != b[7]:
            return None
        return cls(kind=b[0] >> 5, msg_id=b[1], frag_idx=int.from_bytes(b[2:4], "big"),
                   frag_cnt=int.from_bytes(b[4:6], "big"), length=b[6],
                   fec=(b[0] >> 2) & 7, interleave=bool(b[0] & 2))

    def plausible(self) -> bool:
        return (self.kind in KINDS and self.fec in F.FEC_NAMES and 1 <= self.frag_cnt
                and self.frag_idx < self.frag_cnt and 0 < self.length <= MAX_PAYLOAD)


# --------------------------------------------------------------------------- #
# TX side
# --------------------------------------------------------------------------- #
def _code(code: int, bits: np.ndarray, interleave: bool) -> np.ndarray:
    c = F.encode(code, bits)
    return F.interleave(c, F.block(code)[1]) if interleave else c


def body_coded_bits(hdr: Header) -> int:
    return F.coded_len(hdr.fec, (hdr.length + CRC_BYTES) * 8)


def header_coded_bits(header: Header) -> np.ndarray:
    """The first HEADER_CODED_BITS of :func:`coded_bits` (they do not depend on the
    payload): once a header is decoded, its symbols are known reference symbols."""
    hbits = _code(HEADER_FEC, bytes_to_bits(header.pack()), True)
    return hbits ^ _WHITEN_BITS[:HEADER_CODED_BITS]


def coded_bits(header: Header, payload: bytes) -> np.ndarray:
    """Header + body after FEC, interleaving and whitening."""
    crc = zlib.crc32(header.fields() + payload).to_bytes(4, "big")
    hbits = _code(HEADER_FEC, bytes_to_bits(header.pack()), True)
    bbits = _code(header.fec, bytes_to_bits(payload + crc), header.interleave)
    allbits = np.concatenate([hbits, bbits])
    return allbits ^ _WHITEN_BITS[: len(allbits)]


def frame_bits(header: Header, payload: bytes) -> np.ndarray:
    return np.concatenate([LEADIN, PREAMBLE, SYNC, coded_bits(header, payload)])


def frame_len_bits(header: Header) -> int:
    return LEADIN_BITS + PREAMBLE_BITS + SYNC_BITS + HEADER_CODED_BITS + body_coded_bits(header)


# --------------------------------------------------------------------------- #
# RX side (soft values, > 0 = bit 1)
# --------------------------------------------------------------------------- #
def _decode(code: int, soft: np.ndarray, nbits: int, interleave: bool):
    if interleave:
        soft = F.deinterleave(soft, F.block(code)[1])
    return F.decode(code, soft, nbits)


def parse_header(soft: np.ndarray) -> Header | None:
    """Decode the 144 header soft values that follow the sync word."""
    s = np.asarray(soft[:HEADER_CODED_BITS], dtype=np.float64) * _WHITEN_SIGN[:HEADER_CODED_BITS]
    bits, _, _ = _decode(HEADER_FEC, s, HEADER_BYTES * 8, True)
    hdr = Header.unpack(bits_to_bytes(bits))
    return hdr if hdr is not None and hdr.plausible() else None


def parse_body(hdr: Header, soft: np.ndarray) -> tuple[bytes, int] | None:
    """Decode the body soft values (right after the header).

    Returns ``(payload, corrected_bits)`` if the CRC matches, else None."""
    n = body_coded_bits(hdr)
    if len(soft) < n:
        return None
    w = _WHITEN_SIGN[HEADER_CODED_BITS:HEADER_CODED_BITS + n]
    nbits = (hdr.length + CRC_BYTES) * 8
    bits, corrected, _ = _decode(hdr.fec, np.asarray(soft[:n], np.float64) * w, nbits,
                                 hdr.interleave)
    raw = bits_to_bytes(bits)
    payload, crc = raw[: hdr.length], raw[hdr.length: hdr.length + CRC_BYTES]
    if zlib.crc32(hdr.fields() + payload).to_bytes(4, "big") != crc:
        return None
    return payload, corrected


# --------------------------------------------------------------------------- #
# Messages <-> fragments
# --------------------------------------------------------------------------- #
def fragment(kind: int, data: bytes, msg_id: int, fec: int = F.FEC_NONE,
             interleave: bool = False) -> list[tuple[Header, bytes]]:
    if not data:
        raise ValueError("Nothing to send (empty message).")
    chunks = [data[i:i + MAX_PAYLOAD] for i in range(0, len(data), MAX_PAYLOAD)]
    if len(chunks) > MAX_FRAGMENTS:
        raise ValueError(f"Message too large: max {MAX_FRAGMENTS * MAX_PAYLOAD} bytes "
                         f"({len(data)} given).")
    n = len(chunks)
    return [(Header(kind, msg_id & 0xFF, i, n, len(c), fec, interleave), c)
            for i, c in enumerate(chunks)]


@dataclass
class Message:
    kind: int
    msg_id: int
    data: bytes
    repeats: int = 1
    first_seen: float = field(default_factory=time.time)

    @property
    def text(self) -> str:
        return self.data.decode("utf-8", errors="replace")


@dataclass
class Progress:
    kind: int
    msg_id: int
    received: int
    total: int


class Reassembler:
    """Collects fragments; emits each complete message once (repeats are counted)."""

    def __init__(self, timeout_s: float = 120.0):
        self.timeout_s = timeout_s
        self._partial: dict[tuple[int, int, int], dict] = {}
        self._done: dict[tuple[int, int, int], tuple[int, Message]] = {}

    def add(self, hdr: Header, payload: bytes) -> tuple[Message | None, Message | None]:
        """Returns (new_message, repeated_message)."""
        key = (hdr.kind, hdr.msg_id, hdr.frag_cnt)
        now = time.time()
        for k in [k for k, v in self._partial.items() if now - v["t"] > self.timeout_s]:
            del self._partial[k]
        entry = self._partial.setdefault(key, {"t": now, "frags": {}})
        entry["t"] = now
        entry["frags"][hdr.frag_idx] = payload
        if len(entry["frags"]) < hdr.frag_cnt:
            return None, None
        data = b"".join(entry["frags"][i] for i in range(hdr.frag_cnt))
        del self._partial[key]
        digest = zlib.crc32(data)
        if key in self._done and self._done[key][0] == digest:
            msg = self._done[key][1]
            msg.repeats += 1
            return None, msg
        msg = Message(hdr.kind, hdr.msg_id, data)
        self._done[key] = (digest, msg)
        return msg, None

    def progress(self) -> list[Progress]:
        """Messages still being received (most recently active first); repeat
        passes of messages already completed are not listed."""
        items = sorted(((k, v) for k, v in self._partial.items() if k not in self._done),
                       key=lambda kv: -kv[1]["t"])
        return [Progress(k[0], k[1], len(v["frags"]), k[2]) for k, v in items]

    def pending(self) -> int:
        return len(self._partial)
