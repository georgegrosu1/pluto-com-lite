"""Packet framing: preamble + sync word + whitened header/payload/CRC32.

Frame layout (bits, MSB first)::

    | lead-in | preamble 32b 0101.. | sync 0x1ACFFC1D | whitened body ............ |
                                                      | hdr 5B | payload | CRC32 |

Header: ``kind, msg_id, frag_idx, frag_cnt, length`` (one byte each).
Body bytes are XOR-ed with a PN9 sequence (x^9 + x^5 + 1) to break long runs
of identical bits (keeps FSK DC-free and gives PSK timing transitions).
Messages longer than ``MAX_PAYLOAD`` are fragmented and reassembled.
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field

import numpy as np

LEADIN_BITS = 16                 # extra alternating bits for ramp-up / AGC settle
PREAMBLE_BITS = 32
SYNC_WORD = 0x1ACFFC1D           # CCSDS attached sync marker, good autocorrelation
SYNC_BITS = 32
HEADER_BYTES = 5
CRC_BYTES = 4
MAX_PAYLOAD = 240
MAX_FRAGMENTS = 255

KIND_TEXT = 0
KIND_FILE = 1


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


_WHITEN = _pn9(HEADER_BYTES + MAX_PAYLOAD + CRC_BYTES)


def whiten(data: bytes) -> bytes:
    arr = np.frombuffer(bytes(data), dtype=np.uint8)
    return (arr ^ _WHITEN[: len(arr)]).tobytes()


@dataclass
class Header:
    kind: int
    msg_id: int
    frag_idx: int
    frag_cnt: int
    length: int

    def pack(self) -> bytes:
        return bytes([self.kind, self.msg_id, self.frag_idx, self.frag_cnt, self.length])

    @classmethod
    def unpack(cls, b: bytes) -> "Header":
        return cls(b[0], b[1], b[2], b[3], b[4])

    def plausible(self) -> bool:
        return (self.kind in (KIND_TEXT, KIND_FILE) and 1 <= self.frag_cnt
                and self.frag_idx < self.frag_cnt and 0 < self.length <= MAX_PAYLOAD)


def body_bits(header: Header, payload: bytes) -> np.ndarray:
    raw = header.pack() + payload
    crc = zlib.crc32(raw).to_bytes(4, "big")
    return bytes_to_bits(whiten(raw + crc))


def frame_bits(header: Header, payload: bytes) -> np.ndarray:
    return np.concatenate([LEADIN, PREAMBLE, SYNC, body_bits(header, payload)])


def body_len_bits(payload_len: int) -> int:
    return (HEADER_BYTES + payload_len + CRC_BYTES) * 8


MAX_BODY_BITS = body_len_bits(MAX_PAYLOAD)


def parse_header(header_bits: np.ndarray) -> Header:
    return Header.unpack(whiten(bits_to_bytes(header_bits[: HEADER_BYTES * 8])))


def parse_body(bits: np.ndarray) -> tuple[Header, bytes] | None:
    """Return (header, payload) if the CRC matches, else None."""
    raw = whiten(bits_to_bytes(bits))
    hdr = Header.unpack(raw[:HEADER_BYTES])
    n = HEADER_BYTES + hdr.length
    if not hdr.plausible() or len(raw) < n + CRC_BYTES:
        return None
    if zlib.crc32(raw[:n]).to_bytes(4, "big") != raw[n:n + CRC_BYTES]:
        return None
    return hdr, raw[HEADER_BYTES:n]


# --------------------------------------------------------------------------- #
# Messages <-> fragments
# --------------------------------------------------------------------------- #
def encode_file_payload(name: str, data: bytes) -> bytes:
    return name.encode("utf-8")[:120] + b"\x00" + data


def fragment(kind: int, data: bytes, msg_id: int) -> list[tuple[Header, bytes]]:
    if not data:
        raise ValueError("Nothing to send (empty message).")
    chunks = [data[i:i + MAX_PAYLOAD] for i in range(0, len(data), MAX_PAYLOAD)]
    if len(chunks) > MAX_FRAGMENTS:
        raise ValueError(f"Message too large: max {MAX_FRAGMENTS * MAX_PAYLOAD} bytes "
                         f"({len(data)} given).")
    n = len(chunks)
    return [(Header(kind, msg_id & 0xFF, i, n, len(c)), c) for i, c in enumerate(chunks)]


@dataclass
class Message:
    kind: int
    msg_id: int
    data: bytes
    filename: str | None = None
    repeats: int = 1
    first_seen: float = field(default_factory=time.time)

    @property
    def text(self) -> str:
        return self.data.decode("utf-8", errors="replace")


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
        name = None
        if hdr.kind == KIND_FILE:
            name, _, data = data.partition(b"\x00")
            name = name.decode("utf-8", errors="replace") or "received.bin"
        msg = Message(hdr.kind, hdr.msg_id, data, name)
        self._done[key] = (digest, msg)
        return msg, None

    def pending(self) -> int:
        return len(self._partial)
