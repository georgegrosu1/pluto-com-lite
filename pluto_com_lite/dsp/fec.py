"""Forward error correction for the packet modem (all decoders are vectorized).

Codes (``k`` data bits -> ``n`` coded bits):

* **Repetition 3** (1/3): every bit sent three times; decoded by summing the
  soft values (maximum-ratio combining, ~4.8 dB gain on AWGN).
* **Hamming (7,4)** (4/7): corrects one bit error per 7-bit codeword.
* **Golay (24,12)** (1/2): extended binary Golay code, d_min = 8; corrects up
  to three bit errors per 24-bit codeword (syndrome table decoding).

Soft-value convention used throughout: ``soft > 0`` means bit 1.

The block interleaver writes codewords as rows and sends columns, so a burst of
errors on the air is spread over many codewords.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

FEC_NONE, FEC_REP3, FEC_HAMMING74, FEC_GOLAY24 = 0, 1, 2, 3
FEC_NAMES = {FEC_NONE: "None", FEC_REP3: "Repetition 3", FEC_HAMMING74: "Hamming (7,4)",
             FEC_GOLAY24: "Golay (24,12)"}
FEC_BY_NAME = {v: k for k, v in FEC_NAMES.items()}
_KN = {FEC_NONE: (1, 1), FEC_REP3: (1, 3), FEC_HAMMING74: (4, 7), FEC_GOLAY24: (12, 24)}


def block(code: int) -> tuple[int, int]:
    """(k, n) of one codeword."""
    return _KN[code]


def rate(code: int) -> float:
    k, n = _KN[code]
    return k / n


def coded_len(code: int, nbits: int) -> int:
    k, n = _KN[code]
    return -(-nbits // k) * n


# --------------------------------------------------------------------------- #
# Hamming (7,4), systematic: codeword = d1 d2 d3 d4 p1 p2 p3
# --------------------------------------------------------------------------- #
_H74_P = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
_H74_G = np.hstack([np.eye(4, dtype=np.uint8), _H74_P])
_H74_H = np.hstack([_H74_P.T, np.eye(3, dtype=np.uint8)])
_H74_FIX = np.full(8, -1, dtype=np.int64)          # syndrome -> erroneous bit position
for _j in range(7):
    _H74_FIX[int(_H74_H[:, _j] @ np.array([4, 2, 1]))] = _j

# --------------------------------------------------------------------------- #
# Extended Golay (24,12), systematic: codeword = data(12) | data @ B (12)
# --------------------------------------------------------------------------- #
_GOLAY_B = np.array([[int(c) for c in row] for row in (
    "110111000101", "101110001011", "011100010111", "111000101101",
    "110001011011", "100010110111", "000101101111", "001011011101",
    "010110111001", "101101110001", "011011100011", "111111111110")], dtype=np.uint8)
_GOLAY_G = np.hstack([np.eye(12, dtype=np.uint8), _GOLAY_B])
_GOLAY_H = np.hstack([_GOLAY_B.T, np.eye(12, dtype=np.uint8)])
_W12 = (1 << np.arange(11, -1, -1)).astype(np.int64)


def _golay_table() -> tuple[np.ndarray, np.ndarray]:
    """Syndrome -> coset leader for every error pattern of weight <= 3 (2325 of 4096)."""
    err = np.zeros((4096, 24), dtype=np.uint8)
    ok = np.zeros(4096, dtype=bool)
    ok[0] = True
    for w in (1, 2, 3):
        for pos in combinations(range(24), w):
            e = np.zeros(24, dtype=np.uint8)
            e[list(pos)] = 1
            s = int(((_GOLAY_H @ e) % 2) @ _W12)
            err[s], ok[s] = e, True
    return err, ok


_GOLAY_ERR, _GOLAY_OK = _golay_table()


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def encode(code: int, bits: np.ndarray) -> np.ndarray:
    """Encode ``bits`` (zero padded to whole codewords)."""
    bits = np.asarray(bits, dtype=np.uint8)
    k, n = _KN[code]
    if code == FEC_NONE:
        return bits.copy()
    pad = (-len(bits)) % k
    d = np.concatenate([bits, np.zeros(pad, np.uint8)]).reshape(-1, k)
    if code == FEC_REP3:
        return np.repeat(d, 3, axis=1).ravel()
    g = _H74_G if code == FEC_HAMMING74 else _GOLAY_G
    return ((d.astype(np.int64) @ g) % 2).astype(np.uint8).ravel()


def decode(code: int, soft: np.ndarray, nbits: int) -> tuple[np.ndarray, int, bool]:
    """Decode soft values (``> 0`` = 1).

    Returns ``(bits[:nbits], corrected_bit_count, all_codewords_valid)``; the
    last flag is False when a Golay word had more errors than it can fix (the
    frame CRC is the final judge anyway)."""
    soft = np.asarray(soft, dtype=np.float64)
    k, n = _KN[code]
    need = coded_len(code, nbits)
    soft = soft[:need]
    hard = (soft > 0).astype(np.uint8)
    if code == FEC_NONE:
        return hard[:nbits], 0, True
    words = hard.reshape(-1, n)
    if code == FEC_REP3:
        dec = (soft.reshape(-1, 3).sum(axis=1) > 0).astype(np.uint8)
        corrected = int(np.sum(words != dec[:, None]))
        return dec[:nbits], corrected, True
    if code == FEC_HAMMING74:
        syn = ((words.astype(np.int64) @ _H74_H.T) % 2) @ np.array([4, 2, 1])
        pos = _H74_FIX[syn]
        rows = np.flatnonzero(pos >= 0)
        words = words.copy()
        words[rows, pos[rows]] ^= 1
        return words[:, :4].ravel()[:nbits], len(rows), True
    syn = ((words.astype(np.int64) @ _GOLAY_H.T) % 2) @ _W12
    fixed = words ^ _GOLAY_ERR[syn]
    corrected = int(_GOLAY_ERR[syn].sum())
    return fixed[:, :12].ravel()[:nbits], corrected, bool(_GOLAY_OK[syn].all())


def interleave(bits: np.ndarray, n: int) -> np.ndarray:
    """Rows = codewords of length ``n``; transmit column by column."""
    if n <= 1:
        return np.asarray(bits)
    return np.asarray(bits).reshape(-1, n).T.ravel()


def deinterleave(values: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return np.asarray(values)
    return np.asarray(values).reshape(n, -1).T.ravel()
