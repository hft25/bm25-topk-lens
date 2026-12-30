"""Minimal stdlib-only reader for 1-D NumPy ``.npy`` files.

Only what a saved BM25S index needs: a single 1-D, C-contiguous numeric array
(float32 / float64 / int32 / int64 and friends).  Anything else -- pickled
object arrays, structured dtypes, n-D shapes -- is rejected with a clear
error instead of being guessed at.
"""

from __future__ import annotations

import array
import ast
import sys
from pathlib import Path

MAGIC = b"\x93NUMPY"

# numpy dtype kind+itemsize -> (array typecode, itemsize)
_TYPE_TABLE = {
    "i1": ("b", 1),
    "u1": ("B", 1),
    "i2": ("h", 2),
    "u2": ("H", 2),
    "i4": ("i", 4),
    "u4": ("I", 4),
    "i8": ("q", 8),
    "u8": ("Q", 8),
    "f4": ("f", 4),
    "f8": ("d", 8),
}


class NpyFormatError(ValueError):
    """Raised when a file is not a plain 1-D numeric ``.npy`` array."""


def _parse_header(raw: bytes) -> tuple[dict, int]:
    """Parse the header; return ``(header_dict, payload_offset)``."""
    if len(raw) < 10 or raw[:6] != MAGIC:
        raise NpyFormatError("not a .npy file (bad magic)")
    major, minor = raw[6], raw[7]
    if major == 1:
        header_len = int.from_bytes(raw[8:10], "little")
        offset = 10
    elif major in (2, 3):
        header_len = int.from_bytes(raw[8:12], "little")
        offset = 12
    else:
        raise NpyFormatError(f"unsupported .npy version {major}.{minor}")
    end = offset + header_len
    try:
        header = ast.literal_eval(raw[offset:end].decode("latin1"))
    except (SyntaxError, ValueError) as exc:  # pragma: no cover - corrupted file
        raise NpyFormatError(f"unreadable .npy header: {exc}") from exc
    if not isinstance(header, dict):
        raise NpyFormatError("unreadable .npy header: not a dict")
    return header, end


def _split_descr(descr) -> tuple[str, str]:
    """Return ``(endian, kind_itemsize)`` from a numpy dtype descriptor."""
    if not isinstance(descr, str) or len(descr) < 3:
        raise NpyFormatError(f"unsupported dtype descriptor: {descr!r}")
    endian, kind = descr[0], descr[1:]
    if endian not in "<>=|":
        raise NpyFormatError(f"unsupported byte order in dtype: {descr!r}")
    if kind not in _TYPE_TABLE:
        raise NpyFormatError(f"unsupported dtype: {descr!r}")
    return endian, kind


def read_npy(path) -> array.array:
    """Read a 1-D ``.npy`` file into an ``array.array``.

    Values keep their on-disk dtype (e.g. float32 stays float32 precision).
    """
    raw = Path(path).read_bytes()
    header, data_offset = _parse_header(raw)
    if header.get("fortran_order"):
        raise NpyFormatError("Fortran-ordered arrays are not supported")
    shape = header.get("shape")
    if not isinstance(shape, tuple) or len(shape) != 1:
        raise NpyFormatError(f"only 1-D arrays are supported, got shape={shape!r}")
    (length,) = shape

    endian, kind = _split_descr(header.get("descr"))
    typecode, itemsize = _TYPE_TABLE[kind]
    if array.array(typecode).itemsize != itemsize:  # pragma: no cover - exotic platform
        raise NpyFormatError(
            f"platform array({typecode!r}) itemsize differs from dtype {kind!r}"
        )

    payload = raw[data_offset:]
    expected = length * itemsize
    if len(payload) != expected:
        raise NpyFormatError(
            f"payload size mismatch: expected {expected} bytes, got {len(payload)}"
        )

    values = array.array(typecode)
    values.frombytes(payload)
    # '>' means big-endian; '<' is little-endian; '=' and '|' are host order.
    host_big = sys.byteorder == "big"
    if (endian == ">" and not host_big) or (endian == "<" and host_big):
        values.byteswap()
    return values


def write_npy(path, typecode: str, values) -> None:
    """Write a 1-D array in ``.npy`` v1.0 format (test/fixture helper)."""
    if typecode not in ("i", "I", "q", "Q", "f", "d", "b", "B", "h", "H"):
        raise ValueError(f"unsupported typecode: {typecode!r}")
    dtype = {
        "b": "|i1",
        "B": "|u1",
        "h": "<i2",
        "H": "<u2",
        "i": "<i4",
        "I": "<u4",
        "q": "<i8",
        "Q": "<u8",
        "f": "<f4",
        "d": "<f8",
    }[typecode]
    arr = array.array(typecode)
    arr.extend(values)
    if sys.byteorder == "big" and typecode not in ("b", "B"):
        arr.byteswap()
    header = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({len(arr)},), }}".encode("latin1")
    # numpy pads the header so that the payload starts on a 64-byte boundary
    pad = 64 - ((10 + len(header) + 1) % 64)
    header = header + b" " * pad + b"\n"
    with open(path, "wb") as fh:
        fh.write(MAGIC + b"\x01\x00")
        fh.write(len(header).to_bytes(2, "little"))
        fh.write(header)
        fh.write(arr.tobytes())
