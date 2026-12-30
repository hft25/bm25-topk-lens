import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topklens.npyio import NpyFormatError, read_npy, write_npy


def _raw_npy(header: bytes, payload: bytes, major: int = 1) -> bytes:
    magic = b"\x93NUMPY" + bytes([major, 0])
    if major == 1:
        return magic + len(header).to_bytes(2, "little") + header + payload
    return magic + len(header).to_bytes(4, "little") + header + payload


class NpyIoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_roundtrip_float32_int32_int64(self):
        cases = [
            ("f", [1.5, -0.25, 2.4539594650268555]),
            ("i", [0, 7, -3, 2_000_000_000]),
            ("q", [0, 10**12]),
        ]
        for index, (typecode, values) in enumerate(cases):
            path = self._path(f"a{index}.npy")
            write_npy(path, typecode, values)
            got = read_npy(path)
            self.assertEqual(list(got), values)

    def test_float32_precision_is_preserved(self):
        path = self._path("f32.npy")
        write_npy(path, "f", [2.4539594650268555])
        got = read_npy(path)[0]
        self.assertEqual(got, 2.4539594650268555)
        self.assertNotEqual(got, 2.45395946502685)

    def test_bad_magic_rejected(self):
        path = self._path("bad.npy")
        with open(path, "wb") as fh:
            fh.write(b"NOTNPY" + b"\x00" * 20)
        with self.assertRaises(NpyFormatError):
            read_npy(path)

    def test_two_dimensional_rejected(self):
        header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }" + b" " * 20 + b"\n"
        payload = b"\x00" * 16
        path = self._path("2d.npy")
        with open(path, "wb") as fh:
            fh.write(_raw_npy(header, payload))
        with self.assertRaises(NpyFormatError):
            read_npy(path)

    def test_fortran_order_rejected(self):
        header = b"{'descr': '<f4', 'fortran_order': True, 'shape': (2,), }" + b" " * 20 + b"\n"
        path = self._path("fortran.npy")
        with open(path, "wb") as fh:
            fh.write(_raw_npy(header, b"\x00" * 8))
        with self.assertRaises(NpyFormatError):
            read_npy(path)

    def test_object_dtype_rejected(self):
        header = b"{'descr': '|O', 'fortran_order': False, 'shape': (1,), }" + b" " * 20 + b"\n"
        path = self._path("obj.npy")
        with open(path, "wb") as fh:
            fh.write(_raw_npy(header, b"\x00" * 8))
        with self.assertRaises(NpyFormatError):
            read_npy(path)

    def test_truncated_payload_rejected(self):
        path = self._path("trunc.npy")
        write_npy(path, "f", [1.0, 2.0])
        with open(path, "rb") as fh:
            raw = fh.read()
        with open(path, "wb") as fh:
            fh.write(raw[:-3])
        with self.assertRaises(NpyFormatError):
            read_npy(path)


if __name__ == "__main__":
    unittest.main()
