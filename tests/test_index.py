import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topklens.index import (
    IndexFormatError,
    SavedIndex,
    UnknownTokenError,
    f32,
)
from topklens.npyio import write_npy


def _write_index(base, data, indices, indptr, vocab, params, nonoccurrence=None):
    write_npy(os.path.join(base, "data.csc.index.npy"), "f", data)
    write_npy(os.path.join(base, "indices.csc.index.npy"), "i", indices)
    write_npy(os.path.join(base, "indptr.csc.index.npy"), "q", indptr)
    with open(os.path.join(base, "vocab.index.json"), "w", encoding="utf-8") as fh:
        json.dump(vocab, fh)
    with open(os.path.join(base, "params.index.json"), "w", encoding="utf-8") as fh:
        json.dump(params, fh)
    if nonoccurrence is not None:
        write_npy(os.path.join(base, "nonoccurrence_array.index.npy"), "f", nonoccurrence)


def _tiny_params(method="lucene"):
    return {
        "k1": 1.5,
        "b": 0.75,
        "delta": 0.5,
        "method": method,
        "idf_method": method,
        "dtype": "float32",
        "int_dtype": "int32",
        "num_docs": 3,
        "version": "0.0.0",
        "backend": "numpy",
    }


class SavedIndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name

    def _build_tiny(self, method="lucene", nonoccurrence=None):
        # 3 docs, 3 terms:  a -> docs {0, 2}, b -> doc {1}, c -> doc {2}
        data = [1.5, 2.5, 4.0, 0.5]
        indices = [0, 2, 1, 2]
        indptr = [0, 2, 3, 4]
        vocab = {"a": 0, "b": 1, "c": 2, "": 3}
        params = _tiny_params(method)
        _write_index(self.base, data, indices, indptr, vocab, params, nonoccurrence)
        return SavedIndex.load(self.base)

    def _write_custom(self, data, indices, indptr, vocab):
        _write_index(self.base, data, indices, indptr, vocab, _tiny_params())

    def test_load_and_score_single_term(self):
        index = self._build_tiny()
        self.assertEqual(index.num_docs, 3)
        self.assertEqual(index.n_vocab, 3)
        self.assertEqual(index.nnz, 4)
        self.assertEqual(index.score(index.token_ids(["a"])), [1.5, 0.0, 2.5])

    def test_score_multiple_terms_accumulate(self):
        index = self._build_tiny()
        self.assertEqual(index.score([0, 2]), [1.5, 0.0, 3.0])

    def test_duplicate_query_terms_are_counted_twice(self):
        index = self._build_tiny()
        self.assertEqual(index.score([0, 0]), [3.0, 0.0, 5.0])

    def test_empty_query_is_all_zero(self):
        index = self._build_tiny()
        self.assertEqual(index.score([]), [0.0, 0.0, 0.0])

    def test_oov_tokens_are_dropped(self):
        index = self._build_tiny()
        self.assertEqual(index.token_ids(["a", "zzz", "b"]), [0, 1])

    def test_empty_token_sentinel_past_n_vocab_is_not_queryable(self):
        index = self._build_tiny()
        # upstream appends "" with id == n_vocab; it has no column
        self.assertIsNone(index.token_id(""))
        self.assertEqual(index.token_ids([""]), [])

    def test_unknown_token_id_raises(self):
        index = self._build_tiny()
        with self.assertRaises(UnknownTokenError):
            index.score([3])
        with self.assertRaises(UnknownTokenError):
            index.score([-1])

    def test_nonoccurrence_constant_added_to_all_docs_in_f32(self):
        nonocc = [0.1, 0.2, 0.3]
        index = self._build_tiny(method="bm25+", nonoccurrence=nonocc)
        expected = [f32(1.5 + f32(0.1)), f32(0.0 + f32(0.1)), f32(2.5 + f32(0.1))]
        self.assertEqual(index.score([0]), expected)
        # two query terms sum the constant first, then add once
        shared = f32(f32(0.1) + f32(0.3))
        expected_two = [f32(1.5 + shared), f32(0.0 + shared), f32(3.0 + shared)]
        self.assertEqual(index.score([0, 2]), expected_two)

    def test_bm25plus_without_nonoccurrence_file_rejected(self):
        with self.assertRaises(IndexFormatError):
            self._build_tiny(method="bm25+", nonoccurrence=None)

    def test_indptr_mismatch_rejected(self):
        self._write_custom([1.5, 2.5], [0, 2, 1], [0, 2, 3], {"a": 0, "b": 1})
        with self.assertRaises(IndexFormatError):
            SavedIndex.load(self.base)

    def test_indptr_decreasing_rejected(self):
        self._write_custom([1.5, 2.5, 4.0, 0.5], [0, 2, 1, 2], [0, 2, 1, 4], {"a": 0, "b": 1, "c": 2})
        with self.assertRaises(IndexFormatError):
            SavedIndex.load(self.base)

    def test_rows_must_be_strictly_increasing_per_column(self):
        # column a lists docs [2, 0]: within-column order is broken
        self._write_custom([1.5, 2.5, 4.0, 0.5], [2, 0, 1, 2], [0, 2, 3, 4], {"a": 0, "b": 1, "c": 2})
        with self.assertRaises(IndexFormatError):
            SavedIndex.load(self.base)

    def test_row_out_of_range_rejected(self):
        self._write_custom([1.5, 2.5], [0, 9], [0, 2], {"a": 0})
        with self.assertRaises(IndexFormatError):
            SavedIndex.load(self.base)

    def test_missing_file_rejected(self):
        with self.assertRaises(IndexFormatError):
            SavedIndex.load(self.base)


if __name__ == "__main__":
    unittest.main()
