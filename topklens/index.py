"""Stdlib-only loader and scorer for an index saved by BM25S ``save()``.

The on-disk layout produced by upstream ``BM25.save`` is::

    data.csc.index.npy             float32[idf * tfc (+ nonoccurrence adjust)]
    indices.csc.index.npy          int32   row (document) ids, grouped by column
    indptr.csc.index.npy           int64   column boundaries, length n_vocab + 1
    vocab.index.json               {token: token_id}
    params.index.json              {k1, b, delta, method, idf_method, num_docs, ...}
    nonoccurrence_array.index.npy  float32[n_vocab]   (only for bm25l / bm25+)

Query-time scoring is the same posting-list accumulation upstream performs in
``BM25._compute_relevance_from_scores``: start from zeros, add each posting
score in float32 order, then (for methods that need it) add one shared
non-occurrence constant to every document.  We emulate that float32 rounding
with ``struct`` so the scores are bit-identical, not merely close.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

from .npyio import NpyFormatError, read_npy

DEFAULT_FILES = {
    "data": "data.csc.index.npy",
    "indices": "indices.csc.index.npy",
    "indptr": "indptr.csc.index.npy",
    "vocab": "vocab.index.json",
    "params": "params.index.json",
    "nonoccurrence": "nonoccurrence_array.index.npy",
}

_F32 = struct.Struct("<f")
_NONOCCURRENCE_METHODS = frozenset({"bm25l", "bm25+"})


def f32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32 (same as numpy float32)."""
    return _F32.unpack(_F32.pack(value))[0]


class IndexFormatError(ValueError):
    """Raised when a saved index violates the structural invariants."""


class UnknownTokenError(ValueError):
    """Raised when a token id has no column in the index."""


class SavedIndex:
    """Read-only view of a saved BM25S index.

    Attributes are plain Python sequences (``array.array`` or ``list``), so this
    class works without numpy installed.
    """

    def __init__(self, data, indices, indptr, vocab, params, nonoccurrence=None):
        self.data = data
        self.indices = indices
        self.indptr = indptr
        self.vocab = vocab
        self.params = params
        self.nonoccurrence = nonoccurrence
        self._validate()

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, directory, files: dict | None = None) -> "SavedIndex":
        """Load an index directory written by ``BM25.save(save_dir)``."""
        base = Path(directory)
        names = dict(DEFAULT_FILES)
        if files:
            names.update(files)

        def _need(key: str) -> Path:
            path = base / names[key]
            if not path.is_file():
                raise IndexFormatError(f"missing index file: {path.name}")
            return path

        with open(_need("vocab"), "r", encoding="utf-8") as fh:
            vocab = json.load(fh)
        with open(_need("params"), "r", encoding="utf-8") as fh:
            params = json.load(fh)

        data = read_npy(_need("data"))
        indices = read_npy(_need("indices"))
        indptr = read_npy(_need("indptr"))

        nonoccurrence = None
        nnoc_path = base / names["nonoccurrence"]
        if nnoc_path.is_file():
            nonoccurrence = read_npy(nnoc_path)

        return cls(data, indices, indptr, vocab, params, nonoccurrence)

    # -------------------------------------------------------------- validate
    def _validate(self) -> None:
        if len(self.indptr) < 1:
            raise IndexFormatError("indptr must contain at least one element")
        if self.indptr[0] != 0:
            raise IndexFormatError("indptr[0] must be 0")
        if self.indptr[-1] != len(self.data) or self.indptr[-1] != len(self.indices):
            raise IndexFormatError(
                "indptr[-1] must equal len(data) == len(indices): "
                f"{self.indptr[-1]} vs {len(self.data)} / {len(self.indices)}"
            )

        num_docs = int(self.params.get("num_docs", -1))
        if num_docs < 0:
            raise IndexFormatError("params.num_docs must be a non-negative integer")

        prev = 0
        for col in range(self.n_vocab):
            start, end = self.indptr[col], self.indptr[col + 1]
            if end < start:
                raise IndexFormatError(f"indptr decreases at column {col}")
            # Upstream builds the CSC doc-by-doc, so each column's row ids are
            # strictly increasing; a broken order would silently corrupt sums.
            for pos in range(start, end):
                row = self.indices[pos]
                if row < 0 or row >= num_docs:
                    raise IndexFormatError(
                        f"document id {row} out of range [0, {num_docs}) at position {pos}"
                    )
                if pos > start and row <= prev:
                    raise IndexFormatError(
                        f"column {col} row ids are not strictly increasing at position {pos}"
                    )
                prev = row

        if self.nonoccurrence is not None and len(self.nonoccurrence) != self.n_vocab:
            raise IndexFormatError(
                "nonoccurrence array length must equal n_vocab: "
                f"{len(self.nonoccurrence)} vs {self.n_vocab}"
            )

        method = self.params.get("method")
        if method in _NONOCCURRENCE_METHODS and self.nonoccurrence is None:
            raise IndexFormatError(
                f"method {method!r} needs nonoccurrence_array.index.npy, but it is missing"
            )

    # ------------------------------------------------------------- accessors
    @property
    def n_vocab(self) -> int:
        return len(self.indptr) - 1

    @property
    def num_docs(self) -> int:
        return int(self.params["num_docs"])

    @property
    def nnz(self) -> int:
        return len(self.data)

    def token_id(self, token: str):
        """Map a token string to its column id, or ``None`` if OOV."""
        token_id = self.vocab.get(token)
        if token_id is None or not isinstance(token_id, int):
            return None
        if token_id < 0 or token_id >= self.n_vocab:
            # e.g. the "" sentinel upstream appends one past n_vocab
            return None
        return token_id

    def token_ids(self, tokens) -> list[int]:
        """Map query tokens, dropping OOV ones (same policy as upstream)."""
        out = []
        for token in tokens:
            token_id = self.token_id(token)
            if token_id is not None:
                out.append(token_id)
        return out

    # --------------------------------------------------------------- scoring
    def score(self, token_ids) -> list[float]:
        """Return full ``num_docs`` score list for query token ids.

        Accumulation order and float32 rounding mirror upstream:
        posting lists are walked in query order; for bm25l/bm25+ the shared
        non-occurrence constant is summed in float32 and then added to every
        document.  Duplicate ids are counted as many times as they appear,
        matching ``get_scores_from_ids`` which does no de-duplication.
        """
        num_docs = self.num_docs
        scores = [0.0] * num_docs
        data, indices, indptr = self.data, self.indices, self.indptr

        for token_id in token_ids:
            if not isinstance(token_id, int) or token_id < 0 or token_id >= self.n_vocab:
                raise UnknownTokenError(
                    f"token id {token_id!r} has no column (n_vocab={self.n_vocab})"
                )
            for pos in range(indptr[token_id], indptr[token_id + 1]):
                doc = indices[pos]
                scores[doc] = f32(scores[doc] + data[pos])

        if self.nonoccurrence is not None:
            # 查询词共享的"零词频基础分"：与上游一致，先在 float32 下求和，再加给全部文档
            shared = 0.0
            for token_id in token_ids:
                shared = f32(shared + self.nonoccurrence[token_id])
            if shared != 0.0:
                scores = [f32(value + shared) for value in scores]
        return scores


__all__ = [
    "DEFAULT_FILES",
    "IndexFormatError",
    "SavedIndex",
    "UnknownTokenError",
    "NpyFormatError",
    "f32",
]
