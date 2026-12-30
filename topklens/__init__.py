"""topklens — deterministic, tie-aware top-k selection over saved BM25S indexes.

Zero third-party dependencies: standard library only.
"""

from .index import (
    DEFAULT_FILES,
    IndexFormatError,
    SavedIndex,
    UnknownTokenError,
    f32,
)
from .npyio import NpyFormatError, read_npy, write_npy
from .select import (
    TieAudit,
    TopKResult,
    canonical_topk,
    reference_topk,
    set_overlap,
    summarize_audits,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_FILES",
    "IndexFormatError",
    "NpyFormatError",
    "SavedIndex",
    "TieAudit",
    "TopKResult",
    "UnknownTokenError",
    "canonical_topk",
    "f32",
    "read_npy",
    "reference_topk",
    "set_overlap",
    "summarize_audits",
    "write_npy",
]
