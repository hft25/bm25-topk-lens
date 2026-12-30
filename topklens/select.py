"""Deterministic, tie-aware top-k selection for BM25 score arrays.

Why this exists
---------------
BM25 scores are full of exact ties: the score of a document for a term depends
only on (term frequency, document length), so every document with the same
profile lands on the identical float.  Whenever the k-th score is shared by
more documents than there are remaining slots, "top-k" is no longer a single
well-defined set unless a tie-break rule is fixed.

Upstream picks the set with ``np.argpartition`` (numpy backend) or a binary
min-heap (numba backend); both leave the boundary tie group only partially
ordered, so the two backends disagree with each other and with a full sort.

This module fixes the rule explicitly: **score descending, then document id
ascending**.  Selection runs in two linear passes over a score histogram
instead of sorting all n scores:

1. count how many documents sit on each distinct score (ties collapse into one
   bucket, so the number of buckets D is typically far below n);
2. walk the buckets from the top until k documents are covered -- that gives
   the boundary score, how many slots come from it, and the full tie-group size;
3. scan documents in id order: take everything strictly above the boundary,
   then the lowest ``slots`` ids from the boundary group.

Complexity is O(n + D log D + k log k) time and O(D + k) extra memory, and the
result only depends on the score vector, never on partition internals.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class TieAudit:
    """What happened at the top-k boundary of one query."""

    k: int
    threshold: float          # k-th largest score
    strict_above: int         # documents scoring strictly above the threshold
    tie_group_size: int       # documents sharing the threshold score
    slots_from_tie_group: int  # how many of them the canonical answer takes
    kth_score_tied: bool      # True iff more than one document has the k-th score
    boundary_tie: bool        # True iff the boundary group is cut (partial take)
    zero_slots: int           # selected slots whose score is exactly 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TopKResult:
    scores: list
    doc_ids: list
    audit: TieAudit


def _select(scores, k: int) -> TopKResult:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int, got {type(k).__name__}")
    n = len(scores)
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if k > n:
        raise ValueError(f"k={k} exceeds the number of documents ({n})")

    # NaN 无法参与全序比较，宁可报错也不要返回任意答案。
    # 用 C 层的 sum() + isnan 判断：任何 NaN 都会污染总和，成本 O(n) 但不占 Python 循环。
    try:
        total = sum(scores)
    except TypeError as exc:
        raise ValueError("scores must be finite numbers") from exc
    if math.isnan(total):
        raise ValueError("scores must be finite numbers (NaN is not allowed)")

    if k == 0:
        return TopKResult([], [], TieAudit(0, 0.0, 0, 0, 0, False, False, 0))

    # 第一遍：按分数做直方图。BM25 分数重复度很高，并列会折叠成同一个桶，
    # 所以后续只需要给 D 个"不同分数"排序，而不是给 n 篇文档排序。
    # Counter(list) 走 C 层计数，比 Python 循环累加 dict 快一倍以上。
    counts = Counter(scores)

    remaining = k
    strict_above = 0
    threshold = 0.0
    tie_group_size = 0
    slots = 0
    for value in sorted(counts, reverse=True):
        bucket = counts[value]
        if remaining <= bucket:
            threshold = value
            tie_group_size = bucket
            slots = remaining
            break
        remaining -= bucket
        strict_above += bucket

    # 第二遍：按文档号升序扫描。严格高于阈值的全部入选；阈值组按编号从小到大
    # 截取 slots 篇 —— 这就是"并列时小文档号优先"的唯一确定规则。
    chosen: list[tuple[float, int]] = []
    taken_at_threshold = 0
    for doc_id, value in enumerate(scores):
        if value > threshold:
            chosen.append((value, doc_id))
        elif value == threshold and taken_at_threshold < slots:
            chosen.append((value, doc_id))
            taken_at_threshold += 1

    # 只对选中的 k 篇排序：分数降序，同分时文档号升序
    chosen.sort(key=lambda pair: (-pair[0], pair[1]))
    top_scores = [pair[0] for pair in chosen]
    top_ids = [pair[1] for pair in chosen]

    audit = TieAudit(
        k=k,
        threshold=threshold,
        strict_above=strict_above,
        tie_group_size=tie_group_size,
        slots_from_tie_group=slots,
        kth_score_tied=tie_group_size > 1,
        boundary_tie=tie_group_size > slots,
        zero_slots=sum(1 for value in top_scores if value == 0.0),
    )
    return TopKResult(top_scores, top_ids, audit)


def canonical_topk(scores, k: int) -> TopKResult:
    """Return the unique top-k under the rule *score desc, doc id asc*.

    Besides the top scores/ids, the result carries a :class:`TieAudit` that
    explains how the boundary was resolved (how large the tied group was and
    how many of its documents were actually taken).
    """
    return _select(scores, k)


def reference_topk(scores, k: int) -> tuple[list, list]:
    """Naive full-sort reference used by tests and as an oracle in benchmarks."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if k > len(scores):
        raise ValueError(f"k={k} exceeds the number of documents ({len(scores)})")
    order = sorted(range(len(scores)), key=lambda doc_id: (-scores[doc_id], doc_id))
    order = order[:k]
    return [scores[doc_id] for doc_id in order], order


def summarize_audits(audits) -> dict:
    """Aggregate per-query tie audits into a compact report."""
    audits = list(audits)
    total = len(audits)
    if total == 0:
        return {"queries": 0}
    tied = [item for item in audits if item.boundary_tie]
    return {
        "queries": total,
        "kth_tied_queries": sum(1 for item in audits if item.kth_score_tied),
        "boundary_tie_queries": len(tied),
        "boundary_tie_rate": len(tied) / total,
        "mean_tie_group_all": sum(item.tie_group_size for item in audits) / total,
        "max_tie_group": max(item.tie_group_size for item in audits),
        "mean_tie_group_tied": (sum(item.tie_group_size for item in tied) / len(tied)) if tied else 0.0,
        "mean_slots_from_tie_group_tied": (
            sum(item.slots_from_tie_group for item in tied) / len(tied) if tied else 0.0
        ),
        "zero_fill_queries": sum(1 for item in audits if item.zero_slots > 0),
    }


def set_overlap(left_ids, right_ids) -> float:
    """Jaccard overlap of two top-k id sets (1.0 == identical set)."""
    left, right = set(left_ids), set(right_ids)
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


__all__ = [
    "TieAudit",
    "TopKResult",
    "canonical_topk",
    "reference_topk",
    "set_overlap",
    "summarize_audits",
]
