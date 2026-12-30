"""Upstream oracle: compare topklens against real bm25s (numpy + numba backends).

Must run with an interpreter that has bm25s + numpy + numba installed, e.g.::

    D:/实习/Daily_Hunt/bm25s/.venv/Scripts/python.exe scripts/oracle_upstream.py

It:
  1. builds a deterministic tie-heavy corpus (3000 docs, Zipf vocabulary),
  2. saves a real BM25S index to examples/sample_index/ (committed, ~0.5 MB),
  3. records upstream top-k for three rules on the same 200 queries:
       * numpy backend  (argpartition, upstream default)
       * numba backend  (binary min-heap)
       * canonical      (full sort: score desc, doc id asc)
  4. checks that topklens' stdlib scoring is bit-identical to upstream get_scores,
  5. writes results/oracle_upstream.json.
"""

from __future__ import annotations

import bisect
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import bm25s  # noqa: E402

from topklens import SavedIndex, canonical_topk, summarize_audits  # noqa: E402

SEED = 20261231
N_DOCS = 3000
DOC_LEN = 24
N_VOCAB = 2000
N_QUERIES = 200
K = 10


def make_corpus():
    rng = random.Random(SEED)
    weights = [1.0 / (i + 1) ** 0.9 for i in range(N_VOCAB)]
    total = sum(weights)
    cumulative, acc = [], 0.0
    for weight in weights:
        acc += weight
        cumulative.append(acc / total)
    words = [f"w{i}" for i in range(N_VOCAB)]
    docs = [
        [words[bisect.bisect_left(cumulative, rng.random())] for _ in range(DOC_LEN)]
        for _ in range(N_DOCS)
    ]
    queries = [[words[rng.randrange(N_VOCAB)] for _ in range(3)] for _ in range(N_QUERIES)]
    return docs, queries


def canonical_reference(scores_np, k):
    """score desc, doc id asc -- what a full sort gives."""
    order = np.lexsort((np.arange(len(scores_np)), -scores_np))[:k]
    return [int(i) for i in order], [float(scores_np[i]) for i in order]


def main():
    docs, queries = make_corpus()
    retriever = bm25s.BM25(corpus=None)
    retriever.index(docs, show_progress=False)

    index_dir = REPO / "examples" / "sample_index"
    retriever.save(str(index_dir), corpus=None, show_progress=False)
    with open(REPO / "examples" / "queries.json", "w", encoding="utf-8") as fh:
        json.dump({"k": K, "queries": queries}, fh, ensure_ascii=False, indent=1)

    # ---------------------------------------------------------------- upstream
    res_np = retriever.retrieve(queries, k=K, backend_selection="numpy", show_progress=False)
    ids_np = [[int(x) for x in row] for row in res_np.documents]
    scores_np_out = [[float(x) for x in row] for row in res_np.scores]

    _ = retriever.retrieve([queries[0]], k=K, backend_selection="numba", show_progress=False)
    res_nb = retriever.retrieve(queries, k=K, backend_selection="numba", show_progress=False)
    ids_nb = [[int(x) for x in row] for row in res_nb.documents]

    upstream_scores = [retriever.get_scores(q) for q in queries]
    ref_ids, ref_scores = [], []
    for scores_q in upstream_scores:
        ids, sc = canonical_reference(scores_q, K)
        ref_ids.append(ids)
        ref_scores.append(sc)

    # ---------------------------------------------------------------- upstream timing
    t0 = time.perf_counter()
    for _ in range(3):
        retriever.retrieve(queries, k=K, backend_selection="numpy", show_progress=False)
    t_np = (time.perf_counter() - t0) / 3
    t0 = time.perf_counter()
    for _ in range(3):
        retriever.retrieve(queries, k=K, backend_selection="numba", show_progress=False)
    t_nb = (time.perf_counter() - t0) / 3

    # ------------------------------------------------------------------ topklens
    index = SavedIndex.load(index_dir)
    t0 = time.perf_counter()
    for _ in range(3):
        mine, audits = [], []
        for query in queries:
            scores = index.score(index.token_ids(query))
            result = canonical_topk(scores, K)
            mine.append(result)
    t_mine = (time.perf_counter() - t0) / 3

    # 逐查询把 topklens 全量分数与 upstream get_scores 做位级比较（float32 view 成 uint32）
    bit_equal = 0
    for qi in range(N_QUERIES):
        full_mine = np.asarray(index.score(index.token_ids(queries[qi])), dtype=np.float32)
        full_up = np.asarray(upstream_scores[qi], dtype=np.float32)
        if np.array_equal(full_mine.view(np.uint32), full_up.view(np.uint32)):
            bit_equal += 1

    def set_of(rows):
        return [frozenset(row) for row in rows]

    sets_np, sets_nb, sets_ref = set_of(ids_np), set_of(ids_nb), set_of(ref_ids)
    sets_mine = [frozenset(r.doc_ids) for r in mine]

    def agree(a, b):
        return sum(1 for x, y in zip(a, b) if x == y)

    score_seq_equal = sum(
        1 for qi in range(N_QUERIES) if scores_np_out[qi] == ref_scores[qi]
    )

    audits = [r.audit for r in mine]
    tie_stats = summarize_audits(audits)
    tie_stats["cut_boundary_queries"] = tie_stats["boundary_tie_queries"]

    oracle = {
        "generated_by": "scripts/oracle_upstream.py",
        "seed": SEED,
        "corpus": {"num_docs": N_DOCS, "doc_len": DOC_LEN, "vocab_draw": N_VOCAB, "index_nnz": int(index.nnz)},
        "queries": {"count": N_QUERIES, "terms_per_query": 3, "k": K},
        "method": index.params.get("method"),
        "scoring": {
            "queries_bit_identical_full_vector": bit_equal,
            "queries_total": N_QUERIES,
        },
        "agreement": {
            "numpy_backend_vs_canonical": agree(sets_np, sets_ref),
            "numba_backend_vs_canonical": agree(sets_nb, sets_ref),
            "numpy_vs_numba": agree(sets_np, sets_nb),
            "topklens_vs_canonical": agree(sets_mine, sets_ref),
            "total_queries": N_QUERIES,
        },
        "scores": {
            "numpy_output_scores_equal_canonical_scores": score_seq_equal,
            "total_queries": N_QUERIES,
        },
        "tie_stats": tie_stats,
        "timing_seconds_200_queries": {
            "upstream_numpy_backend": round(t_np, 4),
            "upstream_numba_backend": round(t_nb, 4),
            "topklens_stdlib_score_plus_select": round(t_mine, 4),
        },
        "canonical_first_query": {
            "query": queries[0],
            "doc_ids": ref_ids[0],
            "scores": ref_scores[0],
        },
        "example_query0": {
            "query": queries[0],
            "numpy_ids": ids_np[0],
            "numba_ids": ids_nb[0],
            "canonical_ids": ref_ids[0],
            "topklens_ids": mine[0].doc_ids,
            "audit": mine[0].audit.to_dict(),
        },
    }

    out_path = REPO / "results" / "oracle_upstream.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(oracle, fh, ensure_ascii=False, indent=2)

    print(json.dumps({k: oracle[k] for k in ("scoring", "agreement", "scores", "tie_stats", "timing_seconds_200_queries")}, ensure_ascii=False, indent=2))
    print("first query:", json.dumps(oracle["example_query0"], ensure_ascii=False))


if __name__ == "__main__":
    main()
