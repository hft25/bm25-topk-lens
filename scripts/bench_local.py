"""Local (stdlib-only) micro-benchmarks for topklens.

Run:  python scripts/bench_local.py [--n 200000] [--trials 25]

Compares, on synthetic tie-heavy score vectors (BM25 scores are full of exact
ties), the histogram-based canonical selector against the naive full sort that
also implements the same rule.  Absolute Python numbers are not comparable to
numpy/numba; the point is the algorithmic shape (D distinct scores vs n docs)
and that the canonical answer costs no more than a full sort.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from topklens import SavedIndex, canonical_topk, reference_topk, summarize_audits  # noqa: E402


def make_tie_heavy(n: int, distinct: int, seed: int = 11):
    rng = random.Random(seed)
    values = [round(0.01 * i, 2) for i in range(1, distinct + 1)]
    # Zipf-like popularity of score values so the top is crowded, like BM25
    weights = [1.0 / (i + 1) ** 0.8 for i in range(distinct)]
    picks = rng.choices(range(distinct), weights=weights, k=n)
    return [values[i] for i in picks]


def time_it(fn, trials: int):
    samples = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200_000)
    parser.add_argument("--distinct", type=int, default=512)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--trials", type=int, default=25)
    args = parser.parse_args()

    scores = make_tie_heavy(args.n, args.distinct)
    out = {
        "synthetic": {
            "n": args.n,
            "distinct_scores": args.distinct,
            "k": args.k,
            "trials": args.trials,
        }
    }
    result = canonical_topk(scores, args.k)
    assert result.doc_ids == reference_topk(scores, args.k)[1]
    out["synthetic"]["boundary_tie_group"] = result.audit.tie_group_size
    out["synthetic"]["slots_from_tie_group"] = result.audit.slots_from_tie_group

    t_canonical = time_it(lambda: canonical_topk(scores, args.k), args.trials)
    t_reference = time_it(lambda: reference_topk(scores, args.k), args.trials)
    out["synthetic"]["canonical_topk_ms"] = round(t_canonical * 1e3, 3)
    out["synthetic"]["full_sort_reference_ms"] = round(t_reference * 1e3, 3)
    out["synthetic"]["speedup_vs_full_sort"] = round(t_reference / t_canonical, 2)

    # -- selection-only cost on the committed sample index (n = 3000) ---------
    index_dir = REPO / "examples" / "sample_index"
    queries_path = REPO / "examples" / "queries.json"
    if index_dir.is_dir() and queries_path.is_file():
        index = SavedIndex.load(index_dir)
        payload = json.loads(queries_path.read_text(encoding="utf-8"))
        k = payload.get("k", 10)
        score_lists = [index.score(index.token_ids(q)) for q in payload["queries"]]
        audit_list = []

        def select_all():
            return [canonical_topk(scores, k) for scores in score_lists]

        results = select_all()
        audit_list = [r.audit for r in results]
        t_select = time_it(select_all, 15)
        t_ref = time_it(lambda: [reference_topk(scores, k) for scores in score_lists], 5)
        out["sample_index"] = {
            "num_docs": index.num_docs,
            "queries": len(score_lists),
            "k": k,
            "select_all_queries_ms": round(t_select * 1e3, 3),
            "select_per_query_us": round(t_select * 1e6 / len(score_lists), 2),
            "full_sort_all_queries_ms": round(t_ref * 1e3, 3),
            "speedup_vs_full_sort": round(t_ref / t_select, 2),
            "tie_summary": summarize_audits(audit_list),
        }

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
