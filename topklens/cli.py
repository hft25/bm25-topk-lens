"""Command line entry point: ``python -m topklens audit ...``."""

from __future__ import annotations

import argparse
import json
import sys

from .index import SavedIndex
from .select import canonical_topk, summarize_audits


def _load_queries(path: str, k_override):
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if isinstance(payload, dict):
        queries = payload.get("queries", [])
        k = k_override if k_override is not None else payload.get("k", 10)
    elif isinstance(payload, list):
        queries = payload
        k = k_override if k_override is not None else 10
    else:
        raise ValueError("queries file must be a JSON list or an object with a 'queries' field")
    if k is None:
        k = 10
    return queries, int(k)


def _cell(text: str, width: int) -> str:
    return str(text).rjust(width)


def run_audit(args) -> int:
    index = SavedIndex.load(args.index)
    queries, k = _load_queries(args.queries, args.k)

    rows = []
    audits = []
    for query in queries:
        token_ids = index.token_ids(query)
        scores = index.score(token_ids)
        result = canonical_topk(scores, k)
        audits.append(result.audit)
        rows.append((len(token_ids), result))

    summary = summarize_audits(audits)
    summary.update(
        {
            "index": str(args.index),
            "num_docs": index.num_docs,
            "n_vocab": index.n_vocab,
            "nnz": index.nnz,
            "method": index.params.get("method"),
            "k": k,
        }
    )

    if args.json:
        payload = {
            "summary": summary,
            "queries": [
                {
                    "query": list(query),
                    "in_vocab_terms": len(index.token_ids(query)),
                    "audit": result.audit.to_dict(),
                    "top_scores": [float(s) for s in result.scores],
                    "top_doc_ids": result.doc_ids,
                }
                for query, (_, result) in zip(queries, rows)
            ],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        else:
            print(text)
        return 0

    show = max(0, min(args.show, len(rows)))
    if show:
        header = (
            f"{'query':>5} {'terms':>5} {'threshold':>12} {'tie_group':>9} "
            f"{'taken':>5} {'cut':>4} {'zero':>4} {'top1_doc':>8} {'top1_score':>11}"
        )
        print(header)
        print("-" * len(header))
        for position in range(show):
            terms, result = rows[position]
            audit = result.audit
            print(
                f"{position:>5} {terms:>5} {audit.threshold:>12.6f} {audit.tie_group_size:>9} "
                f"{audit.slots_from_tie_group:>5} {str(audit.boundary_tie):>4} {audit.zero_slots:>4} "
                f"{result.doc_ids[0] if result.doc_ids else -1:>8} "
                f"{result.scores[0] if result.scores else 0.0:>11.6f}"
            )
        print()

    print(f"index        : {args.index} (docs={index.num_docs}, vocab={index.n_vocab}, nnz={index.nnz}, method={index.params.get('method')})")
    print(f"queries      : {summary['queries']}  k={k}")
    print(
        "k-th score tie: {}/{} queries have >1 doc on the k-th score".format(
            summary["kth_tied_queries"], summary["queries"]
        )
    )
    print(
        "boundary cut : {}/{} ({:.1%})  mean tie group (cut only) = {:.2f}  max = {}".format(
            summary["boundary_tie_queries"],
            summary["queries"],
            summary["boundary_tie_rate"],
            summary["mean_tie_group_tied"],
            summary["max_tie_group"],
        )
    )
    print(
        "tie slots    : mean {:.2f} of k come from the cut group; queries with zero-score fill = {}".format(
            summary["mean_slots_from_tie_group_tied"], summary["zero_fill_queries"]
        )
    )
    print("rule         : score desc, doc id asc  (deterministic, backend-independent)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="topklens", description="Deterministic, tie-aware top-k for saved BM25S indexes (stdlib only).")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="score queries from a saved index and audit their top-k boundary")
    audit.add_argument("--index", required=True, help="directory written by BM25.save()")
    audit.add_argument("--queries", required=True, help="JSON file: list of token lists, or {k, queries}")
    audit.add_argument("--k", type=int, default=None, help="top-k (default: from file, else 10)")
    audit.add_argument("--show", type=int, default=8, help="how many per-query rows to print")
    audit.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    audit.add_argument("--out", default=None, help="write --json output to this file")
    audit.set_defaults(func=run_audit)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"topklens: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
