import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topklens.select import (
    canonical_topk,
    reference_topk,
    set_overlap,
    summarize_audits,
)


class CanonicalTopkTest(unittest.TestCase):
    def test_boundary_tie_prefers_lowest_doc_ids(self):
        scores = [1.0] * 5
        result = canonical_topk(scores, 3)
        self.assertEqual(result.doc_ids, [0, 1, 2])
        self.assertEqual(result.scores, [1.0, 1.0, 1.0])
        self.assertTrue(result.audit.boundary_tie)
        self.assertEqual(result.audit.tie_group_size, 5)
        self.assertEqual(result.audit.slots_from_tie_group, 3)
        self.assertEqual(result.audit.strict_above, 0)

    def test_tie_order_between_docs_is_by_id(self):
        scores = [2.0, 5.0, 5.0, 1.0]
        result = canonical_topk(scores, 3)
        self.assertEqual(result.doc_ids, [1, 2, 0])
        self.assertEqual(result.scores, [5.0, 5.0, 2.0])

    def test_no_tie_at_boundary(self):
        result = canonical_topk([3.0, 2.0, 1.0], 2)
        self.assertEqual(result.doc_ids, [0, 1])
        self.assertEqual(result.audit.tie_group_size, 1)
        self.assertEqual(result.audit.slots_from_tie_group, 1)
        self.assertFalse(result.audit.boundary_tie)

    def test_whole_tie_group_fits_is_not_a_cut(self):
        # top score shared by 2 docs and k=2 -> the group is fully taken
        result = canonical_topk([4.0, 4.0, 1.0], 2)
        self.assertEqual(result.doc_ids, [0, 1])
        self.assertEqual(result.audit.tie_group_size, 2)
        self.assertEqual(result.audit.slots_from_tie_group, 2)
        self.assertFalse(result.audit.boundary_tie)

    def test_zero_score_fill_is_counted(self):
        result = canonical_topk([0.5, 0.0, 0.0, 0.0], 3)
        self.assertEqual(result.doc_ids, [0, 1, 2])
        self.assertEqual(result.audit.zero_slots, 2)
        self.assertEqual(result.audit.tie_group_size, 3)

    def test_k_equals_n_returns_full_order(self):
        scores = [1.0, 3.0, 3.0, 0.5]
        result = canonical_topk(scores, 4)
        self.assertEqual(result.doc_ids, [1, 2, 0, 3])
        # k == n: the boundary is the minimum score (0.5, single doc)
        self.assertEqual(result.audit.threshold, 0.5)
        self.assertEqual(result.audit.slots_from_tie_group, 1)
        self.assertFalse(result.audit.boundary_tie)
        self.assertFalse(result.audit.kth_score_tied)

    def test_k_zero(self):
        result = canonical_topk([1.0, 2.0], 0)
        self.assertEqual(result.doc_ids, [])
        self.assertEqual(result.scores, [])
        self.assertEqual(result.audit.zero_slots, 0)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            canonical_topk([1.0], 2)
        with self.assertRaises(ValueError):
            canonical_topk([1.0], -1)
        with self.assertRaises(TypeError):
            canonical_topk([1.0], 1.0)
        with self.assertRaises(TypeError):
            canonical_topk([1.0], True)

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            canonical_topk([1.0, float("nan")], 1)

    def test_matches_full_sort_reference_on_discrete_scores(self):
        rng = random.Random(7)
        for _ in range(300):
            n = rng.randint(1, 60)
            # discrete values force many exact ties, like BM25 scores do
            scores = [float(rng.choice([0.0, 0.5, 1.5, 2.0, 2.5, 3.0])) for _ in range(n)]
            k = rng.randint(0, n)
            got = canonical_topk(scores, k)
            ref_scores, ref_ids = reference_topk(scores, k)
            self.assertEqual(got.doc_ids, ref_ids)
            self.assertEqual(got.scores, ref_scores)
            # audit invariants
            audit = got.audit
            if k:
                self.assertEqual(audit.strict_above + audit.slots_from_tie_group, k)
                self.assertEqual(audit.boundary_tie, audit.tie_group_size > audit.slots_from_tie_group)
                self.assertLessEqual(audit.slots_from_tie_group, audit.tie_group_size)

    def test_negative_scores(self):
        scores = [-1.0, -1.0, -2.0]
        full_group = canonical_topk(scores, 2)
        self.assertEqual(full_group.doc_ids, [0, 1])
        self.assertFalse(full_group.audit.boundary_tie)  # group of 2 taken whole
        self.assertTrue(full_group.audit.kth_score_tied)
        cut = canonical_topk(scores, 1)
        self.assertEqual(cut.doc_ids, [0])
        self.assertTrue(cut.audit.boundary_tie)

    def test_set_overlap(self):
        self.assertEqual(set_overlap([1, 2], [2, 1]), 1.0)
        self.assertAlmostEqual(set_overlap([1, 2], [2, 3]), 1 / 3)
        self.assertEqual(set_overlap([], []), 1.0)

    def test_summarize_audits(self):
        audits = [
            canonical_topk([1.0, 1.0, 1.0, 0.0], 2).audit,  # cut a group of 3
            canonical_topk([2.0, 1.0, 0.0], 1).audit,
        ]
        summary = summarize_audits(audits)
        self.assertEqual(summary["queries"], 2)
        self.assertEqual(summary["boundary_tie_queries"], 1)
        self.assertEqual(summary["kth_tied_queries"], 1)
        self.assertAlmostEqual(summary["boundary_tie_rate"], 0.5)
        self.assertEqual(summary["max_tie_group"], 3)
        self.assertEqual(summarize_audits([]), {"queries": 0})


if __name__ == "__main__":
    unittest.main()
