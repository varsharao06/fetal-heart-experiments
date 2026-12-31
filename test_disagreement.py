"""Check the published aggregates and the bounds independently."""

import json
import unittest

from disagreement import SOURCE, audit, bounds, compare


class DisagreementTests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(SOURCE.read_text(encoding="utf-8"))
        self.data = compare(self.rows)

    def test_counts_and_scope(self):
        runs = self.data["runs"]
        self.assertEqual(len(runs), 14)
        self.assertEqual(len(self.data["pairs"]), 91)
        self.assertEqual(sum(r["correct"] == 24 for r in runs.values()), 5)

    def test_equal_accuracy_extremes(self):
        pair = next(
            p
            for p in self.data["pairs"]
            if p["a"].startswith("Radiomics 0.38")
            and p["b"].startswith("Radiomics 0.60")
        )
        self.assertEqual(pair["chd"], (12, 16))
        self.assertEqual(pair["non_chd"], (12, 16))
        self.assertEqual(pair["total"], (24, 32))

    def test_identical_margins(self):
        matches = [p for p in self.data["pairs"] if p["total"][0] == 0]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["total"], (0, 34))

    def test_against_feasible_overlap_counts(self):
        for n in range(1, 21):
            for a in range(n + 1):
                for b in range(n + 1):
                    values = [
                        a + b - 2 * k
                        for k in range(n + 1)
                        if k <= a and k <= b and a + b - k <= n
                    ]
                    lo, hi = bounds(n, a, b)
                    self.assertEqual(sorted(values), list(range(lo, hi + 1, 2)))

    def test_order_independence(self):
        self.assertEqual(audit(), compare(reversed(self.rows)))

    def test_bad_counts(self):
        for bad in (True, None, 1.5, -1, 21):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bounds(20, bad, 2)

    def test_duplicate_run(self):
        with self.assertRaises(ValueError):
            compare(self.rows + [self.rows[0]])

    def test_wrong_class_totals(self):
        self.rows[0]["counts"][0] += 1
        self.rows[0]["counts"][3] -= 1
        with self.assertRaises(ValueError):
            compare(self.rows)

    def test_insufficient_records(self):
        with self.assertRaises(ValueError):
            compare(self.rows[:1])


if __name__ == "__main__":
    unittest.main()
