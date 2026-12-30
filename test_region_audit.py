import io
import json
import unittest
from contextlib import redirect_stdout

from region_audit import SUMMARY, audit, geometry, load


class RegionAuditTests(unittest.TestCase):
    def setUp(self):
        self.saved = json.loads(SUMMARY.read_text())
        self.rows = load()
        self.centers = self.saved["centers"]

    def test_distinct_denominators(self):
        with redirect_stdout(io.StringIO()) as report:
            audit(self.saved, self.rows)
        self.assertIn("Preview flags 4/5", report.getvalue())
        self.assertIn("Full CHD evaluation flags 18/24", report.getvalue())
        self.assertEqual(self.saved["labels"]["RA"], 4)

    def test_union(self):
        unique, shared, _ = geometry(self.centers)
        self.assertEqual((unique, shared), (27100, 4900))
        self.assertEqual(unique + shared, 5 * 80**2)

    def test_central_overlap(self):
        _, _, shared = geometry(self.centers)
        self.assertEqual(shared["Aorta"], 32**2 + 2 * 32 * 38 + 38**2)
        self.assertEqual(shared["RA"], 38**2)
        self.assertEqual(sum(shared.values()), 2 * shared["Aorta"])

    def test_missing_window(self):
        del self.centers["LV"]
        with self.assertRaisesRegex(ValueError, "region"):
            geometry(self.centers)

    def test_invalid_center(self):
        self.centers["LV"][0] = -1
        with self.assertRaisesRegex(ValueError, "center"):
            geometry(self.centers)

    def test_missing_label(self):
        self.saved["labels"]["RA"] -= 1
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            audit(self.saved, self.rows)

    def test_unknown_label(self):
        self.saved["labels"]["unknown"] = 0
        with self.assertRaisesRegex(ValueError, "Invalid"):
            audit(self.saved, self.rows)

    def test_preview_too_large(self):
        self.saved["preview_size"] = 25
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            audit(self.saved, self.rows)
