import ast
import importlib.util
import json
import unittest
from collections import Counter

from experiment import check_manifest, quantum_model
from metrics import ROOT, load, measures


class Audit(unittest.TestCase):
    def test_scopes(self):
        counts = Counter((r["study"], r["split"]) for r in load())
        self.assertEqual(
            counts,
            {
                ("CARDIUM", "test"): 14,
                ("Mixed", "test"): 6,
                ("Mixed", "validation"): 1,
                ("Anomaly", "resubstitution + CHD"): 1,
            },
        )

    def test_class_counts(self):
        for row in load():
            tn, fp, fn, tp = row["counts"]
            expected = {"CARDIUM": (20, 20), "Mixed": (23, 20), "Anomaly": (300, 24)}[
                row["study"]
            ]
            if row["split"] == "validation":
                expected = (33, 28)
            self.assertEqual((tn + fp, fn + tp), expected)

    def test_tradeoff(self):
        first, last = [
            measures(r["counts"])
            for r in load()
            if r["method"] in ["Radiomics 0.38 · SVM", "Radiomics 0.60 · SVM"]
        ]
        self.assertEqual(first["accuracy"], last["accuracy"])
        self.assertEqual((first["recall"], last["recall"]), (0.9, 0.3))
        self.assertEqual((first["specificity"], last["specificity"]), (0.3, 0.9))

    def test_mixed_word_models(self):
        rows = [
            r
            for r in load()
            if r["method"].startswith("25 words") and r["study"] == "Mixed"
        ]
        a, b = [measures(r["counts"]) for r in rows]
        self.assertEqual(a["accuracy"], 1.0)
        self.assertAlmostEqual(b["accuracy"], 33 / 43)
        self.assertAlmostEqual(b["f1"], 28 / 38)

    def test_anomaly_orientation(self):
        report = measures(load()[-1]["counts"])
        self.assertAlmostEqual(report["precision"], 18 / 50)
        self.assertAlmostEqual(report["recall"], 18 / 24)
        self.assertEqual(round(report["accuracy"], 2), 0.88)

    def test_reject_empty_manifest(self):
        with self.assertRaises(ValueError):
            check_manifest([], False)

    def test_overlap_rejected(self):
        # Only partition identifiers and binary labels, no image or patient data.
        rows = [
            {"group": k, "source": "same", "split": s, "label": k}
            for k in ("0", "1")
            for s in ("train", "test")
        ]
        with self.assertRaisesRegex(ValueError, "group crosses"):
            check_manifest(rows, False)

    def test_source_guard(self):
        rows = [
            {"group": s + k, "source": k, "split": s, "label": k}
            for k in ("0", "1")
            for s in ("train", "test")
        ]
        with self.assertRaisesRegex(ValueError, "single label"):
            check_manifest(rows, False)

    def test_clean_notebook(self):
        for c in json.loads((ROOT / "review.ipynb").read_text())["cells"]:
            self.assertFalse(c.get("outputs"))
            self.assertIsNone(c.get("execution_count"))
            if c["cell_type"] == "code":
                ast.parse("".join(c["source"]))

    @unittest.skipUnless(
        importlib.util.find_spec("qiskit_machine_learning"), "optional QSVC"
    )
    def test_kernel_construction(self):
        for qubits, connectivity in [(5, "linear"), (6, "full"), (8, "full")]:
            model = quantum_model(qubits, connectivity)
            self.assertEqual(model.quantum_kernel.num_features, qubits)
