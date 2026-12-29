import importlib.util
import inspect
import unittest

from experiment import quantum_model, read_manifest
from features import descriptors
from pilot import SELECTED, WORDS, encode, recorded, summary


class Pilot(unittest.TestCase):
    def test_counts(self):
        data = recorded()
        self.assertEqual(sum(data["original"].values()), 47)
        self.assertEqual(sum(data["train"].values()), 37)
        self.assertEqual(data["augmented_additions"], {"normal": 1, "chd": 0})
        for label in data["train"]:
            self.assertEqual(
                data["train"][label] + data["augmented_additions"][label], 19
            )
        self.assertEqual(data["training_descriptors"], 6643)
        self.assertEqual(
            (data["visual_words"], data["selected_features"]), (WORDS, SELECTED)
        )

    def test_svm(self):
        row = summary(recorded())["svm"]
        self.assertEqual((row["n"], row["recall"], row["specificity"]), (10, 1, 1))

    def test_qsvc(self):
        row = summary(recorded())["qsvc"]
        self.assertEqual(
            (row["accuracy"], row["recall"], row["specificity"]), (0.7, 0.4, 1)
        )
        self.assertAlmostEqual(row["f1"], 4 / 7)

    def test_class_mismatch(self):
        data = recorded()
        data["qsvc"]["fn"] = 0
        with self.assertRaisesRegex(ValueError, "support"):
            summary(data)

    def test_split_mismatch(self):
        data = recorded()
        data["original"]["normal"] += 1
        with self.assertRaisesRegex(ValueError, "split totals"):
            summary(data)

    def test_missing_descriptors(self):
        for values in ([], [None]):
            with self.assertRaises(ValueError):
                encode(values, [], [])

    def test_earlier_pipeline_is_default(self):
        self.assertIs(
            inspect.signature(read_manifest).parameters["word_features"].default,
            descriptors,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("qiskit_machine_learning"), "optional QSVC"
    )
    def test_pilot_kernel(self):
        self.assertEqual(
            quantum_model(SELECTED, "full").quantum_kernel.num_features, 12
        )
