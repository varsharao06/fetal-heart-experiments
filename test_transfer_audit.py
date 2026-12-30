import unittest

from transfer_audit import LOG, check_reports, load, planned_split, reconcile

TEXT = LOG.read_text(encoding="utf-8")
RUN = reconcile(TEXT)


class TransferTest(unittest.TestCase):
    def test_initial_quota(self):
        self.assertEqual(RUN.target, (200, 200))
        self.assertTrue(RUN.already_full)
        self.assertEqual(RUN.before, RUN.checked)

    def test_reported_and_new(self):
        self.assertEqual(sum(RUN.final), 400)
        self.assertEqual(RUN.increments, (0, 0))

    def test_split(self):
        self.assertEqual(planned_split(200), (150, 30, 20))
        with self.assertRaises(ValueError):
            planned_split(0)

    def test_recorded_support(self):
        self.assertEqual(check_reports(RUN, load()), 14)

    def test_missing_or_duplicate(self):
        for log in (TEXT + TEXT, "\n".join(TEXT.splitlines()[1:]), TEXT.split("->")[0]):
            with self.assertRaises(ValueError):
                reconcile(log)

    def test_contradictory_summary(self):
        for a, b in [
            ("400", "200"),
            ("SUCCESS", "CHECK REQUIRED"),
            ("Non_CHD [200]", "Non_CHD [400]"),
            ("Non_CHD class count : 200", "Non_CHD class count : 0"),
        ]:
            with self.subTest(field=a), self.assertRaises(ValueError):
                reconcile(TEXT.replace(a, b))

    def test_missing_reports(self):
        with self.assertRaisesRegex(ValueError, "No CARDIUM"):
            check_reports(RUN, [])

    def test_incompatible_support(self):
        rows = load()
        row = next(r for r in rows if r["study"] == "CARDIUM")
        row["counts"][0] += 1
        with self.assertRaisesRegex(ValueError, "support"):
            check_reports(RUN, rows)
