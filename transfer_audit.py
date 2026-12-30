"""Reconcile CARDIUM transfer counters without accessing the image folders."""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from metrics import ROOT, load, measures

LOG = ROOT / "transfer_counts.txt"


@dataclass(frozen=True)
class Transfer:
    target: tuple[int, int]
    before: tuple[int, int]
    final: tuple[int, int]
    checked: tuple[int, int]

    @property
    def increments(self):
        return tuple(b - a for a, b in zip(self.before, self.final))

    @property
    def already_full(self):
        return all(start >= quota for start, quota in zip(self.before, self.target))


def reconcile(text):
    """Read one transfer summary and its subsequent directory check in order."""
    patterns = [
        r"\[\*\] Target count: (\d+) Non_CHD and (\d+) CHD images\.",
        r"\[\*\] Current existing files: Non_CHD \[(\d+)\] \| CHD \[(\d+)\]",
        r"Non_CHD Images Copied\s*:\s*(\d+)",
        r"CHD Images Copied\s*:\s*(\d+)",
        r"Total Dataset Size\s*:\s*(\d+)",
        r"-> Non_CHD class count\s*:\s*(\d+)",
        r"-> CHD class count\s*:\s*(\d+)",
        r"-> 1:1 Balance Ratio\s*:\s*(SUCCESS|CHECK REQUIRED)",
    ]
    fields = []
    for line in text.splitlines():
        for i, pattern in enumerate(patterns):
            match = re.fullmatch(pattern, line.strip())
            if match:
                if i != len(fields):
                    raise ValueError("Missing, duplicate or out-of-order summary field")
                fields.append(match.groups())
                break
    if len(fields) != len(patterns):
        raise ValueError("Incomplete summary or verification")
    target, before, neg, pos, total, neg_check, pos_check, ratio = fields
    result = Transfer(
        tuple(map(int, target)),
        tuple(map(int, before)),
        (int(neg[0]), int(pos[0])),
        (int(neg_check[0]), int(pos_check[0])),
    )
    if min(result.target) <= 0 or min(result.increments) < 0:
        raise ValueError("Invalid quota or decreasing counter")
    for start, end, limit in zip(result.before, result.final, result.target):
        if end > max(start, limit):
            raise ValueError("Increments exceed available quota")
    if sum(result.final) != int(total[0]) or result.final != result.checked:
        raise ValueError("Summary differs from total or directory check")
    balanced = result.checked[0] == result.checked[1] > 0
    if balanced != (ratio[0] == "SUCCESS"):
        raise ValueError("Balance message contradicts counts")
    return result


def planned_split(n):
    """Expected sizes if all n entries enter the original two shuffle splits."""
    if type(n) is not int or n <= 0:
        raise ValueError("Expected a positive entry count")
    holdout = (n + 3) // 4  # ceil(0.25 * n)
    test = (2 * holdout + 4) // 5  # ceil(0.40 * holdout)
    if holdout == test:
        raise ValueError("No validation entries")
    return n - holdout, holdout - test, test


def check_reports(run, rows):
    expected = tuple(planned_split(n)[2] for n in run.checked)
    matched = 0
    for row in rows:
        if row["study"] != "CARDIUM" or row["split"] != "test":
            continue
        counts = row["counts"]
        measures(counts)
        tn, fp, fn, tp = counts
        if (tn + fp, fn + tp) != expected:
            raise ValueError("Test support differs from conditional split")
        matched += 1
    if not matched:
        raise ValueError("No CARDIUM test reports found")
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log",
        nargs="?",
        type=Path,
        help="Check a local transfer and verification log only",
    )
    args = parser.parse_args()
    try:
        run = reconcile((args.log or LOG).read_text(encoding="utf-8"))
        print("Class       Start   Final   Increments   Recount")
        for j, label in enumerate(("Non_CHD", "CHD")):
            print(
                f"{label:10} {run.before[j]:6} {run.final[j]:7} {run.increments[j]:12} {run.checked[j]:9}"
            )
        if run.already_full:
            print(
                "Both quotas were full at entry. The copy loop stopped before image checks."
            )
        if args.log is None:
            sizes = tuple(map(sum, zip(*(planned_split(n) for n in run.checked))))
            print("Conditional train / validation / test counts:", *sizes)
            print(
                "CARDIUM test reports with matching class counts:",
                check_reports(run, load()),
            )
    except OSError:
        parser.error("Cannot read local audit input")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
