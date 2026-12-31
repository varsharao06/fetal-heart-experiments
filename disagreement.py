"""Bound differences between binary predictions using aggregate CARDIUM counts."""

import json
from itertools import combinations
from pathlib import Path

SOURCE = Path(__file__).with_name("recorded.json")


def bounds(n, a, b):
    """Attainable endpoints for two error sets on the same n examples."""
    if any(type(x) is not int for x in (n, a, b)) or not (0 <= a <= n and 0 <= b <= n):
        raise ValueError("Expected integer error counts within the class total")
    return (abs(a - b), min(a + b, 2 * n - a - b))


def compare(records):
    """Use only CARDIUM test runs with the recorded 20 + 20 class totals."""
    runs = {}
    for row in records:
        if row["study"] != "CARDIUM" or row["split"] != "test":
            continue
        name, counts = row["method"], row["counts"]
        if not isinstance(name, str) or not name.strip() or name in runs:
            raise ValueError("Expected unique run names")
        if (
            not isinstance(counts, list)
            or len(counts) != 4
            or any(type(x) is not int or x < 0 for x in counts)
        ):
            raise ValueError("Expected four nonnegative integer counts")
        tn, fp, fn, tp = counts
        if (tn + fp, fn + tp) != (20, 20):
            raise ValueError("Unexpected CARDIUM class totals")
        runs[name] = {"fp": fp, "fn": fn, "correct": tn + tp}
    if len(runs) < 2:
        raise ValueError("At least two CARDIUM test runs are required")

    pairs = []
    for a, b in combinations(sorted(runs), 2):
        negative = bounds(20, runs[a]["fp"], runs[b]["fp"])
        positive = bounds(20, runs[a]["fn"], runs[b]["fn"])
        pairs.append(
            {
                "a": a,
                "b": b,
                "non_chd": negative,
                "chd": positive,
                "total": tuple(x + y for x, y in zip(negative, positive)),
            }
        )
    return {"runs": runs, "pairs": pairs}


def audit():
    return compare(json.loads(SOURCE.read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
