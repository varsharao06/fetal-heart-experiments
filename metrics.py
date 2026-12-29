"""Image-level summaries for recorded experiments. CHD is the positive class."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def measures(counts):
    tn, fp, fn, tp = counts
    if any(type(v) is not int or v < 0 for v in counts) or not (tn + fp and tp + fn):
        raise ValueError(
            "Expected nonnegative integer counts and both reference classes."
        )
    n = sum(counts)
    return {
        "n": n,
        "accuracy": (tp + tn) / n,
        "recall": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def load():
    return json.loads((ROOT / "recorded.json").read_text())


if __name__ == "__main__":
    for row in load():
        d = measures(row["counts"])
        print(
            f"{row['study']:10} {row['method']:32} {row['split']:12} "
            f"n={d['n']:3}  accuracy {d['accuracy']:.2%}  CHD recall {d['recall']:.2%}"
        )
