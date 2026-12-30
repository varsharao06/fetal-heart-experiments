"""Audit the fixed search windows and printed region labels in the anomaly preview."""

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

from metrics import load, measures

NAMES = ("LV", "RV", "LA", "RA", "Aorta")
SIDE = 256
RADIUS = 40
SUMMARY = Path(__file__).with_name("region_summary.json")


def read_preview(path):
    """Read the original notebook as data. Return only geometry and aggregate counts."""
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    (cell,) = [c for c in cells if "def run_chd_inference(" in "".join(c["source"])]
    tree = ast.parse("".join(cell["source"]))
    values = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in {"CHAMBERS", "centers"}:
                if target.id in values:
                    raise ValueError("Repeated geometry definition.")
                values[target.id] = ast.literal_eval(node.value)
    if tuple(values["CHAMBERS"]) != NAMES or len(values["centers"]) != len(NAMES):
        raise ValueError("Unexpected region layout.")
    log = "".join(
        "".join(o["text"]) for o in cell["outputs"] if o["output_type"] == "stream"
    )
    decisions = re.findall(r"^Result for .*?\[FLAG: ([^\]]+)\]", log, re.MULTILINE)
    labels = Counter(re.findall(r"Specific Outlier Chamber Detected: (\S+)", log))
    if (
        not decisions
        or set(decisions) - {"Normal", "Potential CHD Anomaly"}
        or set(labels) - set(NAMES)
    ):
        raise ValueError("Unrecognized preview.")
    return {
        "centers": {
            key: list(center)
            for key, center in zip(NAMES, values["centers"], strict=True)
        },
        "preview_size": len(decisions),
        "preview_flags": decisions.count("Potential CHD Anomaly"),
        "labels": {name: labels[name] for name in NAMES},
    }


def geometry(centers):
    """Count pixels in search windows before thresholding, using half-open slices."""
    if set(centers) != set(NAMES):
        raise ValueError("Missing or unexpected region.")
    coverage = Counter()
    windows = {}
    for name, (x, y) in centers.items():
        if any(type(v) is not int or not RADIUS <= v <= SIDE - RADIUS for v in (x, y)):
            raise ValueError("Invalid window center.")
        pixels = {
            (i, j)
            for i in range(x - RADIUS, x + RADIUS)
            for j in range(y - RADIUS, y + RADIUS)
        }
        coverage.update(pixels)
        windows[name] = pixels
    shared = {
        name: sum(coverage[p] > 1 for p in pixels) for name, pixels in windows.items()
    }
    return len(coverage), sum(v > 1 for v in coverage.values()), shared


def audit(summary, records):
    (row,) = [
        r for r in records if r["study"] == "Anomaly" and r["method"] == "One-class SVM"
    ]
    measures(row["counts"])
    _, _, missed, flagged = row["counts"]
    size, flags, labels = (
        summary[k] for k in ("preview_size", "preview_flags", "labels")
    )
    if set(labels) != set(NAMES) or any(
        type(x) is not int or x < 0 for x in (size, flags, *labels.values())
    ):
        raise ValueError("Invalid preview counts.")
    if (
        not 0 < size <= missed + flagged
        or not 0 <= flags <= size
        or sum(labels.values()) != flags
    ):
        raise ValueError("Inconsistent preview counts.")
    unique, overlap, shared = geometry(summary["centers"])
    print(f"Preview flags {flags}/{size}")
    print(f"Full CHD evaluation flags {flagged}/{flagged + missed}")
    print(f"Window union {unique}/{SIDE**2} ({unique / SIDE**2:.2%})")
    print(f"Pixels in multiple windows {overlap}")
    for name in NAMES:
        print(
            f"{name:6}  Preview labels {labels[name]}  Shared window pixels {shared[name]}/{(2 * RADIUS) ** 2}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebook",
        type=Path,
        help="Check the original private notebook without executing it.",
    )
    args = parser.parse_args()
    saved = json.loads(SUMMARY.read_text())
    if args.notebook and read_preview(args.notebook) != saved:
        raise ValueError("Notebook preview differs from the recorded summary.")
    audit(saved, load())
