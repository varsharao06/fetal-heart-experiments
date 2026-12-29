"""Read saved aggregate text only. Never execute source notebooks or copy output logs."""

import argparse
import json
import re
from pathlib import Path

from metrics import measures

CARDIUM = {
    5: "Radiomics 0.38",
    6: "Radiomics 0.58",
    7: "Radiomics 0.55",
    8: "Radiomics 0.60",
    9: "15 words",
    11: "50 words",
    12: "25 words",
}
MIXED = {6: "50 words", 7: "Central region", 8: "25 words"}


def read_cells(path):
    return json.loads(Path(path).read_text())["cells"]


def tables(cell):
    text = "\n".join("".join(x.get("text", [])) for x in cell.get("outputs", []))
    pairs = re.findall(
        r"Actual (?:Non_CHD|Normal)\s+(\d+)\s+(\d+)[^\n]*\n\s*Actual CHD\s+(\d+)\s+(\d+)",
        text,
    )
    return [list(map(int, p)) for p in pairs]


def collect(cardium, mixed):
    rows = []
    for study, cells, definitions in [
        ("CARDIUM", cardium, CARDIUM),
        ("Mixed", mixed, MIXED),
    ]:
        for i, description in definitions.items():
            reports = tables(cells[i])
            methods = [("SVM", "test"), ("QSVC", "test")]
            if study == "Mixed" and i == 6:
                methods.insert(0, ("SVM", "validation"))
            for (method, split), counts in zip(methods, reports, strict=True):
                size = (
                    40 if study == "CARDIUM" else (61 if split == "validation" else 43)
                )
                if measures(counts)["n"] != size:
                    raise ValueError(
                        "Unexpected support. Verify source notebook order."
                    )
                name = description + " · " + method
                if description.startswith("Radiomics") and method == "QSVC":
                    name = "Radiomics variant " + str(i - 4) + " · QSVC"
                rows.append(
                    {
                        "study": study,
                        "method": name,
                        "split": split,
                        "cell": i + 1,
                        "counts": counts,
                    }
                )
    if (
        tables(cardium[10]) != tables(cardium[9])
        or cardium[10]["source"] != cardium[9]["source"]
    ):
        raise ValueError("Repeated CARDIUM cells differ. Review the source.")
    # Original heatmap used CHD first. Transcribed [[18,6],[32,268]] and reordered.
    rows.append(
        {
            "study": "Anomaly",
            "method": "One-class SVM",
            "split": "resubstitution + CHD",
            "cell": 10,
            "counts": [268, 32, 6, 18],
        }
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cardium")
    parser.add_argument("mixed")
    args = parser.parse_args()
    print(
        json.dumps(collect(read_cells(args.cardium), read_cells(args.mixed)), indent=2)
    )
