import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from metrics import ROOT, load, measures


def draw():
    rows = [
        r
        for r in load()
        if r["study"] == "CARDIUM"
        and "Radiomics" in r["method"]
        and r["method"].endswith("· SVM")
    ]
    rows.sort(key=lambda r: r["method"])
    fig, ax = plt.subplots(figsize=(9.3, 3.6), layout="constrained")
    for offset, key, title, color in [
        (-0.17, "recall", "CHD recall", "#00786e"),
        (0.17, "specificity", "Specificity", "#3c5791"),
    ]:
        values = [measures(r["counts"])[key] for r in rows]
        bars = ax.barh(
            [k + offset for k in range(4)],
            values,
            height=0.28,
            color=color,
            label=title,
        )
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in values], padding=5)
    ax.set_yticks(range(4), [r["method"].split(" ·")[0] for r in rows])
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.18)
    ax.tick_params(length=0, pad=7)
    ax.set_title(
        "CARDIUM  /  40 test images",
        loc="left",
        fontweight="bold",
        color="#122f43",
        pad=20,
    )
    ax.legend(loc="lower right", ncol=2, bbox_to_anchor=(1, 1), frameon=False)
    return fig


if __name__ == "__main__":
    draw().savefig(ROOT / "tradeoffs.png", dpi=145)
