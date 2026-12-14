"""Rebuild the figures from archived validation events. Run from any directory."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "04-All-Experiments" / "results.csv"
INK = "#13324A"
SLATE = "#455F73"
TEAL = "#006E61"
PALETTE = (INK, TEAL, "#B05D21", "#7551AB")
PAPER = "#FAFCFE"


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def points(model):
    data = rows(ROOT / model["folder"] / "results/validation.csv")
    return [float(d["elapsed_seconds"]) / 3600 for d in data], [float(d["ce"]) for d in data]


def chart():
    fig, ax = plt.subplots(figsize=(11.6, 5.3), facecolor=PAPER)
    fig.subplots_adjust(left=.085, right=.965, bottom=.16, top=.76)
    ax.set_facecolor(PAPER)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#D9E3EB", linewidth=.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE, length=0, pad=9, labelsize=10)
    ax.set_xlabel("Elapsed training time (hours)", labelpad=10, color=SLATE)
    ax.set_ylabel("Next-token CE", labelpad=10, color=SLATE)
    return fig, ax


def save(fig, path):
    fig.savefig(path, dpi=148, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def single(model):
    fig, ax = chart()
    x, y = points(model)
    fig.text(.05, .89, model["model"], fontsize=18, color=INK, weight="bold")
    fig.text(.05, .815, f"{len(x)} validations   /   {int(model['updates']):,} updates   /   "
             f"{int(model['processed_tokens']):,} processed tokens", color=SLATE, fontsize=11)
    fig.text(.954, .89, f"{y[-1]:.6f} CE", ha="right", fontsize=17, weight="bold", color=TEAL)
    fig.text(.954, .815, f"Recorded time   {model['time']}", ha="right", color=SLATE, fontsize=11)
    ax.plot(x, y, color=TEAL, lw=2.2, marker="o", markersize=3.6)
    ax.scatter(x[-1], y[-1], s=68, color=TEAL, ec="white", zorder=5)
    ax.set_xlim(0, x[-1]*1.04)
    ax.margins(y=.1)
    save(fig, ROOT / model["folder"] / "results/learning.png")


def compare(data):
    fig, ax = chart()
    fig.text(.05, .90, "Validation loss over time", fontsize=18, weight="bold", color=INK)
    fig.text(.952, .9, "RTX 3090     /     CE below 3.40", ha="right", fontsize=11, color=SLATE)
    for i, color in zip([0, 4, 2, 1], PALETTE):
        x, y = points(data[i])
        ax.plot(x, y, label=data[i]["model"], color=color, lw=2.4, marker="o", markersize=3.1)
        ax.scatter(x[-1], y[-1], color=color, s=60, ec="white", zorder=5)
    ax.set(xlim=(2, 12), ylim=(2.99, 3.4), xticks=range(2, 13))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.015),
              fontsize=10.6, labelcolor=INK, handlelength=2.7)
    save(fig, ROOT / "resources/learning.png")


if __name__ == "__main__":
    models = rows(TABLE)
    for entry in models:
        single(entry)
    compare(models)
