"""Rebuild the figures from archived training and validation events. Run from any directory."""
from pathlib import Path
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "05-All-Experiments" / "results.csv"
INK = "#13324A"
SLATE = "#455F73"
TEAL = "#006E61"
BASE = "#485A79"
MTP = "#B34813"
FAST = "#00796C"
FAST16 = "#6B3FA0"
GRID = "#DCE2E9"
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


def experiment(data, name):
    """Select by run name, independent of the order of the comparison table."""
    (entry,) = [row for row in data if row["run"] == name]
    return ROOT / entry["folder"] / "results"


def axis_style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#A7B2C0")
    ax.grid(axis="y", color=GRID, lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=SLATE, labelsize=10, length=0, pad=6)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def heading(ax, label):
    ax.set_title(label, loc="left", fontsize=12, color=INK, fontweight="bold", pad=15)


def matched(data):
    """All matched validation times, with the transition point in both panels."""
    def trace(name):
        return {int(p["update"]): float(p["ce"]) for p in rows(experiment(data, name) / "validation.csv")}

    mtp = trace("track_c_temporary_multitoken")
    ordinary = trace("track_c_temporary_multitoken_control")
    if mtp.keys() != ordinary.keys():
        raise ValueError("The paired runs must have the same validation grid")
    gap = {s: mtp[s] - ordinary[s] for s in sorted(mtp)}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.92), gridspec_kw={"width_ratios": [1, 1.42]})
    fig.subplots_adjust(left=.085, right=.97, top=.80, bottom=.185, wspace=.28)
    a, b = axes
    for ax in axes:
        axis_style(ax)
        ax.axhline(0, color="#607287", linestyle=(0, (4, 3)), linewidth=1.1)
        ax.set_xlabel("Optimizer update", fontsize=10.7, color=SLATE, labelpad=9)
    for ax, selected, color in [(a, [s for s in gap if s <= 3000], MTP),
                                (b, [s for s in gap if s >= 3000], FAST)]:
        ax.plot(selected, [gap[s] for s in selected], color=color, lw=1.65,
                marker="o", ms=5.5, mec="white", mew=.8, zorder=3)
    heading(a, "A    Temporary multi-token targets")
    heading(b, "B    Next token only  ·  expanded scale")
    a.set(xlim=(100, 3150), ylim=(-.023, .395), xticks=[250, 750, 1500, 2250, 3000],
          yticks=[0, .1, .2, .3])
    a.set_ylabel("CE difference   (MTP − control)", fontsize=10.7, color=INK, labelpad=8)
    a.axvline(1500, color=SLATE, lw=.85, ls=":")
    a.text(1570, .365, "Third target ends", fontsize=9.7, color=SLATE, va="top")
    b.set(xlim=(2800, 9450), ylim=(-.017, .0028), xticks=[3000, 4500, 6000, 7500, 9250],
          yticks=[0, -.004, -.008, -.012, -.016])
    b.axvspan(6500, 9450, color="#F1F4F7", lw=0, zorder=-1)
    b.axvline(6500, color=SLATE, lw=.85, ls=":")
    b.text(6690, .0011, "Full-vocabulary cooldown", color=SLATE, fontsize=9.7)
    b.text(2940, .0011, "Equal CE", color=SLATE, fontsize=9.7)
    last = max(gap)
    b.scatter(last, gap[last], color=FAST, s=68, edgecolors="white", zorder=4)
    b.annotate(f"{gap[last]:.6f}".replace("-", "−"), (last, gap[last]),
               xytext=(-6, -28), textcoords="offset points", ha="right",
               fontsize=11, color=FAST, fontweight="bold")
    save(fig, ROOT / "resources/paired-ce.png")


def compare(data):
    """Late-stage CE and raw training throughput against the same cumulative clock."""
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(11.6, 7.0), sharex=True,
                                       gridspec_kw={"height_ratios": [1.32, 1]})
    fig.subplots_adjust(left=.088, right=.975, bottom=.115, top=.855, hspace=.36)
    for ax in (upper, lower):
        axis_style(ax)
        ax.set_xlim(0, 12)
        ax.set_xticks(range(13))
        ax.grid(axis="x", lw=.6, color="#E8ECF0")
    series = [
        ("control", "Reproduced baseline", BASE, "s"),
        ("track_c_temporary_multitoken", "Original MTP", MTP, "^"),
        ("cooldown72", "Accelerated MTP · 72%", FAST, "o"),
        ("rtx3090_track_c_3b_cand", "Fast16", FAST16, "D"),
    ]
    endpoints, trains = {}, {}
    for run, label, color, marker in series:
        folder = experiment(data, run)
        validation = rows(folder / "validation.csv")
        x = [float(p["elapsed_seconds"]) / 3600 for p in validation]
        y = [float(p["ce"]) for p in validation]
        upper.plot(x, y, color=color, lw=1.65, marker=marker, markersize=4.4,
                   markeredgecolor="white", markeredgewidth=.4, label=label, zorder=3)
        upper.scatter(x[-1], y[-1], marker=marker, edgecolor="white", color=color, s=72, zorder=4)
        endpoints[run] = x[-1], y[-1], color
        with (folder / "training.jsonl").open(encoding="utf-8") as f:
            windows = trains[run] = [json.loads(line) for line in f]
        lower.scatter([w["elapsed_seconds"] / 3600 for w in windows],
                      [w["tokens_per_second"] / 1000 for w in windows],
                      marker=marker, s=9, linewidths=0, c=color, alpha=.56)
    heading(upper, "A    Next-token validation loss")
    heading(lower, "B    Throughput by training window")
    upper.set(ylim=(2.98, 3.415), yticks=[3, 3.1, 3.2, 3.3, 3.4])
    upper.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    upper.set_ylabel("Cross-entropy", fontsize=11, color=INK, labelpad=9)
    upper.tick_params(axis="x", labelbottom=False)
    threshold = endpoints["track_c_temporary_multitoken"][1]
    upper.axhline(threshold, color=MTP, linewidth=.9, ls=(0, (5, 4)), alpha=.8)
    upper.text(.20, threshold + .009, "Original MTP endpoint", fontsize=9.8, color=MTP)
    offsets = {"control": ((-2, 20), "right"), "track_c_temporary_multitoken": ((0, -22), "center"),
               "cooldown72": ((12, -10), "left"), "rtx3090_track_c_3b_cand": ((12, 5), "left")}
    for run, (x, y, color) in endpoints.items():
        offset, align = offsets[run]
        upper.annotate(f"{y:.6f}", (x, y), xytext=offset, textcoords="offset points",
                       color=color, ha=align, fontsize=10.7, weight="bold")
        if run == "cooldown72":
            first = next(w for w in trains[run] if w["candidate_min"] == 32768 and w["step"] > 9500)
            anchor = (first["elapsed_seconds"] / 3600, first["tokens_per_second"] / 1000)
            lower.annotate("Full vocabulary from update 9,501", xy=anchor, xytext=(7.75, 93),
                           fontsize=10.6, color=FAST, va="center",
                           arrowprops=dict(arrowstyle="-", color=FAST, lw=1, shrinkB=4))
    lower.set(ylim=(60, 125), yticks=[60, 70, 80, 90, 100, 110, 120])
    lower.set_ylabel("Thousand tokens/s", fontsize=11, color=INK, labelpad=9)
    lower.set_xlabel("Elapsed training time (hours)", labelpad=10, fontsize=11, color=INK)
    fig.legend(*upper.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.52, .995),
               frameon=False, ncol=4, fontsize=11.4, labelcolor=INK, markerscale=1.7,
               columnspacing=2.8, handlelength=2.6)
    save(fig, ROOT / "resources/learning.png")


TARGET = 3.0082439556717873


def reference(data):
    """The four reference runs: same schedule and stopping rule, CE and throughput against time."""
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(11.6, 7.0), sharex=True,
                                       gridspec_kw={"height_ratios": [1.32, 1]})
    fig.subplots_adjust(left=.088, right=.975, bottom=.115, top=.855, hspace=.36)
    for ax in (upper, lower):
        axis_style(ax)
        ax.set_xlim(0, 11.5)
        ax.set_xticks(range(12))
        ax.grid(axis="x", lw=.6, color="#E8ECF0")
    series = [
        ("matched_baseline", "Reference baseline", BASE, "s", ((6, 10), "left")),
        ("matched_original-mtp", "Reference original MTP", MTP, "^", ((-8, -20), "right")),
        ("matched_accelerated-mtp", "Reference accelerated MTP", FAST, "o", ((10, -16), "left")),
        ("rtx3090_track_c_3b_cand", "Fast16", FAST16, "D", ((-10, -20), "right")),
    ]
    for run, label, color, marker, (offset, align) in series:
        folder = experiment(data, run)
        validation = rows(folder / "validation.csv")
        x = [float(p["elapsed_seconds"]) / 3600 for p in validation]
        y = [float(p["ce"]) for p in validation]
        upper.plot(x, y, color=color, lw=1.65, marker=marker, markersize=4.4,
                   markeredgecolor="white", markeredgewidth=.4, label=label, zorder=3)
        upper.scatter(x[-1], y[-1], marker=marker, edgecolor="white", color=color, s=72, zorder=4)
        upper.annotate(f"{y[-1]:.6f}", (x[-1], y[-1]), xytext=offset, textcoords="offset points",
                       color=color, ha=align, fontsize=10.7, weight="bold")
        with (folder / "training.jsonl").open(encoding="utf-8") as f:
            windows = [json.loads(line) for line in f]
        lower.scatter([w["elapsed_seconds"] / 3600 for w in windows],
                      [w["tokens_per_second"] / 1000 for w in windows],
                      marker=marker, s=9, linewidths=0, c=color, alpha=.56)
    heading(upper, "A    Next-token validation loss")
    heading(lower, "B    Throughput by training window")
    upper.set(ylim=(2.962, 3.415), yticks=[3, 3.1, 3.2, 3.3, 3.4])
    upper.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    upper.set_ylabel("Cross-entropy", fontsize=11, color=INK, labelpad=9)
    upper.tick_params(axis="x", labelbottom=False)
    upper.axhline(TARGET, color=INK, linewidth=.9, ls=(0, (5, 4)), alpha=.8)
    upper.text(.20, TARGET + .009, "Course target 3.008244", fontsize=9.8, color=INK)
    lower.set(ylim=(60, 125), yticks=[60, 70, 80, 90, 100, 110, 120])
    lower.set_ylabel("Thousand tokens/s", fontsize=11, color=INK, labelpad=9)
    lower.set_xlabel("Elapsed training time (hours)", labelpad=10, fontsize=11, color=INK)
    fig.legend(*upper.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.52, .995),
               frameon=False, ncol=4, fontsize=11.4, labelcolor=INK, markerscale=1.7,
               columnspacing=2.2, handlelength=2.6)
    save(fig, ROOT / "resources/reference-runs.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overview-only", action="store_true", help="Only rebuild the three main README figures")
    models = rows(TABLE)
    if not parser.parse_args().overview_only:
        for entry in models:
            single(entry)
    matched(models)
    compare(models)
    reference(models)
