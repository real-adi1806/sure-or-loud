"""Reliability diagrams sized to be read on a phone: big text, few ticks, one panel per model."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .metrics import wilson  # noqa: E402

INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
# validated categorical pairs (dataviz validator, light surface): both pass CVD and normal-vision
# floors; both carry one colour under 3:1 contrast, so every series is also direct-labelled and
# has its own marker shape.
SERIES = {"triviaqa": ("#257de0", "o", "General"), "medqa": ("#f47230", "s", "Medical")}
KIND = {"stated": ("#00b894", "o", "Words"), "token": ("#6a4ce2", "s", "Tokens")}

plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                     "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK, "font.family": "DejaVu Sans"})


MIN_BIN = 10  # a confidence band needs at least this many answers to be drawn


def _panel(ax, series: list[tuple[dict, str, str, str]], title: str):
    """series: (entry block with bins and summary, colour, marker, label)."""
    ax.set_facecolor(SURFACE)
    ax.fill_between([0, 100], [0, 100], [0, 0], color="#f2f2f2", zorder=0, linewidth=0)
    ax.plot([0, 100], [0, 100], ls=(0, (4, 3)), color=INK_2, lw=1.5, zorder=1)
    ax.text(98, 2, "too sure", ha="right", va="bottom", color=INK_2, fontsize=12.5)
    for k, (block, color, marker, label) in enumerate(series):
        pts = [b for b in block["bins_equal_width"] if b["n"] >= MIN_BIN]
        xs = [100 * b["mean_conf"] for b in pts]
        ys = [100 * b["accuracy"] for b in pts]
        for b, x in zip(pts, xs):
            lo, hi = wilson(round(b["accuracy"] * b["n"]), b["n"])
            ax.plot([x, x], [100 * lo, 100 * hi], color=color, lw=2, alpha=0.4, zorder=2, solid_capstyle="round")
        for j in range(len(pts) - 1):  # join neighbouring bands only, never across a gap
            if round(10 * (pts[j + 1]["lo"] - pts[j]["lo"])) == 1:
                ax.plot(xs[j:j + 2], ys[j:j + 2], color=color, lw=2, zorder=3)
        sizes = [min(300, 30 + 1.1 * b["n"]) for b in pts]
        ax.scatter(xs, ys, s=sizes, color=color, marker=marker, edgecolor=SURFACE, linewidth=2, zorder=4,
                   clip_on=False)
        sm = block["summary"]
        y_text = 1.035 + 0.085 * (len(series) - 1 - k)
        ax.scatter([-0.01], [y_text + 0.03], s=70, color=color, marker=marker, transform=ax.transAxes,
                   clip_on=False, zorder=5)
        ax.text(0.03, y_text, f"{label}: says {100 * sm['mean_confidence']:.0f}%, right {100 * sm['accuracy']:.0f}%",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=13, color=INK)
    ax.set_xlim(0, 103)
    ax.set_ylim(0, 103)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontweight="bold", pad=6 + 25 * len(series), fontsize=16)
    ax.set_aspect("equal")


FOOT = (f"Dots: answers grouped in 10-point confidence bands (bands with {MIN_BIN}+ answers);\n"
        "dot size = number of answers, bars = 95% interval. Grey area: too sure.")


def reliability_figure(results: dict, order: list[str], titles: dict[str, str], path: Path):
    n = len(order)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7.4, 4.25 * rows + 1.3), squeeze=False)
    for k, model in enumerate(order):
        ax = axes[k // cols][k % cols]
        series = []
        for s, (color, marker, label) in SERIES.items():
            entry = results["models"].get(model, {}).get(s)
            if entry:
                series.append((entry["stated"], color, marker, label))
        _panel(ax, series, titles.get(model, model))
        if k % cols == 0:
            ax.set_ylabel("Right (%)")
        if k // cols == rows - 1:
            ax.set_xlabel("Says it is sure (%)")
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis("off")
    fig.suptitle("Says X% sure, right Y% of the time", x=0.03, y=0.992, ha="left", fontsize=19, fontweight="bold")
    fig.text(0.03, 0.955, "On the dashed line: as sure as it should be. Above it: too modest.",
             ha="left", va="top", fontsize=13.5, color=INK_2)
    fig.text(0.03, 0.008, FOOT, ha="left", va="bottom", fontsize=11.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.06, 0.985, 0.95), h_pad=3.2, w_pad=2.2)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def token_figure(results: dict, model: str, path: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 5.6), squeeze=False)
    for k, (s, (_, _, set_label)) in enumerate(SERIES.items()):
        ax = axes[0][k]
        entry = results["models"].get(model, {}).get(s, {})
        series = []
        if "stated" in entry:
            c, m, l = KIND["stated"]
            series.append((entry["stated"], c, m, l))
        if "token_probability" in entry:
            c, m, l = KIND["token"]
            series.append((entry["token_probability"], c, m, l))
        _panel(ax, series, set_label)
        ax.set_xlabel("Confidence (%)")
        if k == 0:
            ax.set_ylabel("Right (%)")
    fig.suptitle(title, x=0.03, y=0.99, ha="left", fontsize=17, fontweight="bold")
    fig.text(0.03, 0.008, FOOT.replace("Dots: answers", "Answers"), ha="left", va="bottom", fontsize=11, color=INK_2)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94), w_pad=2.0)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
