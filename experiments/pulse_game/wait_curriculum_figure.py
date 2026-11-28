"""Plot physical choices and independent frozen-matrix probes from the audit reports."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


EVIDENCE = Path(__file__).resolve().parents[2] / "docs/evidence/wait-curriculum-20261120"
COLORS = {"parent": "#666B76", "narrow": "#B65113", "wide": "#006B7D"}
NAMES = {"parent": "续训前", "narrow": "近固定等待", "wide": "多时长等待"}


def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def plot_interval(ax, times, readings, kind):
    mean, low, high = np.asarray(readings).T
    color = COLORS[kind]
    ax.fill_between(times, low, high, color=color, alpha=0.1, linewidth=0)
    ax.plot(times, mean, color=color, linewidth=2.1, marker="o", markersize=4, label=NAMES[kind])


def main():
    evaluation = read("eval-results.json")
    memory = read("memory-results.json")
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if family in installed:
            plt.rcParams["font.family"] = family
            break
    plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False})
    figure, (action, matrix) = plt.subplots(1, 2, figsize=(10, 4.25), layout="constrained")
    waits = evaluation["delays"]
    probe_waits = memory["waits"]
    for kind in NAMES:
        direction = [evaluation["summary"][f"{t}/{kind}/natural"]["first/exact/direction"] for t in waits]
        plot_interval(action, waits, (1 + np.asarray(direction)) / 2, kind)
        condition = "active" if kind == "parent" else kind
        probed = [memory["birth_bootstrap"][f"{t}/{condition}/recalibrated"]["paired_first"] for t in probe_waits]
        plot_interval(matrix, probe_waits, [(row["mean"], *row["ci95"]) for row in probed], kind)

    action.set(title="首笔改变时，个体第一次走对门的概率", ylabel="每份生命首次选优率", xticks=[0, 12, 24, 36, 48, 72])
    matrix.set(title="仅从快权重恢复首笔观察", ylabel="相反的两份首笔均解码正确", xticks=[0, 12, 24, 36, 48, 72, 96])
    action.axhline(0.5, color="#9DA4A9", linewidth=0.8, zorder=0)
    matrix.set_ylim(0, 1)
    for axis in (action, matrix):
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_xlabel("第二笔观察之后的静默等待（拍）")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.16)
    action.legend(frameon=False)
    figure.savefig(EVIDENCE / "wait-and-choice.png", dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
