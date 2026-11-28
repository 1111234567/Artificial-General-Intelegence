"""Physical integration of new facts and use of two private maps on the same frozen bodies."""

import json

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .running_start_sites import EVIDENCE


def main():
    font_names = {f.name for f in font_manager.fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if family in font_names:
            plt.rcParams["font.family"] = family
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10})
    full = json.loads((EVIDENCE / "eval-results.json").read_text(encoding="utf8"))["summary"]
    decoded = json.loads((EVIDENCE / "site-probe-matched.json").read_text(encoding="utf8"))
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), layout="constrained")

    def series(axis, x, triples, offset, title, color):
        mean, low, high = np.asarray(triples).T
        axis.errorbar(np.asarray(x) + offset, mean, yerr=(mean-low, high-mean), fmt="o", ms=6.5,
                      color=color, capsize=3, elinewidth=1.4, label=title)

    left, right = axes
    cases = ("zero", "before48", "post48", "blank45", "after_a")
    arms = (("wide", "续训前", "#687184"), ("late", "只在目标前等", "#AF581D"), ("placed", "分散等待", "#006C77"))
    for i, (kind, name, shade) in enumerate(arms):
        series(left, range(len(cases)), [full[f"{kind}/{key}"]["critical/first_correct"] for key in cases],
               (i - 1) * .18, name, shade)
    left.set(title="双复查任务 · 首次选对门", xticks=range(5),
             xticklabels=["立即\n开始", "观察前\n等 48 拍", "目标前\n等 48 拍", "空转\n45 拍", "做任务 A\n共 45 拍"])
    kinds = ("parent", "two-site", "credit")
    for col, name, color, dx in ((3, "身体在 B 选对门", "#746383", -.12), (4, "从状态读对 B 的门", "#007B66", .12)):
        series(right, range(3), [decoded[k]["intervals"][col] for k in kinds], dx, name, color)
    right.set(title="两地点游戏 · A、B 各经历四次后", xticks=range(3),
              xticklabels=["续训前", "按实收训练", "实收加归因教学"])
    for ax in axes:
        ax.axhline(.5, color="#A5A7A9", linewidth=.9, zorder=0)
        ax.set_ylim(.42, .75)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    figure.savefig(EVIDENCE / "running-and-learning.png", dpi=165, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
