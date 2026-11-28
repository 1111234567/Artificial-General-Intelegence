"""Draw the checkpoint figure and summarize one-batch swaps and optimizer-state controls."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


EVIDENCE = Path(__file__).resolve().parents[2] / "docs/evidence/learning-fork-20261121"
NAMES = {"joint":"两处都对才得高分", "separate":"各按本地实收"}


def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf8"))


def plot():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":10})
    geometry=read("path-geometry.json")["by_lane"]
    behavior=read("path-reversal.json")["fresh_by_lane"]
    fig,axes=plt.subplots(2,2,figsize=(10.2,5.6),sharex=True,layout="constrained")
    for j,(kind,title) in enumerate(NAMES.items()):
        top,bottom=axes[:,j]
        sel=read(f"path-window-{kind}.json")
        for tape,color in ((34701,"#A64D23"),(34702,"#10696A")):
            key=f"{kind}/{tape}"
            lane=geometry[key]
            t=sorted(int(k) for k in lane)
            top.plot(t,[lane[str(s)]["absolute_cosine"] for s in t],color=color,label=f"抽签 {tape}",lw=1.9)
            points=behavior[key]
            t=sorted(int(k) for k in points)
            bottom.plot(t,[points[str(s)]["after"]["both"] for s in t],color=color,marker="o",ms=3.8,lw=1.4,
                        label=f"抽签 {tape}")
        for axis in (top,bottom):
            axis.axvspan(sel["lo"]-.5,sel["hi"]+.5,color="#697D92",alpha=.16,lw=0)
            axis.spines[["top","right"]].set_visible(False)
            axis.grid(axis="y",alpha=.16)
            axis.set(ylim=(-.03,1.035),xlim=(-3,273))
        top.set_title(title)
        bottom.set_xlabel("已完成训练更新数")
        bottom.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    axes[0,0].set_ylabel("两地读方向的绝对余弦")
    axes[1,0].set_ylabel("新旧两地同时答对的概率")
    axes[1,0].legend(frameon=False,loc="upper right",fontsize=9)
    fig.savefig(EVIDENCE/"training-trajectories.png",dpi=175,facecolor="white")
    plt.close(fig)


def adam_report():
    data=read("adam-results.json")
    lines=["# 窗口开始时的控制器与 Adam", "",
           "在同一训练步、同一目标内，将原两条路径的慢权重和 Adam 分别交叉，再各用两种抽签走完整个窗口。下表用新的闭环抽签评估窗口结束时的双对概率，"
           "单位为百分比。每个单元只有一个确定训练分支。完整数据含读方向、两地边际、实际抽签及检查点散列。"
           " [方案](adam-plan.md) · [计算结果](adam-results.json)", "",
           "| 目标 | 权重来自 | Adam 来自 | 使用原低分块 | 使用原高分块 |","|---|---:|---:|---:|---:|"]
    for k,title in NAMES.items():
        info=data["summary"][k]; c=np.asarray(info["cube"]); t=(info["low"],info["high"])
        for i in (0,1):
            for j in (0,1):
                lines.append(f"| {title} | {t[i]} | {t[j]} | {100*c[i,j,0,0]:.2f}% | {100*c[i,j,1,0]:.2f}% |")
    lines.append("")
    (EVIDENCE/"adam-report.md").write_text("\n".join(lines),encoding="utf8")


def single_report():
    single=read("single-results.json")
    tails=read("single-tail-results.json")["results"]
    lines=["# 只替换一次更新会怎样","",
           "每个窗口的十五批都分别替换。下表的位置按原高分前史、高分底带上的最大绝对余弦上升选定，"
           "同时用同一位置考察反向插入及另一条前史。[事前规则](single-plan.md) · [全部单次替换与原样对照](single-results.json)", "",
           "| 目标／选中的更新 | 窗口前史 | 底带 | 窗口末绝对余弦，原样 → 替换 | 窗口末双对，原样 → 替换 |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,title in NAMES.items():
        sel=single["selection"][k]; n=sel["step"]
        for prefix in (sel["high"],sel["low"]):
            for base in (sel["high"],sel["low"]):
                r=single["rows"][f"{k}/{prefix}/{base}"]; a,b=r["0"],r[str(n)]
                lines.append(f"| {title}／{n} | {prefix} | {base} | {a['cosine']:.3f} → {b['cosine']:.3f} | "
                             f"{100*a['both']:.2f}% → {100*b['both']:.2f}% |")
    lines+=["","## 同一批替换，改接八种新后续到第 270 步","",
            "均从该目标原高分轨迹的窗口前快照出发，每对原样与替换共享后续环境和抽签。"
            "区间只在八个新后续上配对重抽。新终点评估用另行封存的新抽签，"
            "分母为改门之后两地要求相反门的生命。","",
            "| 目标 | 窗口底带 | 原样终点均值 | 替一批的终点均值 | 配对差，百分点 [95% 区间] | 正差／8 |",
            "|---|---:|---:|---:|---:|---:|"]
    for k,title in NAMES.items():
        for base in (single["selection"][k]["high"],single["selection"][k]["low"]):
            x=tails[f"{k}/{base}"]; m=x["both"]; lo,hi=100*np.array(m["interval"])
            lines.append(f"| {title} | {base} | {100*np.mean(m['control']):.2f}% | {100*np.mean(m['changed']):.2f}% | "
                         f"{100*m['average']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {m['positive']}/8 |")
    lines+=["","[八个后续的配对明细](single-tail-results.json) · [单批前后账本核验](single-audit.json)",""]
    (EVIDENCE/"single-report.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which",choices=("plot","adam","single","all"),default="all",nargs="?")
    args=parser.parse_args()
    if args.which in ("plot","all"):
        plot()
    if args.which in ("adam","all"):
        adam_report()
    if args.which in ("single","all"):
        single_report()
