"""Reproduce the frozen closed-loop scores, learned write responses, and figure."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


EVIDENCE = Path(__file__).resolve().parents[2] / "docs/evidence/motor-binding-20261121"
NAMES = {"parent": "继承身体", "state": "地点键读整个旧状态", "pooled": "可写、两地共用键",
         "plastic": "可写、地点感觉生成键", "latch": "提示引起的活动生成键并保留", "rekey": "到达时按活动重新生成写键"}


def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf8"))


def fmt(values):
    return "{:.2f} [{:.2f}, {:.2f}]".format(*(100 * v for v in values))


def main():
    sensory = read("port-results.json")
    activity = read("activity-results.json")
    fit = read("port-fit.json")
    neural_fit = read("activity-fit.json")
    results = sensory["summary"] | activity["summary"]
    lines = ["# 用已学成的身体进行在线读写与选门", "",
             "[感觉接口登记](port-plan.md) · [活动地址登记](activity-plan.md) · [未提示改门登记](reversal-plan.md) · "
             "[感觉接口逐出生数据](port-results.json) · [活动地址逐出生数据](activity-results.json)", "",
             "穷举 A 和 B 各三次的全部 20 种顺序。每出生每个顺序有 384 份生命，两地各自的好门、感觉标记交换、目标排序、门到房间的分配完全交叉，"
             "含四套按地点及访问次数对齐的抽签。当前选择在实际达到的状态上对自主试探及马达概率求精确期望，同时结算抽样走过的真实门。"
             "各表的区间在六个配对出生上重抽 20,000 次，各格等权计入出生内均值。", "",
             "| 条件 | 本地零回执 | 本地一笔 | 本地两笔 | 切回旧地且两地冲突 | 同格实际抽签 | 两地一致时切回 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for kind, name in NAMES.items():
        vals = [results[f"{kind}/natural/{key}"] for key in
                ("previous0", "previous1", "previous2", "switch_conflict", "switch_conflict_sample", "switch_agree")]
        lines.append("| " + " | ".join([name, *(fmt(row) for row in vals)]) + " |")
    lines += ["", "## 同一状态分别提示两地", "",
              "先在一地四次、再去另一地四次，两种地点顺序均纳入。只对两地答案相反的生命，从同一状态分别提示早先及最近地点。"
              "双对按每生两次独立试探与行动抽签的正确概率相乘，再跨生命平均。提示引导的净切换等于两地选优概率之和减一。", "",
              "| 条件 | 回问早先地点 | 问最近地点 | 两处均对 | 提示引导的净切换 | 隐藏两类回执后二处均对 |",
              "|---|---:|---:|---:|---:|---:|"]
    for kind, name in NAMES.items():
        vals = [results[f"{kind}/natural/block_conflict/{key}"] for key in ("earlier", "recent", "both", "signed_switch")]
        vals.append(results[f"{kind}/hidden/block_conflict/both"])
        lines.append("| " + " | ".join([name, *map(fmt, vals)]) + " |")
    lines += ["", "## 写入干预与局部改门", "",
              "| 感觉口可写接口 | 冲突时切回 | 两地均对 |", "|---|---:|---:|"]
    for mode, name in (("natural", "自然"), ("off", "生内写入关闭"), ("swap_write", "只反转写键"),
                       ("hidden", "隐藏到达终点与味觉")):
        vals = [results[f"plastic/{mode}/{key}"] for key in ("switch_conflict", "block_conflict/both")]
        lines.append("| " + " | ".join([name, *map(fmt, vals)]) + " |")
    lines += ["", "各地先实走三次，然后只改变刚访问过的那个地点的好门。两种地点先后顺序配平。未改门的另一支具有同样的变化前历史和后续抽签。"
              "下表是感觉口可写接口的自然行为，百分数为身体在当前提示下选中当前好门的概率。", "",
              "| 已收到变化后几笔反馈 | 变化地点 | 未变的另一个地点 | 同一地点一直不变的对照 |",
              "|---:|---:|---:|---:|"]
    for n in (0, 1, 2, 4):
        vals = [results[f"plastic/change/{flip}/{n}/{site}"] for flip,site in ((1,"new"),(1,"old"),(0,"new"))]
        lines.append("| " + " | ".join([str(n), *map(fmt, vals)]) + " |")
    lines += ["", "## 六个身体分别学到了什么写法", "",
              "写值神经网络只接收实际动作方向及有符号味觉，输出一个实数。写入沿本次地点键发生，读动作对同一键投影。"
              "正写值倾向右门，负写值倾向左门。两地点键点积接近零时，一地的写对另一地读数的直接作用较小。", "",
              "| 出生 | 两地键点积 | 写入步长 | 左门失败 | 左门成功 | 右门失败 | 右门成功 | 冲突时切回选优率 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    births = range(731, 737)
    for i, b in enumerate(births):
        row = fit[f"plastic/{b}"]
        choices = sensory["by_birth"]["plastic/natural/switch_conflict"][i]
        lines.append("| " + " | ".join([str(b), f'{row["key_dot"]:.3f}', f'{row["rate"]:.3f}',
                     *(f"{x:.2f}" for x in row["write_values"]), f"{100*choices:.2f}%"]) + " |")
    lines.extend(["", "增量慢参数量（不含原 40 节点身体）为 " + "、".join(
        f"{NAMES[k]} {a[f'{k}/731']['coefficients']}" for k,a in [("state",fit),("plastic",fit),("pooled",fit),
        ("latch",neural_fit),("rekey",neural_fit)]) + "。可写接口的跨回合数值状态是两个系数。感觉口和活动保留键组还有两个只从提示保持到本次回执的数。"
        "每个新增接口条件总计 884,736 次真实走门；六个出生分别为 512 步 × 48 生 × 6 局。"
        " [感觉口训练账本](port-fit.json) · [活动读写训练账本](activity-fit.json)", ""])
    (EVIDENCE / "port-results.md").write_text("\n".join(lines), encoding="utf8")
    figure(results)


def figure(results):
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if font in installed:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({"font.size":10, "axes.unicode_minus":False})
    fig, (left,right) = plt.subplots(1,2,figsize=(12,4.2),layout="constrained")
    groups = ("parent","state","pooled","plastic","latch","rekey")
    ticks = ["继承身体","按地点读旧状态","共用写键","地点感觉键","保留活动键","回执时重新寻址"]
    for i, key in enumerate(groups):
        center, lo, hi = results[f"{key}/natural/switch_conflict"]
        left.errorbar(center, i, xerr=[[center-lo],[hi-center]], fmt="o", capsize=3,
                      color="#176D70" if key in ("plastic","latch","rekey") else "#675D76")
    left.set(title="两个地点的好门相反，切回旧地点", yticks=range(len(ticks)), yticklabels=ticks,
             xlim=(0,1.02), xlabel="首次选优概率")
    left.invert_yaxis()
    left.axvline(.5,color="#A8A8A8",lw=.8)
    left.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    right.set(title="只翻转一地的好门 · 地点感觉键组", xlabel="改门以后得到的本地真实回执", ylabel="当前选优概率",
              xticks=[0,1,2,4],ylim=(-.02,1.02))
    for site,label,color in (("new","被改的地点","#975024"),("old","原规则仍有效的另一地点","#176D70")):
        n = (0,1,2,4)
        m,lo,hi = np.array([results[f"plastic/change/1/{i}/{site}"] for i in n]).T
        right.plot(n,m,"o-",color=color,label=label)
        right.fill_between(n,lo,hi,color=color,alpha=.13,lw=0)
    right.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    right.legend(frameon=False, loc="lower right")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.13)
    fig.savefig(EVIDENCE / "binding-and-reversal.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
