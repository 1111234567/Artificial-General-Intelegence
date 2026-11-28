"""Report closed-loop action, receipt attribution, and outcome timing from frozen archival data."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


EVIDENCE=Path(__file__).resolve().parents[2]/"docs/evidence/delayed-binding-20261121"
NAMES={"carried":"亲本固定保留感觉键","sense":"感觉输入，仅实收","sense_guided":"感觉输入，加训练期指导",
       "body":"本体活动，仅实收","body_guided":"本体活动，加训练期指导"}


def read(name):
    return json.loads((EVIDENCE/name).read_text(encoding="utf8"))


def interval(values,scale=100):
    return "{:.2f} [{:.2f}, {:.2f}]".format(*(scale*x for x in values))


def make():
    measured=read("stream-results.json")
    scores=measured["summary"]
    usage=read("stream-usage.json")["summary"]
    lines=["# 连续控制器怎样在迟到的反馈下选门", "",
           "[训练登记](stream-plan.md) · [冻结行为登记](stream-eval-plan.md) · [逐出生实走、干预与区间](stream-results.json)", "",
           "表中为有过当地真实回执、刚从另一地切回、两地正确门相反的选择。完整交错列穷举两地各三次的 20 种顺序；"
           "三个延迟列在相同的四种对称顺序、同一批经历和抽签上配对。每顺序每出生 384 份生命。延迟发生在选门后，"
           "每次活体决策按本次试探及马达概率求期望，继续训练或测试的那条轨迹只接收实际抽签走门所得的回执。"
           "括号范围为以六个出生为单位重抽 20,000 次的 95% 百分位区间。", "",
           "| 接口 | 完整交错，随机等待 | 同格实际抽签 | 四顺序 0 拍 | 四顺序随机等待 | 四顺序 48 拍 |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        vals=[scores[f"{k}/{key}"] for key in ("full/conflict","full/sample","zero/conflict","mixed/conflict","long/conflict")]
        lines.append("| "+" | ".join([label,*map(interval,vals)])+" |")
    lines+=["", "## 当场去掉回执、写入或循环痕迹", "",
            "下表为四顺序随机等待的切回旧地点正确率。去痕迹发生在回执前最后一拍空白结束之后，只把额外八个循环单元的状态归零，"
            "原 40 节点身体和两个可写系数完整保留。这个切口可影响此前地点、动作与写入时机的判断。", "",
            "| 接口 | 自然 | 隐藏终点和味觉 | 关闭写入 | 回执前抹去循环痕迹 |",
            "|---|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        if k=="carried":
            continue
        vals=[scores[f"{k}/{cell}/conflict"] for cell in ("mixed","hidden","off","erase")]
        lines.append("| "+" | ".join([label,*map(interval,vals)])+" |")
    lines+=["", "## 模型用了什么线索", "",
            "在四个对称顺序的随机延迟生命中，逐拍复算每次对两个生内系数的实改向量。以每个出生的系数移动总长度为分母，"
            "计算真实末端两拍占比。写门的激活度和实际系数移动各自计量。动作符号指能否从当下控制器输出还原自己刚走的门。"
            "有指导组另列回执时预测地址与亲本地点键的点积；无指导组可独立选择坐标方向。", "",
            "| 接口 | 非回执拍平均开门度 | 回执拍平均开门度 | 回执拍的系数移动占比 | 回执时记对动作 | 指导地址点积 |",
            "|---|---:|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        if k=="carried":
            continue
        cell=scores[f"{k}/mixed/idle_gate"],scores[f"{k}/mixed/paid_gate"],usage[f"{k}/receipt"],scores[f"{k}/mixed/action_sign"]
        dot=interval(scores[f"{k}/mixed/write_key"],1) if k.endswith("guided") else "—"
        lines.append("| "+" | ".join([label,*map(interval,cell),dot])+" |")
    lines+=["", "## 不通知地翻转一个地点的好门", "",
            "两地先各走三次，复制同一状态后，一支只翻转最近地点规则，另一支原样。下表各格为均值，"
            "两种访问顺序均进入统计。零笔时两支的原始决策和抽签动作逐行相同，计分按翻转后的新门表。", "",
            "| 接口 | 变化地点 0 笔 | 1 笔 | 2 笔 | 4 笔 | 另一地点 1 笔时 | 另一地点 4 笔时 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        seq=[(i,"recent") for i in (0,1,2,4)]+[(i,"early") for i in (1,4)]
        vals=[f"{100*scores[f'{k}/switch/1/{i}/{site}'][0]:.2f}%" for i,site in seq]
        lines.append("| "+" | ".join([label,*vals])+" |")
    lines+=["", "[训练账本与系数](stream-fit.json) · [每拍实际写入量和归档指纹](stream-usage.json)", ""]
    (EVIDENCE/"stream-results.md").write_text("\n".join(lines),encoding="utf8")
    plot(scores)


def plot(scores):
    installed={f.name for f in font_manager.fontManager.ttflist}
    for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if f in installed:
            plt.rcParams["font.family"]=f
            break
    plt.rcParams.update({"font.size":10,"axes.unicode_minus":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(11.2,4.1),layout="constrained")
    colors=["#63697B","#B56424","#176F74"]
    groups=["carried","sense","sense_guided","body","body_guided"]
    for i,(k,label,c) in enumerate(zip(("zero","mixed","long"),("0 拍","随机 0–24 拍","48 拍"),colors)):
        m,lo,hi=np.array([scores[f"{a}/{k}/conflict"] for a in groups]).T
        left.errorbar(m,np.arange(len(groups))+(i-1)*.19,xerr=(m-lo,hi-m),fmt="o",ms=4,capsize=2,color=c,label=label)
    left.set(yticks=range(len(groups)),yticklabels=["固定保留键","感觉·仅实收","感觉·有指导","活动·仅实收","活动·有指导"],
             title="反馈延迟与切回旧地点",xlabel="冲突时首次选优概率",xlim=(0,1.02))
    left.invert_yaxis()
    left.axvline(.5,color="#AAA",lw=.8)
    left.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    left.legend(frameon=False,fontsize=8,loc="lower left")
    for site,name,c in (("recent","改变的地点","#B56424"),("early","未变的另一地点","#176F74")):
        n=(0,1,2,4)
        m,lo,hi=np.array([scores[f"sense_guided/switch/1/{i}/{site}"] for i in n]).T
        right.plot(n,m,"o-",color=c,label=name)
        right.fill_between(n,lo,hi,color=c,alpha=.12,lw=0)
    right.set(title="感觉指导组 · 一地改门后",xlabel="新收到的实际反馈（笔）",ylabel="当前地点选优概率",
              xticks=(0,1,2,4),ylim=(-.02,1.02))
    right.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    right.legend(frameon=False,fontsize=8,loc="lower right")
    for ax in (left,right):
        ax.grid(alpha=.12)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(EVIDENCE/"delayed-choice.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    make()
