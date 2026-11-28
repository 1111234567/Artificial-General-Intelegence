"""Report intervention contrasts on the very same choice and two write pathways."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


EVIDENCE = Path(__file__).resolve().parents[2]/"docs/evidence/receipt-order-20261121"
NAMES={"parent":"续训前","together_true":"同时·显示可信","together_mixed":"同时·偶有误导",
       "independent_true":"独立时间·显示可信","independent_mixed":"独立时间·偶有误导",
       "independent_mixed_guided":"独立时间·偶有误导·继续指导",
       "endpoint_first":"只练终点先到","taste_first":"只练收益先到"}


def read(name):
    return json.loads((EVIDENCE/name).read_text(encoding="utf8"))


def interval(values,scale=100):
    return "{:.2f} [{:.2f}, {:.2f}]".format(*(scale*x for x in values))


def contrast(values,idx):
    a=np.array(values,dtype=float)
    return [a.mean().item(),*np.quantile(a[idx].mean(1),(.025,.975)).tolist()]


def make():
    exp=read("fork-results.json")
    signals=read("signal-movement.json")["summary"]
    result=exp["summary"]
    births=exp["by_birth"]
    ix=np.random.default_rng(94724903).integers(6,size=(20000,6))
    lines=["# 同一次实走的显示与收益分叉", "",
           "[事前方案](fork-plan.md) · [逐出生因果对照、原始档案指纹](fork-results.json) · [写门与实际写入量](signal-movement.json)", "",
           "在旧地点实走三次，再到新地点第一次自己选门。以下各格都从这一次实际选择之后分叉。收益到达起点均为窗口第 7 拍，"
           "视觉分别在第 3 或 11 拍到达；表中近距均值等权计两种先后和两种地点分配。对随后真实走门的原生双阶段概率精确积分，前史均沿自己的抽签真实形成。"
           "每出生、每方向 384 个配置；同一份身体出发的四格共用抽签和此前全部状态。区间是按六个出生配对重抽 20,000 次的 95% 区间。", "",
           "| 身体 | 显示与实收相反时照实收选 | 同格实际抽签 | 两者一致时照实收选 | 另一个地点仍选优 |",
           "|---|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        vals=[result[f"{k}/0/near/natural/{p}"] for p in ("discordant","actual_discordant","concordant","other_correct")]
        lines.append("| "+" | ".join([label,*map(interval,vals)])+" |")
    lines+=["","## 分别改变终点暗示的好坏和实收正负","",
            "固定显示只变实收，计算下次重走原门的概率差，正值表示真赚比真亏更容易重选；固定实收改变显示，正值表示显示为好时更容易重选。"
            "带符号差衡量一致的引导方向，先在每条生命上取绝对值再平均能看见可能在均值中相互抵消的影响。两项带符号效应之差恰为上表冲突选对率的两倍减一，"
            "这几个量共享同一组四格，不能算作独立的行为证据。单位为百分点。", "",
            "| 身体 | 实收带符号效应 | 显示带符号效应 | 实收绝对变化 | 显示绝对变化 | 实收翻转时另一地的选择绝对变化 |",
            "|---|---:|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        base=k+"/0/near/natural/"
        vals=[result[base+"pay"],result[base+"visual"],signals[k+"/near/abs_pay_shift"],signals[k+"/near/abs_visual_shift"],result[base+"other_pay_shift"]]
        lines.append("| "+" | ".join([label,*map(interval,vals)])+" |")
    lines+=["","## 相同收益时刻，反转两种事件先后","",
            "远距在 32 拍窗口把实收到达固定于第 14 拍，终点在第 2 或 26 拍。其间隔、收益时刻、窗口长度均超出续训。"
            "末两行单一先后组，训练只出现收益在第 6 或 8 拍、终点提前或延后 3 或 5 拍。", "",
            "| 身体 | 近距终点先到 | 近距收益先到 | 远距终点先到 | 远距收益先到 |",
            "|---|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        vals=[result[f"{k}/0/{t}/natural/discordant"] for t in ("early","late","far_early","far_late")]
        lines.append("| "+" | ".join([label,*map(interval,vals)])+" |")
    lines+=["","## 两个因素的同出生配对比较","",
            "以下使用新地点、两种相反顺序的近距均值，单位为正确率百分点。四个组仅按实际回报续训。","",
            "| 比较 | 冲突时照实收选择的差 |","|---|---:|"]
    base={k:np.array(births[k+"/0/near/natural/discordant"]) for k in NAMES}
    comparisons={
        "时间独立减同时，显示总可信":base["independent_true"]-base["together_true"],
        "时间独立减同时，有误导显示":base["independent_mixed"]-base["together_mixed"],
        "有误导减总可信，同时":base["together_mixed"]-base["together_true"],
        "有误导减总可信，时间独立":base["independent_mixed"]-base["independent_true"],
        "时间处理与显示可靠性的交互":base["independent_mixed"]-base["together_mixed"]-base["independent_true"]+base["together_true"],
        "继续指导减只按回报，时间独立且显示偶有误导":base["independent_mixed_guided"]-base["independent_mixed"],
    }
    for label,v in comparisons.items():
        lines.append("| "+label+" | "+interval(contrast(v,ix))+" |")
    lines+=["","## 一地真的改门，视觉仍支持旧规则","",
            "两地先各实走三次。固定身体已选的门、此前两地的真实规则及所有抽签，只翻转刚访问地点的真实好门，显示终点依旧暗示过去的收益。"
            "下表在这笔反馈之后从同一状态分别问改门地点和未改的另一地。两种地点先后与两种近距事件时序等权。", "",
            "| 身体 | 改门后一笔，显示仍指旧规则 | 另一地原规则 | 改门后显示也如实更新 |",
            "|---|---:|---:|---:|"]
    for k,label in NAMES.items():
        vals=[signals[f"{k}/near/experienced/{suffix}"] for suffix in ("1/1/current","1/1/other","1/0/current")]
        lines.append("| "+" | ".join([label,*map(interval,vals)])+" |")
    lines+=["","## 回执抵达时新控制器与继承写值通路的作用","",
            "表中均为视觉与真实账目相反时，下一次照真实账目选门的概率。两项只遮一条通路的操作保留原 40 节点身体从当次路线实际收到的感觉，"
            "也保留已赚到的账目。整包遮挡则同时影响身体及新接口。仅留显示时，2×2 平衡的真值会使按实收计分的总体指标还受显示支配，"
            "这里仍只报符号相反的两支，完整四格及边际效应见 JSON。","",
            "| 身体 | 自然 | 写值函数收不到味觉 | 新循环单元收不到味觉 | 只剩视觉包 | 只剩味觉包 |",
            "|---|---:|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        vals=[result[f"{k}/0/near/{m}/discordant"] for m in ("natural","value_blind","trace_blind","no_taste","no_endpoint")]
        lines.append("| "+" | ".join([label,*map(interval,vals)])+" |")
    lines+=["","## 写门开启和动作系数的实际移动","",
            "将同次冲突之前的状态复走，并逐拍累加两个动作系数改变量的长度。"
            "以下平均全部四种符号组合及近距的两种抵达顺序，视觉和味觉两个包各持续两拍，开门强度以 0–1 表示并包含继承的写入步长。","",
            "| 身体 | 看见终点时开门 | 收益到来时开门 | 视觉两拍的系数移动 | 味觉两拍的系数移动 |",
            "|---|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        vals=[signals[f"{k}/near/{m}"] for m in ("endpoint_gate","taste_gate","endpoint_movement","taste_movement")]
        lines.append("| "+" | ".join([label,*(interval(v,1) for v in vals)])+" |")
    lines.append("")
    (EVIDENCE/"fork-results.md").write_text("\n".join(lines),encoding="utf8")
    figure(result, signals)


def figure(result,signals):
    available={f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if name in available:
            plt.rcParams["font.family"]=name
            break
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":10})
    fig,(left,right)=plt.subplots(1,2,figsize=(12.2,4.9),layout="constrained")
    kinds=list(NAMES)
    y=np.arange(len(kinds))
    for name,label,dy,c in (("early","终点先到",-.14,"#B45E26"),("late","收益先到",.14,"#17726D")):
        mean,lo,hi=np.array([result[f"{k}/0/{name}/natural/discordant"] for k in kinds]).T
        left.errorbar(mean,y+dy,xerr=(mean-lo,hi-mean),fmt="o",color=c,ms=4.7,capsize=2,label=label)
    left.set(yticks=y,yticklabels=list(NAMES.values()),title="显示与收益相反时，下次照实收选门",xlabel="选择概率",xlim=(0,1.025))
    left.invert_yaxis()
    left.axvline(.5,color="#A9A9AC",lw=.8)
    left.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    left.legend(loc="lower left",fontsize=8,frameon=False)
    for name,label,dy,c in (("endpoint_gate","看见终点",-.14,"#B45E26"),("taste_gate","收到收益",.14,"#17726D")):
        mean,lo,hi=np.array([signals[f"{k}/near/{name}"] for k in kinds]).T
        right.errorbar(mean,y+dy,xerr=(mean-lo,hi-mean),fmt="o",color=c,ms=4.7,capsize=2,label=label)
    right.set(yticks=y,yticklabels=[],title="同一批经历中，何时开启写门",xlabel="平均有效写入强度",xlim=(-.02,1.02))
    right.invert_yaxis()
    right.legend(loc="lower center",fontsize=8,frameon=False)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.13)
    fig.savefig(EVIDENCE/"sign-and-timing.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    make()
