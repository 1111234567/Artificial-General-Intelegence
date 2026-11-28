"""Render the paired training comparisons and the frozen 732 write-time figure."""

import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np


ROOT=Path(__file__).resolve().parents[2]
EVIDENCE=ROOT/"docs/evidence/cross-write-20261121"
DATA=ROOT/"data/cross-write-20261121"
NAMES={"parent":"续训前","serial":"顺次结算","separate":"同状态分问，各按实收","joint":"同状态分问，两处都对才得高分"}
REV="reversal/1/0/final_conflict/"


def read(name):
    return json.loads((EVIDENCE/name).read_text(encoding="utf8"))


def interval(x):
    return "{:.2f} [{:.2f}, {:.2f}]".format(*(100*v for v in x))


def matched_change(registered):
    """Score actual flip and sham forks against the identical *new* pair of desired doors."""
    import hashlib
    rows={}
    for kind in NAMES:
        bank=[]
        for b in range(731,737):
            f=DATA/"practice-eval"/f"{kind}-{b}.npz"
            with f.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest()==registered["archives"][f.name]
            case=[]
            with np.load(f) as z:
                best=z["design"][:,1:3]
                scope=best[:,0]==best[:,1]
                for t in ("visual_first","taste_first"):
                    for s in (0,1):
                        aligned=[]
                        for flipped in (0,1):
                            p=z[f"reversal/{t}/{s}/{flipped}/0/current"][:,0].astype(float)
                            q=z[f"reversal/{t}/{s}/{flipped}/0/old"][:,0].astype(float)
                            curr=np.where(1-best[:,s],p,1-p)[scope]
                            old=np.where(best[:,1-s],q,1-q)[scope]
                            aligned.append(np.array([curr.mean(),old.mean(),(curr*old).mean()]))
                        case.append(aligned[1]-aligned[0])
            bank.append(np.asarray(case).mean(0))
        rows[kind]=np.asarray(bank)
    idx=np.random.default_rng(5621381).integers(6,size=(20000,6))
    result={k:{"by_birth":a.tolist(),"intervals":np.vstack((a.mean(0),np.quantile(a[idx].mean(1),(.025,.975),axis=0))).T.tolist()}
            for k,a in rows.items()}
    (EVIDENCE/"practice-payoff.json").write_text(json.dumps(dict(order=["current","old","both"],
                condition="same visible route, flip minus stay, both scored against changed rule",groups=result),
                indent=2)+"\n",encoding="utf8")
    return result


def make():
    result=read("practice-results.json")
    summary=result["summary"];by=result["by_birth"]
    longer=read("long-results.json")["summary"]
    effects=matched_change(result)
    lines=["# 同预算改变两地的行动计分", "",
           "[训练方案](practice-plan.md) · [冻结检验登记](practice-eval-plan.md) · [逐出生数据与验收结果](practice-results.json)", "",
           "每个出生从相同的已训感觉控制器出发。每个条件共六个出生 × 270 次更新 × 48 生命 × 六次真实到访 = 466,560 条路线。"
           "前三次访问已见两处，第四次访问时一半生命只翻转当次地点的真实好门，没有变化提示，公开显示地图始终固定且独立于真实地图。"
           "最后各走两个地点一次。顺次组保留第五局结算后的状态才开始第六局。另两组把第四局后的同一个状态复制两份，在每个地点独立试探并走门，各实得一笔回报。"
           "分问实收组的两个末次动作分别按自己的收益更新；双对组的组合分数为两处都赚给 3，否则给 −1。三组部署结构相同，所有写入按本生原规则进行。", "",
           "## 只改变一个地方的规则", "",
           "测试先让两个地点各被访问两次；改门前两地的好门相同，本次只改其中一处使两地好门相反。旧的公开显示不变。"
           "身体在改门地选门前没有得到新信息，真实结算后从同一个状态问两个地方。每个出生的估计在两种访问顺序、两种终点与味觉先后及全部符合条件的生命上平均。"
           "每处选择对本次试探与动作的两阶段概率积分，两处均对按各行两个独立询问的正确概率乘积计算。区间为六个配对出生的 95% 重抽区间。", "",
           "| 身体 | 第一笔新回执前选中新门 | 收据后新地 | 旧地 | 两地同时对 | 实走双对 |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        cols=[summary[k+"/"+REV+v] for v in ("before_current","current","old","both","sample_both")]
        lines.append("| "+" | ".join([label,*map(interval,cols)])+" |")
    lines+=["","## 同一批出生的配对差","",
            "| 比较 | 新地 | 旧地 | 两地同时对 |","|---|---:|---:|---:|"]
    for k,label in (("separate-serial","分问实收减顺次"),("joint-serial","双对计分减顺次"),
                    ("joint-separate","双对计分减分问实收"),("joint-parent","双对计分减续训前")):
        rows=[summary[k+"/"+REV+v] for v in ("current","old","both")]
        lines.append("| "+" | ".join([label,*map(interval,rows)])+" |")
    exhaustive=np.array(list(product(range(6),repeat=6)))
    differences=np.array(by["joint-serial/"+REV+"both"])
    exact=100*np.quantile(differences[exhaustive].mean(1),(.025,.975))
    lines+=["","预设联合判据要求双对概率差的下限高于零，且新旧两个边际差的下限都高于 −5 个百分点。"
            f"分问实收组{'通过' if result['gates']['separate'] else '未通过'}，双对计分组{'通过' if result['gates']['joint'] else '未通过'}。"
            f"穷举六个出生有放回重抽的全部 46,656 种组合，双对计分减顺次结算的区间为 [{exact[0]:.2f}, {exact[1]:.2f}] 点，结论一致。", "",
            "## 每个出生改门后的两地同时正确率", "",
            "| 出生 | 续训前 | 顺次结算 | 同状态分问，各按实收 | 同状态分问，双对计分 |","|---:|---:|---:|---:|---:|"]
    for i,b in enumerate(range(731,737)):
        lines.append("| "+" | ".join([str(b),*(f"{100*by[k+'/'+REV+'both'][i]:.2f}%" for k in NAMES)])+" |")
    lines+=["","## 同一选择上，真实账目改变了多少","",
            "保持首次所选门及显示完全相同，只变更本局真实账目。两支都按改门后的真规则评分。以下为翻转支减保持支的概率差，"
            "从而衡量新回执本身使身体倾向新门的程度，以及当时对另一地的影响。单位为百分点。","",
            "| 身体 | 增加选中新门 | 另一地选择的变化 | 增加两地都答对 |","|---|---:|---:|---:|"]
    for k,label in NAMES.items():
        lines.append("| "+" | ".join([label,*map(interval,effects[k]["intervals"])])+" |")
    lines+=["","## 既有持续误导任务和 24 局生命", "",
            "六局测试沿用过去的四种访问顺序判据，另外穷举全部 20 种顺序。24 局使用新顺序，无中途清零。"
            "长期固定环境看末 12 局，换地且两地真实好门相反、当前显示误导。另一个环境在第 7、13、19 局开头翻转当前地点的好门，"
            "‘一笔后’只计该地点本次变化后已有一次反馈的再次访问；另一地列包含该区段所有未翻转的地点访问。"
            "这几个统计的条件不同，各列独立解释。", "",
            "| 身体 | 原四顺序冲突切回 | 20 顺序冲突切回 | 24 局末半段稳定冲突切回 | 三次改门后各地首笔前 | 一笔后 | 同区段未改地 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        vals=[summary[k+"/stable/"+tag+"/misled"] for tag in ("canonical","full")]
        vals.extend(longer[k+"/"+tag] for tag in ("flip0/late_conflict","flip1/changed0","flip1/changed1","flip1/other"))
        lines.append("| "+" | ".join([label,*map(interval,vals)])+" |")
    lines+=["","[24 局方案](long-plan.md) · [外推数据](long-results.json) · [训练账本](practice-fit.json) · "
            "[每个出生和每种目标的前两步重放](practice-audit.json)",""]
    (EVIDENCE/"practice-report.md").write_text("\n".join(lines),encoding="utf8")
    plot(by)


def plot(by):
    fonts={font.name for font in font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if font in fonts:
            plt.rcParams["font.family"]=font
            break
    plt.rcParams.update({"font.size":10,"axes.unicode_minus":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(11.6,4.3),layout="constrained")
    with np.load(DATA/"ticks-732.npz") as z:
        old=z["old_attribution"];other=z["other_attribution"]
        timings=z["timing"]
        if timings.dtype.kind in "iu":
            first=np.where(timings==0,31,23)
        else:
            first=np.where(timings.astype(str)=="near_visual_first",31,23)
        ticks=np.arange(-4,5);indices=first[:,None]+ticks[None,:]
        yy=np.arange(len(first))[:,None]
        vals=[old[yy,indices].mean(0),other[yy,indices].mean(0)]
    left.bar(ticks-.18,vals[0],width=.36,color="#AA542C",label="旧地点")
    left.bar(ticks+.18,vals[1],width=.36,color="#176F70",label="刚走访地点")
    left.axhline(0,color="#68686B",lw=.8)
    left.set(xticks=ticks,xlabel="相对第一拍真实收益（拍）",ylabel="对正确门 logit 的平均贡献",title="732 · 哪一次写入改变了回答")
    left.legend(frameon=False,loc="lower right")
    y=np.arange(6)
    for j,(k,label,color) in enumerate((("parent","续训前","#535563"),("serial","顺次结算","#AD612C"),
            ("separate","分问、各按实收","#487EA3"),("joint","分问、双对计分","#137461"))):
        right.scatter(100*np.array(by[k+"/"+REV+"both"]),y+(j-1.5)*.16,s=19,label=label,color=color)
    right.set(yticks=y,yticklabels=range(731,737),xlabel="两处均答对的概率（%）",title="一地改门后 · 同时保住两个答案",xlim=(-2,103))
    right.invert_yaxis()
    right.legend(loc="center left",fontsize=8,frameon=False)
    for a in (left,right):
        a.grid(axis="y",alpha=.15)
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(EVIDENCE/"receipt-and-retention.png",dpi=175,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    make()
