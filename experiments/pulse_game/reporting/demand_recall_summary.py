"""Check published receipts, measure an obsolete first fact, and plot native first choices."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .. import demand_recall_fit as fit
from .. import double_visit_world as world
from .. import interleave_revisit_train as storage


E=fit.EVIDENCE
PAIR="pairs/first_only_changes/natural/both"


def read(name):
    return json.loads((E/name).read_text(encoding="utf8"))


def plot(main,constant,centroids):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
                         "font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    panels=[
        ("同一出生和训练预算",[
            ("活动生成地址，读本生快权",main["summary"]["active/natural"][PAIR]),
            ("固定一个地址，读本生快权",constant["active_minus_fixed_paired"][PAIR]["fixed"]),
            ("活动生成地址，读静态矩阵",main["summary"]["static/natural"][PAIR]),
            ("训练时将新增电流设为零",main["summary"]["native_ref/natural"][PAIR])]),
        ("固定同一个已学会读快权的身体",[
            ("自然地址",main["summary"]["active/natural"][PAIR]),
            ("按预测房间选两个方向之一",centroids["score"]["native_rooms"]["both"]),
            ("所有房间用一个平均方向",centroids["score"]["single"]["both"]),
            ("当场关读",main["summary"]["active/off"][PAIR]),
            ("换成对立历史的同幅读电流",main["summary"]["active/donor_equal_norm"][PAIR])])]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.3),constrained_layout=True,sharex=True)
    for ax,(title,items) in zip(axes,panels,strict=True):
        for i,(label,values) in enumerate(items):
            val,lo,hi=np.asarray(values)*100
            ax.errorbar(val,len(items)-1-i,xerr=[[val-lo],[hi-val]],color="#11776c" if i==0 else "#506b85",
                        fmt="o",capsize=3)
        ax.set(yticks=list(reversed(range(len(items)))),yticklabels=[x[0] for x in items],xlim=(5,46),
               ylim=(-.6,len(items)-.35),xlabel="两份生命第一次都选对（%）")
        ax.set_title(title,pad=10)
        ax.grid(axis="x",alpha=.15)
    fig.savefig(E/"paired-choices.png",dpi=165);plt.close(fig)


def paired_boot(v):
    rng=np.random.default_rng(741633)
    counts=rng.multinomial(len(v),np.full(len(v),1/len(v)),20000)/len(v)
    return dict(mean=float(v.mean()),ci95=np.quantile(counts@v,[.025,.975]).tolist(),by_birth=v.tolist())


def countercheck():
    e,_,_=world.panel();e=e[world.heldout_map(e)]
    x=world.first_observation_pairs(e).numpy()
    def identity(e,i):
        return (*e.prior_endpoints[i].tolist(),int(e.door_rooms[i,0]),int(e.visit_order[i,0]),
                *e.inspected_rooms[i].tolist(),*e.observed_endpoints[i].tolist(),*e.goals[i].tolist())
    positions={identity(e,i):i for i in range(len(e))}
    def obsolete(i):
        key=list(identity(e,int(i)))
        # Query the first room again at the second review, overwriting the first observation.
        key[5]=key[4]
        return positions[tuple(key)]
    z=np.asarray([[obsolete(a),obsolete(b)] for a,b in x])
    truth=world.oracle(e)
    strict=(truth.payoffs[z[:,0],0]!=truth.payoffs[z[:,0],1]).numpy()
    assert np.array_equal(truth.payoffs[z[:,0]],truth.payoffs[z[:,1]])
    # Same doors, endpoint observations, late goals and noise, only the identity of the second room changes.
    assert np.array_equal(e.observed_endpoints[x.flatten()],e.observed_endpoints[z.flatten()])
    x,z=x[strict],z[strict]
    results={};files={}
    for kind in ("active","static","native_ref"):
        modes=("natural","off") if kind=="active" else ("natural",)
        for birth in fit.BIRTHS:
            path=fit.FIT_ROOT/f"eval-{kind}-{birth}.npz"
            files[path.name]=fit.digest(path)
            with np.load(path,allow_pickle=False) as a:
                assert np.array_equal(a["observed_endpoints"],e.observed_endpoints.numpy())
                assert np.array_equal(a["door_rooms"],e.door_rooms.numpy())
                for mode in modes:
                    qp=a[mode+"/query_p"];ap=a[mode+"/action_p"]
                    right=(1-qp)*ap[:,0]+qp*ap[:,1]
                    ask_first=(e.door_rooms[:,0]!=e.inspected_rooms[:,0]).numpy()
                    p=np.where(ask_first,right,1-right)
                    useful=(p[x[:,0]]-p[x[:,1]]).mean()
                    outdated=(p[z[:,0]]-p[z[:,1]]).mean()
                    bank=results.setdefault(kind+"/"+mode,{})
                    for key,v in (("useful",useful),("obsolete",outdated),("difference",useful-outdated)):
                        bank.setdefault(key,[]).append(float(v))
    for key in ("natural","off"):
        assert len(results["active/"+key]["difference"])==len(fit.BIRTHS)
    r={name:{k:paired_boot(np.asarray(v)) for k,v in group.items()} for name,group in results.items()}
    r["active/natural minus active/off"]={k:paired_boot(np.asarray(results["active/natural"][k])-results["active/off"][k])
                                          for k in results["active/natural"]}
    return dict(results=r,matched_cells=len(x),archive_sha256=files,
                scope="Post hoc. Same first signed fact contrast when still valid vs overwritten to zero; "
                      "exact probability to choose the first-reviewed room, only strict current maps retained.")


def main():
    primary=read("eval-results.json")
    plot(primary,read("constant-results.json"),read("centroid-results.json"))
    storage._write_json(E/"obsolete-pair-check.json",countercheck())


if __name__=="__main__":
    main()
