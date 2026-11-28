"""Repeated new rules on 24 continuous visits, without controller resets or a switch signal."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
import argparse
import subprocess
import sys

import numpy as np
import torch

from . import cross_write_practice_eval as main_eval, interleave_revisit_train as store


fit=main_eval.fit
ev=main_eval.ev
DIR=fit.DATA/"long"
PLAN=fit.EVIDENCE/"long-plan.md"


def orders():
    rng=np.random.default_rng(5621547)
    base=np.array([0]*3+[1]*3)
    for _ in range(2):
        one=np.concatenate([rng.permutation(base) for _ in range(4)])
        yield one
        yield 1-one


@torch.inference_mode()
def collect(birth,kind):
    torch.set_num_threads(1)
    model,head,checkpoint=fit.load(birth,kind)
    scene,table,_,shown=main_eval.panel(birth)
    _,group=np.unique(table[:,[0,3,4,5]],axis=0,return_inverse=True)
    rng=np.random.default_rng([5621551,birth])
    tape=torch.from_numpy(rng.random((2,12,group.max()+1,2),dtype=np.float32)[:,:,group])
    clocks=np.random.default_rng(5621567).integers(2,size=24)
    n=len(table)
    rows={}
    measures={}
    def save(key,values):
        measures.setdefault(key,[]).extend(np.asarray(values,dtype=float).tolist())
    for oi,order in enumerate(orders()):
        for flip in (False,True):
            scene_now=scene
            source=(model.start(n),*head.start(n)); receipts=[]
            local_seen=[0,0]
            switched_site=None
            since_change=[0,0]
            for i,s in enumerate(order):
                s=int(s)
                if i in (6,12,18):
                    switched_site=s;since_change=[0,0]
                    if flip:
                        best=scene_now.best.clone();best[:,s]^=1
                        scene_now=replace(scene_now,best=best)
                starts=np.broadcast_to((2,10) if clocks[i]==0 else (10,2),(n,2)).copy()
                draw=tape[s,local_seen[s]]
                st,z,m,row,codes=ev.actual_visit(model,head,*source,scene_now,torch.full((n,),s,dtype=torch.long),
                                                  draw,shown,starts,16,False)
                ref=table.copy();ref[:,1:3]=scene_now.best.numpy()
                ev.verify_route(ref,shown.numpy(),s,draw.numpy(),starts,16,False,row,codes)
                good=np.where(ref[:,1+s],row[:,0],1-row[:,0])
                code=f"flip{int(flip)}"
                if i>=12 and local_seen[s] and s!=order[i-1]:
                    scope=(ref[:,1]!=ref[:,2])&(shown[:,s].numpy()!=ref[:,1+s])
                    save(code+"/late_conflict",good[scope])
                    save(code+"/sample_late_conflict",(row[scope,7]+1)/2)
                if i>=6:
                    if s==switched_site and since_change[s]<2:
                        save(code+f"/changed{since_change[s]}",good)
                    if s!=switched_site:
                        save(code+"/other",good)
                receipts.append(row)
                source=st,z,m
                local_seen[s]+=1;since_change[s]+=1
            rows[f"{oi}/{int(flip)}"]=np.stack(receipts)
        np.testing.assert_array_equal(rows[f"{oi}/0"][:6],rows[f"{oi}/1"][:6])
        np.testing.assert_array_equal(rows[f"{oi}/0"][6,:,:7],rows[f"{oi}/1"][6,:,:7])
        np.testing.assert_array_equal(rows[f"{oi}/0"][6,:,7],-rows[f"{oi}/1"][6,:,7])
    filename=DIR/f"{kind}-{birth}.npz"
    store._write_raw(filename,**rows,checkpoint=checkpoint,table=table,shown=shown.numpy(),draws=tape.numpy(),
                     orders=np.array(list(orders())),clocks=clocks,source=ev.DIGEST(__file__),plan=ev.DIGEST(PLAN))
    store._write_json(filename.with_suffix(".json"),dict(metrics={k:np.mean(v).item() for k,v in measures.items()},
                 samples={k:len(v) for k,v in measures.items()},archive=ev.DIGEST(filename)))


def summarize():
    import json
    bank={};hashes={}
    for k in main_eval.KINDS:
        group=[]
        for b in fit.BIRTHS:
            f=DIR/f"{k}-{b}.npz"
            row=json.loads(f.with_suffix(".json").read_text(encoding="utf8"))
            assert row["archive"]==ev.DIGEST(f)
            with np.load(f) as z:
                if str(z["checkpoint"])!=fit.load(b,k)[2] or str(z["source"])!=ev.DIGEST(__file__):
                    raise ValueError("Stale long-sequence evaluation")
            hashes[f.name]=row["archive"]
            group.append(row["metrics"])
        for key in group[0]:
            bank[k+"/"+key]=[v[key] for v in group]
    for k in ("joint","separate"):
        for key in group[0]:
            bank[k+"-serial/"+key]=(np.array(bank[k+"/"+key])-bank["serial/"+key]).tolist()
    boot=np.random.default_rng(5621611).integers(6,size=(20000,6))
    summary={k:[np.mean(v).item(),*np.quantile(np.array(v)[boot].mean(1),(.025,.975)).tolist()] for k,v in bank.items()}
    store._write_json(fit.EVIDENCE/"long-results.json",dict(archives=hashes,summary=summary,by_birth=bank))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=main_eval.KINDS)
    p.add_argument("--birth",type=int,choices=fit.BIRTHS)
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.birth and args.kind:
        collect(args.birth,args.kind)
    else:
        def run(case):
            k,b=case
            with (DIR/f"{k}-{b}.log").open("w") as out:
                subprocess.run([sys.executable,"-m",__spec__.name,"--kind",k,"--birth",str(b)],
                               stdout=out,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run,product(main_eval.KINDS,fit.BIRTHS)))
        summarize()
