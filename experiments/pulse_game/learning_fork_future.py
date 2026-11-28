"""Cross selected training windows over fresh futures and independently sampled, unselected prefixes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from . import learning_fork_path as paths, cross_write_practice as fit
from . import interleave_revisit_train as store


EVIDENCE=paths.EVIDENCE
DATA=fit.ROOT/"data/learning-fork-20261121/future"
PLAN=EVIDENCE/"future-plan.md"
PREFIXES=tuple(range(561501,561509))
FUTURES=tuple(range(561401,561409))
ORIGINALS=(34701,34702)
OBJECTIVES=("joint","separate")


def window(kind):
    f=EVIDENCE/f"path-window-{kind}.json"
    config=json.loads(f.read_text(encoding="utf8"))
    if not config["selected"] or config["lo"]!=config["checkpoint_step"]+1 or config["hi"]-config["lo"]!=14:
        raise ValueError(f"No registered qualifying window: {kind}")
    return config,fit.prior.digest(f)


def starts_path(kind,src,block):
    return DATA/"starts"/f"{kind}-{src}-{block}.pt"


def endpoint(kind,src,block,future):
    return DATA/"runs"/f"{kind}-{src}-{block}-{future}.pt"


def learn(model,head,opt,tape,steps,kind):
    ledger=[];logs=[]
    for step in steps:
        row,metrics=fit.update(model,head,opt,tape,step,kind)
        ledger.append(row.detach());logs.append(metrics)
    return ledger,logs


def snapshot(model,head,opt,**extra):
    return dict(head=head.state_dict(),opt=opt.state_dict(),frozen_body=fit.prior.state_digest(model.state_dict()),**extra)


def reload(saved):
    model,head=fit.start(732)
    if fit.prior.state_digest(model.state_dict())!=saved["frozen_body"]:
        raise ValueError("Frozen original body changed")
    for key,v in head.inherited.state_dict().items():
        torch.testing.assert_close(v,saved["head"]["inherited."+key],atol=0,rtol=0)
    head.load_state_dict(saved["head"],strict=True)
    opt=fit.prior.new_optimizer(head)
    opt.load_state_dict(saved["opt"])
    return model,head,opt


def save(path,contents):
    store._atomic(path,lambda tmp:torch.save(contents,tmp))


def prepare(kind,src):
    config,win_sha=window(kind)
    hi,lo=config["hi"],config["lo"]
    key=dict(kind=kind,prefix=src,lo=lo,hi=hi,window=win_sha,source=fit.prior.digest(__file__),
             plan=fit.prior.digest(PLAN),update=fit.prior.digest(fit.__file__))
    if src in ORIGINALS:
        model,head,opt,prefix_sha=paths.load(src,kind,lo-1)
    else:
        model,head=fit.start(732)
        opt=fit.prior.new_optimizer(head)
        prefix_file=DATA/"starts"/f"prefix-{kind}-{src}.pt"
        if prefix_file.exists():
            initial=torch.load(prefix_file,weights_only=True,map_location="cpu")
            if initial["key"]!=key:
                raise ValueError("Incompatible prefix")
            model,head,opt=reload(initial)
        else:
            ledger,logs=learn(model,head,opt,src,range(1,lo),kind)
            save(prefix_file,snapshot(model,head,opt,key=key,step=lo-1,ledger=ledger,logs=logs))
        prefix_sha=fit.prior.digest(prefix_file)
    base_head={k:v.clone() for k,v in head.state_dict().items()}
    import copy
    base_opt=copy.deepcopy(opt.state_dict())
    for block in ORIGINALS:
        f=starts_path(kind,src,block)
        identity=key|dict(block=block,prefix_sha=prefix_sha)
        if f.exists():
            if torch.load(f,map_location="cpu",weights_only=True)["key"]!=identity:
                raise ValueError(f"Incompatible {f.name}")
            continue
        head.load_state_dict(base_head)
        opt=fit.prior.new_optimizer(head)
        opt.load_state_dict(copy.deepcopy(base_opt))
        ledger,logs=learn(model,head,opt,block,range(lo,hi+1),kind)
        if src==block:
            actual=paths.load_saved(src,kind,hi)
            paths.assert_exact(head.state_dict(),actual["head"],"window/head")
            paths.assert_exact(opt.state_dict(),actual["opt"],"window/optimizer")
        save(f,snapshot(model,head,opt,key=identity,step=hi,ledger=ledger,logs=logs))


def train(kind,src,block,future):
    initial=starts_path(kind,src,block)
    saved=torch.load(initial,weights_only=True,map_location="cpu")
    key=dict(kind=kind,prefix=src,block=block,future=future,
             initial=fit.prior.digest(initial),source=fit.prior.digest(__file__),plan=fit.prior.digest(PLAN))
    f=endpoint(kind,src,block,future)
    if f.exists():
        continued=torch.load(f,weights_only=True,map_location="cpu")
        if continued["key"]!=key:
            raise ValueError("Incompatible common-future continuation")
        if continued["step"]==fit.STEPS:
            return
        model,head,opt=reload(continued)
        start,ledger,logs=continued["step"],continued["ledger"],continued["logs"]
    else:
        model,head,opt=reload(saved)
        start,ledger,logs=saved["step"],[],[]
    for step in range(start+1,fit.STEPS+1):
        row,met=fit.update(model,head,opt,future,step,kind)
        ledger.append(row);logs.append(met)
        if step%90==0 or step==fit.STEPS:
            save(f,snapshot(model,head,opt,key=key,step=step,ledger=ledger,logs=logs))


def cases():
    for kind,i in product(OBJECTIVES,range(len(FUTURES))):
        for src,block in product((*ORIGINALS,PREFIXES[i]),ORIGINALS):
            yield kind,src,block,FUTURES[i]


def launch(args):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if args.prepare:
        prepare(args.kind,args.prefix)
    elif args.future:
        train(args.kind,args.prefix,args.block,args.future)
    else:
        environment=os.environ|{"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
        def worker(cmd):
            subprocess.run([sys.executable,"-m",__spec__.name,*map(str,cmd)],check=True,env=environment)
        with ThreadPoolExecutor(args.jobs) as pool:
            for kind in OBJECTIVES:
                deadline=time.monotonic()+1800
                while not (EVIDENCE/f"path-window-{kind}.json").exists():
                    if time.monotonic()>deadline:
                        raise TimeoutError("Window selection did not finish")
                    time.sleep(2)
                list(pool.map(worker,(("--kind",kind,"--prefix",p,"--prepare") for p in (*ORIGINALS,*PREFIXES))))
            list(pool.map(worker,(("--kind",kind,"--prefix",prefix,"--block",block,"--future",future)
                                  for kind,prefix,block,future in cases())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--kind",choices=OBJECTIVES)
    parser.add_argument("--prefix",type=int)
    parser.add_argument("--block",type=int,choices=ORIGINALS)
    parser.add_argument("--future",type=int,choices=FUTURES)
    args=parser.parse_args()
    (DATA/"starts").mkdir(parents=True,exist_ok=True)
    (DATA/"runs").mkdir(parents=True,exist_ok=True)
    launch(args)
