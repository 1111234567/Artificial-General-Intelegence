"""Factorially separate slow controller parameters and Adam history at the selected window entrance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import subprocess
import sys

import numpy as np
import torch

from . import learning_fork_future as future, learning_fork_path as paths
from . import learning_fork_path_probe as probe, learning_fork_path_behavior as behavior


DIR=future.DATA.parent/"adam"
PLAN=future.EVIDENCE/"adam-plan.md"


def name(kind,head,optimizer,block):
    return DIR/f"{kind}-{head}-{optimizer}-{block}.json"


def run(kind,weights,moments,block):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    window,_=future.window(kind)
    start,stop=window["lo"]-1,window["hi"]
    model,head,opt,sha=paths.load(weights,kind,start)
    donor=paths.load_saved(moments,kind,start)
    opt.load_state_dict(donor["opt"])
    ledger,logs=future.learn(model,head,opt,block,range(start+1,stop+1),kind)
    if weights==moments:
        reference=torch.load(future.starts_path(kind,weights,block),map_location="cpu",weights_only=True)
        for actual,expected,label in ((head.state_dict(),reference["head"],"weights"),
                (opt.state_dict(),reference["opt"],"Adam"),(ledger,reference["ledger"],"routes"),
                (logs,reference["logs"],"metrics")):
            paths.assert_exact(actual,expected,label)
    dst=name(kind,weights,moments,block)
    future.save(dst.with_suffix(".pt"),future.snapshot(model,head,opt,step=stop,ledger=ledger,logs=logs,
                    weights_input=sha,adam_input=paths.DIGEST(paths.checkpoint_path(moments,kind,start))))
    with torch.inference_mode():
        geo=probe.geometry(model,head,probe.geometry_inputs())
        measured=behavior.reversal(model,head,behavior.behavior_panel(fresh=True))
    paths.store._write_json(dst,dict(geometry=geo,physical=measured,checkpoint=paths.DIGEST(dst.with_suffix(".pt")),
                                   source=paths.DIGEST(__file__),plan=paths.DIGEST(PLAN)))


def report():
    rows={}
    per_kind={}
    for kind in future.OBJECTIVES:
        high=future.window(kind)[0]["source_tape"]
        low=next(x for x in paths.TAPES if x!=high)
        cube=np.empty((2,2,2,2))
        for i,j,k in product(range(2),repeat=3):
            tags=tuple((low,high)[t] for t in (i,j,k))
            file=name(kind,*tags)
            row=json.loads(file.read_text(encoding="utf8"))
            if row["checkpoint"]!=paths.DIGEST(file.with_suffix(".pt")) or row["source"]!=paths.DIGEST(__file__):
                raise ValueError(f"Incompatible {file.name}")
            rows[file.stem]=row
            cube[i,j,k]=row["physical"]["after"]["both"],row["geometry"]["absolute_cosine"]
        per_kind[kind]=dict(high=high,low=low,columns=["both","abs_cos"],
            marginal_high_minus_low={label:np.diff(cube,axis=axis).mean(axis=(0,1,2)).tolist()
                for axis,label in enumerate(("weights","Adam","window"))},
            cube=cube.tolist())
    paths.store._write_json(future.EVIDENCE/"adam-results.json",dict(cases=rows,summary=per_kind))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",nargs=4)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.case:
        run(args.case[0],*map(int,args.case[1:]))
    else:
        def launch(case):
            subprocess.run([sys.executable,"-m",__spec__.name,"--case",*map(str,case)],check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(launch,product(future.OBJECTIVES,paths.TAPES,paths.TAPES,paths.TAPES)))
        report()
