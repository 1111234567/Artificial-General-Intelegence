"""Split matched-step Adam moments on the historically favorable block, with identical first gradients."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import subprocess
import sys

import numpy as np
import torch

from . import learning_fork_adam as parent


paths, future = parent.paths, parent.future
DIR = future.DATA.parent / "moments"
PLAN = future.EVIDENCE / "moments-plan.md"


def run(kind, weights, mean, square):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    w,_ = future.window(kind)
    donor, start, stop = w["source_tape"], w["lo"]-1, w["hi"]
    model, head, opt, _ = paths.load(weights, kind, start)
    m = paths.load_saved(mean,kind,start)["opt"]
    v = paths.load_saved(square,kind,start)["opt"]
    paths.assert_exact(m["param_groups"],v["param_groups"],"Adam settings")
    assert m["state"].keys() == v["state"].keys()
    here = {}
    for idx, ms in m["state"].items():
        vs = v["state"][idx]
        if set(ms) != {"step","exp_avg","exp_avg_sq"} or set(ms) != set(vs):
            raise ValueError("Unexpected optimizer state")
        paths.assert_exact(ms["step"],vs["step"],"Adam step")
        here[idx] = dict(step=ms["step"],exp_avg=ms["exp_avg"],exp_avg_sq=vs["exp_avg_sq"])
    opt.load_state_dict(dict(state=here,param_groups=m["param_groups"]))
    def trainable_vector():
        return torch.cat([p.detach().flatten() for p in head.parameters() if p.requires_grad])
    before=trainable_vector().clone()
    ledger, logs=future.learn(model,head,opt,donor,range(start+1,start+2),kind)
    movement=trainable_vector()-before
    tail_ledger,tail_logs=future.learn(model,head,opt,donor,range(start+2,stop+1),kind)
    ledger+=tail_ledger
    logs+=tail_logs
    if mean==square:
        baseline=torch.load(parent.name(kind,weights,mean,donor).with_suffix(".pt"),weights_only=True,map_location="cpu")
        for name,a,b in (("head",head.state_dict(),baseline["head"]),("opt",opt.state_dict(),baseline["opt"]),
                         ("ledger",ledger,baseline["ledger"]),("logs",logs,baseline["logs"])):
            paths.assert_exact(a,b,name)
    dst=DIR/f"{kind}-{weights}-{mean}-{square}"
    future.save(dst.with_suffix(".pt"), future.snapshot(model,head,opt,step=stop,ledger=ledger,logs=logs,first_move=movement))
    with torch.inference_mode():
        geometry=parent.probe.geometry(model,head,parent.probe.geometry_inputs())
        scores=parent.behavior.reversal(model,head,parent.behavior.behavior_panel(fresh=True))
    paths.store._write_json(dst.with_suffix(".json"),dict(checkpoint=paths.DIGEST(dst.with_suffix(".pt")),
                   absolute_cosine=geometry["absolute_cosine"],after=scores["after"],source=paths.DIGEST(__file__),
                   first_move_size=float(movement.norm()),plan=paths.DIGEST(PLAN)))


def summarize():
    cases={}
    for k,weights in product(future.OBJECTIVES,future.ORIGINALS):
        base=DIR/f"{k}-{weights}-{weights}-{weights}.pt"
        reference=torch.load(base,weights_only=True,map_location="cpu")
        for m,v in product(future.ORIGINALS,repeat=2):
            f=DIR/f"{k}-{weights}-{m}-{v}.pt"
            data=torch.load(f,weights_only=True,map_location="cpu")
            obs=json.loads(f.with_suffix(".json").read_text(encoding="utf8"))
            if obs["checkpoint"]!=paths.DIGEST(f):
                raise ValueError("Changed moment fork")
            paths.assert_exact(reference["ledger"][0],data["ledger"][0],"same first paths")
            paths.assert_exact(reference["logs"][0],data["logs"][0],"same first losses and gradient norm")
            x=reference["first_move"].double();y=data["first_move"].double()
            obs["first_move_cos_to_native"]=float((x@y)/(x.norm()*y.norm()))
            cases[f.stem]=obs
    future.fit.store._write_json(future.EVIDENCE/"moments-results.json",dict(rows=cases))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",nargs=4)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.case:
        run(args.case[0],*map(int,args.case[1:]))
    else:
        def dispatch(case):
            subprocess.run([sys.executable,"-m",__spec__.name,"--case",*map(str,case)],check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(dispatch,product(future.OBJECTIVES,future.ORIGINALS,future.ORIGINALS,future.ORIGINALS)))
        summarize()
