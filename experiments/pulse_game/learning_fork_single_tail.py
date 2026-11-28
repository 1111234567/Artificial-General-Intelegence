"""Test a geometry-selected single training batch across eight new paired continuation tapes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import subprocess
import sys
import time

import numpy as np
import torch

from . import learning_fork_future_eval as audit, learning_fork_single as single


future,paths,fit = single.future,single.paths,single.fit
DIR = single.DIR.parent/"single-tail"
SELECT = single.EVIDENCE/"single-selection.json"


def output(kind,background,tail):
    return DIR/f"{kind}-{background}-{tail}.pt"


def run(kind,background,tail):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    decision = json.loads(SELECT.read_text(encoding="utf8"))["rows"][kind]
    high, step = decision["high"], decision["step"]
    pre = single.case_path(kind,high,background,step)
    saved = torch.load(pre,weights_only=True,map_location="cpu")
    dest = output(kind,background,tail)
    key = dict(source=paths.DIGEST(__file__),selection=paths.DIGEST(SELECT),
               start=paths.DIGEST(pre),step=step,tail=tail,kind=kind,background=background)
    prefix_step=saved["step"]
    if dest.exists():
        finished=torch.load(dest,weights_only=True,map_location="cpu")
        if finished["key"]!=key or finished["step"]!=fit.STEPS:
            raise ValueError("Incompatible single-batch test")
        z,head,opt=future.reload(finished)
        ledger=finished["ledger"]
    else:
        z,head,opt=future.reload(saved)
        ledger,logs=future.learn(z,head,opt,tail,range(prefix_step+1,fit.STEPS+1),kind)
        future.save(dest,future.snapshot(z,head,opt,key=key,step=fit.STEPS,ledger=ledger,logs=logs))
    if len(ledger)!=fit.STEPS-prefix_step:
        raise ValueError("Incomplete continuation")
    for s,receipt in enumerate(ledger,prefix_step+1):
        audit.swap.check_training_route(tail,s,receipt)
    panel=audit.panel()
    geo=single.probe.geometry_inputs()
    def measure(model,controller):
        controller.eval()
        with torch.inference_mode():
            scores,_=audit.measure_behavior(model,controller,panel)
            return scores|single.probe.geometry(model,controller,geo)
    changed=measure(z,head)
    reference=future.endpoint(kind,high,background,tail)
    ref=torch.load(reference,weights_only=True,map_location="cpu")
    if ref["key"]["initial"]!=paths.DIGEST(future.starts_path(kind,high,background)) or ref["step"]!=fit.STEPS:
        raise ValueError("Mismatched natural comparison")
    zm,control,_=future.reload(ref)
    base=measure(zm,control)
    fit.store._write_json(dest.with_suffix(".json"),dict(key=key,checkpoint=paths.DIGEST(dest),
        baseline_checkpoint=paths.DIGEST(reference),changed=changed,control=base))


def summarize():
    results={}
    draws=np.random.default_rng(5194921).integers(8,size=(20000,8))
    for kind,background in product(future.OBJECTIVES,future.ORIGINALS):
        rows=[]
        for tail in future.FUTURES:
            f=output(kind,background,tail)
            observation=json.loads(f.with_suffix(".json").read_text(encoding="utf8"))
            if observation["checkpoint"]!=paths.DIGEST(f) or observation["key"]["source"]!=paths.DIGEST(__file__):
                raise ValueError("Changed single-batch assessment")
            rows.append(observation)
        measures={}
        for variable in ("current","old","both","sample_both"):
            x=np.array([r["changed"]["after"][variable] for r in rows])
            b=np.array([r["control"]["after"][variable] for r in rows])
            diff=x-b
            measures[variable]=dict(changed=x.tolist(),control=b.tolist(),difference=diff.tolist(),
                average=diff.mean().item(),interval=np.quantile(diff[draws].mean(1),(.025,.975)).tolist(),
                positive=int((diff>0).sum()),negative=int((diff<0).sum()))
        results[f"{kind}/{background}"]=measures
    fit.store._write_json(single.EVIDENCE/"single-tail-results.json",dict(results=results,
                                                            selection=paths.DIGEST(SELECT)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=future.OBJECTIVES)
    p.add_argument("--background",type=int,choices=future.ORIGINALS)
    p.add_argument("--tail",type=int,choices=future.FUTURES)
    p.add_argument("--jobs",type=int,default=7)
    args=p.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.kind and args.background and args.tail:
        run(args.kind,args.background,args.tail)
    else:
        deadline=time.monotonic()+1500
        while not SELECT.is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Waiting for selection")
            time.sleep(2)
        def job(case):
            kind,background,tail=case
            subprocess.run([sys.executable,"-m",__spec__.name,"--kind",kind,"--background",str(background),
                            "--tail",str(tail)],check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(job,product(future.OBJECTIVES,future.ORIGINALS,future.FUTURES)))
        summarize()
