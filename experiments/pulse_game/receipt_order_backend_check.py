"""Measure numerical agreement of the two local CPU runtimes on three identical starting updates."""

import argparse
import sys

import numpy as np
import torch

from . import receipt_order_fit as fit, receipt_order_direction as direction
from . import interleave_revisit_train as store


DIR=fit.DATA/"backend-check"


def run(label):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out={"version":torch.__version__,"python":sys.version.split()[0]}
    for name in ("independent_mixed","endpoint_first"):
        model,head=fit.start(731)
        opt=fit.new_optimizer(head)
        logs,ledger=[],[]
        for step in range(1,4):
            scene,order,draws,turns=fit.world.episodes(731,step,fit.BATCH)
            e,r=(fit.world.starts(731,step,name) if name=="independent_mixed" else direction.times(731,step,name))
            scores,routes=fit.update(model,head,opt,scene,order,draws,e,r,turns)
            logs.append(scores)
            ledger.append(routes)
        out[name+"/ledger"]=torch.stack(ledger).numpy()
        out[name+"/coefficients"]=np.concatenate([p.detach().numpy().ravel() for p in head.parameters() if p.requires_grad])
        out[name+"/metrics"]=np.array(logs)
    store._write_raw(DIR/f"{label}.npz",**out)


def compare():
    with np.load(DIR/"system.npz") as a,np.load(DIR/"project.npz") as b:
        result={"system":[str(a["python"]),str(a["version"])],"project":[str(b["python"]),str(b["version"])]}
        for name in ("independent_mixed","endpoint_first"):
            result[name]=dict(ledger_exact=np.array_equal(a[name+"/ledger"],b[name+"/ledger"]),
                maximum_metric_difference=np.abs(a[name+"/metrics"]-b[name+"/metrics"]).max().item(),
                maximum_coefficient_difference=np.abs(a[name+"/coefficients"]-b[name+"/coefficients"]).max().item(),
                updates=3,birth=731)
    store._write_json(fit.EVIDENCE/"backend-check.json",result)
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("system","project","compare"))
    args=parser.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.mode=="compare":
        compare()
    else:
        run(args.mode)
