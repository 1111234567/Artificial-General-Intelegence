"""Audit the sampled route, selection and provenance of every isolated training-batch replacement."""

from itertools import product
import json

import numpy as np
import torch

from . import learning_fork_single as single, learning_fork_swap as swap


def first_different(actions, baseline):
    changed = [i for i,(row,ref) in enumerate(zip(actions,baseline,strict=True))
               if not torch.equal(row,ref)]
    return None if not changed else changed[0]


def run():
    torch.set_num_threads(1)
    summary = {}
    for kind,prefix,bg in product(single.future.OBJECTIVES,single.future.ORIGINALS,single.future.ORIGINALS):
        w,_=single.future.window(kind)
        start,last=w["lo"],w["hi"]
        alternate=next(t for t in single.future.ORIGINALS if t!=bg)
        ref=torch.load(single.case_path(kind,prefix,bg,0),weights_only=True,map_location="cpu")
        rows={}
        for step in (0,*range(start,last+1)):
            file=single.case_path(kind,prefix,bg,step)
            ck=torch.load(file,weights_only=True,map_location="cpu")
            json_file=json.loads(file.with_suffix(".json").read_text(encoding="utf8"))
            if json_file["checkpoint"]!=single.paths.DIGEST(file) or ck["key"]!=json_file["key"]:
                raise ValueError(f"Changed single-step artifact at {file}")
            if len(ck["ledger"])!=15 or len(ck["logs"])!=15 or ck["step"]!=last:
                raise ValueError("Wrong update budget")
            downstream=[]
            for i,receipt in enumerate(ck["ledger"]):
                absolute=start+i
                tape=alternate if absolute==step else bg
                swap.check_training_route(tape,absolute,receipt)
                if step and absolute>step:
                    downstream.append((receipt[:,:,1]!=ref["ledger"][i][:,:,1]).float().mean().item())
            changed=first_different(ck["ledger"],ref["ledger"])
            if changed!=(step-start if step else None):
                raise ValueError("Unexpected first map/receipt divergence")
            if step:
                single.paths.assert_exact(ck["logs"][:step-start],ref["logs"][:step-start],"pre-substitution scores")
            rows[str(step)]=dict(checkpoint=json_file["checkpoint"],audited_physical_visits=15*single.fit.BATCH*6,
                first_difference=None if changed is None else start+changed,
                subsequent_same_tape_door_difference=None if not downstream else float(np.mean(downstream)))
        summary[f"{kind}/{prefix}/{bg}"]=rows
    single.fit.store._write_json(single.EVIDENCE/"single-audit.json",dict(cases=summary,source=single.paths.DIGEST(__file__)))


if __name__=="__main__":
    run()
