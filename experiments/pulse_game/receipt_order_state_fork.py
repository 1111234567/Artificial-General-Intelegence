"""After a real interfering visit, restore the previous trace or two motor coefficients separately."""

from itertools import product
import json

import numpy as np
import torch

from . import receipt_order_eval as evaluation
from . import receipt_order_fork as fork


@torch.inference_mode()
def audit(birth):
    model,head,sha=evaluation.load("independent_mixed",birth)
    scene,table,draws,timing=evaluation.panel(birth)
    shown=torch.from_numpy(evaluation.visual_map(birth,table))
    best=table[:,1:3]
    totals={}
    with np.load(evaluation.archive("independent_mixed",birth)) as z:
        assert str(z["checkpoint"])==sha
        for label in evaluation.NEAR:
            window,starts=timing[label]
            for order in evaluation.ORDERS[:2]:
                target=order[1]
                sites=[torch.full((len(scene),),s,dtype=torch.long) for s in (0,1)]
                matched=(best[:,0]!=best[:,1]) & (shown[:,target].numpy()!=best[:,target])
                source=(model.start(len(scene)),*head.start(len(scene)))
                history=[source]
                for i,s in enumerate(order):
                    j=order[:i].count(s)
                    st,tr,mem,rows,_=evaluation.actual_visit(model,head,*source,scene,sites[s],draws[s,j],
                                                             shown,starts[s,j],window,False)
                    np.testing.assert_array_equal(rows,z[f"routes/{label}"][evaluation.PREFIX_INDEX[order[:i+1]]])
                    source=st,tr,mem
                    history.append(source)
                for i in (3,5):
                    old,live=history[i-1],history[i]
                    draw=draws[target,order[:i].count(target)]
                    sources=(old,live)
                    native=[fork.prep_query(model,state[0],scene,sites[target],draw) for state in sources]
                    for body,trace,memory in product((0,1),repeat=3):
                        observation=fork.probe(head,sources[trace][1],sources[memory][2],native[body],draw)
                        q,p0,p1=observation[:,:3].astype(float).T
                        right=(1-q)*p0+q*p1
                        hit=np.where(best[:,target],right,1-right)
                        key=f"body{body}_trace{trace}_memory{memory}"
                        totals.setdefault(key,[]).extend(hit[matched].tolist())
    return dict(checkpoint=sha,rows=len(next(iter(totals.values()))),mean={k:np.mean(v).item() for k,v in totals.items()})


if __name__=="__main__":
    torch.set_num_threads(1)
    rows={str(b):audit(b) for b in (732,731)}
    blank=evaluation.EVIDENCE/"eval-blank-replay.json"
    comparison=json.loads(blank.read_text(encoding="utf8"))["by_birth"]
    for b,case in rows.items():
        base=comparison[b]["strata"]["all"]
        np.testing.assert_allclose(case["mean"]["body0_trace0_memory0"],base["factual_immediate_expected"],atol=2e-6)
        np.testing.assert_allclose(case["mean"]["body1_trace1_memory1"],base["factual_switch_expected"],atol=2e-6)
    evaluation.store._write_json(evaluation.EVIDENCE/"state-fork.json",dict(status="exploratory, 732 with 731 as comparison",
        keys="0=immediately after prior local receipt, 1=after one actual other-site visit",
        source=fork.fit.digest(__file__),by_birth=rows))
