"""Post hoc comparison of effective two-site reads across eight paired re-trainings of 732."""

import json
import numpy as np
import torch

from . import cross_write_replica as sweep, cross_write_ticks as ticks


@torch.inference_mode()
def read_angles(model,head,history_inputs,scene,matched):
    initial=model.start(len(scene))
    pre=[]
    for s in (0,1):
        site=torch.full((len(scene),),s,dtype=torch.long)
        mark=ticks.evaluation.WORLD.senses(initial,room=site^scene.site_flip)
        goal=ticks.evaluation.WORLD.senses(initial,goal=scene.goals)
        zero=ticks.evaluation.WORLD.senses(initial)
        pre.append(torch.cat((mark.expand(2,-1,-1),goal.expand(3,-1,-1),zero.expand(10,-1,-1))))
    values=[]
    for (label,order),tapes in history_inputs.items():
        z,m=head.start(len(scene))
        for i,site in enumerate(order[:5]):
            z,m,_=head.run(z,m,pre[site],None)
            z,m,_=head.run(z,m,tapes[i],None)
            if i+1 not in ticks.POSITIONS:
                continue
            readers=[]
            for s in (0,1):
                signals=head.run(z,m,pre[s],None)[2]
                reader,_=ticks.effective_read(ticks.writes(head,pre[s],signals))
                readers.append(reader/np.linalg.norm(reader,axis=1,keepdims=True))
            values.extend((readers[0]*readers[1]).sum(1)[matched[order[i+1]]])
    return np.asarray(values)


def main():
    torch.set_num_threads(1)
    ev=ticks.evaluation;b=732
    scene,table,_,_=ev.panel(b);shown=ev.visual_map(b,table)
    masks=[(table[:,1]!=table[:,2])&(shown[:,s]!=table[:,1+s]) for s in (0,1)]
    bit=1<<np.arange(10,dtype=np.uint16)
    tapes={}
    with np.load(ev.archive("independent_mixed",b)) as data:
        for t in ev.NEAR:
            for order in ev.ORDERS[:2]:
                tapes[t,order]=[torch.from_numpy(((data["sensors/"+t][ev.PREFIX_INDEX[order[:i+1]]][...,None]&bit)!=0).astype(np.float32))
                                for i in range(5)]
    model,head,_=ev.load("independent_mixed",b)
    parent=read_angles(model,head,tapes,scene,masks)
    with np.load(ticks.raw_path(b)) as raw:
        a=raw["old_reader"];c=raw["other_reader"]
        expected=(a*c).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(c,axis=1))
        np.testing.assert_allclose(parent,expected,atol=3e-6,rtol=0)
    spec,registry=sweep.register()
    dest=sweep.practice.EVIDENCE
    paired=json.loads((dest/"replica-results.json").read_bytes())
    report={}
    for kind in sweep.KINDS:
        scores=paired["results"][paired["primary"]][kind]["values"]
        for i,seed in enumerate(sweep.TAPES):
            model,head,_,sha=sweep.load(seed,kind,spec,registry)
            cos=read_angles(model,head,tapes,scene,masks)
            report[f"{kind}/{seed}"]=dict(checkpoint=sha,matched_rows=len(cos),signed_cos=cos.mean().item(),
                absolute_cos=np.abs(cos).mean().item(),reversal_dual=scores[i])
    sweep.practice.store._write_json(dest/"replica-geometry.json",dict(rows=report,parent_mean_cosine=parent.mean().item(),
        designation="After replication results; all controllers replay the original 732 physical input and action tapes",
        source=ev.DIGEST(__file__)))


if __name__=="__main__":
    main()
