"""How much fast-coefficient movement really happened before and during the physical receipt?"""

import numpy as np
import torch

from . import delayed_binding_stream_eval as ev, delayed_binding_stream as game
from . import interleave_revisit_train as store


def replay(head, z, m, x, h):
    z, target, signals = head.run(z, m, x, h)
    keys, action, gate = signals
    taste=x[...,8]-x[...,9]
    movement=[]
    for key, direction, taste_tick, gate_logit in zip(keys,action,taste,gate,strict=True):
        event=torch.stack((direction,taste_tick),1)
        value=torch.tanh(torch.nn.functional.linear(event,head.inherited.value_in,head.inherited.value_bias)) @ head.inherited.value_out
        delta=(head.inherited.rate.sigmoid()*gate_logit.sigmoid()*(value-(key*m).sum(1)))[:,None]*key
        m=m+delta
        movement.append(delta.norm(dim=1))
    torch.testing.assert_close(m,target,atol=1.2e-4,rtol=3e-5)
    return z,target,keys[-1],torch.stack(movement),gate.sigmoid()


@torch.inference_mode()
def measure(birth,kind):
    model,head,sha=ev.load(kind,birth)
    scene,table,tape,delays=ev.panel(birth)
    phase_sums={}
    for group in range(4):
        ix=np.flatnonzero(table[:,-1]==group)
        local=scene.select(ix)
        for order in ev.SHORT:
            state=model.start(len(ix))
            z,m=head.start(len(ix))
            nseen=[0,0]
            for s in order:
                site=torch.full((len(ix),),s,dtype=torch.long)
                lag=delays[s,nseen[s],group]
                draws=tape[s,nseen[s],ix]
                _,query,trial,x,h=game.prepare(model,state,local,site,draws)
                z,m,key,pre,pre_gate=replay(head,z,m,x,h)
                p=(head.inherited.native_gain*model.logit(trial.final)+(key*m).sum(1)).sigmoid()
                door=(draws[:,1]<p).long()
                state,x,h,receipt=game.route(model,trial.final,local,site,door,lag,False)
                z,m,_,post,post_gate=replay(head,z,m,x,h)
                assert torch.equal(receipt.door,door)
                for name,cost,gate in (("until_choice",pre,pre_gate),("walk",post[:6],post_gate[:6]),
                                       ("extra_wait",post[6:-2],post_gate[6:-2]),
                                       ("receipt",post[-2:],post_gate[-2:])):
                    row=phase_sums.setdefault(name,np.zeros(3))
                    row+=np.array([cost.double().sum().item(),gate.double().sum().item(),cost.numel()])
                nseen[s]+=1
    total=sum(v[0] for v in phase_sums.values())
    return dict(checkpoint=sha,phase={k:dict(total_change=v[0],fraction=v[0]/max(total,1e-20),
           mean_gate=v[1]/v[2],sample_ticks=int(v[2])) for k,v in phase_sums.items()})


def main():
    torch.set_num_threads(1)
    rows={f"{kind}/{birth}":measure(birth,kind) for kind in game.KINDS for birth in ev.fit.BIRTHS}
    ix=np.random.default_rng(94713623).integers(6,size=(20000,6))
    summary={}
    for kind in game.KINDS:
        for phase in ("until_choice","walk","extra_wait","receipt"):
            vals=np.array([rows[f"{kind}/{b}"]["phase"][phase]["fraction"] for b in ev.fit.BIRTHS])
            summary[kind+"/"+phase]=[vals.mean().item(),*np.quantile(vals[ix].mean(1),(.025,.975)).tolist()]
    store._write_json(game.EVIDENCE/"stream-usage.json",dict(rows=rows,summary=summary,code=game.sites.previous.digest(__file__),
                     definition="sum of Euclidean per-tick changes to the two online coefficients, normalized within birth"))


if __name__=="__main__":
    main()
