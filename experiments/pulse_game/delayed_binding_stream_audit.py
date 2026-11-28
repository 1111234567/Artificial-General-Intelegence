"""Replay the first two actual updates of each stream fit and verify shared starts and traces."""

import numpy as np
import torch

from . import delayed_binding_stream_fit as fit, delayed_binding_stream as game
from . import interleave_revisit_train as store


def verify(birth, kind):
    checkpoint=torch.load(fit.path(birth,kind),weights_only=True,map_location="cpu")
    body,head=fit.start(birth,kind)
    trainable=[p for p in head.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(trainable,lr=fit.LR)
    initial=[]
    errors=[]
    for step in (1,2):
        scene,sequence,draws,lags=game.episodes(birth,step,fit.BATCH)
        state=body.start(fit.BATCH)
        z,m=head.start(fit.BATCH)
        actions,pay,logp,lessons=[],[],[],[]
        for site,tape,lag in zip(sequence,draws,lags,strict=True):
            state,z,m,r,lp,_,aux,_=game.visit(body,head,state,z,m,scene,site,tape,lag,
                                              exploration=fit.EXPLORATION,teach=kind.endswith("guided"))
            actions.append(torch.column_stack((site,r.door,r.room,r.endpoint,r.paid)).to(torch.int8))
            pay.append(r.paid)
            logp.append(lp)
            if aux is not None:
                lessons.append(aux)
        receipts=torch.stack(actions)
        torch.testing.assert_close(receipts,checkpoint["ledger"][step-1],atol=0,rtol=0)
        if step==1:
            initial=receipts.clone()
        # Use each round's remaining real bills directly to reconstruct the policy objective.
        rewards=torch.stack(pay)
        future=torch.stack([rewards[i:].sum(0) for i in range(len(pay))])
        advantage=(future-future.mean(1,keepdim=True))*(fit.BATCH/(fit.BATCH-1))
        policy=-(torch.stack(logp)*advantage).mean()
        loss=policy+(torch.stack(lessons).mean() if lessons else 0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(trainable,2.,error_if_nonfinite=True)
        optimizer.step()
        measured=np.array([rewards.mean().item(),policy.item(),loss.item(),norm.item()])
        ref=checkpoint["log"][step-1]
        np.testing.assert_allclose(measured,ref,rtol=1e-6,atol=1e-7)
        errors.append(float(abs(measured-ref).max()))
    return initial,dict(max_error=max(errors),matched_receipts=2*fit.BATCH*6,
                        checkpoint=game.sites.previous.digest(fit.path(birth,kind)))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records={}
    for b in fit.BIRTHS:
        initial={}
        for k in game.KINDS:
            initial[k],records[f"{k}/{b}"]=verify(b,k)
        for k in ("sense","body"):
            torch.testing.assert_close(initial[k],initial[k+"_guided"],atol=0,rtol=0)
    store._write_json(game.EVIDENCE/"stream-replay.json",dict(cases=records,
                      source=game.sites.previous.digest(__file__),updates_per_case=2))


if __name__=="__main__":
    main()
