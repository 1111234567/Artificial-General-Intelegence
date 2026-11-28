"""Paired frozen on-policy feedback delays including unannounced local rule reversals."""

import argparse
from dataclasses import replace
from itertools import product

import numpy as np
import torch

from . import delayed_binding_stream as game, delayed_binding_stream_fit as fit
from . import running_start_site_order as order_bank, interleave_revisit_train as store


DIR = game.DATA / "stream-eval"
PLAN = game.EVIDENCE / "stream-eval-plan.md"
KINDS = ("carried", *game.KINDS)
SHORT = tuple(tuple(int(letter=="B") for letter in word) for word in ("ABABAB","BABABA","AABBAB","BBAABA"))
CELLS = {"mixed":"natural","zero":"natural","long":"natural","hidden":"hidden","off":"off","erase":"erase"}
COUNTS = (0,1,2,4)


def path(kind,birth):
    return DIR/f"{kind}-{birth}.npz"


def load(kind,birth):
    return game.old.load(birth,"plastic") if kind=="carried" else fit.load(birth,kind)


def panel(birth):
    scene,table,_=game.sites.panel()
    _,group=np.unique(table[:,[0,3,4,5]],axis=0,return_inverse=True)
    rng=np.random.default_rng([94713901,birth])
    tape=torch.from_numpy(rng.random((2,9,int(group.max())+1,2),dtype=np.float32)[:,:,group])
    timing=np.array([[rng.permutation(game.LAGS) for _ in range(9)] for _ in range(2)])
    return scene,table,tape,timing


def word(sequence):
    return "".join("AB"[s] for s in sequence)


def actual_step(kind,model,head,state,z,m,scene,site,tape,extra,mode):
    if kind!="carried":
        final,z,m,receipt,lp,exact,_,diag=game.visit(model,head,state,z,m,scene,site,tape,extra,
                                                    mode=mode,integrate=True)
        right=torch.where(receipt.door.bool(),lp.exp(),-lp.expm1())
    else:
        ready,query,trial,x,_=game.prepare(model,state,scene,site,tape)
        key=head.key(x[0,:,game.sites.world.ROOM_PORTS])
        value=(key*m).sum(1)
        right=(head.native_gain*model.logit(trial.final)+value).sigmoid()
        choice=(tape[:,1]<right).long()
        alternate=game.sites.body.try_side(model,ready,1-query.side)
        other=(head.native_gain*model.logit(alternate.final)+value).sigmoid()
        weight=torch.where(query.side.bool(),query.probability,1-query.probability)
        exact=weight*right+(1-weight)*other
        final,_,_,receipt=game.route(model,trial.final,scene,site,choice,extra,mode=="hidden")
        taste=receipt.paid if mode!="hidden" else torch.zeros_like(receipt.paid)
        m=head.write(m,key,choice,taste,off=mode=="off")
        diag=right.new_zeros((len(right),5))
    theoretical=scene.best.gather(1,site[:,None]).squeeze(1)
    torch.testing.assert_close(receipt.paid,2*(receipt.door==theoretical).float()-1)
    torch.testing.assert_close(receipt.room,receipt.door^scene.room_flip)
    torch.testing.assert_close(receipt.paid,scene.goals.gather(1,receipt.endpoint[:,None]).squeeze(1))
    # Sampling took place upstream; log-probability conversion may round one float ULP.
    mismatch=(receipt.door.bool()!=(tape[:,1]<right)) & ((tape[:,1]-right).abs()>2e-7)
    if mismatch.any():
        raise AssertionError("Actual door contradicts the frozen motor draw")
    row=torch.column_stack((exact,right,receipt.door,receipt.room,receipt.endpoint,receipt.paid,diag))
    return final,z,m,row.numpy()


@torch.inference_mode()
def collect(kind,birth):
    torch.set_num_threads(1)
    model,head,sha=load(kind,birth)
    full,table,draws,timing=panel(birth)
    chunks={}
    def save(key,ix,values):
        if key not in chunks:
            chunks[key]=np.empty((len(table),values.shape[1]),dtype=values.dtype)
        chunks[key][ix]=values
    for j in range(4):
        ix=np.flatnonzero(table[:,-1]==j)
        scene=full.select(ix)
        tape=draws[:,:,ix]
        n=len(ix)
        identities=[torch.full((n,),s,dtype=torch.long) for s in (0,1)]
        def initial():
            return model.start(n),torch.zeros((1,n,game.WIDTH)),torch.zeros((n,2))
        for cell,mode in CELLS.items():
            if cell=="erase" and kind=="carried":
                continue
            orders=order_bank.ORDERS if cell=="mixed" else SHORT
            prefixes={seq[:r] for seq in orders for r in range(1,7)}
            def walk(past,state,z,m):
                for s,site in enumerate(identities):
                    seq=past+(s,)
                    if seq not in prefixes:
                        continue
                    seen=past.count(s)
                    lag={"zero":0,"long":48}.get(cell,int(timing[s,seen,j]))
                    after,z2,m2,row=actual_step(kind,model,head,state,z,m,scene,site,tape[s,seen],lag,mode)
                    save(f"{cell}/{word(seq)}",ix,row)
                    walk(seq,after,z2,m2)
            walk((),*initial())
        for first in (0,1):
            recent=1-first
            st,z,m=initial()
            for s in (first,recent):
                for r in range(3):
                    st,z,m,_=actual_step(kind,model,head,st,z,m,scene,identities[s],tape[s,r],timing[s,r,j],"natural")
            for flip in (0,1):
                best=scene.best.clone()
                best[:,recent]^=flip
                changed=replace(scene,best=best)
                state,trace,mem=st,z,m
                for r in range(5):
                    after,z2,m2,row=actual_step(kind,model,head,state,trace,mem,changed,identities[recent],
                                                tape[recent,r+3],timing[recent,r+3,j],"natural")
                    if r in COUNTS:
                        label=f"flip/{first}/{flip}/{r}"
                        save(label+"/recent",ix,row)
                        old=actual_step(kind,model,head,state,trace,mem,changed,identities[first],tape[first,3],
                                        timing[first,3,j],"natural")[-1]
                        save(label+"/early",ix,old)
                    state,trace,mem=after,z2,m2
    for seq in {seq[:r] for seq in SHORT for r in range(1,7)}:
        s=seq[-1]
        for cell in ("hidden","mixed") if seq.count(s)==1 else ("hidden",):
            grid=chunks[f"{cell}/{word(seq)}"][:,:3].reshape(6,2,2,2,2,4,3)
            np.testing.assert_allclose(np.take(grid,0,axis=1+s),np.take(grid,1,axis=1+s),rtol=0,atol=4e-6)
    for s,tag in product((0,1),("recent","early")):
        np.testing.assert_array_equal(chunks[f"flip/{s}/0/0/{tag}"][:,:3],chunks[f"flip/{s}/1/0/{tag}"][:,:3])
    digest=game.sites.previous.digest
    store._write_raw(path(kind,birth),**chunks,design=table,draws=draws.numpy(),timing=timing,checkpoint=sha,
                     protocol=digest(PLAN),source=digest(__file__))


def measure(kind,birth):
    measured={}
    def add(key,v):
        measured.setdefault(key,[]).append(float(np.asarray(v).mean()))
    with np.load(path(kind,birth)) as z:
        assert str(z["checkpoint"])==load(kind,birth)[2]
        assert str(z["protocol"])==game.sites.previous.digest(PLAN) and str(z["source"])==game.sites.previous.digest(__file__)
        _,table,tape,timing=panel(birth)
        for key,array in (("design",table),("draws",tape),("timing",timing)):
            np.testing.assert_array_equal(z[key],array)
        best=table[:,1:3]
        conflict=best[:,0]!=best[:,1]
        for label,cell,orders in [("full","mixed",order_bank.ORDERS)]+[(k,k,SHORT) for k in CELLS]:
            if kind=="carried" and cell=="erase":
                continue
            for order in orders:
                for i,s in enumerate(order):
                    seen=order[:i].count(s)
                    info=z[f"{cell}/{word(order[:i+1])}"]
                    p=info[:,0]
                    hit=np.where(best[:,s],p,1-p)
                    sample=(info[:,5]+1)/2
                    np.testing.assert_array_equal(sample,info[:,2]==best[:,s])
                    if seen==0:
                        add(label+"/unseen",hit)
                    if seen and order[i-1]!=s:
                        add(label+"/conflict",hit[conflict])
                        add(label+"/sample",sample[conflict])
                        add(label+"/agree",hit[~conflict])
                    if kind!="carried":
                        for j,k in enumerate(("read_key","write_key","action_sign","idle_gate","paid_gate")):
                            add(label+"/"+k,info[:,6+j])
        for first,flip,r,which in product((0,1),(0,1),COUNTS,("recent","early")):
            s=first if which=="early" else 1-first
            row=z[f"flip/{first}/{flip}/{r}/{which}"]
            truth=best[:,s] ^ (flip if which=="recent" else 0)
            add(f"switch/{flip}/{r}/{which}",np.where(truth,row[:,0],1-row[:,0]))
    return {k:np.mean(v).item() for k,v in measured.items()}


def summarize():
    bank,hashes={},{}
    for k in KINDS:
        rows=[measure(k,b) for b in fit.BIRTHS]
        for key in rows[0]:
            bank[k+"/"+key]=[r[key] for r in rows]
        for b in fit.BIRTHS:
            hashes[path(k,b).name]=game.sites.previous.digest(path(k,b))
    for a,b in (("sense_guided","sense"),("body_guided","body"),("sense_guided","body_guided"),
                ("sense","body"),("sense_guided","carried"),("body_guided","carried")):
        for metric in ("full/conflict","zero/conflict","long/conflict","switch/1/1/recent","switch/1/1/early"):
            bank[f"{a}-{b}/{metric}"]=(np.array(bank[f"{a}/{metric}"])-bank[f"{b}/{metric}"]).tolist()
    for k in game.KINDS:
        for cell in ("hidden","off","erase","long","zero"):
            bank[f"{k}/mixed-{cell}/conflict"]=(np.array(bank[f"{k}/mixed/conflict"])-bank[f"{k}/{cell}/conflict"]).tolist()
    idx=np.random.default_rng(94713613).integers(6,size=(20000,6))
    summary={k:[np.mean(v).item(),*np.quantile(np.array(v)[idx].mean(1),(.025,.975)).tolist()] for k,v in bank.items()}
    store._write_json(game.EVIDENCE/"stream-results.json",dict(summary=summary,by_birth=bank,archives=hashes,
           columns=["integrated_right","sampled_query_conditional_right","door","room","endpoint","pay",
                    "read_key_dot","receipt_key_dot","receipt_action_hit","other_gate","receipt_gate"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=KINDS)
    p.add_argument("--birth",type=int,choices=fit.BIRTHS)
    args=p.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.kind and args.birth:
        collect(args.kind,args.birth)
    else:
        summarize()
