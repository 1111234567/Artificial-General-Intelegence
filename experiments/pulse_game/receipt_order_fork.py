"""Independent sign forks after the same actual action, with fixed reward arrival time."""

import argparse
from dataclasses import fields, replace
from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from . import receipt_order_direction as direction, receipt_order_fit as fit, receipt_order_world as world
from . import interleave_revisit_train as store


KINDS = ("parent", *fit.KINDS, *direction.KINDS)
DIR = fit.DATA / "fork"
PLAN = direction.PLAN
TIMES = {"early":(3,7,16), "joint":(7,7,16), "late":(11,7,16),
         "far_early":(2,14,32), "far_late":(26,14,32)}
SIGNS = ((1,1),(1,-1),(-1,1),(-1,-1))  # genuine payoff, displayed valence
MODES = ("natural","value_blind","trace_blind","no_taste","no_endpoint")


def frozen(birth,kind):
    if kind == "parent":
        return fit.parent.load(birth,"sense_guided")
    if kind in direction.KINDS:
        return direction.load_final(birth,kind)
    return fit.load_final(birth,kind)


def path(birth,kind):
    return DIR/f"{kind}-{birth}.npz"


def panel(birth):
    scene,table,_=world.sites.panel()
    _, group=np.unique(table[:,[0,3,4,5]],axis=0,return_inverse=True)
    rng=np.random.default_rng([94724851,birth])
    tape=rng.random((2,6,int(group.max())+1,2),dtype=np.float32)
    return scene,table,torch.from_numpy(tape[:,:,group])


def tiled_state(state,indices):
    return replace(state,**{field.name:getattr(state,field.name)[indices] for field in fields(state)})


def credited_run(head,z,m,physical,mode):
    """Intervene only on the two explicit taste input paths; the original body has its own physical tape."""
    if mode not in ("value_blind","trace_blind"):
        return head.run(z,m,physical,None)[:2]
    sensed=physical
    taste=physical[...,8]-physical[...,9]
    if mode=="trace_blind":
        sensed=physical.clone()
        sensed[...,8:10]=0
    else:
        taste=torch.zeros_like(taste)
    states,z=head.trace(sensed,z)
    key=F.normalize(head.address(states),dim=-1,eps=1e-5)
    action=head.direction(states).squeeze(-1).tanh()
    gate=head.when(torch.cat((states,sensed),-1)).squeeze(-1).sigmoid()*head.inherited.rate.sigmoid()
    event=torch.stack((action,taste),-1)
    value=torch.tanh(F.linear(event,head.inherited.value_in,head.inherited.value_bias))@head.inherited.value_out
    return z,world.stream.compose_writes(m,key,gate,value)


def prep_query(model,state,scene,site,draw):
    ready,q,left,x,_=world.stream.prepare(model,state,scene,site,draw,forced_query=0)
    right=world.sites.body.try_side(model,ready,torch.ones_like(site))
    return q.probability,model.logit(left.final),model.logit(right.final),x


def probe(head,z,m,native,draw):
    q,logit0,logit1,x=native
    _,mem,(keys,_,_)=head.run(z,m,x,None)
    val=(keys[-1]*mem).sum(1)
    p0=(head.inherited.native_gain*logit0+val).sigmoid()
    p1=(head.inherited.native_gain*logit1+val).sigmoid()
    queried=draw[:,0]<q
    door=draw[:,1]<torch.where(queried,p1,p0)
    return torch.column_stack((q,p0,p1,queried,door)).numpy()


def intervention(model,head,st,z,m,scene,place,decision_draw,next_draw,other_draw,prior_count,*,chunk_audit=False):
    _,_,trial,x,_=world.stream.prepare(model,st,scene,place,decision_draw)
    z0,m0,(key,_,_)=head.run(z,m,x,None)
    right=(head.inherited.native_gain*model.logit(trial.final)+(key[-1]*m0).sum(1)).sigmoid()
    actual=(decision_draw[:,1]<right).long()
    # Quartet shares all preceding states, including which door this organism actually chose.
    n=len(scene); indices=torch.arange(n).repeat(4)
    paid,visual=torch.tensor(SIGNS).repeat_interleave(n,dim=0).T
    recent=place[indices]
    door=actual[indices]
    copied=scene.select(indices)
    best=copied.best.clone()
    best.scatter_(1,recent[:,None],torch.where(paid>0,door,1-door)[:,None])
    altered=replace(copied,best=best)
    start=tiled_state(trial.final,indices)
    zt=z0[:,indices]
    mt=m0[indices]
    next_draw=next_draw[indices]
    other_draw=other_draw[indices]
    cells={}
    for timing,(ep,r,window) in TIMES.items():
        diagnostic=prior_count==0 and timing in ("early","late")
        variants=("natural","no_taste","no_endpoint") if diagnostic else ("natural",)
        for variant in variants:
            route,out=world.route_tape(start,altered,recent,door,ep if variant!="no_endpoint" else None,
                                       r if variant!="no_taste" else None,paid!=visual,window=window)
            torch.testing.assert_close(out.paid,paid.float())
            torch.testing.assert_close(altered.goals.gather(1,out.displayed_endpoint[:,None]).squeeze(1),visual.float())
            state=start
            for pulse in route:
                state,_=model.tick(state,pulse)
            native_local=prep_query(model,state,altered,recent,next_draw)
            native_other=prep_query(model,state,altered,1-recent,other_draw)
            modes=("natural","value_blind","trace_blind") if variant=="natural" and diagnostic else (variant,)
            for mode in modes:
                zz,mm=credited_run(head,zt,mt,route,mode)
                local=probe(head,zz,mm,native_local,next_draw)
                other=probe(head,zz,mm,native_other,other_draw)
                if mode=="natural" and chunk_audit and timing=="early":
                    # Re-enact an ordinary native query and real door with independent data flow.
                    _,q,check,xq,_=world.stream.prepare(model,state,altered,recent,next_draw)
                    _,mq,(kq,_,_)=head.run(zz,mm,xq,None)
                    pr=(head.inherited.native_gain*model.logit(check.final)+(kq[-1]*mq).sum(1)).sigmoid()
                    sampled=(next_draw[:,1]<pr).long()
                    np.testing.assert_array_equal(sampled,local[:,4])
                    np.testing.assert_array_equal(q.side,local[:,3])
                    _,real=world.route_tape(check.final,altered,recent,sampled,ep,r,False,window=window)
                    torch.testing.assert_close(real.paid,2*(sampled==best.gather(1,recent[:,None]).squeeze(1)).float()-1)
                info=np.column_stack((door.numpy(),out.room.numpy(),out.displayed_endpoint.numpy(),out.paid.numpy(),local,other))
                cells[f"{timing}/{mode}"]=info.reshape(4,n,-1).transpose(1,0,2)
    return cells


@torch.inference_mode()
def collect(birth,kind):
    torch.set_num_threads(1)
    model,head,sha=frozen(birth,kind)
    scene,table,draws=panel(birth)
    raw={}
    # Fixed B across-site tape groups keep both private maps balanced within every draw.
    for ix in np.array_split(np.arange(len(scene)),4):
        local=scene.select(ix); draw=draws[:,:,ix]
        for first in (0,1):
            other=1-first
            sites=[torch.full((len(ix),),s,dtype=torch.long) for s in (0,1)]
            st=model.start(len(ix));z,m=head.start(len(ix))
            for visit_no,(e,r) in enumerate(((6,6),(0,12),(12,0))):
                st,z,m,*_=world.visit(model,head,st,z,m,local,sites[first],draw[first,visit_no],e,r)
            for prior_count in (0,3):
                if prior_count:
                    for visit_no,(e,r) in enumerate(((6,6),(0,12),(12,0))):
                        st,z,m,*_=world.visit(model,head,st,z,m,local,sites[other],draw[other,visit_no],e,r)
                result=intervention(model,head,st,z,m,local,sites[other],draw[other,prior_count],
                                    draw[other,prior_count+1],draw[first,3],prior_count,
                                    chunk_audit=(ix[0]==0 and first==0))
                for k,arr in result.items():
                    raw.setdefault(f"{first}/{prior_count}/{k}",[]).append(arr)
    collected={k:np.concatenate(parts) for k,parts in raw.items()}
    for first,t in product((0,1),("early","late")):
        for mode,pair in (("no_taste",(0,2)),("no_taste",(1,3)),("no_endpoint",(0,1)),("no_endpoint",(2,3))):
            v=collected[f"{first}/0/{t}/{mode}"][:,:,4:]
            np.testing.assert_allclose(v[:,pair[0]],v[:,pair[1]],rtol=0,atol=3e-6)
    store._write_raw(path(birth,kind),**collected,design=table,draws=draws.numpy(),checkpoint=sha,
                     plan=fit.digest(PLAN),source=fit.digest(__file__))


def prob(v,i):
    q,p0,p1=v[:,:,i:i+3].astype(np.float64).transpose(2,0,1)
    return (1-q)*p0+q*p1


def effects(stay):
    plus_plus,plus_minus,minus_plus,minus_minus=stay.T
    pay=.5*((plus_plus-minus_plus)+(plus_minus-minus_minus))
    visual=.5*((plus_plus-plus_minus)+(minus_plus-minus_minus))
    oppose=.5*(plus_minus+1-minus_plus)
    agree=.5*(plus_plus+1-minus_minus)
    np.testing.assert_allclose(pay-visual,2*oppose-1,atol=1e-12)
    return pay,visual,oppose,agree


def measure(birth,kind):
    bank={}
    with np.load(path(birth,kind)) as z:
        if str(z["checkpoint"])!=frozen(birth,kind)[2] or str(z["source"])!=fit.digest(__file__) or str(z["plan"])!=fit.digest(PLAN):
            raise ValueError("Frozen fork no longer matches code, protocol or model")
        _,table,draw=panel(birth)
        np.testing.assert_array_equal(table,z["design"])
        np.testing.assert_array_equal(draw.numpy(),z["draws"])
        for k in z.files:
            if k.split("/")[0] not in ("0","1"):
                continue
            first,prior_count,t,mode=k.split("/")
            first,prior_count=int(first),int(prior_count)
            v=z[k]
            d=v[:,0,0]
            np.testing.assert_array_equal(v[:,:,0],np.broadcast_to(d[:,None],v.shape[:2]))
            np.testing.assert_array_equal(v[:,:,3],np.broadcast_to(np.array(SIGNS)[:,0],v.shape[:2]))
            for offset,tape in ((4,draw[1-first,prior_count+1]),(9,draw[first,3])):
                q,p0,p1=v[:,:,offset:offset+3].transpose(2,0,1)
                query=tape[:,0,None].numpy()<q
                chosen=tape[:,1,None].numpy()<np.where(query,p1,p0)
                np.testing.assert_array_equal(v[:,:,offset+3],query)
                np.testing.assert_array_equal(v[:,:,offset+4],chosen)
            local=prob(v,4);other=prob(v,9)
            stay=np.where(d[:,None],local,1-local)
            other_correct=np.where(table[:,first+1,None],other,1-other)
            pay,visual,oppose,agree=effects(stay)
            sampled=effects((v[:,:,8]==d[:,None]).astype(float))[2]
            collateral=.5*(abs(other[:,0]-other[:,2])+abs(other[:,1]-other[:,3]))
            score=dict(pay=pay,visual=visual,discordant=oppose,concordant=agree,
                       actual_discordant=sampled,other_correct=other_correct,other_pay_shift=collateral)
            for name,vals in score.items():
                bank.setdefault(f"{prior_count}/{t}/{mode}/{name}",[]).append(float(vals.mean()))
    vals={k:float(np.mean(v)) for k,v in bank.items()}
    for prior_count in (0,3):
        for mode in (MODES if not prior_count else ("natural",)):
            for m in ("pay","visual","discordant","concordant","actual_discordant","other_correct","other_pay_shift"):
                left,right=[vals[f"{prior_count}/{t}/{mode}/{m}"] for t in ("early","late")]
                vals[f"{prior_count}/near/{mode}/{m}"]=(left+right)/2
    return vals


def summarize():
    bank,hashes={},{}
    for k in KINDS:
        rows=[measure(b,k) for b in fit.BIRTHS]
        for name in rows[0]:
            bank[k+"/"+name]=[r[name] for r in rows]
        for b in fit.BIRTHS:
            hashes[path(b,k).name]=fit.digest(path(b,k))
    for a,b in (("independent_mixed","together_true"),("independent_mixed","parent"),
                ("independent_mixed_guided","independent_mixed"),("endpoint_first","taste_first")):
        for time in ("early","late","near","far_early","far_late"):
            for mm in ("pay","visual","discordant","other_correct"):
                suffix=f"/0/{time}/natural/{mm}"
                bank[a+"-"+b+suffix]=(np.array(bank[a+suffix])-bank[b+suffix]).tolist()
    for k in KINDS:
        for m in MODES[1:]:
            key=k+"/0/near/"
            bank[key+"natural-"+m+"/discordant"]=(np.array(bank[key+"natural/discordant"])-bank[key+m+"/discordant"]).tolist()
    idx=np.random.default_rng(94724903).integers(6,size=(20000,6))
    summary={k:[np.mean(v).item(),*np.quantile(np.asarray(v)[idx].mean(1),(.025,.975)).tolist()] for k,v in bank.items()}
    store._write_json(fit.EVIDENCE/"fork-results.json",dict(summary=summary,by_birth=bank,archives=hashes,
        columns=["input_door","room","displayed_endpoint","real_return","local_query_right","local_p0","local_p1",
                 "local_query","local_door","old_query_right","old_p0","old_p1","old_query","old_door"],sign_order=SIGNS))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=KINDS)
    parser.add_argument("--birth",type=int,choices=fit.BIRTHS)
    args=parser.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.birth and args.kind:
        collect(args.birth,args.kind)
    else:
        summarize()
