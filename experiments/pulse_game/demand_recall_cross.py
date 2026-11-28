"""Cross a neutral-history neural query with a different life's fast weights, fixing the recipient."""

import argparse
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from . import demand_recall_fit as fit, demand_recall_model as recall, double_visit_world as world
from . import interleave_revisit_train as storage


DATA=fit.FIT_ROOT/"cross"
PLAN=fit.EVIDENCE/"query-plan.md"
SEEDS=(30157301,30157907)


def swap_members(x):
    return x.reshape(-1,2,*x.shape[1:]).flip(1).reshape_as(x)


def door_of(e,room):
    return (e.door_rooms[:,0]!=room).long()


def key_episode(e,mirrored):
    both=e.observed_endpoints[:,1,None].expand(-1,2).clone()
    result=replace(e,observed_endpoints=both)
    if mirrored:
        result=replace(result,door_rooms=e.door_rooms.flip(1),visit_order=1-e.visit_order)
    return result


def keys(model,e):
    assert torch.all(e.inspected_rooms[:,0]!=e.inspected_rooms[:,1])
    data={}
    for label,mirrored in (("ownside",False),("mirrored",True)):
        ref=key_episode(e,mirrored)
        truth=world.oracle(ref)
        assert torch.all(truth.payoffs==0)
        prepared=world.prepare(model,ref)
        result=[]
        for i in (0,1):
            query=door_of(ref,e.inspected_rooms[:,i])
            roll=recall.try_side(model,prepared,query)
            assert torch.equal(roll.read.address,swap_members(roll.read.address))
            result.append(roll.read.address)
        data[label]=result
    return data


def currents(model,weights,questions,gate):
    answers=[]
    for key in questions:
        readings=[]
        for matrix in weights:
            value=torch.bmm(matrix,key.unsqueeze(2)).squeeze(2)
            readings.append(F.linear(value,model.recall_output)*gate)
        answers.append(torch.stack(readings))
    natural=torch.stack(answers)
    difference=(natural[:,0]-natural[:,1])/2
    centers=(natural[:,0]+natural[:,1])/2
    magnitude=difference.double().norm(dim=-1,keepdim=True)
    shared=magnitude.min(0).values
    shrunk=(difference.double()*(shared/magnitude.clamp_min(1e-20))).to(difference)
    matched=torch.stack((centers+shrunk,centers-shrunk),1)
    error=((matched[0,0]-matched[0,1]).norm(dim=-1)-(matched[1,0]-matched[1,1]).norm(dim=-1)).abs()
    if error.max()>3e-5:raise ValueError("Unmatched read-current doses")
    return natural,matched,error


def after_current(model,tr,current):
    """Run only the suffix from the already observed, unchanged full recipient state."""
    state=tr.states[recall.READ_TICK-2]
    back=tr.returns[recall.READ_TICK-1]
    zero=world.senses(state)
    state,_=model.tick(state,zero,feedback_override=back+current)
    forecast=None;endpoints=None
    for t in range(recall.READ_TICK+1,world.TRIAL_TICKS+1):
        state,_=model.tick(state,zero)
        if t==world.FORECAST_TICK:
            forecast=state.h[:,world.READOUT]
            endpoints=(world.ENDPOINT_GAIN*state.h[:,world.ENDPOINT_READOUT]).softmax(1)
    return state,forecast,endpoints


def score(model,tr,e,query,current,uniforms):
    state,forecast,endpoint=after_current(model,tr,current)
    rows=torch.arange(len(e))
    endpoint_mean=(endpoint*e.goals).sum(1)
    motor=(model.logit(state)*(2*query-1)).sigmoid()
    values={"value":forecast,"endpoint_value":endpoint_mean,"motor":motor}
    for seed,draw in zip(SEEDS,uniforms,strict=True):
        decision=world.select(model,state,draw,0.)
        walked=world.settle(model,state,e,decision)
        assert torch.equal(walked.paid,world.oracle(e).payoffs[rows,decision.side])
        values[f"tested_{seed}"]=(decision.side==query).float()
        values[f"paid_{seed}"]=walked.paid
    return values


def interaction(cells,metric):
    return ((cells[0][0][metric]-cells[0][1][metric])-(cells[1][0][metric]-cells[1][1][metric]))/2


@torch.no_grad()
def collect(birth,kind):
    torch.set_num_threads(1);model,_,model_sha=fit.load_final(birth,kind)
    scene,_,_=world.panel()
    pairs=world.first_observation_pairs(scene)
    pairs=pairs[world.heldout_map(scene)[pairs[:,0]]]
    assert len(pairs)==144
    real=scene[pairs.flatten()]
    tapes=[torch.from_numpy(np.repeat(np.random.default_rng(seed).random(len(pairs),dtype=np.float32),2)) for seed in SEEDS]
    data={}
    for start in range(0,len(real),96):
        sl=slice(start,start+96);e=real[sl];q=door_of(e,e.inspected_rooms[:,0]);u=[a[sl] for a in tapes]
        gains=world.oracle(e).payoffs.gather(1,q[:,None]).flatten()
        assert torch.all(gains[::2]==1) and torch.all(gains[1::2]==-1)
        history,events=world.history(model,e,return_receipts=True)
        end_first=2*world.VISIT_TICKS+world.INSPECTION_TICKS
        for tick in range(end_first,world.HISTORY_TICKS):
            assert torch.equal(events.inputs[tick],swap_members(events.inputs[tick]))
        prepared=world.prepare(model,e,shared=history)
        native=recall.try_side(model,prepared,q)
        own,check,_=after_current(model,native,native.read.current)
        for name in ("h","trace","fast","candidate"):
            torch.testing.assert_close(getattr(own,name),getattr(native.final,name),atol=0,rtol=0)
        torch.testing.assert_close(check,native.forecast,atol=0,rtol=0)
        group={"query":q,"law":gains}
        # Use the matrix saved by the actual path, even in the static control.
        sources={"read_time":native.read.matrix,
                 "pre_goal":history.fast[:,:20,:20] if kind=="active" else native.read.matrix}
        qs=keys(model,e)
        for label,addresses in qs.items():
            group[label+"/key_cosine"]=F.cosine_similarity(*addresses,dim=1)
            for time,source in sources.items():
                weights=[source[i::2].repeat_interleave(2,dim=0) for i in (0,1)]
                natural,matched,error=currents(model,weights,addresses,native.read.gate)
                pref=f"{label}/{time}"
                group[pref+"/dose_error"]=error
                for mode,values in (("natural",natural),("matched",matched)):
                    cells=[[score(model,native,e,q,values[key,spot],u) for spot in (0,1)] for key in (0,1)]
                    for metric in cells[0][0]:
                        for key in (0,1):
                            for spot in (0,1):
                                group[f"{pref}/{mode}/{metric}/{key}{spot}"]=cells[key][spot][metric]
                        group[f"{pref}/{mode}/{metric}/interaction"]=interaction(cells,metric)
                    if kind=="static" and not torch.equal(values[:,0],values[:,1]):
                        raise AssertionError("Independent static body acquired a historical matrix")
        for k,value in group.items():data.setdefault(k,[]).append(value.numpy())
    storage._write_raw(DATA/f"{kind}-{birth}.npz",**{k:np.concatenate(v) for k,v in data.items()},
                       pairs=pairs.numpy(),plan=fit.digest(PLAN),source=fit.digest(__file__),body=model_sha)


def summarize():
    results={};hashes={};max_error=0
    rng=np.random.default_rng(4518327)
    bootstrap=rng.multinomial(6,np.ones(6)/6,8192)/6
    for kind in ("active","static"):
        rates={}
        for birth in fit.BIRTHS:
            path=DATA/f"{kind}-{birth}.npz";hashes[path.name]=fit.digest(path)
            with np.load(path,allow_pickle=False) as z:
                assert str(z["source"])==fit.digest(__file__) and str(z["body"])==fit.digest(fit.destination(birth,kind))
                for name in z.files:
                    if name.endswith("/dose_error"):max_error=max(max_error,float(z[name].max()))
                    if not name.endswith("/interaction") and not name.endswith("/key_cosine"):continue
                    if name.endswith("/interaction"):
                        base=name.removesuffix("/interaction")
                        raw=((z[base+"/00"]-z[base+"/01"])-(z[base+"/10"]-z[base+"/11"]))/2
                        np.testing.assert_array_equal(raw,z[name])
                        if kind=="static":np.testing.assert_array_equal(raw,0)
                    rates.setdefault(name,[]).append(float(z[name].mean()))
        for key,vals in rates.items():
            vals=np.asarray(vals,dtype=float)
            results[kind+"/"+key]=dict(mean=float(vals.mean()),by_birth=vals.tolist(),
                ci95=np.quantile(bootstrap@vals,[.025,.975]).tolist())
    storage._write_json(fit.EVIDENCE/"query-results.json",dict(results=results,seeds=SEEDS,finite_pairs_per_birth=144,
                        births=fit.BIRTHS,max_current_matching_error=max_error,raw_sha256=hashes,plan=fit.digest(PLAN),
                        note="Four donor combinations enter one unchanged receiving state; a separate static source "
                             "is invariant to the two histories. Normal trials use endogenous addresses."))
    for label in ("ownside","mirrored"):
        for time in ("read_time","pre_goal"):
            print(label,time,[(m,round(results[f"active/{label}/{time}/natural/{m}/interaction"]["mean"],5))
                              for m in ("value","motor",f"tested_{SEEDS[0]}")])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--birth",type=int);p.add_argument("--kind",choices=("active","static"))
    a=p.parse_args()
    if a.birth:collect(a.birth,a.kind)
    else:summarize()
