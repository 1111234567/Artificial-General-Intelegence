"""Geometry of two affine effective memory reads after the intervening visit."""

import json

import numpy as np

from . import cross_write_practice as study, interleave_revisit_train as store


PLAN=study.EVIDENCE/"geometry-plan.md"


def success(logits, q, sign, shift):
    signed=sign[:,None]*logits + shift[:,None]
    sigmoid=np.exp(-np.logaddexp(0.,-signed))
    return (1-q)*sigmoid[:,0]+q*sigmoid[:,1]


def threshold(logits,q,sign,rate):
    # When both query branches reach the threshold their mixture does as well.
    target=np.log(rate/(1-rate)); x=sign[:,None]*logits
    lo=target-x.max(1)-1; hi=target-x.min(1)+1
    for _ in range(48):
        mid=(lo+hi)/2
        enough=success(logits,q,sign,mid)>=rate
        hi=np.where(enough,mid,hi);lo=np.where(enough,lo,mid)
    return (lo+hi)/2


def closest(a,b,qa,qb):
    """Project the origin onto the intersection of a·x >= qa and b·x >= qb."""
    n=len(a)
    candidates=[np.zeros((n,2))]
    for vec,quota in ((a,qa),(b,qb)):
        norm=np.square(vec).sum(1)
        candidates.append(np.divide(vec*quota[:,None],norm[:,None],out=np.zeros_like(vec),where=norm[:,None]>0))
    determinant=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    numer=np.column_stack((qa*b[:,1]-a[:,1]*qb,a[:,0]*qb-qa*b[:,0]))
    corner=np.divide(numer,determinant[:,None],out=np.full_like(numer,np.nan),where=determinant[:,None]!=0)
    proposals=np.stack([*candidates,corner],axis=1)
    valid=((proposals*a[:,None,:]).sum(2)>=qa[:,None]-1e-9)&((proposals*b[:,None,:]).sum(2)>=qb[:,None]-1e-9)
    length=np.where(valid,np.linalg.norm(proposals,axis=2),np.inf)
    index=length.argmin(1)
    return proposals[np.arange(n),index],length[np.arange(n),index]


def collect(birth):
    path=study.DATA/f"ticks-{birth}.npz"
    with np.load(path) as z:
        mem=z["memory"].astype(float);delta=mem[:,1]-mem[:,0]
        vec=[z[g+"_reader"].astype(float) for g in ("old","other")]
        signs=[z[g+"_sign"].astype(float) for g in ("old","other")]
        query=[z[g+"_query"].astype(float) for g in ("old","other")]
        logits=[z[g+"_logits"][:,1].astype(float) for g in ("old","other")]
        unit=vec[0]/np.linalg.norm(vec[0],axis=1,keepdims=True)
        along=(unit*delta).sum(1,keepdims=True)*unit
        states={"before":-delta,"after":np.zeros_like(delta),"hold_old_coordinate":-along,
                "hold_orthogonal_coordinate":along-delta}
        values={}
        for mode,edit in states.items():
            hits=[success(logits[i],query[i],signs[i],signs[i]*(vec[i]*edit).sum(1)) for i in (0,1)]
            for key,prob in zip(("old","other","both"),(*hits,hits[0]*hits[1]),strict=True):
                values[mode+"/"+key]=prob
        for i,g in enumerate(("old","other")):
            for mode,idx in (("before",0),("after",1)):
                np.testing.assert_allclose(values[mode+"/"+g],z[g+"_hit"][:,idx],atol=4e-6,rtol=0)
        np.testing.assert_allclose(values["before/old"],values["hold_old_coordinate/old"],atol=1e-10)
        summary={}
        for rate in (.7,.9):
            quotas=[threshold(logits[i],query[i],signs[i],rate) for i in (0,1)]
            rows=[vec[i]*signs[i][:,None] for i in (0,1)]
            edit,dist=closest(*rows,*quotas)
            if not np.isfinite(dist).all():
                raise ValueError("Encountered infeasible read pair; report separately")
            for i in (0,1):
                validated=success(logits[i],query[i],signs[i],(rows[i]*edit).sum(1))
                assert validated.min()>rate-2e-8
            summary[str(rate)]=dict(median_edit=np.median(dist).item(),quartiles=np.quantile(dist,(.25,.75)).tolist(),
                already_satisfy=np.mean(dist==0).item(),within_actual_move=np.mean(dist<=np.linalg.norm(delta,axis=1)+1e-10).item())
            values[str(rate)+"/min_edit"]=dist
        raw=study.DATA/"geometry"/f"{birth}.npz"
        store._write_raw(raw,**values,source=study.prior.digest(__file__),input_sha=study.prior.digest(path))
        return dict(fork={k:v.mean().item() for k,v in values.items() if not k.endswith("/min_edit")},
                    threshold=summary,median_actual_move=np.median(np.linalg.norm(delta,axis=1)).item(),
                    median_actual_memory=np.median(np.linalg.norm(mem[:,1],axis=1)).item(),
                    median_area=np.median(abs(vec[0][:,0]*vec[1][:,1]-vec[0][:,1]*vec[1][:,0])).item(),
                    rows=len(delta),archive=study.prior.digest(raw))


if __name__=="__main__":
    store._write_json(study.EVIDENCE/"geometry-results.json",dict(by_birth={str(b):collect(b) for b in study.BIRTHS},
                       plan=study.prior.digest(PLAN),source=study.prior.digest(__file__)))
