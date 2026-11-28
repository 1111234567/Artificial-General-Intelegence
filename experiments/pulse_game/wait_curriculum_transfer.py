"""Move the same quiet interval and cross the same organism's early/late address and fast matrix."""

import argparse
from dataclasses import fields

import numpy as np
import torch
from torch.nn import functional as F

from . import demand_recall_eval as ev, demand_recall_eval_report as scoring
from . import demand_recall_fit as parent, demand_recall_model as circuit
from . import double_visit_eval_report as pairs, double_visit_world as world
from . import interleave_revisit_train as store, wait_curriculum_fit as fit


DATA=fit.FIT_ROOT/"transfer"
PLAN=fit.EVIDENCE/"transfer-plan.md"
SEEDS=(60571213,60571249)
ROWS=("zero","before","between","goal","split")
KINDS=("parent","wide","narrow")


def load(kind,birth):
    if kind=="parent":
        return parent.load_final(birth,"active")
    return fit.load_final(birth,kind)


def advance_tape(model,state,tape):
    for pulse in tape:
        state=model.advance(state,pulse,1)
    return state


def placement(model,e):
    """Only change which interval has zero inputs; births and all displayed ports are shared."""
    end,history=world.history(model,e,return_receipts=True)
    tape=history.inputs
    n_first=world.HISTORY_TICKS-world.INSPECTION_TICKS
    born=model.start(len(e))
    zero=world.senses(born)
    first=advance_tape(model,born,tape[:n_first])
    duplicate=advance_tape(model,first,tape[n_first:])
    for field in fields(end):
        torch.testing.assert_close(getattr(end,field.name),getattr(duplicate,field.name),rtol=0,atol=0)
    split=advance_tape(model,model.advance(first,zero,24),tape[n_first:])
    return {
        "zero":end,
        "before":advance_tape(model,model.advance(born,zero,48),tape),
        "between":advance_tape(model,model.advance(first,zero,48),tape[n_first:]),
        "goal":model.advance(end,zero,48),
        "split":model.advance(split,zero,24),
    }


def record(model,e,ready,trials,tape):
    values=ev.record_routes(model,e,trials,ev.motor_p(model,ready),tape)
    return {k:values[k] for k in ("query_p","action_p","physical/paid","sample/paid","sample/door")}


def extend(storage,key,items):
    for name,x in items.items():
        storage.setdefault(key+"/"+name,[]).append(x)


def cross(model,e,ready,tries,tape):
    out={}
    max_norm_error=0.
    fallback=0
    for recipient_time in (0,48):
        receiver=tries[recipient_time]
        for m in (0,48):
            for a in (0,48):
                for matched in (False,True):
                    branches=[]
                    for q,own in enumerate(receiver):
                        matrix=tries[m][q].read.matrix
                        key=tries[a][q].read.address
                        value=torch.bmm(matrix,key.unsqueeze(2)).squeeze(2)
                        current=F.linear(value,model.recall_output)*own.read.gate
                        if matched:
                            current,blanks,error=ev.norm_graft(own.read.current,current)
                            fallback+=blanks
                            max_norm_error=max(max_norm_error,error)
                        ask=torch.full((len(e),),q,dtype=torch.long)
                        trial=circuit.try_side(model,ready[recipient_time],ask,mode="current",current_override=current)
                        ev.verify_pre_read(own,trial,circuit.READ_TICK)
                        if recipient_time==m==a:
                            for field in fields(own.final):
                                torch.testing.assert_close(getattr(own.final,field.name),getattr(trial.final,field.name),rtol=0,atol=0)
                        branches.append(trial)
                    tag=f"{recipient_time}/matrix{m}_address{a}/"+("matched" if matched else "original")
                    out[tag]=record(model,e,ready[recipient_time],branches,tape)
        other=48-recipient_time
        currents=[branch.read.current for branch in tries[other]]
        branches=ev.run_pair(model,ready[recipient_time],currents=currents)
        out[f"{recipient_time}/other_whole"]=record(model,e,ready[recipient_time],branches,tape)
    return out,max_norm_error,fallback


@torch.inference_mode()
def collect(kind,birth):
    torch.set_num_threads(1)
    model,_,checkpoint=load(kind,birth)
    support=ev.panel();e=support.episode;critical=support.pairs["first_only_changes"]
    tape=torch.from_numpy(np.stack([ev.draws(seed,support.group)[:,0] for seed in SEEDS]))
    data={};norm_error=0.;fallback=0
    for begin in range(0,len(e),ev.BATCH):
        sl=slice(begin,begin+ev.BATCH);p=e[sl]
        for name,st in placement(model,p).items():
            ready=world.prepare(model,p,shared=st)
            branches=ev.run_pair(model,ready)
            extend(data,"place/"+name,record(model,p,ready,branches,tape[:,sl]))
    ids=critical.ravel()
    for begin in range(0,len(ids),96):
        select=ids[begin:begin+96];p=e[select]
        state=world.history(model,p)
        ready={i:world.prepare(model,p,shared=model.advance(state,world.senses(state),i)) for i in (0,48)}
        branches={i:ev.run_pair(model,ready[i]) for i in (0,48)}
        measured,error,blanks=cross(model,p,ready,branches,tape[:,select])
        norm_error=max(norm_error,error);fallback+=blanks
        for name,result in measured.items():extend(data,"cross/"+name,result)
    packed={k:np.concatenate(v) for k,v in data.items()}
    store._write_raw(DATA/f"{kind}-{birth}.npz",**packed,critical=critical,tape=tape.numpy(),kind=kind,birth=birth,
                     checkpoint=checkpoint,plan=fit.digest(PLAN),source=fit.digest(__file__),
                     norm_error=norm_error,zero_direction_count=fallback)


def metrics(z,prefix,indices,rows,subset):
    q,p,paid,sample_door,sample_pay=[z[prefix+"/"+k] for k in ("query_p","action_p","physical/paid","sample/door","sample/paid")]
    tape=z["tape"][:,rows]
    for t in range(len(tape)):
        query=(tape[t,:,0]<q).astype(int)
        door=tape[t,:,1]<p[np.arange(len(q)),query]
        np.testing.assert_array_equal(door,sample_door[:,t])
        np.testing.assert_array_equal(paid[np.arange(len(q)),door.astype(int)],sample_pay[:,t])
    expected_right=(1-q.astype(float))*p[:,0]+q.astype(float)*p[:,1]
    value=paid[:,0]*(1-expected_right)+paid[:,1]*expected_right
    wanted=paid.argmax(1)
    paired=pairs.integrate_pair(q,p,wanted,indices)
    out={key:float(paired[key].mean()) for key in ("both","neither","direction")}
    out["paid"]=float(value.mean())
    for t,seed in enumerate(SEEDS):
        out[f"sample/{seed}/both"]=float((sample_door[:,t][indices]==wanted[indices]).all(1).mean())
    if subset is not None:
        good=np.where(wanted==1,expected_right,1-expected_right)
        for tag in ("obsolete_first_opposes","retain_changed"):
            out[tag]=float(good[subset[tag]].mean())
    return out


def summarize():
    support=ev.panel();s=support.episode;critical=support.pairs["first_only_changes"]
    truth=world.oracle(s)
    subsets,_,_=scoring.stratify(support,truth.payoffs.numpy(),truth.prior_payoffs.numpy())
    hashes={};bank={};max_norm_error=0.;fallback=0
    for kind in KINDS:
        for birth in fit.BIRTHS:
            name=DATA/f"{kind}-{birth}.npz";hashes[name.name]=fit.digest(name)
            with np.load(name,allow_pickle=False) as z:
                if str(z["source"])!=fit.digest(__file__) or str(z["plan"])!=fit.digest(PLAN):
                    raise ValueError(f"Stale transfer result at {name}")
                checkpoint=parent.destination(birth,"active") if kind=="parent" else fit.destination(birth,kind)
                if str(z["checkpoint"])!=fit.digest(checkpoint):raise ValueError("Changed frozen checkpoint")
                max_norm_error=max(max_norm_error,float(z["norm_error"]));fallback+=int(z["zero_direction_count"])
                np.testing.assert_array_equal(z["critical"],critical)
                scores={}
                for label in sorted(item.removesuffix("/query_p") for item in z.files if item.endswith("/query_p")):
                    full=label.startswith("place/")
                    indices=critical if full else np.arange(critical.size).reshape(-1,2)
                    rows=np.arange(len(s)) if full else critical.ravel()
                    np.testing.assert_array_equal(z[label+"/physical/paid"],truth.payoffs.numpy()[rows])
                    scores[label]=metrics(z,label,indices,rows,subsets if full else None)
                # The crossed diagonal is a real, same-time native continuation.
                for delay,pattern in ((0,"zero"),(48,"goal")):
                    for key in ("both","neither","direction"):
                        np.testing.assert_allclose(scores[f"cross/{delay}/matrix{delay}_address{delay}/original"][key],
                                                   scores[f"place/{pattern}"][key],rtol=0,atol=2e-7)
                    for magnitude in ("original","matched"):
                        def at(m,a):
                            return scores[f"cross/{delay}/matrix{m}_address{a}/{magnitude}"]
                        scores[f"cross/{delay}/diagonal_interaction/{magnitude}"]={
                            key:(v+at(48,48)[key]-at(0,48)[key]-at(48,0)[key])*.5
                            for key,v in at(0,0).items()}
                for label,values in scores.items():
                    group=bank.setdefault(kind+"/"+label,{})
                    for metric,value in values.items():group.setdefault(metric,[]).append(value)
    pairs_to_report=[("wide/place/"+tag,"narrow/place/"+tag) for tag in ROWS]
    pairs_to_report.extend((kind+"/place/"+tag,kind+"/place/goal") for kind in KINDS for tag in ("zero","between","split","before"))
    for kind in KINDS:
        for alt in ("matrix0_address48/original","matrix48_address0/original","matrix0_address0/original",
                    "matrix0_address0/matched","other_whole"):
            pairs_to_report.append((kind+"/cross/48/"+alt,kind+"/cross/48/matrix48_address48/original"))
    for left, right in pairs_to_report:
        bank[left + " minus " + right] = {
            metric: (np.asarray(values) - bank[right][metric]).tolist()
            for metric, values in bank[left].items() if metric in bank[right]
        }
    boot=np.random.default_rng(780413).integers(len(fit.BIRTHS),size=(20000,len(fit.BIRTHS)))
    output={name:{k:scoring.point_interval(v,boot) for k,v in group.items()} for name,group in bank.items()}
    store._write_json(fit.EVIDENCE/"transfer-results.json",dict(summary=output,by_birth=bank,
        plan=fit.digest(PLAN),source=fit.digest(__file__),raw_sha256=hashes,max_norm_error=max_norm_error,
        fallback=fallback,action_seeds=SEEDS,births=fit.BIRTHS))
    for kind in KINDS:
        print(kind,[(tag,round(output[kind+"/place/"+tag]["both"][0]*100,2),
                     round(output[kind+"/place/"+tag]["direction"][0]*100,2)) for tag in ROWS])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=KINDS);parser.add_argument("--birth",type=int)
    args=parser.parse_args()
    if args.kind:collect(args.kind,args.birth)
    else:summarize()
