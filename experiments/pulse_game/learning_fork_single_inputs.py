"""On the selected single update, exchange each input source while surrounding batches stay factual."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
import json
import subprocess
import sys

import torch

from . import learning_fork_components as comp, learning_fork_single as single


DIR = single.DIR.parent / "single-inputs"


def run(kind, cell):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    registered = json.loads((single.EVIDENCE/"single-selection.json").read_text(encoding="utf8"))["rows"][kind]
    first,last=registered["bounds"]
    high,low=registered["high"],registered["low"]
    changed=registered["step"]
    sources={factor:high if level=="1" else low for factor,level in zip(comp.FACTORS,cell,strict=True)}
    model,head,opt,_=single.paths.load(high,kind,first-1)
    altered=comp.bound_update(partial(comp.component_episode,sources))
    ledger=[]; logs=[]
    for step in range(first,last+1):
        update=altered if step==changed else single.fit.update
        row,measure=update(model,head,opt,high,step,kind)
        comp.swap.check_training_route(sources["world"] if step==changed else high,step,row)
        ledger.append(row);logs.append(measure)
    if cell in ("000","111"):
        ref=torch.load(single.case_path(kind,high,high,changed if cell=="000" else 0),weights_only=True,map_location="cpu")
        for name,data in (("head",head.state_dict()),("opt",opt.state_dict()),("logs",logs),("ledger",ledger)):
            single.paths.assert_exact(data,ref[name],name)
    final=DIR/f"{kind}-{cell}.pt"
    single.future.save(final,single.future.snapshot(model,head,opt,step=last,selected=changed,tapes=sources,
                                                      ledger=ledger,logs=logs))
    with torch.inference_mode():
        measured=single.behavior.reversal(model,head,single.behavior.behavior_panel(fresh=True))
        geo=single.probe.geometry(model,head,single.probe.geometry_inputs())
    single.fit.store._write_json(final.with_suffix(".json"),dict(physical=measured["after"],geometry=geo,
                       checkpoint=single.paths.DIGEST(final),source=single.paths.DIGEST(__file__)))


if __name__=="__main__":
    DIR.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)==3:
        run(sys.argv[1],sys.argv[2])
    else:
        cases=list(product(single.future.OBJECTIVES,("".join(bits) for bits in product("01",repeat=3))))
        def dispatch(case):
            subprocess.run([sys.executable,"-m",__spec__.name,*case],check=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(dispatch,cases))
        rows={kind+"/"+cell:json.loads((DIR/f"{kind}-{cell}.json").read_text(encoding="utf8")) for kind,cell in cases}
        single.fit.store._write_json(single.EVIDENCE/"single-inputs.json",dict(
            status="exploratory after one-batch selection, original high prefix and all other batches from high",
            selection=single.paths.DIGEST(single.EVIDENCE/"single-selection.json"),components=comp.FACTORS,rows=rows))
