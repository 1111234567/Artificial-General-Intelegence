"""Complete the original high-history tail after one selected update is replaced."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import subprocess
import sys

import torch

from . import learning_fork_single as single, learning_fork_swap as swap


DIR=single.DIR.parent/"single-original-tail"


def evaluate(kind,background):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sel=json.loads((single.EVIDENCE/"single-selection.json").read_text(encoding="utf8"))["rows"][kind]
    high, step=sel["high"],sel["step"]
    start=single.case_path(kind,high,background,step)
    checkpoint=torch.load(start,map_location="cpu",weights_only=True)
    cfg,_=single.future.window(kind)
    model,head,opt=single.future.reload(checkpoint)
    ledger,logs=single.future.learn(model,head,opt,high,range(cfg["hi"]+1,single.fit.STEPS+1),kind)
    for i,row in enumerate(ledger,cfg["hi"]+1):
        swap.check_training_route(high,i,row)
    final=DIR/f"{kind}-{background}.pt"
    single.future.save(final,single.future.snapshot(model,head,opt,step=single.fit.STEPS,ledger=ledger,logs=logs,
                       start=single.paths.DIGEST(start),suffix=high))
    refdir=swap.DIR/f"{kind}-{high}-selected-{background}"
    ref=refdir/f"terminal-{high}.pt"
    reference=torch.load(ref,weights_only=True,map_location="cpu")
    head0=single.fit.start(732)[1]
    head0.load_state_dict(reference["head"],strict=True)
    panel=single.behavior.behavior_panel(fresh=True)
    with torch.inference_mode():
        control=single.behavior.reversal(model,head0,panel)["after"]
        changed=single.behavior.reversal(model,head,panel)["after"]
    return dict(step=step,prefix=high,background=background,control=control,changed=changed,
                endpoint=single.paths.DIGEST(final),control_endpoint=single.paths.DIGEST(ref))


if __name__=="__main__":
    DIR.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)==3:
        k,b=sys.argv[1],int(sys.argv[2])
        single.fit.store._write_json(DIR/f"{k}-{b}.json",evaluate(k,b))
    else:
        def dispatch(case):
            k,b=case
            subprocess.run([sys.executable,"-m",__spec__.name,k,str(b)],check=True)
        cases=list(product(single.future.OBJECTIVES,single.future.ORIGINALS))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(dispatch,cases))
        single.fit.store._write_json(single.EVIDENCE/"single-original-tail.json",
            dict(status="original tail follow-up after selecting the single batches",
                 cases={f"{k}/{b}":json.loads((DIR/f"{k}-{b}.json").read_text(encoding="utf8")) for k,b in cases},
                 source=single.paths.DIGEST(__file__)))
