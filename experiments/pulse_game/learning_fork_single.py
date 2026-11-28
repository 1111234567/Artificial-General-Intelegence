"""Replace one training batch at a time within the registered 732 divergence windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import product
import json
import subprocess
import sys

import numpy as np
import torch

from . import learning_fork_future as future, learning_fork_path as paths
from . import learning_fork_path_probe as probe, learning_fork_path_behavior as behavior


fit = future.fit
EVIDENCE = future.EVIDENCE
DIR = future.DATA.parent / "single"
PLAN = EVIDENCE / "single-plan.md"


def case_path(kind, prefix, background, step):
    return DIR / f"{kind}-{prefix}-{background}" / f"batch-{step}.pt"


def train_lane(kind, prefix, background):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selection, window_hash = future.window(kind)
    first, last = selection["lo"], selection["hi"]
    other = next(t for t in future.ORIGINALS if t != background)
    model, head, opt, start_hash = paths.load(prefix, kind, first - 1)
    start_weights = deepcopy(head.state_dict())
    start_adam = deepcopy(opt.state_dict())
    geo = probe.geometry_inputs()
    panel = behavior.behavior_panel(fresh=True)
    directory = case_path(kind, prefix, background, 0).parent
    directory.mkdir(parents=True, exist_ok=True)
    src = paths.DIGEST(__file__)
    base_key = dict(kind=kind, prefix=prefix, background=background, start=start_hash,
                    window=window_hash, plan=paths.DIGEST(PLAN), source=src)
    for changed in (0, *range(first, last + 1)):
        endpoint = case_path(kind, prefix, background, changed)
        datafile = endpoint.with_suffix(".json")
        key = base_key | {"changed": changed}
        if endpoint.exists():
            saved = torch.load(endpoint, weights_only=True, map_location="cpu")
            if saved["key"] != key or saved["step"] != last:
                raise ValueError(f"Stale batch intervention {endpoint}")
            if datafile.exists():
                cached = json.loads(datafile.read_text(encoding="utf8"))
                if cached["key"] == key and cached["checkpoint"] == paths.DIGEST(endpoint):
                    continue
            head.load_state_dict(saved["head"], strict=True)
        else:
            head.load_state_dict(start_weights, strict=True)
            head.train()
            opt = fit.prior.new_optimizer(head)
            opt.load_state_dict(deepcopy(start_adam))
            ledger, logs = [], []
            for i in range(first, last + 1):
                tape = other if i == changed else background
                row, scores = fit.update(model, head, opt, tape, i, kind)
                ledger.append(row)
                logs.append(scores)
            if changed == 0:
                reference = torch.load(future.starts_path(kind, prefix, background), weights_only=True,
                                       map_location="cpu")
                paths.assert_exact(head.state_dict(), reference["head"], "unchanged/head")
                paths.assert_exact(opt.state_dict(), reference["opt"], "unchanged/Adam")
                paths.assert_exact(ledger, reference["ledger"], "unchanged/routes")
                paths.assert_exact(logs, reference["logs"], "unchanged/scores")
            future.save(endpoint, future.snapshot(model, head, opt, key=key, step=last, ledger=ledger, logs=logs))
        with torch.inference_mode():
            geometry = probe.geometry(model, head, geo)
            physical = behavior.reversal(model, head, panel)
        fit.store._write_json(datafile, dict(key=key, checkpoint=paths.DIGEST(endpoint), geometry=geometry,
                                              physical=physical))
    print(kind, prefix, background, "complete", flush=True)


def summarize():
    records, selections = {}, {}
    for kind in future.OBJECTIVES:
        w, _ = future.window(kind)
        source, alternative = w["source_tape"], w["other_tape"]
        for prefix, background in product(future.ORIGINALS, repeat=2):
            lane = {}
            for n in (0, *range(w["lo"], w["hi"]+1)):
                f = case_path(kind, prefix, background, n)
                value = json.loads(f.with_suffix(".json").read_text(encoding="utf8"))
                if value["checkpoint"] != paths.DIGEST(f) or value["key"]["source"] != paths.DIGEST(__file__):
                    raise ValueError(f"Changed immediate result {f}")
                lane[str(n)] = dict(checkpoint=value["checkpoint"], cosine=value["geometry"]["absolute_cosine"],
                                    **value["physical"]["after"])
            records[f"{kind}/{prefix}/{background}"] = lane
        primary = records[f"{kind}/{source}/{source}"]
        chosen = max(range(w["lo"],w["hi"]+1), key=lambda n: primary[str(n)]["cosine"] - primary["0"]["cosine"])
        selections[kind] = dict(step=chosen, high=source, low=alternative,
            gap=float(primary[str(chosen)]["cosine"]-primary["0"]["cosine"]), bounds=[w["lo"],w["hi"]])
    fit.store._write_json(EVIDENCE/"single-selection.json", dict(rows=selections, source=paths.DIGEST(__file__),
                          plan=paths.DIGEST(PLAN)))
    fit.store._write_json(EVIDENCE/"single-results.json",dict(rows=records,selection=selections))
    print(selections, flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=future.OBJECTIVES)
    p.add_argument("--prefix",type=int,choices=future.ORIGINALS)
    p.add_argument("--background",type=int,choices=future.ORIGINALS)
    p.add_argument("--jobs",type=int,default=5)
    args=p.parse_args()
    if args.kind and args.prefix and args.background:
        train_lane(args.kind,args.prefix,args.background)
    else:
        def run(case):
            k,prefix,bg=case
            subprocess.run([sys.executable,"-m",__spec__.name,"--kind",k,"--prefix",str(prefix),
                            "--background",str(bg)],check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run,product(future.OBJECTIVES,future.ORIGINALS,future.ORIGINALS)))
        summarize()
