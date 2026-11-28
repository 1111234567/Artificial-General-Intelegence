"""Paired continuations that have seen only one within-receipt order."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import receipt_order_fit as fit
from . import receipt_order_world as world
from . import interleave_revisit_train as store


KINDS = ("endpoint_first", "taste_first")
PLAN = fit.EVIDENCE / "fork-plan.md"
DIR = fit.DATA / "direction"
CELLS = ((6, 3), (6, 5), (8, 3), (8, 5))


def times(birth, step, kind):
    if kind not in KINDS:
        raise ValueError(kind)
    block, slot = divmod(step - 1, 4)
    rng = np.random.default_rng([94724819, birth, block])
    taste, distance = np.array([CELLS[rng.permutation(4)[slot]] for _ in range(world.VISITS)]).T
    endpoint = taste - distance if kind == "endpoint_first" else taste + distance
    return endpoint, taste


def path(birth, kind):
    return DIR / f"{kind}-{birth}.pt"


def protocol(birth, kind):
    return fit.protocol(birth, "independent_mixed") | {
        "kind": kind, "direction_plan": fit.digest(PLAN), "direction_source": fit.digest(__file__),
        "taste_lag_cells": CELLS}


def load_final(birth, kind):
    model, head = fit.start(birth)
    ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
    if ck["protocol"] != protocol(birth, kind) or ck["step"] != fit.STEPS:
        raise ValueError("Incompatible or unfinished direction checkpoint")
    for name, tensor in head.inherited.state_dict().items():
        torch.testing.assert_close(ck["head"]["inherited."+name], tensor, rtol=0, atol=0)
    head.load_state_dict(ck["head"], strict=True)
    return model, head.eval().requires_grad_(False), fit.digest(path(birth, kind))


def train(birth, kind):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, head = fit.start(birth)
    optimizer = fit.new_optimizer(head)
    proto = protocol(birth, kind)
    start, ledger, metrics = 0, [], []
    if path(birth, kind).exists():
        ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
        if ck["protocol"] != proto:
            raise ValueError("Direction schedule changed")
        head.load_state_dict(ck["head"], strict=True)
        optimizer.load_state_dict(ck["opt"])
        start, ledger, metrics = ck["step"], ck["ledger"], ck["metrics"]
    for step in range(start + 1, fit.STEPS + 1):
        scene, order, draws, inversions = world.episodes(birth, step, fit.BATCH)
        endpoint, taste = times(birth, step, kind)
        result, routes = fit.update(model, head, optimizer, scene, order, draws, endpoint, taste, inversions)
        ledger.append(routes)
        metrics.append(result)
        if step % fit.INTERVAL == 0:
            world.sites.previous.atomic(path(birth, kind), lambda tmp: torch.save(dict(step=step, protocol=proto,
                head=head.state_dict(), opt=optimizer.state_dict(), ledger=ledger, metrics=metrics), tmp))
            print(kind,birth,step,np.array(metrics[-fit.INTERVAL:]).mean(0).round(4).tolist(),flush=True)


def audit():
    records = {}
    for birth, kind in product(fit.BIRTHS, KINDS):
        _, _, sha = load_final(birth, kind)
        ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
        for step, row in enumerate(ck["ledger"], 1):
            scene, order, draws, inverted = world.episodes(birth, step, fit.BATCH)
            site, door, room, end, shown, paid, e, r, flip = row.long().unbind(-1)
            torch.testing.assert_close(site, order)
            torch.testing.assert_close(flip.bool(), inverted)
            benefit = 2 * (door == scene.best.T.gather(0, site)).long() - 1
            torch.testing.assert_close(room, door ^ scene.room_flip)
            torch.testing.assert_close(paid, benefit)
            torch.testing.assert_close(scene.goals.T.gather(0, end), benefit.float())
            torch.testing.assert_close(scene.goals.T.gather(0, shown), (benefit * (1-2*flip)).float())
            e0, r0 = times(birth, step, kind)
            np.testing.assert_array_equal(e, np.broadcast_to(e0[:,None], e.shape))
            np.testing.assert_array_equal(r, np.broadcast_to(r0[:,None], r.shape))
            assert ((r-e).sign() == (1 if kind == "endpoint_first" else -1)).all()
        records[f"{kind}/{birth}"] = dict(checkpoint=sha, visits=fit.STEPS*fit.BATCH*6,
            display_inversions=fit.STEPS*fit.BATCH*6//4, last45_pay=np.array(ck["metrics"])[-45:,0].mean())
    store._write_json(fit.EVIDENCE/"direction-fit.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=KINDS)
    parser.add_argument("--birth",type=int,choices=fit.BIRTHS)
    parser.add_argument("--jobs",type=int,default=5)
    args = parser.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.kind and args.birth:
        train(args.birth,args.kind)
    else:
        def launch(case):
            b,k = case
            with (DIR/f"{k}-{b}.log").open("a",encoding="utf8") as log:
                subprocess.run([sys.executable,"-m",__spec__.name,"--birth",str(b),"--kind",k],check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(launch,product(fit.BIRTHS,KINDS)))
        audit()
