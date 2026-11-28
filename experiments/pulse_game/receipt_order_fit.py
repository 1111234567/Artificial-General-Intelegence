"""Paired continuation of the sensory trace with crossed event timing and cue reliability."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import delayed_binding_stream_fit as parent
from . import interleave_revisit_train as store
from . import receipt_order_world as world


BIRTHS, KINDS = parent.BIRTHS, world.KINDS
STEPS, BATCH, INTERVAL = 360, 48, 45
LR, EXPLORATION = parent.LR, parent.EXPLORATION
DATA, EVIDENCE = world.DATA, world.EVIDENCE
DIR = DATA / "fit"
PLAN = EVIDENCE / "fit-plan.md"
digest = world.sites.previous.digest
state_digest = world.sites.previous.state_digest
LEDGER_FIELDS = ("site", "door", "room", "endpoint", "displayed_endpoint", "paid",
                 "endpoint_start", "taste_start", "inverted")


def path(birth, kind):
    return DIR / f"{kind}-{birth}.pt"


def protocol(birth, kind):
    if kind not in KINDS:
        raise ValueError(kind)
    return dict(birth=birth, kind=kind, plan=digest(PLAN), world=digest(world.__file__), fit=digest(__file__),
                stream=digest(world.stream.__file__), parent=digest(parent.path(birth, "sense_guided")),
                steps=STEPS, batch=BATCH, lr=LR, exploration=EXPLORATION,
                route_prefix=world.ROUTE_PREFIX, route_window=world.WINDOW, starts=world.STARTS,
                guided=kind.endswith("guided"), ledger=LEDGER_FIELDS)


def start(birth):
    model, head, _ = parent.load(birth, "sense_guided")
    assert not head.body_inputs
    head.train().requires_grad_(True)
    head.inherited.eval().requires_grad_(False)
    return model.eval().requires_grad_(False), head


def new_optimizer(head):
    return torch.optim.Adam((p for p in head.parameters() if p.requires_grad), lr=LR)


def update(model, head, opt, scene, order, draws, endpoint_starts, taste_starts, inversions, *, guided=False):
    """Perform one update with visit-by-life input rows and one start offset per visit."""
    count = len(scene)
    state = model.start(count)
    trace, memory = head.start(count)
    rewards, scores, lessons, routes = [], [], [], []
    inputs = zip(order, draws, endpoint_starts, taste_starts, inversions, strict=True)
    for site, tape, e, r, inversion in inputs:
        state, trace, memory, receipt, logp, _, aux, _ = world.visit(
            model, head, state, trace, memory, scene, site, tape, e, r, inversion,
            exploration=EXPLORATION, teach=guided)
        rewards.append(receipt.paid)
        scores.append(logp)
        if guided:
            lessons.append(aux)
        routes.append(torch.stack((site, receipt.door, receipt.room, receipt.endpoint, receipt.displayed_endpoint,
                                  receipt.paid, torch.full_like(site, e), torch.full_like(site, r), inversion), 1)
                      .to(torch.int8))
    paid = torch.stack(rewards)
    returns = paid.flip((0,)).cumsum(0).flip((0,))
    advantage = (returns - returns.mean(1, keepdim=True)) * (count / (count - 1))
    policy = -(torch.stack(scores) * advantage).mean()
    loss = policy + (torch.stack(lessons).mean() if guided else 0.)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        [p for group in opt.param_groups for p in group["params"]], 2., error_if_nonfinite=True)
    opt.step()
    return (paid.mean().item(), policy.item(), loss.item(), grad.item()), torch.stack(routes)


def load_final(birth, kind):
    model, head = start(birth)
    ck = torch.load(path(birth, kind), map_location="cpu", weights_only=True)
    if ck["protocol"] != protocol(birth, kind) or ck["step"] != STEPS:
        raise ValueError(f"Incompatible or unfinished continuation: {kind}/{birth}")
    if ck["frozen_body"] != state_digest(model.state_dict()):
        raise ValueError(f"Frozen body differs: {kind}/{birth}")
    for name, value in head.inherited.state_dict().items():
        torch.testing.assert_close(value, ck["head"]["inherited." + name], atol=0, rtol=0)
    head.load_state_dict(ck["head"], strict=True)
    return model, head.eval().requires_grad_(False), digest(path(birth, kind))


def train(birth, kind):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, head = start(birth)
    spec = protocol(birth, kind)
    body_sha = state_digest(model.state_dict())
    opt = new_optimizer(head)
    last, log, ledger = 0, [], []
    destination = path(birth, kind)
    if destination.exists():
        ck = torch.load(destination, map_location="cpu", weights_only=True)
        if ck["protocol"] != spec or ck["frozen_body"] != body_sha:
            raise ValueError(f"Incompatible continuation checkpoint: {destination}")
        head.load_state_dict(ck["head"], strict=True)
        opt.load_state_dict(ck["opt"])
        last, log, ledger = ck["step"], ck["log"], ck["ledger"]
    for step in range(last + 1, STEPS + 1):
        scene, order, draws, inversions = world.episodes(birth, step, BATCH)
        e, r = world.starts(birth, step, kind)
        if kind.endswith("true"):
            inversions = torch.zeros_like(inversions)
        metrics, routes = update(model, head, opt, scene, order, draws, e, r, inversions, guided=spec["guided"])
        log.append(metrics)
        ledger.append(routes)
        if step % INTERVAL == 0:
            assert state_digest(model.state_dict()) == body_sha
            world.sites.previous.atomic(destination, lambda tmp: torch.save(dict(
                step=step, protocol=spec, frozen_body=body_sha, head=head.state_dict(), opt=opt.state_dict(),
                log=log, ledger=ledger), tmp))
            print(kind, birth, step, np.mean(log[-INTERVAL:], axis=0).round(4).tolist(), flush=True)


def register():
    registered = {f"{kind}/{birth}": protocol(birth, kind) for birth, kind in product(BIRTHS, KINDS)}
    manifest = EVIDENCE / "fit-protocol.json"
    if manifest.exists():
        import json
        if json.loads(manifest.read_text(encoding="utf8")) != json.loads(json.dumps(registered)):
            raise ValueError("Registered fit protocol differs")
    else:
        store._write_json(manifest, registered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    register()
    if args.birth and args.kind:
        train(args.birth, args.kind)
        return

    def launch(case):
        birth, kind = case
        with (DIR / f"{kind}-{birth}.log").open("a", encoding="utf8") as log:
            subprocess.run([sys.executable, "-m", __spec__.name, "--kind", kind, "--birth", str(birth)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    cases = product((args.birth,) if args.birth else BIRTHS, (args.kind,) if args.kind else KINDS)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(launch, cases))


if __name__ == "__main__":
    main()
