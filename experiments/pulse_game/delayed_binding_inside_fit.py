"""Paired training of an affine trace readout with and without original-body gradients."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from . import delayed_binding_inside as game, delayed_binding_native as native


BIRTHS = native.BIRTHS
STEPS, BATCH, INTERVAL = 192, 24, 64
LR, EXPLORATION = .012, .12
TAPE_OFFSET, PILOT_OFFSET = 100_000, 200_000
DIR = game.stream.DATA / "inside-fit"
EVIDENCE = game.stream.EVIDENCE
PLAN = EVIDENCE / "inside-plan.md"
PROTOCOL = EVIDENCE / "inside-fit-protocol.json"
LOG_COLUMNS = ("paid", "policy", "guidance", "readout_grad_l2", "body_grad_l2")
ROUTE_COLUMNS = ("site", "query", "door", "room", "endpoint", "paid")
digest, state_digest, atomic = native.digest, native.state_digest, native.atomic


def path(birth, kind):
    return DIR / f"{kind}-{birth}.pt"


def sample(birth, step, *, pilot=False):
    return game.stream.episodes(birth + (PILOT_OFFSET if pilot else TAPE_OFFSET), step, BATCH)


def initialize(birth, kind):
    model, inherited, parent_sha = game.stream.old.load(birth, "plastic")
    model.requires_grad_(kind == "body").train(kind == "body")
    return model, game.Head(birth, model.width, inherited), parent_sha


def new_optimizer(model, head, kind):
    groups = [dict(params=list(head.affine.parameters()), lr=LR)]
    if kind == "body":
        groups.append(dict(params=list(model.parameters()), lr=game.sites.previous.prior.LR))
    return torch.optim.Adam(groups, foreach=False, fused=False)


def register():
    modules = (sys.modules[__name__], game, game.stream, game.stream.old, game.stream.old.port, native)
    sources = {Path(m.__file__).relative_to(native.ROOT).as_posix(): digest(m.__file__) for m in modules}
    parents = {}
    for birth in BIRTHS:
        model, head, sha = initialize(birth, "readout")
        parents[str(birth)] = dict(port_sha256=sha, body_state_sha256=state_digest(model.state_dict()),
                                   initial_head_sha256=state_digest(head.state_dict()),
                                   body_checkpoint_sha256=digest(game.stream.old.port.parent.path(birth)))
    protocol = dict(plan_sha256=digest(PLAN), sources=sources, fit_parents=parents, births=BIRTHS, kinds=game.KINDS,
                    updates=STEPS, batch=BATCH, visits=6, interval=INTERVAL, lags=game.stream.LAGS,
                    seed_birth_offset=TAPE_OFFSET, pilot_birth_offset=PILOT_OFFSET,
                    query_exploration=0., exploration=EXPLORATION, lrs=(LR, game.sites.previous.prior.LR), clip=2.,
                    clip_applies_per_group=True, optimizer="Adam, foreach=False, fused=False",
                    log_columns=LOG_COLUMNS, route_columns=ROUTE_COLUMNS,
                    backend="CPU", threads_per_worker=1, deterministic=True,
                    torch=str(torch.__version__), numpy=np.__version__)
    content = json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
    if PROTOCOL.is_file():
        if PROTOCOL.read_text(encoding="utf8") != content:
            raise ValueError(f"Existing inside-body protocol differs at {PROTOCOL}")
    else:
        atomic(PROTOCOL, lambda tmp: tmp.write_text(content, encoding="utf8"))
    return digest(PROTOCOL)


def update(model, head, optimizer, scene, order, tape, lags, kind):
    state, memory = model.start(len(scene)), head.start(len(scene))
    scores, outcomes, lessons, route, logits = [], [], [], [], []
    for site, draws, lag in zip(order, tape, lags, strict=True):
        visit = game.visit(model, head, state, memory, scene, site, draws, lag, exploration=EXPLORATION, teach=True)
        state, memory, receipt = visit.state, visit.memory, visit.receipt
        scores.append(visit.logp)
        outcomes.append(receipt.paid)
        lessons.append(visit.auxiliary)
        route.append(torch.stack((site, visit.query.side, receipt.door, receipt.room, receipt.endpoint,
                                  receipt.paid.long()), 1).to(torch.int8))
        logits.append(torch.stack((visit.query.logit.detach(), visit.action_logit.detach()), dim=1))
    paid = torch.stack(outcomes)
    returns = paid.flip((0,)).cumsum(0).flip((0,))
    advantage = (returns - returns.mean(1, keepdim=True)) * (len(scene) / (len(scene) - 1))
    policy = -(torch.stack(scores) * advantage).mean()
    guidance = torch.stack(lessons).mean()
    optimizer.zero_grad(set_to_none=True)
    (policy + guidance).backward()
    norms = [torch.nn.utils.clip_grad_norm_(group["params"], 2., error_if_nonfinite=True)
             for group in optimizer.param_groups]
    optimizer.step()
    body_norm = norms[1] if kind == "body" else norms[0].new_zeros(())
    return (torch.stack((paid.mean(), policy.detach(), guidance.detach(), norms[0], body_norm)),
            torch.stack(route), torch.stack(logits))


def signature(birth, kind, parent_sha):
    return dict(birth=birth, kind=kind, port_parent_sha256=parent_sha, protocol_sha256=digest(PROTOCOL))


def train(birth, kind):
    game.sites.previous.base.prior_fit.configure("cpu")
    model, head, parent_sha = initialize(birth, kind)
    optimizer = new_optimizer(model, head, kind)
    spec = signature(birth, kind, parent_sha)
    body_initial = state_digest(model.state_dict())
    head_initial = state_digest(head.state_dict())
    destination = path(birth, kind)
    start, logs, routes, logits, elapsed = 0, [], [], [], 0.
    if destination.exists():
        ck = torch.load(destination, weights_only=True, map_location="cpu")
        validate(ck, spec, body_initial, head_initial)
        model.load_state_dict(ck["body"], strict=True)
        head.load_state_dict(ck["head"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        if game.sites.previous.optimizer_digest(optimizer) != ck["optimizer_sha256"]:
            raise ValueError("Incompatible inside-body optimizer hash")
        start, logs, routes, logits, elapsed = ck["step"], list(ck["logs"]), list(ck["routes"]), list(ck["logits"]), ck["seconds"]
    running = perf_counter()
    for step in range(start + 1, STEPS + 1):
        update_log, route, logit = update(model, head, optimizer, *sample(birth, step), kind)
        logs.append(update_log)
        routes.append(route)
        logits.append(logit)
        if step % INTERVAL == 0:
            body, controller = model.state_dict(), head.state_dict()
            seconds = elapsed + perf_counter() - running
            ck = dict(step=step, signature=spec, body=body, head=controller, body_initial_sha256=body_initial,
                      head_initial_sha256=head_initial, body_sha256=state_digest(body),
                      head_sha256=state_digest(controller), optimizer=optimizer.state_dict(),
                      optimizer_sha256=game.sites.previous.optimizer_digest(optimizer),
                      logs=torch.stack(logs), routes=torch.stack(routes), logits=torch.stack(logits), seconds=seconds)
            atomic(destination, lambda tmp: torch.save(ck, tmp))
            print(kind, birth, step, ck["logs"][-INTERVAL:].mean(0).tolist(), round(seconds, 2), "s", flush=True)


def validate(ck, spec, body_initial, head_initial):
    if (ck["signature"] != spec or ck["step"] not in range(INTERVAL, STEPS + 1, INTERVAL)
            or ck["body_initial_sha256"] != body_initial or ck["head_initial_sha256"] != head_initial
            or ck["body_sha256"] != state_digest(ck["body"]) or ck["head_sha256"] != state_digest(ck["head"])
            or (spec["kind"] == "readout" and ck["body_sha256"] != body_initial)):
        raise ValueError("Incomplete or incompatible inside-body fit")


def load(birth, kind):
    model, head, sha = initialize(birth, kind)
    target = path(birth, kind)
    ck = torch.load(target, weights_only=True, map_location="cpu")
    validate(ck, signature(birth, kind, sha), state_digest(model.state_dict()), state_digest(head.state_dict()))
    if ck["step"] != STEPS:
        raise ValueError("Inside-body fit has not finished")
    for name, value in head.inherited.state_dict().items():
        torch.testing.assert_close(ck["head"]["inherited." + name], value, atol=0, rtol=0)
    model.load_state_dict(ck["body"], strict=True)
    head.load_state_dict(ck["head"], strict=True)
    return model.eval().requires_grad_(False), head.eval().requires_grad_(False), digest(target)


def run_all(jobs):
    print("registration", register(), flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def run(case):
        birth, kind = case
        with (DIR / f"{kind}-{birth}.log").open("a", encoding="utf8") as stream:
            subprocess.run((sys.executable, "-B", "-m", __spec__.name, kind, str(birth), "--worker"),
                           env=env, cwd=native.ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(kind, birth, "sealed", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, product(BIRTHS, game.KINDS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=game.KINDS, nargs="?")
    parser.add_argument("birth", choices=BIRTHS, nargs="?", type=int)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.jobs:
        run_all(args.jobs)
    elif args.pilot:
        game.sites.previous.base.prior_fit.configure("cpu")
        birth = BIRTHS[0]
        for kind in game.KINDS:
            model, head, _ = initialize(birth, kind)
            optimizer = new_optimizer(model, head, kind)
            start = perf_counter()
            log, _, _ = update(model, head, optimizer, *sample(birth, 1, pilot=True), kind)
            print(kind, log.tolist(), round(perf_counter() - start, 3), "s", flush=True)
    elif args.kind and args.birth:
        if not args.worker:
            register()
        DIR.mkdir(parents=True, exist_ok=True)
        train(args.birth, args.kind)
    else:
        parser.error("Use --pilot, --jobs N, or specify kind and birth")


if __name__ == "__main__":
    main()
