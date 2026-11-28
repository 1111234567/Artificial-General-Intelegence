"""Continue matched native graphs under two physical receipt schedules."""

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

from . import delayed_binding_inside_fit as parent
from . import receipt_order_inside as game


world = game.world
BIRTHS = parent.BIRTHS
ARMS = ("together_true", "independent_mixed")
STEPS, BATCH, INTERVAL = 192, 24, 64
DIR = world.DATA / "inside-fit"
PLAN = world.EVIDENCE / "inside-plan.md"
PROTOCOL = world.EVIDENCE / "inside-fit-protocol.json"
LOG_COLUMNS = parent.LOG_COLUMNS
ROUTE_COLUMNS = ("site", "query", "door", "room", "endpoint", "displayed_endpoint", "paid")
digest, state_digest, atomic = parent.digest, parent.state_digest, parent.atomic


def path(birth, arm):
    return DIR / f"{arm}-{birth}.pt"


def sample(birth, step, arm):
    scene, order, tape, inverted = world.episodes(birth, step, BATCH)
    e, r = world.starts(birth, step, arm)
    if arm == "together_true":
        inverted = torch.zeros_like(inverted)
    return scene, order, tape, e, r, inverted


def initialize(birth):
    model, head, sha = parent.load(birth, "body")
    model.train().requires_grad_(True)
    head.affine.train().requires_grad_(True)
    return model, head, sha


def source_paths():
    modules = (sys.modules[__name__], game, world, parent, game.inside, game.stream, game.sites.body,
               game.sites.world, game.sites.previous.prior)
    return {Path(m.__file__).relative_to(game.sites.ROOT).as_posix(): digest(m.__file__) for m in modules}


def register():
    world.EVIDENCE.mkdir(parents=True, exist_ok=True)
    parents = {}
    for birth in BIRTHS:
        model, head, sha = initialize(birth)
        parents[str(birth)] = dict(checkpoint=sha, body=state_digest(model.state_dict()),
                                   head=state_digest(head.state_dict()))
    protocol = dict(plan_sha256=digest(PLAN), parent_protocol_sha256=digest(parent.PROTOCOL),
                    sources=source_paths(), parents=parents, births=BIRTHS, arms=ARMS,
                    updates=STEPS, batch=BATCH, visits=world.VISITS, checkpoint_interval=INTERVAL,
                    route_prefix_ticks=world.ROUTE_PREFIX, window_ticks=world.WINDOW,
                    event_ticks=world.PULSE_TICKS, training_starts=world.STARTS,
                    query_exploration=0., exploration=parent.EXPLORATION,
                    learning_rates=(parent.LR, game.sites.previous.prior.LR), gradient_clip_per_group=2.,
                    optimizer="new Adam, foreach=False, fused=False", log_columns=LOG_COLUMNS,
                    route_columns=ROUTE_COLUMNS, backend="CPU", threads_per_worker=1,
                    deterministic=True, torch=str(torch.__version__), numpy=np.__version__)
    content = json.dumps(protocol, indent=2) + "\n"
    if PROTOCOL.is_file():
        if PROTOCOL.read_text(encoding="utf8") != content:
            raise ValueError(f"Registered fit protocol differs at {PROTOCOL}")
    else:
        atomic(PROTOCOL, lambda tmp: tmp.write_text(content, encoding="utf8"))
    return digest(PROTOCOL)


def update(model, head, optimizer, scene, order, tape, endpoint, taste, inverted):
    state, memory = model.start(len(scene)), head.start(len(scene))
    scores, outcomes, lessons, routes, logits = [], [], [], [], []
    for site, draws, e, r, inv in zip(order, tape, endpoint, taste, inverted, strict=True):
        visit = game.visit(model, head, state, memory, scene, site, draws, e, r, inv,
                           exploration=parent.EXPLORATION, teach=True)
        state, memory, receipt = visit.state, visit.memory, visit.receipt
        scores.append(visit.logp)
        outcomes.append(receipt.paid)
        lessons.append(visit.auxiliary)
        routes.append(torch.stack((site, visit.query.side, receipt.door, receipt.room, receipt.endpoint,
                                   receipt.displayed_endpoint, receipt.paid.long()), 1).to(torch.int8))
        logits.append(torch.stack((visit.query.logit.detach(), visit.action_logit.detach()), 1))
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
    return (torch.stack((paid.mean(), policy.detach(), guidance.detach(), *norms)),
            torch.stack(routes), torch.stack(logits))


def signature(birth, arm, model, head, sha):
    return dict(birth=birth, arm=arm, parent=sha, protocol=digest(PROTOCOL),
                initial_body=state_digest(model.state_dict()), initial_head=state_digest(head.state_dict()))


def validate(checkpoint, spec):
    expected = (checkpoint["signature"] == spec
                and checkpoint["step"] in range(INTERVAL, STEPS + 1, INTERVAL)
                and checkpoint["body_sha256"] == state_digest(checkpoint["body"])
                and checkpoint["head_sha256"] == state_digest(checkpoint["head"]))
    if not expected:
        raise ValueError("Incomplete or incompatible receipt-order continuation")


def train(birth, arm):
    game.sites.previous.base.prior_fit.configure("cpu")
    model, head, sha = initialize(birth)
    spec = signature(birth, arm, model, head, sha)
    optimizer = parent.new_optimizer(model, head, "body")
    destination = path(birth, arm)
    start, logs, routes, logits, elapsed = 0, [], [], [], 0.
    if destination.is_file():
        ck = torch.load(destination, weights_only=True, map_location="cpu")
        validate(ck, spec)
        model.load_state_dict(ck["body"], strict=True)
        head.load_state_dict(ck["head"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        if game.sites.previous.optimizer_digest(optimizer) != ck["optimizer_sha256"]:
            raise ValueError("Stored optimizer hash mismatch")
        start, elapsed = ck["step"], ck["seconds"]
        logs, routes, logits = (list(ck[k]) for k in ("logs", "routes", "logits"))
    running = perf_counter()
    for step in range(start + 1, STEPS + 1):
        log, route, logit = update(model, head, optimizer, *sample(birth, step, arm))
        logs.append(log)
        routes.append(route)
        logits.append(logit)
        if step % INTERVAL == 0:
            body, controller = model.state_dict(), head.state_dict()
            seconds = elapsed + perf_counter() - running
            ck = dict(step=step, signature=spec, body=body, head=controller, body_sha256=state_digest(body),
                      head_sha256=state_digest(controller), optimizer=optimizer.state_dict(),
                      optimizer_sha256=game.sites.previous.optimizer_digest(optimizer), logs=torch.stack(logs),
                      routes=torch.stack(routes), logits=torch.stack(logits), seconds=seconds)
            atomic(destination, lambda tmp: torch.save(ck, tmp))
            print(arm, birth, step, ck["logs"][-INTERVAL:].mean(0).tolist(), round(seconds, 2), "s", flush=True)


def load_final(birth, arm):
    model, head, sha = initialize(birth)
    target = path(birth, arm)
    ck = torch.load(target, weights_only=True, map_location="cpu")
    validate(ck, signature(birth, arm, model, head, sha))
    if ck["step"] != STEPS:
        raise ValueError(f"Receipt-order continuation has not finished for {arm} {birth}")
    for name, value in head.inherited.state_dict().items():
        torch.testing.assert_close(ck["head"]["inherited." + name], value, atol=0, rtol=0)
    model.load_state_dict(ck["body"], strict=True)
    head.load_state_dict(ck["head"], strict=True)
    return model.eval().requires_grad_(False), head.eval().requires_grad_(False), digest(target)


def run_all(jobs):
    DIR.mkdir(parents=True, exist_ok=True)
    print("native fit registration", register(), flush=True)
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def run(case):
        birth, arm = case
        with (DIR / f"{arm}-{birth}.log").open("a", encoding="utf8") as output:
            subprocess.run((sys.executable, "-B", "-m", __spec__.name, arm, str(birth), "--worker"),
                           env=env, cwd=game.sites.ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)
        print(arm, birth, "sealed", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, product(BIRTHS, ARMS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS, nargs="?")
    parser.add_argument("birth", type=int, choices=BIRTHS, nargs="?")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.jobs:
        run_all(args.jobs)
    elif args.pilot:
        game.sites.previous.base.prior_fit.configure("cpu")
        for arm in ARMS:
            model, head, _ = initialize(BIRTHS[0])
            start = perf_counter()
            log, _, _ = update(model, head, parent.new_optimizer(model, head, "body"),
                               *sample(BIRTHS[0] + 227_000, 1, arm))
            print(arm, log.tolist(), round(perf_counter() - start, 3), "s", flush=True)
    elif args.arm and args.birth:
        if not args.worker:
            register()
        DIR.mkdir(parents=True, exist_ok=True)
        train(args.birth, args.arm)
    else:
        parser.error("Use --pilot, --jobs N, or specify arm and birth")


if __name__ == "__main__":
    main()
