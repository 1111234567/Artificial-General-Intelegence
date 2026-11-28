"""Fit the original two-site body under paired fixed and varied receipt delay."""

from argparse import ArgumentParser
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
from torch.nn import functional as F

from . import fork_lesson_native_request, fork_lesson_whatif, fork_lesson_world
from . import native_rehearsal_graph, native_rehearsal_trial
from . import running_start_credit as credit, running_start_sites as sites


ROOT = sites.ROOT
DATA = ROOT / "data/delayed-binding-20261121/native-fit"
EVIDENCE = ROOT / "docs/evidence/delayed-binding-20261121"
PLAN = EVIDENCE / "native-fit-plan.md"
REGISTRATION = EVIDENCE / "native-fit-protocol.json"
BIRTHS = sites.previous.BIRTHS
KINDS = ("variable", "fixed")
STEPS, BATCH, VISITS, SAVE_EVERY = 384, 32, 6, 64
LEVELS, FIXED = (0, 4, 12, 24), 10
DOMAIN, PILOT_DOMAIN = 91521171, 91521172
EXPLORATION = credit.direct.EXPLORATION
WORLD_COLUMNS = ("goal_order", "best_A", "best_B", "site_flip", "room_flip")
ROUTE_COLUMNS = ("site", "query", "door", "room", "endpoint", "paid", "prior_receipt_target")
LOGIT_COLUMNS = ("query", "action")
CURVE_COLUMNS = ("paid", "policy", "prior_receipt_bce", "preclip_gradient_l2")
PLASTIC_PARAMETERS = ("keep_logit", "gate", "post_bias", "edit_rate",
                      "adopt_bias", "adopt_receiver", "adopt_sender")
digest, state_digest, atomic = sites.previous.digest, sites.previous.state_digest, sites.previous.atomic


def physical(state, game, site, action, model, *, extra=0, hide=False):
    """Advance the chosen route, with extra zero ticks just before receipt."""
    if extra == 0:
        return sites.physical(state, game, site, action, model, hide=hide)
    if not isinstance(extra, int) or extra < 0:
        raise ValueError("Extra delay must be a nonnegative integer")
    world = sites.world
    room = action ^ game.room_flip
    best = game.best.gather(1, site[:, None]).squeeze(1)
    endpoint = torch.where(action == best, game.goals.argmax(1), game.goals.argmin(1))
    paid = game.goals.gather(1, endpoint[:, None]).squeeze(1)
    state = model.advance(state, world.senses(state, door=action), 1)
    state = model.advance(state, world.senses(state, room=room), 2)
    state = model.advance(state, world.senses(state), 3 + extra)
    last = world.senses(state, room=room) if hide else world.senses(state, room=room, endpoint=endpoint, paid=paid)
    return model.advance(state, last, 2), world.Outcome(action, room, endpoint, paid)


def visit(model, state, game, site, draws, exploration=0., *, extra=0, hide=False):
    ready = sites.prepare(model, state, game, site)
    query = sites.world.select(model, ready, draws[:, 0], exploration)
    trial = sites.body.try_side(model, ready, query.side)
    action = sites.world.select(model, trial.final, draws[:, 1], exploration)
    state, receipt = physical(trial.final, game, site, action.side, model, extra=extra, hide=hide)
    return state, receipt, query, action


def schedule(birth, step, kind, *, pilot=False):
    """Balance every visit rank over each four updates; keep a batch in lockstep."""
    if kind == "fixed":
        return (FIXED,) * VISITS
    if kind != "variable":
        raise ValueError(f"Unknown receipt-delay condition {kind!r}")
    block, index = divmod(step - 1, len(LEVELS))
    rng = np.random.default_rng([PILOT_DOMAIN if pilot else DOMAIN, birth, block, 1])
    return tuple(int(rng.permutation(LEVELS)[index]) for _ in range(VISITS))


def sample(birth, step, *, pilot=False):
    rng = np.random.default_rng([PILOT_DOMAIN if pilot else DOMAIN, birth, step, 0])
    table = rng.integers([6, 2, 2, 2, 2], size=(BATCH, len(WORLD_COLUMNS)))
    order = np.take_along_axis(np.tile((0, 0, 0, 1, 1, 1), (BATCH, 1)),
                               rng.random((BATCH, VISITS)).argsort(1), axis=1)
    draws = rng.random((VISITS, BATCH, len(LOGIT_COLUMNS)), dtype=np.float32)
    return sites.make_game(table), torch.from_numpy(table).to(torch.int8), torch.from_numpy(order.T), torch.from_numpy(draws)


def path(birth, kind):
    return DATA / f"{kind}-{birth}.pt"


def ledger_path(birth, kind):
    return path(birth, kind).with_suffix(".ledger.pt")


def specification():
    parents = {}
    for birth in BIRTHS:
        model, protocol, sha = credit.load(birth)
        parents[str(birth)] = dict(path=credit.path(birth).relative_to(ROOT).as_posix(), sha256=sha,
                                   state_sha256=state_digest(model.state_dict()), source_protocol=protocol)
    optimizer = sites.previous.new_optimizer(model)
    optimizer_options = {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}
    sources = (sys.modules[__name__], credit, credit.direct, sites, sites.body, sites.world, sites.world.reroute,
               fork_lesson_native_request, fork_lesson_whatif, fork_lesson_world, native_rehearsal_graph,
               native_rehearsal_trial, sites.previous, sites.previous.prior)
    return dict(plan_sha256=digest(PLAN), source_sha256={
        Path(source.__file__).resolve().relative_to(ROOT).as_posix(): digest(source.__file__) for source in sources
    }, parents=parents, births=BIRTHS, kinds=KINDS, updates=STEPS, batch=BATCH, visits=VISITS,
        checkpoint_every=SAVE_EVERY, round_ticks=sites.ROUND_TICKS, visits_per_place=3,
        variable_extra_ticks=LEVELS, fixed_extra_ticks=FIXED, extra_ticks_per_life_position_per_four_updates=sum(LEVELS),
        insertion="after three original blank route ticks, before two endpoint/taste ticks",
        input="zero on every original port, native advance including within-life plasticity",
        paired_tape_seed=[DOMAIN, "birth", "one_based_update", 0],
        variable_delay_seed=[DOMAIN, "birth", "zero_based_four_update_block", 1],
        smoke_domain=PILOT_DOMAIN, worlds=WORLD_COLUMNS, routes=ROUTE_COLUMNS, logits=LOGIT_COLUMNS,
        curve=CURVE_COLUMNS, parameter_gradient_order=[name for name, _ in model.named_parameters()],
        parameter_shapes={name: list(p.shape) for name, p in model.named_parameters()},
        plastic_parameters=PLASTIC_PARAMETERS, exploration=EXPLORATION,
        optimizer=dict(name=type(optimizer).__name__, inherited=False, **optimizer_options),
        clip_norm=sites.previous.prior.CLIP,
        teacher="mean door BCE only on four revisits, target from the earlier same-place realized outcome",
        policy="mean query+door log likelihood times physical return-to-go minus other lives' mean",
        teacher_weight=1., backend="CPU", threads_per_worker=1, deterministic=True, dtype="float32",
        torch=str(torch.__version__), numpy=np.__version__)


def register():
    content = json.dumps(specification(), ensure_ascii=False, indent=2) + "\n"
    if REGISTRATION.exists():
        if REGISTRATION.read_text(encoding="utf8") != content:
            raise ValueError(f"Current fit inputs differ from {REGISTRATION}")
    else:
        REGISTRATION.parent.mkdir(parents=True, exist_ok=True)
        atomic(REGISTRATION, lambda target: target.write_text(content, encoding="utf8"))
    return digest(REGISTRATION)


def initialize(birth):
    model, _, parent_sha = credit.load(birth)
    return model.requires_grad_(True).train(), parent_sha


def update(model, optimizer, scene, order, draws, delays):
    previous_good = torch.full_like(scene.best, -1)
    rows = torch.arange(len(scene))
    state = model.start(len(scene))
    scores, receipts, teacher_losses, routes, logits = [], [], [], [], []
    for site, pair, delay in zip(order, draws, delays, strict=True):
        target = previous_good[rows, site]
        state, receipt, query, action = visit(model, state, scene, site, pair, EXPLORATION, extra=delay)
        has_receipt = target >= 0
        teacher_losses.append(F.binary_cross_entropy_with_logits(
            action.logit[has_receipt], target[has_receipt].float(), reduction="sum",
        ))
        previous_good[rows, site] = torch.where(receipt.paid > 0, receipt.door, 1 - receipt.door)
        scores.append(query.loglikelihood + action.loglikelihood)
        receipts.append(receipt.paid)
        routes.append(torch.stack((site, query.side, receipt.door, receipt.room, receipt.endpoint,
                                   receipt.paid.long(), target), 1).to(torch.int8))
        logits.append(torch.stack((query.logit.detach(), action.logit.detach()), 1))
    paid = torch.stack(receipts)
    returns = paid.flip((0,)).cumsum(0).flip((0,))
    advantage = (returns - returns.mean(1, keepdim=True)) * (len(scene) / (len(scene) - 1))
    policy = -(torch.stack(scores) * advantage).mean()
    teaching = torch.stack(teacher_losses).sum() / ((VISITS - 2) * len(scene))
    optimizer.zero_grad(set_to_none=True)
    (policy + teaching).backward()
    gradients = torch.stack([p.grad.detach().norm() for p in model.parameters()])
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), sites.previous.prior.CLIP, error_if_nonfinite=True)
    optimizer.step()
    curve = torch.stack((paid.mean(), policy.detach(), teaching.detach(), norm.detach()))
    return dict(curve=curve, gradients=gradients, routes=torch.stack(routes), logits=torch.stack(logits))


def signature(birth, kind, parent_sha):
    return dict(birth=birth, kind=kind, parent_sha256=parent_sha, protocol_sha256=digest(REGISTRATION))


def train(birth, kind):
    sites.previous.base.prior_fit.configure("cpu")
    model, parent_sha = initialize(birth)
    run = signature(birth, kind, parent_sha)
    initial_sha = state_digest(model.state_dict())
    optimizer = sites.previous.new_optimizer(model)
    history = dict(
        curve=torch.empty(STEPS, len(CURVE_COLUMNS)),
        gradients=torch.empty(STEPS, len(tuple(model.parameters()))),
        worlds=torch.empty(STEPS, BATCH, len(WORLD_COLUMNS), dtype=torch.int8),
        routes=torch.empty(STEPS, VISITS, BATCH, len(ROUTE_COLUMNS), dtype=torch.int8),
        logits=torch.empty(STEPS, VISITS, BATCH, len(LOGIT_COLUMNS)),
        draws=torch.empty(STEPS, VISITS, BATCH, len(LOGIT_COLUMNS)),
        delays=torch.empty(STEPS, VISITS, dtype=torch.int8),
    )
    checks = []
    start, elapsed = 0, 0.
    ledger = ledger_path(birth, kind)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    if ledger.is_file():
        saved = torch.load(ledger, weights_only=True, map_location="cpu")
        start, elapsed = saved["step"], saved["seconds"]
        if (saved["signature"] != run or saved["initial_sha256"] != initial_sha
                or start not in range(SAVE_EVERY, STEPS + 1, SAVE_EVERY)
                or state_digest(saved["state"]) != saved["state_sha256"]):
            raise ValueError(f"Incompatible continuation ledger in {ledger}")
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if sites.previous.optimizer_digest(optimizer) != saved["optimizer_sha256"]:
            raise ValueError(f"Optimizer digest mismatch in {ledger}")
        for key, value in history.items():
            value[:start] = saved[key]
        checks = saved["checks"]
        if start == STEPS and path(birth, kind).is_file():
            load_final(birth, kind)
            return

    running = perf_counter()
    for step in range(start + 1, STEPS + 1):
        scene, worlds, order, draws = sample(birth, step)
        delays = schedule(birth, step, kind)
        results = update(model, optimizer, scene, order, draws, delays)
        for key, value in results.items():
            history[key][step - 1] = value
        history["worlds"][step - 1] = worlds
        history["draws"][step - 1] = draws
        history["delays"][step - 1] = torch.tensor(delays, dtype=torch.int8)
        if step % SAVE_EVERY == 0:
            state = model.state_dict()
            state_sha = state_digest(state)
            optimizer_sha = sites.previous.optimizer_digest(optimizer)
            checks.append(dict(step=step, state_sha256=state_sha, optimizer_sha256=optimizer_sha))
            seconds = elapsed + perf_counter() - running
            payload = dict(signature=run, step=step, state=state, state_sha256=state_sha,
                           initial_sha256=initial_sha, optimizer=optimizer.state_dict(), optimizer_sha256=optimizer_sha,
                           checks=checks, seconds=seconds, **{key: value[:step].clone() for key, value in history.items()})
            atomic(ledger, lambda target: torch.save(payload, target))
            print(kind, birth, step, history["curve"][step - SAVE_EVERY:step].mean(0).tolist(),
                  round(seconds, 2), "s", flush=True)

    state = model.state_dict()
    final = dict(signature=run, step=STEPS, state=state, initial_sha256=initial_sha,
                 state_sha256=state_digest(state), ledger_sha256=digest(ledger))
    atomic(path(birth, kind), lambda target: torch.save(final, target))


def load_final(birth, kind="variable"):
    """Load frozen slow weights into the original live, locally plastic body."""
    if birth not in BIRTHS or kind not in KINDS:
        raise ValueError("Unknown native delay birth or condition")
    target = path(birth, kind)
    saved = torch.load(target, weights_only=True, map_location="cpu")
    model, _, parent_sha = credit.load(birth)
    if (saved["signature"] != signature(birth, kind, parent_sha) or saved["step"] != STEPS
            or saved["initial_sha256"] != state_digest(model.state_dict())):
        raise ValueError(f"Unfinished or incompatible continuation in {target}")
    model.load_state_dict(saved.pop("state"), strict=True)
    if state_digest(model.state_dict()) != saved["state_sha256"]:
        raise ValueError(f"Invalid final state digest in {target}")
    return model.eval().requires_grad_(False), saved, digest(target)


def run_all(jobs):
    registration = register()
    DATA.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    print("registration", registration, flush=True)

    def run(case):
        birth, kind = case
        log = DATA / f"{kind}-{birth}.log"
        with log.open("a", encoding="utf8") as stream:
            result = subprocess.run((sys.executable, "-m", __spec__.name, kind, str(birth), "--worker"),
                                    cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        print(kind, birth, result.returncode, log, flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run, product(BIRTHS, KINDS)))
    if any(results):
        raise RuntimeError("Native delay workers failed. See the corresponding logs.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("kind", nargs="?", choices=KINDS)
    parser.add_argument("birth", nargs="?", type=int, choices=BIRTHS)
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--worker", action="store_true", help="Use the supervisor's validated registration")
    args = parser.parse_args()
    if args.register:
        print(register())
    elif args.jobs:
        run_all(args.jobs)
    elif args.pilot:
        sites.previous.base.prior_fit.configure("cpu")
        birth = BIRTHS[0]
        for kind in KINDS:
            model, _ = initialize(birth)
            optimizer = sites.previous.new_optimizer(model)
            scene, _, order, draws = sample(birth, 1, pilot=True)
            started = perf_counter()
            result = update(model, optimizer, scene, order, draws, schedule(birth, 1, kind, pilot=True))
            print(kind, "one smoke update", round(perf_counter() - started, 3), "s", result["curve"].tolist())
    elif args.kind and args.birth:
        if not args.worker:
            register()
        train(args.birth, args.kind)
    else:
        parser.error("Use --register, --pilot, --jobs N, or specify kind and birth")


if __name__ == "__main__":
    main()
