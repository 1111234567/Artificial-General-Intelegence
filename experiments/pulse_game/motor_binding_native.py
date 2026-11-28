"""Continue the sealed two-site body, limiting the motor arm to its native intake."""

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

from . import fork_lesson_native_request, fork_lesson_whatif, fork_lesson_world, native_rehearsal_graph
from . import native_rehearsal_trial
from . import running_start_credit as credit
from . import running_start_sites as sites


ROOT = sites.ROOT
DATA = ROOT / "data/motor-binding-20261121/native-fit"
EVIDENCE = ROOT / "docs/evidence/motor-binding-20261121"
PLAN = EVIDENCE / "native-fit-plan.md"
REGISTRATION = EVIDENCE / "native-fit-protocol.json"
BIRTHS = sites.previous.BIRTHS
KINDS = ("motor", "whole")
STEPS, BATCH, VISITS, SAVE_EVERY = 512, 32, 6, 64
EXPLORATION = credit.direct.EXPLORATION
DOMAIN, PILOT_DOMAIN = 91521101, 91521102
MOTOR = slice(10, 12)
WORLD_COLUMNS = ("goal_order", "best_A", "best_B", "site_flip", "room_flip")
ROUTE_COLUMNS = ("site", "query", "door", "room", "endpoint", "paid", "prior_receipt_target")
LOGIT_COLUMNS = ("query", "action")
CURVE_COLUMNS = ("paid", "policy", "prior_receipt_bce", "gradient_norm_before_clip")
REGION = sites.world.REGION
digest, state_digest, atomic = sites.previous.digest, sites.previous.state_digest, sites.previous.atomic


def path(birth, kind):
    return DATA / f"{kind}-{birth}.pt"


def ledger_path(birth, kind):
    return path(birth, kind).with_suffix(".ledger.pt")


def allow_motor(model):
    """Enumerate exactly the original mask-present primary motor afferents and two biases."""
    weight = torch.zeros_like(model.weight, dtype=torch.bool)
    weight[MOTOR] = model.mask[MOTOR]
    bias = torch.zeros_like(model.bias, dtype=torch.bool)
    bias[MOTOR] = True
    return {"weight": weight, "bias": bias}


def fixed_digest(state, allow):
    return state_digest({name: value[~allow[name]] if name in allow else value for name, value in state.items()})


def mask_description(model, allow):
    primary = allow["weight"][:, :REGION].nonzero().tolist()
    bridge = allow["weight"][:, REGION:].nonzero().tolist()
    return {
        "weight_indices_receiver_sender": allow["weight"].nonzero().tolist(),
        "bias_indices": allow["bias"].nonzero().flatten().tolist(),
        "primary_intra_coefficients_also_used_by_replica": len(primary),
        "shared_replica_pairs_receiver_sender": [[row + REGION, col + REGION] for row, col in primary],
        "replica_to_primary_bridge_coefficients": len(bridge),
        "total_mutable_scalars": sum(int(mask.sum()) for mask in allow.values()),
        "mask_state_sha256": state_digest(allow),
        "frozen_initial_sha256": fixed_digest(model.state_dict(), allow),
    }


def specification():
    parents = {}
    for birth in BIRTHS:
        model, protocol, sha = credit.load(birth)
        parents[str(birth)] = dict(path=credit.path(birth).relative_to(ROOT).as_posix(), sha256=sha,
                                   state_sha256=state_digest(model.state_dict()), source_protocol=protocol,
                                   motor=mask_description(model, allow_motor(model)))
    optimizer = sites.previous.new_optimizer(model)
    group = {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}
    sources = (sys.modules[__name__], credit, credit.direct, sites, sites.body, sites.world, sites.world.reroute,
               fork_lesson_native_request, fork_lesson_whatif, fork_lesson_world, native_rehearsal_graph,
               native_rehearsal_trial, sites.previous, sites.previous.prior)
    return dict(plan_sha256=digest(PLAN), source_sha256={
        Path(source.__file__).resolve().relative_to(ROOT).as_posix(): digest(source.__file__) for source in sources
    }, parents=parents, births=BIRTHS, kinds=KINDS, updates=STEPS, batch=BATCH, visits=VISITS,
        checkpoint_every=SAVE_EVERY, round_ticks=sites.ROUND_TICKS, visits_per_place=3,
        seed=[DOMAIN, "birth", "one_based_update"], smoke_domain=PILOT_DOMAIN,
        logits=LOGIT_COLUMNS, worlds=WORLD_COLUMNS, routes=ROUTE_COLUMNS, curve=CURVE_COLUMNS,
        exploration=EXPLORATION, optimizer=dict(name=type(optimizer).__name__, inherited=False, **group),
        clip_norm=sites.previous.prior.CLIP, clip_parameters="all unmasked gradient entries, global L2",
        teacher="previous same-site physical door if receipt +1, opposite door if -1; mean BCE on four revisits",
        policy="mean query+door log likelihood times return-to-go minus leave-one-life-out batch mean",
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


def sample(birth, step, *, pilot=False):
    rng = np.random.default_rng([PILOT_DOMAIN if pilot else DOMAIN, birth, step])
    table = rng.integers([6, 2, 2, 2, 2], size=(BATCH, len(WORLD_COLUMNS)))
    order = np.take_along_axis(np.tile([0, 0, 0, 1, 1, 1], (BATCH, 1)),
                               rng.random((BATCH, VISITS)).argsort(1), axis=1)
    draws = rng.random((VISITS, BATCH, len(LOGIT_COLUMNS)), dtype=np.float32)
    return sites.make_game(table), torch.from_numpy(table).to(torch.int8), torch.from_numpy(order.T), torch.from_numpy(draws)


def initialize(birth, kind):
    model, _, parent_sha = credit.load(birth)
    allow = allow_motor(model)
    model.requires_grad_(kind == "whole").train()
    if kind == "motor":
        for name, parameter in model.named_parameters():
            if name in allow:
                parameter.requires_grad_(True)
    return model, allow, parent_sha


def update(model, optimizer, scene, order, draws, allow=None):
    previous_good = torch.full_like(scene.best, -1)
    rows = torch.arange(len(scene))
    state = model.start(len(scene))
    scores, receipts, teacher_losses, routes, logits = [], [], [], [], []
    for site, pair in zip(order, draws, strict=True):
        target = previous_good[rows, site]
        state, receipt, query, action = sites.visit(model, state, scene, site, pair, EXPLORATION)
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
    if allow is not None:
        parameters = dict(model.named_parameters())
        for name, mask in allow.items():
            parameters[name].grad.masked_fill_(~mask, 0.)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), sites.previous.prior.CLIP, error_if_nonfinite=True)
    optimizer.step()
    curve = torch.stack((paid.mean(), policy.detach(), teaching.detach(), norm.detach()))
    return curve, torch.stack(routes), torch.stack(logits)


def signature(birth, kind, parent_sha):
    return dict(birth=birth, kind=kind, parent_sha256=parent_sha, protocol_sha256=digest(REGISTRATION))


def verify_optimizer_mask(model, optimizer, allow):
    for name, param in model.named_parameters():
        state = optimizer.state.get(param, {})
        if name in allow:
            for moment in ("exp_avg", "exp_avg_sq"):
                if torch.count_nonzero(state[moment][~allow[name]]):
                    raise ValueError(f"Optimizer moment leaked outside {name}'s native motor entries")
        elif state or param.grad is not None:
            raise ValueError(f"Motor-only optimizer reached frozen parameter {name}")


def train(birth, kind):
    sites.previous.base.prior_fit.configure("cpu")
    model, allow, parent_sha = initialize(birth, kind)
    run = signature(birth, kind, parent_sha)
    original = {name: value.detach().clone() for name, value in model.state_dict().items()}
    initial_sha = state_digest(original)
    frozen_sha = fixed_digest(original, allow)
    optimizer = sites.previous.new_optimizer(model)
    curve = torch.empty(STEPS, len(CURVE_COLUMNS))
    worlds = torch.empty(STEPS, BATCH, len(WORLD_COLUMNS), dtype=torch.int8)
    routes = torch.empty(STEPS, VISITS, BATCH, len(ROUTE_COLUMNS), dtype=torch.int8)
    logits = torch.empty(STEPS, VISITS, BATCH, len(LOGIT_COLUMNS))
    tapes = torch.empty_like(logits)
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
            raise ValueError(f"Incompatible resume checkpoint in {ledger}")
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if sites.previous.optimizer_digest(optimizer) != saved["optimizer_sha256"]:
            raise ValueError(f"Optimizer digest mismatch in {ledger}")
        if kind == "motor":
            verify_optimizer_mask(model, optimizer, allow)
            if fixed_digest(model.state_dict(), allow) != frozen_sha:
                raise ValueError(f"Frozen state mismatch in {ledger}")
        curve[:start], worlds[:start], routes[:start] = saved["curve"], saved["worlds"], saved["routes"]
        logits[:start], tapes[:start], checks = saved["logits"], saved["draws"], saved["checks"]
        if start == STEPS and path(birth, kind).is_file():
            load_final(birth, kind)
            return

    running = perf_counter()
    for step in range(start + 1, STEPS + 1):
        scene, world_rows, order, draws = sample(birth, step)
        curve[step - 1], routes[step - 1], logits[step - 1] = update(
            model, optimizer, scene, order, draws, allow if kind == "motor" else None,
        )
        worlds[step - 1], tapes[step - 1] = world_rows, draws
        if step % SAVE_EVERY == 0:
            state = model.state_dict()
            checksum = state_digest(state)
            fixed = fixed_digest(state, allow)
            if kind == "motor":
                verify_optimizer_mask(model, optimizer, allow)
                if fixed != frozen_sha:
                    raise ValueError(f"Frozen state changed in {kind} {birth} at update {step}")
            optimizer_sha = sites.previous.optimizer_digest(optimizer)
            checks.append(dict(step=step, state_sha256=checksum, optimizer_sha256=optimizer_sha,
                               outside_motor_sha256=fixed))
            seconds = elapsed + perf_counter() - running
            payload = dict(signature=run, step=step, state=state, state_sha256=checksum,
                           initial_sha256=initial_sha, optimizer=optimizer.state_dict(), optimizer_sha256=optimizer_sha,
                           checks=checks, seconds=seconds, curve=curve[:step].clone(), worlds=worlds[:step].clone(),
                           routes=routes[:step].clone(), logits=logits[:step].clone(), draws=tapes[:step].clone())
            atomic(ledger, lambda target: torch.save(payload, target))
            print(kind, birth, step, curve[step - SAVE_EVERY:step].mean(0).tolist(), round(seconds, 2), "s", flush=True)

    state = model.state_dict()
    final = dict(signature=run, step=STEPS, state=state, initial_sha256=initial_sha,
                 state_sha256=state_digest(state), ledger_sha256=digest(ledger))
    atomic(path(birth, kind), lambda target: torch.save(final, target))


def load_final(birth, kind):
    """Load the original live graph without the training-only teacher or mask machinery."""
    if birth not in BIRTHS or kind not in KINDS:
        raise ValueError("Unknown native motor birth or condition")
    target = path(birth, kind)
    saved = torch.load(target, weights_only=True, map_location="cpu")
    model, _, parent_sha = credit.load(birth)
    if (saved["signature"] != signature(birth, kind, parent_sha) or saved["step"] != STEPS
            or saved["initial_sha256"] != state_digest(model.state_dict())):
        raise ValueError(f"Unfinished or incompatible continuation in {target}")
    if kind == "motor":
        allow = allow_motor(model)
        if fixed_digest(model.state_dict(), allow) != fixed_digest(saved["state"], allow):
            raise ValueError(f"State outside native motor entries changed in {target}")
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
        raise RuntimeError("Native motor workers failed. See the corresponding logs.")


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
        for kind in KINDS:
            model, allow, _ = initialize(BIRTHS[0], kind)
            before = fixed_digest(model.state_dict(), allow)
            optimizer = sites.previous.new_optimizer(model)
            started = perf_counter()
            for step in (1, 2):
                scene, _, order, draws = sample(BIRTHS[0], step, pilot=True)
                update(model, optimizer, scene, order, draws, allow if kind == "motor" else None)
            if kind == "motor":
                verify_optimizer_mask(model, optimizer, allow)
                if fixed_digest(model.state_dict(), allow) != before:
                    raise ValueError("Pilot changed state outside native motor entries")
            print(kind, "two smoke updates", round(perf_counter() - started, 3), "s", flush=True)
    elif args.kind and args.birth:
        if not args.worker:
            register()
        train(args.birth, args.kind)
    else:
        parser.error("Use --register, --pilot, --jobs N, or specify kind and birth")


if __name__ == "__main__":
    main()
