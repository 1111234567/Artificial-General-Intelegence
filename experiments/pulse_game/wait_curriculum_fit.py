"""Continue two courses with equal total wait time and paired physical lives."""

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

from . import demand_recall_fit as prior
from . import demand_recall_model as recall
from . import double_visit_fit as base
from . import double_visit_world as world


ROOT = prior.ROOT
FIT_ROOT = ROOT / "data/wait-curriculum-20261120"
EVIDENCE = ROOT / "docs/evidence/wait-curriculum-20261120"
PROTOCOL = EVIDENCE / "fit-protocol.json"
BIRTHS, BATCH, EASY_STEPS = prior.BIRTHS, prior.BATCH, prior.EASY_STEPS
STEPS, CHECKPOINT_EVERY = 1024, prior.CHECKPOINT_EVERY
DOMAIN = 37120139
PARENT_CONDITION = "active"
SCHEDULES = {"wide": (0, 6, 24, 48), "narrow": (19, 19, 20, 20)}
CONDITIONS = tuple(SCHEDULES)
LEDGER_WORLD, LEDGER_TRACE, METRICS = prior.LEDGER_WORLD, prior.LEDGER_TRACE, prior.METRICS
digest, state_digest, atomic = prior.digest, prior.state_digest, prior.atomic
new_optimizer, optimizer_digest = prior.new_optimizer, prior.optimizer_digest


def destination(birth, condition, root=FIT_ROOT):
    return Path(root) / f"fit-{condition}-{birth}.pt"


def ledger_path(birth, condition, root=FIT_ROOT):
    return Path(root) / f"fit-ledger-{condition}-{birth}.pt"


def initial_model(birth):
    model, _, _ = prior.load_final(birth, PARENT_CONDITION)
    return model.requires_grad_(True).train()


def signature(birth, condition, protocol):
    return {"birth": birth, "condition": condition, "protocol_sha256": protocol}


def specification():
    parent_registration = prior.register()
    parent_spec = json.loads(prior.PROTOCOL.read_text(encoding="utf8"))
    traces = {}
    for birth in BIRTHS:
        model, metadata, sha = prior.load_final(birth, PARENT_CONDITION)
        traces[str(birth)] = {
            "path": prior.destination(birth, PARENT_CONDITION).relative_to(ROOT).as_posix(),
            "sha256": sha, "state_sha256": state_digest(model.state_dict()),
            "update": metadata["step"],
        }
    return {
        "plan_sha256": digest(EVIDENCE / "fit-plan.md"),
        "births": BIRTHS, "updates": STEPS, "batch": BATCH, "easy_updates": EASY_STEPS,
        "checkpoint_interval": CHECKPOINT_EVERY, "wait_schedules": SCHEDULES,
        "wait_budget_per_four_updates_per_row": 78,
        "wait_seed": [DOMAIN, "birth", "zero_based_four_step_block", 2],
        "world_seed": [DOMAIN, "birth", "one_based_step", 0],
        "motor_seed": [DOMAIN, "birth", "one_based_step", 1],
        "slot_permutation_shared_by_conditions": True,
        "wait_location": "after both visits and checks, before goal", "wait_sensory_input": "all zeros",
        "clock": parent_spec["clock"], "clock_input_to_body": False,
        "calibration_clock": parent_spec["calibration_clock"],
        "world_columns": LEDGER_WORLD, "trace_columns": LEDGER_TRACE, "curve_columns": METRICS,
        "training_maps": prior.TRAINING_MAPS, "heldout_maps": prior.HELDOUT_MAPS,
        "inheritance": {"condition": PARENT_CONDITION, "protocol_sha256": parent_registration,
                        "optimizer_inherited": False, "files": traces},
        "source": "live", "nodes": parent_spec["nodes"],
        "parameter_shapes": {key: list(value.shape) for key, value in model.named_parameters()},
        "objective": parent_spec["objective"] | {"conditions_with_identity": CONDITIONS},
        **{key: parent_spec[key] for key in ("exploration", "optimizer", "backend", "threads_per_worker",
                                            "deterministic", "dtype", "torch", "numpy")},
        "source_sha256": parent_spec["source_sha256"] | {
            Path(__file__).relative_to(ROOT).as_posix(): digest(__file__),
        },
    }


def register():
    content = json.dumps(specification(), indent=2, ensure_ascii=False) + "\n"
    if PROTOCOL.exists():
        if PROTOCOL.read_text(encoding="utf8") != content:
            raise ValueError(f"Current inputs differ from the frozen protocol {PROTOCOL}")
    else:
        atomic(PROTOCOL, lambda path: path.write_text(content, encoding="utf8"))
    return digest(PROTOCOL)


def wait_schedule(birth, condition):
    durations = np.array(SCHEDULES[condition], dtype=np.int8)
    slots = np.stack([np.random.default_rng([DOMAIN, birth, block, 2]).permutation(4)
                      for block in range(STEPS // 4)])
    return torch.from_numpy(durations[slots].ravel())


def episode(birth, step):
    scene = world.scenes([DOMAIN, birth, step, 0], BATCH, easy=step <= EASY_STEPS)
    if world.heldout_map(scene).any():
        raise AssertionError("Held-out old map on the training tape")
    draws = np.random.default_rng([DOMAIN, birth, step, 1]).random((2, BATCH), dtype=np.float32)
    return scene, *torch.from_numpy(draws)


def waited_state(model, history, wait):
    return model.advance(history, world.senses(history), wait) if wait else history


def update(model, optimizer, scene, query_draw, action_draw, wait, *, check_grad=False):
    # Keep demand_recall_fit.update's loss and trace. The added state transition stays on the same graph.
    shared = world.history(model, scene)
    ready = world.prepare(model, scene, shared=waited_state(model, shared, wait))
    query = world.select(model, ready, query_draw, prior.QUERY_EXPLORATION)
    trial = recall.try_side(model, ready, query.side)
    action = world.select(model, trial.final, action_draw, prior.ACTION_EXPLORATION)
    with torch.no_grad():
        outcome = world.settle(model, trial.final, scene, action)
        eligible = query.side.eq(action.side)
        propensity = torch.where(query.side.bool(), action.probability, 1. - action.probability)
        weights = eligible / propensity
        room_target = (2 * outcome.room - 1).to(trial.mid)
        endpoint_target = outcome.endpoint.masked_fill(~eligible, 0)
        advantage = (outcome.paid - outcome.paid.mean()) * len(scene) / (len(scene) - 1)

    weighted = base.weighted
    policy = -((query.loglikelihood + action.loglikelihood) * advantage).mean()
    payoff = weighted((trial.forecast - outcome.paid).square(), weights)
    room = weighted((trial.mid - room_target).square(), weights)
    identity = weighted(F.cross_entropy(trial.endpoint_logits, endpoint_target, reduction="none"), weights)
    objective = policy + payoff + room + base.IDENTITY_WEIGHT * identity
    gradient = base.gradient_evidence(shared, trial, dict(payoff=payoff, room=room, policy=policy,
                                                          identity=identity)) if check_grad else None
    optimizer.zero_grad(set_to_none=True)
    objective.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), prior.CLIP, error_if_nonfinite=True, foreach=False)
    optimizer.step()
    with torch.no_grad():
        room_accuracy = weighted(trial.mid.ge(0).eq(outcome.room.bool()).to(weights), weights)
        identity_accuracy = weighted(trial.endpoint_logits.argmax(1).eq(outcome.endpoint).to(weights), weights)
        curve = torch.stack((outcome.paid.mean(), eligible.float().mean(), payoff, room, room_accuracy,
                             identity, identity_accuracy, policy, grad_norm))
        read = trial.read
        trace = torch.column_stack((query_draw, query.probability, query.side, action_draw, action.probability,
                                   action.side, outcome.room, outcome.endpoint, outcome.paid, trial.mid,
                                   trial.forecast, trial.endpoint_logits, eligible, weights,
                                   outcome.endpoint.masked_fill(~eligible, -1), query.logit, action.logit,
                                   read.gate, read.address.norm(dim=1), read.matrix.flatten(1).norm(dim=1),
                                   read.response.norm(dim=1), read.current.norm(dim=1)))
    return curve, trace, gradient


def train(birth, condition):
    base.prior_fit.configure("cpu")
    run = signature(birth, condition, digest(PROTOCOL))
    model = initial_model(birth)
    beginning = state_digest(model.state_dict())
    optimizer = new_optimizer(model)
    pauses = wait_schedule(birth, condition)
    curve = torch.empty(STEPS, len(METRICS))
    worlds = torch.empty(STEPS, BATCH, len(LEDGER_WORLD), dtype=torch.int8)
    trace = torch.empty(STEPS, BATCH, len(LEDGER_TRACE))
    checks, start, elapsed = {}, 0, 0.
    ledger = ledger_path(birth, condition)

    if ledger.is_file():
        saved = torch.load(ledger, weights_only=True, map_location="cpu")
        start, elapsed = saved["step"], saved["seconds"]
        if (saved["signature"] != run or saved["initial_sha256"] != beginning
                or start < 1 or start > STEPS or state_digest(saved["state"]) != saved["state_sha256"]
                or not torch.equal(saved["waits"], pauses[:start])):
            raise ValueError(f"Incompatible resumable checkpoint in {ledger}")
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if optimizer_digest(optimizer) != saved["optimizer_sha256"]:
            raise ValueError(f"Invalid optimizer state in {ledger}")
        curve[:start], worlds[:start], trace[:start] = saved["curve"], saved["worlds"], saved["trace"]
        checks = saved["checks"]

    running = perf_counter()
    for step in range(start + 1, STEPS + 1):
        scene, query_draw, action_draw = episode(birth, step)
        wait = int(pauses[step - 1])
        curve[step - 1], trace[step - 1], evidence = update(
            model, optimizer, scene, query_draw, action_draw, wait, check_grad=step <= 4,
        )
        worlds[step - 1] = base.world_rows(scene)
        if evidence is not None:
            checks[str(step)] = {"wait": wait, "pre_wait_gradient": evidence,
                                 "state_sha256": state_digest(model.state_dict()),
                                 "optimizer_sha256": optimizer_digest(optimizer)}
        if step % CHECKPOINT_EVERY == 0 or step == STEPS:
            seconds = elapsed + perf_counter() - running
            state = model.state_dict()
            payload = dict(signature=run, initial_sha256=beginning, step=step, state=state,
                           state_sha256=state_digest(state), optimizer=optimizer.state_dict(),
                           optimizer_sha256=optimizer_digest(optimizer), seconds=seconds, checks=checks,
                           waits=pauses[:step].clone(), curve=curve[:step].clone(),
                           worlds=worlds[:step].clone(), trace=trace[:step].clone())
            atomic(ledger, lambda path: torch.save(payload, path))
            recent = curve[step - 64:step].mean(0).tolist()
            print(condition, birth, step, [round(value, 5) for value in recent], round(seconds, 2), "s", flush=True)

    state = model.state_dict()
    final = dict(signature=run, step=STEPS, state=state, initial_sha256=beginning,
                 state_sha256=state_digest(state), ledger_sha256=digest(ledger))
    atomic(destination(birth, condition), lambda path: torch.save(final, path))


def load_final(birth, condition, root=FIT_ROOT, device="cpu"):
    if birth not in BIRTHS or condition not in CONDITIONS:
        raise ValueError("Unknown wait-curriculum birth or training condition")
    name = destination(birth, condition, root)
    saved = torch.load(name, weights_only=True, map_location="cpu")
    if saved["signature"] != signature(birth, condition, digest(PROTOCOL)) or saved["step"] != STEPS:
        raise ValueError(f"Unfinished or incompatible final state in {name}")
    model = recall.RecallGraph(birth, source="live")
    model.load_state_dict(saved.pop("state"), strict=True)
    if state_digest(model.state_dict()) != saved["state_sha256"]:
        raise ValueError(f"Final state digest mismatch in {name}")
    return model.to(device).requires_grad_(False).eval(), saved, digest(name)


def run_all(jobs):
    register()
    logs = FIT_ROOT / "fit-logs"
    logs.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def run(pair):
        birth, condition = pair
        log = logs / f"{condition}-{birth}.txt"
        with log.open("a", encoding="utf8") as stream:
            command = (sys.executable, "-m", __spec__.name, condition, str(birth), "--worker")
            task = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        print(condition, birth, task.returncode, log, flush=True)
        return task.returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        status = list(pool.map(run, product(BIRTHS, CONDITIONS)))
    if any(status):
        raise RuntimeError("Some training runs failed. See the individual logs.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("condition", nargs="?", choices=CONDITIONS)
    parser.add_argument("birth", nargs="?", type=int, choices=BIRTHS)
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--worker", action="store_true", help="Use the supervisor's validated protocol")
    args = parser.parse_args()
    if args.register:
        print(register())
    elif args.jobs:
        run_all(args.jobs)
    elif args.condition and args.birth:
        if not args.worker:
            register()
        train(args.birth, args.condition)
    else:
        parser.error("Provide a condition and birth, --register, or --jobs")


if __name__ == "__main__":
    main()
