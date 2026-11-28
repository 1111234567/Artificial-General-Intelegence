"""Continue paired 40-node bodies using only the consequences of their own walks."""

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

from . import demand_recall_model as recall
from . import double_visit_fit as parent_fit
from . import double_visit_world as world


ROOT = parent_fit.ROOT
FIT_ROOT = ROOT / "data/demand-recall-20261120"
EVIDENCE = ROOT / "docs/evidence/demand-recall-20261120"
PROTOCOL = EVIDENCE / "fit-protocol.json"
BIRTHS = parent_fit.BIRTHS
SOURCES = {"active": "live", "static": "static", "native_ref": "none"}
CONDITIONS = tuple(SOURCES)
PARENT = "identity"
TRAINING_MAPS = parent_fit.TRAINING_MAPS
HELDOUT_MAPS = parent_fit.HELDOUT_MAPS
DOMAIN, SMOKE_DOMAIN = 30261977, 30262001
STEPS, BATCH, EASY_STEPS = parent_fit.STEPS, parent_fit.BATCH, parent_fit.EASY_STEPS
CHECKPOINT_EVERY = parent_fit.CHECKPOINT_EVERY
LR, CLIP = parent_fit.LR, parent_fit.CLIP
QUERY_EXPLORATION, ACTION_EXPLORATION = parent_fit.QUERY_EXPLORATION, parent_fit.ACTION_EXPLORATION
LEDGER_WORLD = parent_fit.LEDGER_WORLD
LEDGER_TRACE = parent_fit.LEDGER_TRACE + ("read_gate", "read_address_norm", "read_matrix_norm",
                                        "read_response_norm", "read_current_norm")
METRICS = parent_fit.METRICS
digest, state_digest, atomic = parent_fit.digest, parent_fit.state_digest, parent_fit.atomic


def source_weight_file(birth):
    return parent_fit.destination(birth, PARENT)


def specification():
    parent_registration = parent_fit.register()
    parent_spec = json.loads(parent_fit.PROTOCOL.read_text(encoding="utf8"))
    paths = {Path(__file__), Path(recall.__file__), *(ROOT / path for path in parent_spec["source_sha256"])}
    sample = initial_model(BIRTHS[0], CONDITIONS[0])
    parameters = {name: list(value.shape) for name, value in sample.named_parameters()}
    return {
        "plan_sha256": digest(EVIDENCE / "fit-plan.md"), "births": BIRTHS, "conditions": SOURCES,
        "updates": STEPS, "batch": BATCH, "easy_updates": EASY_STEPS,
        "checkpoint_interval": CHECKPOINT_EVERY, "world_seed": [DOMAIN, "birth", "step", 0],
        "motor_seed": [DOMAIN, "birth", "step", 1], "smoke_domain": SMOKE_DOMAIN,
        "training_maps": TRAINING_MAPS, "heldout_maps": HELDOUT_MAPS,
        "inheritance": {"condition": PARENT, "update": parent_fit.STEPS,
                        "protocol_sha256": parent_registration, "optimizer_inherited": False,
                        "files": {str(birth): {"path": source_weight_file(birth).relative_to(ROOT).as_posix(),
                                               "sha256": digest(source_weight_file(birth))} for birth in BIRTHS}},
        "clock": parent_spec["clock"] | {"reader_trial_tick": recall.READ_TICK},
        "calibration_clock": parent_spec["calibration_clock"],
        "exploration": {"trial": QUERY_EXPLORATION, "commit": ACTION_EXPLORATION},
        "objective": parent_spec["objective"] | {"conditions_with_identity": CONDITIONS,
                       "reader_target": None, "one_physical_route_per_life": True},
        "optimizer": parent_spec["optimizer"], "parameter_shapes": parameters,
        "parameter_count": sum(value.numel() for value in sample.parameters()),
        "nodes": 2 * world.REGION, "backend": "cpu", "threads_per_worker": 1,
        "deterministic": True, "dtype": "torch.float32",
        "torch": str(torch.__version__), "numpy": np.__version__,
        "world_columns": LEDGER_WORLD, "trace_columns": LEDGER_TRACE, "curve_columns": METRICS,
        "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)},
    }


def register():
    content = json.dumps(specification(), indent=2, ensure_ascii=False) + "\n"
    if PROTOCOL.exists():
        if PROTOCOL.read_text(encoding="utf8") != content:
            raise ValueError(f"Current inputs differ from the frozen protocol {PROTOCOL}")
    else:
        PROTOCOL.parent.mkdir(parents=True, exist_ok=True)
        atomic(PROTOCOL, lambda path: path.write_text(content, encoding="utf8"))
    return digest(PROTOCOL)


def load_parent(birth, device="cpu"):
    return parent_fit.load_final(birth, PARENT, device=device)


def initial_model(birth, condition):
    native, _, _ = load_parent(birth)
    model = recall.RecallGraph(birth, source=SOURCES[condition])
    model.inherit(native)
    return model.to(device="cpu", dtype=torch.float32)


def episode(birth, step, *, smoke=False):
    domain = SMOKE_DOMAIN if smoke else DOMAIN
    scene = world.scenes([domain, birth, step, 0], BATCH, easy=step <= EASY_STEPS)
    if world.heldout_map(scene).any():
        raise AssertionError("Held-out old map on the training tape")
    draws = np.random.default_rng([domain, birth, step, 1]).random((2, BATCH), dtype=np.float32)
    return scene, *torch.from_numpy(draws)


def update(model, optimizer, scene, query_draw, action_draw, *, check_grad=False):
    shared = world.history(model, scene)
    ready = world.prepare(model, scene, shared=shared)
    query = world.select(model, ready, query_draw, QUERY_EXPLORATION)
    trial = recall.try_side(model, ready, query.side)
    action = world.select(model, trial.final, action_draw, ACTION_EXPLORATION)
    with torch.no_grad():
        outcome = world.settle(model, trial.final, scene, action)
        eligible = query.side.eq(action.side)
        propensity = torch.where(query.side.bool(), action.probability, 1. - action.probability)
        weights = eligible / propensity
        room_target = (2 * outcome.room - 1).to(trial.mid)
        endpoint_target = outcome.endpoint.masked_fill(~eligible, 0)
        advantage = (outcome.paid - outcome.paid.mean()) * len(scene) / (len(scene) - 1)

    weighted = parent_fit.weighted
    policy = -((query.loglikelihood + action.loglikelihood) * advantage).mean()
    payoff = weighted((trial.forecast - outcome.paid).square(), weights)
    room = weighted((trial.mid - room_target).square(), weights)
    identity = weighted(F.cross_entropy(trial.endpoint_logits, endpoint_target, reduction="none"), weights)
    objective = policy + payoff + room + parent_fit.IDENTITY_WEIGHT * identity
    gradient = parent_fit.gradient_evidence(shared, trial, dict(payoff=payoff, room=room, policy=policy,
                                                                identity=identity)) if check_grad else None
    optimizer.zero_grad(set_to_none=True)
    objective.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True, foreach=False)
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


def destination(birth, condition, root=FIT_ROOT):
    return Path(root) / f"fit-{condition}-{birth}.pt"


def ledger_path(birth, condition, root=FIT_ROOT):
    return Path(root) / f"fit-ledger-{condition}-{birth}.pt"


def signature(birth, condition, protocol):
    return {"birth": birth, "condition": condition, "protocol_sha256": protocol}


def new_optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=LR, foreach=False, fused=False)


def optimizer_digest(optimizer):
    values = {f"{index}.{key}": value for index, fields in optimizer.state_dict()["state"].items()
              for key, value in fields.items()}
    return state_digest(values)


def train(birth, condition, *, smoke=False):
    parent_fit.prior_fit.configure("cpu")
    run = signature(birth, condition, None if smoke else digest(PROTOCOL))
    model = initial_model(birth, condition)
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    beginning = state_digest(initial)
    optimizer = new_optimizer(model)
    name = ledger_path(birth, condition)
    total = 2 if smoke else STEPS
    curve = torch.empty(total, len(METRICS))
    worlds = torch.empty(total, BATCH, len(LEDGER_WORLD), dtype=torch.int8)
    trace = torch.empty(total, BATCH, len(LEDGER_TRACE))
    gradients, first_update = {}, None
    start, elapsed = 0, 0.

    if not smoke and name.is_file():
        saved = torch.load(name, weights_only=True, map_location="cpu")
        if saved["signature"] != run or saved["initial_sha256"] != beginning:
            raise ValueError(f"Incompatible resumable checkpoint in {name}")
        start, elapsed = saved["step"], saved["seconds"]
        if start < 1 or start > total or state_digest(saved["state"]) != saved["state_sha256"]:
            raise ValueError(f"Invalid checkpoint step or weights in {name}")
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if optimizer_digest(optimizer) != saved["optimizer_sha256"]:
            raise ValueError(f"Invalid optimizer state in {name}")
        curve[:start], worlds[:start], trace[:start] = saved["curve"], saved["worlds"], saved["trace"]
        gradients, first_update = saved["gradients"], saved["first_update"]

    running = perf_counter()
    for step in range(start + 1, total + 1):
        scene_step = EASY_STEPS + 1 if smoke and step == 2 else step
        scene, query_draw, action_draw = episode(birth, scene_step, smoke=smoke)
        curve[step - 1], trace[step - 1], evidence = update(
            model, optimizer, scene, query_draw, action_draw, check_grad=scene_step in (1, EASY_STEPS + 1),
        )
        worlds[step - 1] = parent_fit.world_rows(scene)
        if evidence is not None:
            gradients[str(scene_step)] = evidence
        if step == 1:
            first_update = {"state_sha256": state_digest(model.state_dict()),
                            "optimizer_sha256": optimizer_digest(optimizer)}
        if step % CHECKPOINT_EVERY == 0 or step == total:
            seconds = elapsed + perf_counter() - running
            if not smoke:
                payload = dict(signature=run, initial_sha256=beginning, step=step, state=model.state_dict(),
                               state_sha256=state_digest(model.state_dict()), optimizer=optimizer.state_dict(),
                               optimizer_sha256=optimizer_digest(optimizer), seconds=seconds, gradients=gradients,
                               first_update=first_update, curve=curve[:step].clone(),
                               worlds=worlds[:step].clone(), trace=trace[:step].clone())
                atomic(name, lambda path: torch.save(payload, path))
            recent = curve[max(0, step - 64):step].mean(0).tolist()
            print(condition, birth, step, [round(value, 5) for value in recent], round(seconds, 2), "s", flush=True)
    if smoke:
        print(first_update, gradients, flush=True)
    else:
        state = model.state_dict()
        payload = dict(signature=run, step=total, state=state, initial_sha256=beginning,
                       state_sha256=state_digest(state), ledger_sha256=digest(name),
                       parameter_delta={key: state[key] - initial[key] for key, _ in model.named_parameters()})
        atomic(destination(birth, condition), lambda path: torch.save(payload, path))


def load_final(birth, condition, root=FIT_ROOT, device="cpu"):
    if birth not in BIRTHS or condition not in CONDITIONS:
        raise ValueError("Unknown demand-recall birth or training condition")
    name = destination(birth, condition, root)
    saved = torch.load(name, weights_only=True, map_location="cpu")
    if saved["signature"] != signature(birth, condition, digest(PROTOCOL)) or saved["step"] != STEPS:
        raise ValueError(f"Unfinished or incompatible final state in {name}")
    model = recall.RecallGraph(birth, source=SOURCES[condition])
    model.load_state_dict(saved["state"], strict=True)
    if saved["state_sha256"] != state_digest(model.state_dict()):
        raise ValueError(f"Final state digest mismatch in {name}")
    metadata = {key: value for key, value in saved.items() if key not in ("state", "parameter_delta")}
    return model.to(device).requires_grad_(False).eval(), metadata, digest(name)


def run_all(jobs):
    register()
    logs = FIT_ROOT / "fit-logs"
    logs.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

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
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true", help="Use the parent's validated protocol")
    args = parser.parse_args()
    if args.register:
        print(register())
    elif args.jobs:
        run_all(args.jobs)
    elif args.condition and args.birth:
        if not (args.smoke or args.worker):
            register()
        train(args.birth, args.condition, smoke=args.smoke)
    else:
        parser.error("Provide a condition and birth, --register, or --jobs")


if __name__ == "__main__":
    main()
