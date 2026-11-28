"""Continue paired active bodies with the same waits at redistributed or late slots."""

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

from . import wait_curriculum_fit as parent


ROOT = parent.ROOT
FIT_ROOT = ROOT / "data/running-start-20261121/fit"
EVIDENCE = ROOT / "docs/evidence/running-start-20261121"
PROTOCOL = EVIDENCE / "fit-protocol.json"
BIRTHS, BATCH, EASY_STEPS = parent.BIRTHS, parent.BATCH, parent.EASY_STEPS
STEPS, CHECKPOINT_EVERY = 512, parent.CHECKPOINT_EVERY
DOMAIN = 37120221
PARENT_CONDITION = "wide"
CONDITIONS = ("placed", "late")
DELAYS = parent.SCHEDULES[PARENT_CONDITION]
SLOTS = ("pre", "between", "post")
BLOCK = len(DELAYS) * len(SLOTS)
LEDGER_WORLD, LEDGER_TRACE, METRICS = parent.LEDGER_WORLD, parent.LEDGER_TRACE, parent.METRICS
base, world, recall = parent.base, parent.world, parent.recall
SLOT_TICKS = (0, world.HISTORY_TICKS - world.INSPECTION_TICKS, world.HISTORY_TICKS)
digest, state_digest, atomic = parent.digest, parent.state_digest, parent.atomic
new_optimizer, optimizer_digest = parent.new_optimizer, parent.optimizer_digest


def destination(birth, condition, root=FIT_ROOT):
    return Path(root) / condition / f"seed-{birth}" / "final.pt"


def ledger_path(birth, condition, root=FIT_ROOT):
    return destination(birth, condition, root).with_name("ledger.pt")


def initial_model(birth):
    model, _, _ = parent.load_final(birth, PARENT_CONDITION)
    return model.requires_grad_(True).train()


def signature(birth, condition, protocol):
    return {"birth": birth, "condition": condition, "protocol_sha256": protocol}


def specification():
    parent_registration = parent.register()
    parent_spec = json.loads(parent.PROTOCOL.read_text(encoding="utf8"))
    traces = {}
    for birth in BIRTHS:
        model, metadata, sha = parent.load_final(birth, PARENT_CONDITION)
        traces[str(birth)] = {
            "path": parent.destination(birth, PARENT_CONDITION).relative_to(ROOT).as_posix(),
            "sha256": sha, "state_sha256": metadata["state_sha256"], "update": metadata["step"],
        }
    blocks, tail = divmod(STEPS, BLOCK)
    return {
        "plan_sha256": digest(EVIDENCE / "fit-plan.md"),
        "births": BIRTHS, "conditions": CONDITIONS, "updates": STEPS, "batch": BATCH,
        "easy_updates": EASY_STEPS, "checkpoint_interval": CHECKPOINT_EVERY,
        "delays": DELAYS, "slots": dict(zip(SLOTS, SLOT_TICKS, strict=True)),
        "complete_blocks": blocks, "updates_per_complete_block": BLOCK, "tail_updates": tail,
        "tail_omitted_slot_index": "(birth - first_birth + delay_index) % 3",
        "wait_budget_per_complete_block": len(SLOTS) * sum(DELAYS), "wait_budget_tail": 2 * sum(DELAYS),
        "wait_budget_per_life_summed_over_all_batches": STEPS // len(DELAYS) * sum(DELAYS),
        "wait_seed": [DOMAIN, "birth", "zero_based_block", 2],
        "world_seed": [DOMAIN, "birth", "one_based_step", 0],
        "motor_seed": [DOMAIN, "birth", "one_based_step", 1],
        "schedule": "placed crosses delays with slots; late uses the same delay rows with post slot throughout",
        "wait_sensory_input": "all zeros", "state_reset_at_gap": False,
        "clock": parent_spec["clock"], "clock_input_to_body": False,
        "calibration_clock": parent_spec["calibration_clock"],
        "world_columns": LEDGER_WORLD, "trace_columns": LEDGER_TRACE, "curve_columns": METRICS,
        "training_maps": parent_spec["training_maps"], "heldout_maps": parent_spec["heldout_maps"],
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


def schedule(birth, condition):
    """Return one (delay, slot index) row per update."""
    rows = np.array(tuple(product(DELAYS, range(len(SLOTS)))), dtype=np.int8)
    blocks, tail = divmod(STEPS, BLOCK)
    planned = [np.random.default_rng([DOMAIN, birth, block, 2]).permutation(rows) for block in range(blocks)]
    if tail:
        omit = (birth - BIRTHS[0] + np.repeat(np.arange(len(DELAYS)), len(SLOTS))) % len(SLOTS)
        planned.append(np.random.default_rng([DOMAIN, birth, blocks, 2]).permutation(rows[rows[:, 1] != omit]))
    paired = np.concatenate(planned)
    if condition == "late":
        paired[:, 1] = SLOTS.index("post")
    return torch.from_numpy(paired)


def episode(birth, step):
    scene = world.scenes([DOMAIN, birth, step, 0], BATCH, easy=step <= EASY_STEPS)
    if world.heldout_map(scene).any():
        raise AssertionError("Held-out old map on the training tape")
    draws = np.random.default_rng([DOMAIN, birth, step, 1]).random((2, BATCH), dtype=np.float32)
    return scene, *torch.from_numpy(draws)


class _Gap:
    """Insert silence at birth or between calls in the existing physical history."""

    def __init__(self, model, boundary, delay):
        self.model = model
        self.remaining = boundary
        self.delay = delay

    def __getattr__(self, name):
        return getattr(self.model, name)

    def start(self, batch):
        state = self.model.start(batch)
        if self.remaining == 0:
            state = self.model.advance(state, world.senses(state), self.delay)
        return state

    def advance(self, state, pulse, ticks):
        state = self.model.advance(state, pulse, ticks)
        if self.remaining > 0:
            self.remaining -= ticks
            if self.remaining < 0:
                raise RuntimeError("A placement boundary fell inside a physical pulse")
            if self.remaining == 0:
                state = self.model.advance(state, world.senses(state), self.delay)
        return state


def history(model, scene, delay, slot):
    """Replay native physical history through the last observation and any scheduled silence."""
    if slot == "post":
        return parent.waited_state(model, world.history(model, scene), delay)
    body = _Gap(model, SLOT_TICKS[SLOTS.index(slot)], delay) if delay else model
    return world.history(body, scene)


def update(model, optimizer, scene, query_draw, action_draw, delay, slot, *, check_grad=False):
    if slot != "post" and delay:
        model = _Gap(model, SLOT_TICKS[SLOTS.index(slot)], delay)
        delay = 0
    return parent.update(model, optimizer, scene, query_draw, action_draw, delay, check_grad=check_grad)


def train(birth, condition):
    base.prior_fit.configure("cpu")
    run = signature(birth, condition, digest(PROTOCOL))
    model = initial_model(birth)
    beginning = state_digest(model.state_dict())
    optimizer = new_optimizer(model)
    pauses = schedule(birth, condition)
    curve = torch.empty(STEPS, len(METRICS))
    worlds = torch.empty(STEPS, BATCH, len(LEDGER_WORLD), dtype=torch.int8)
    trace = torch.empty(STEPS, BATCH, len(LEDGER_TRACE))
    checks, start, elapsed = {}, 0, 0.
    ledger = ledger_path(birth, condition)
    ledger.parent.mkdir(parents=True, exist_ok=True)

    if ledger.is_file():
        saved = torch.load(ledger, weights_only=True, map_location="cpu")
        start, elapsed = saved["step"], saved["seconds"]
        if (saved["signature"] != run or saved["initial_sha256"] != beginning
                or start < 1 or start > STEPS or state_digest(saved["state"]) != saved["state_sha256"]
                or not torch.equal(saved["schedule"], pauses[:start])):
            raise ValueError(f"Incompatible resumable checkpoint in {ledger}")
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if optimizer_digest(optimizer) != saved["optimizer_sha256"]:
            raise ValueError(f"Invalid optimizer state in {ledger}")
        curve[:start], worlds[:start], trace[:start] = saved["curve"], saved["worlds"], saved["trace"]
        checks = saved["checks"]
        if start == STEPS and destination(birth, condition).is_file():
            load_final(birth, condition)
            return

    running = perf_counter()
    for step in range(start + 1, STEPS + 1):
        scene, query_draw, action_draw = episode(birth, step)
        delay, slot_index = pauses[step - 1].tolist()
        slot = SLOTS[slot_index]
        curve[step - 1], trace[step - 1], evidence = update(
            model, optimizer, scene, query_draw, action_draw, delay, slot, check_grad=step <= BLOCK,
        )
        worlds[step - 1] = base.world_rows(scene)
        if evidence is not None:
            checks[str(step)] = {"delay": delay, "slot": slot, "history_gradient": evidence,
                                 "state_sha256": state_digest(model.state_dict()),
                                 "optimizer_sha256": optimizer_digest(optimizer)}
        if step % CHECKPOINT_EVERY == 0 or step == STEPS:
            seconds = elapsed + perf_counter() - running
            state = model.state_dict()
            payload = dict(signature=run, initial_sha256=beginning, step=step, state=state,
                           state_sha256=state_digest(state), optimizer=optimizer.state_dict(),
                           optimizer_sha256=optimizer_digest(optimizer), seconds=seconds, checks=checks,
                           schedule=pauses[:step].clone(), curve=curve[:step].clone(),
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
        raise ValueError("Unknown running-start birth or training condition")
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
    logs = FIT_ROOT / "logs"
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
