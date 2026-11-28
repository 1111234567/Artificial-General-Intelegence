"""Learn one input-independent address while continuing to read the body's live fast weights."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from math import sqrt
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch
from torch.nn import functional as F

from . import demand_recall_fit as fit
from . import demand_recall_model as recall


CONDITION = "constant_address"
PROTOCOL = fit.EVIDENCE / "constant-protocol.json"


class ConstantQueryGraph(recall.RecallGraph):
    def __init__(self, birth):
        super().__init__(birth, source="live")
        size = fit.world.REGION
        self.register_buffer("public_query", (1 - 2 * torch.arange(size).remainder(2)) / sqrt(size), persistent=False)

    def read(self, state, *, mode="natural", donor_fast=None, address_override=None, current_override=None):
        if mode != "natural" or any(value is not None for value in (donor_fast, address_override, current_override)):
            raise ValueError("The fixed-address fit and evaluation use the natural read")
        n = fit.world.REGION
        primary = state.h[:, :n]
        matrix = state.fast[:, :n, :n]
        address = F.linear(self.public_query.expand(len(primary), -1), self.recall_address).tanh()
        gate = F.linear(primary, self.recall_gate, self.recall_gate_bias).sigmoid()
        response = torch.bmm(matrix, address.unsqueeze(2)).squeeze(2)
        current = F.linear(response, self.recall_output) * gate
        return recall.Read(matrix, address, gate, response, current)


def initial_model(birth):
    parent, _, _ = fit.load_parent(birth)
    return ConstantQueryGraph(birth).inherit(parent)


def target(birth, *, checkpoint=False):
    kind = "ledger" if checkpoint else "fit"
    return fit.FIT_ROOT / f"constant-{kind}-{birth}.pt"


def register():
    parent_protocol = fit.register()
    sample = initial_model(fit.BIRTHS[0])
    if fit.state_digest(sample.state_dict()) != fit.state_digest(fit.initial_model(fit.BIRTHS[0], "active").state_dict()):
        raise ValueError("The fixed-address and live-address initial parameters differ")
    registration = {
        "fit_protocol_sha256": parent_protocol, "plan_sha256": fit.digest(fit.EVIDENCE / "constant-plan.md"),
        "source_sha256": fit.digest(__file__), "births": fit.BIRTHS, "condition": CONDITION,
        "updates": fit.STEPS, "batch": fit.BATCH, "pulses_and_tapes": "Identical to active",
        "address": "tanh(A @ c), same learnable A as active, independent of current state h",
        "public_input": sample.public_query.tolist(), "gate": "sigmoid(g @ h + bias), as in active",
        "matrix": "same current native primary fast weights as active", "projection": "same output projection",
        "parameter_slots": sum(value.numel() for value in sample.parameters()),
        "optimizer": "fresh Adam with settings from the fit protocol",
    }
    content = json.dumps(registration, indent=2, ensure_ascii=False) + "\n"
    if PROTOCOL.exists():
        if PROTOCOL.read_text(encoding="utf8") != content:
            raise ValueError(f"Current source or settings differ from registration {PROTOCOL}")
    else:
        fit.atomic(PROTOCOL, lambda path: path.write_text(content, encoding="utf8"))
    return fit.digest(PROTOCOL)


def train(birth, *, smoke=False):
    fit.parent_fit.prior_fit.configure("cpu")
    model = initial_model(birth)
    initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
    beginning = fit.state_digest(initial)
    if beginning != fit.state_digest(fit.initial_model(birth, "active").state_dict()):
        raise ValueError("Birth does not match the active condition")
    optimizer = fit.new_optimizer(model)
    identity = fit.signature(birth, CONDITION, None if smoke else fit.digest(PROTOCOL))
    total = 2 if smoke else fit.STEPS
    curve = torch.empty(total, len(fit.METRICS))
    worlds = torch.empty(total, fit.BATCH, len(fit.LEDGER_WORLD), dtype=torch.int8)
    trace = torch.empty(total, fit.BATCH, len(fit.LEDGER_TRACE))
    checkpoint = target(birth, checkpoint=True)
    gradients, first_update = {}, None
    start, elapsed = 0, 0.
    if not smoke and checkpoint.is_file():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if saved["signature"] != identity or saved["initial_sha256"] != beginning:
            raise ValueError(f"Incompatible checkpoint in {checkpoint}")
        start, elapsed = saved["step"], saved["seconds"]
        if not 1 <= start <= total or fit.state_digest(saved["state"]) != saved["state_sha256"]:
            raise ValueError(f"Incompatible step or weights in {checkpoint}")
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if fit.optimizer_digest(optimizer) != saved["optimizer_sha256"]:
            raise ValueError(f"Invalid optimizer state in {checkpoint}")
        curve[:start], worlds[:start], trace[:start] = saved["curve"], saved["worlds"], saved["trace"]
        gradients, first_update = saved["gradients"], saved["first_update"]

    running = perf_counter()
    for step in range(start + 1, total + 1):
        scene_step = fit.EASY_STEPS + 1 if smoke and step == 2 else step
        scene, query, action = fit.episode(birth, scene_step, smoke=smoke)
        curve[step - 1], trace[step - 1], evidence = fit.update(
            model, optimizer, scene, query, action, check_grad=scene_step in (1, fit.EASY_STEPS + 1))
        worlds[step - 1] = fit.parent_fit.world_rows(scene)
        if evidence is not None:
            gradients[str(scene_step)] = evidence
        if step == 1:
            first_update = {"state_sha256": fit.state_digest(model.state_dict()),
                            "optimizer_sha256": fit.optimizer_digest(optimizer)}
        if step % fit.CHECKPOINT_EVERY == 0 or step == total:
            seconds = elapsed + perf_counter() - running
            if not smoke:
                state = model.state_dict()
                payload = dict(signature=identity, initial_sha256=beginning, step=step, state=state,
                               state_sha256=fit.state_digest(state), optimizer=optimizer.state_dict(),
                               optimizer_sha256=fit.optimizer_digest(optimizer), seconds=seconds, gradients=gradients,
                               first_update=first_update, curve=curve[:step].clone(), worlds=worlds[:step].clone(),
                               trace=trace[:step].clone())
                fit.atomic(checkpoint, lambda path: torch.save(payload, path))
            recent = curve[max(0, step - 64):step].mean(0).tolist()
            print(CONDITION, birth, step, [round(value, 5) for value in recent], round(seconds, 2), "s", flush=True)
    if not smoke:
        state = model.state_dict()
        payload = dict(signature=identity, initial_sha256=beginning, step=total, state=state,
                       state_sha256=fit.state_digest(state), ledger_sha256=fit.digest(checkpoint),
                       parameter_delta={key: state[key] - initial[key] for key, _ in model.named_parameters()})
        fit.atomic(target(birth), lambda path: torch.save(payload, path))


def load_final(birth, device="cpu"):
    path = target(birth)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["signature"] != fit.signature(birth, CONDITION, fit.digest(PROTOCOL)) or saved["step"] != fit.STEPS:
        raise ValueError(f"Unfinished or incompatible final state in {path}")
    model = ConstantQueryGraph(birth)
    model.load_state_dict(saved["state"], strict=True)
    if fit.state_digest(model.state_dict()) != saved["state_sha256"]:
        raise ValueError(f"Final weight fingerprint mismatch in {path}")
    return model.to(device).eval().requires_grad_(False), saved, fit.digest(path)


def run_all(jobs):
    register()
    logs = fit.FIT_ROOT / "constant-logs"
    logs.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def run(birth):
        log = logs / f"{birth}.txt"
        with log.open("a", encoding="utf8") as out:
            command = (sys.executable, "-m", __spec__.name, "--birth", str(birth), "--worker")
            task = subprocess.run(command, cwd=fit.ROOT, env=environment, stdout=out, stderr=subprocess.STDOUT)
        print(CONDITION, birth, task.returncode, log, flush=True)
        return task.returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        status = list(pool.map(run, fit.BIRTHS))
    if any(status):
        raise RuntimeError("A fixed-address run failed. See the individual logs.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS)
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register())
    elif args.jobs:
        run_all(args.jobs)
    elif args.birth:
        if not (args.worker or args.smoke):
            register()
        train(args.birth, smoke=args.smoke)
    else:
        parser.error("Choose --birth, --jobs or --register")


if __name__ == "__main__":
    main()
