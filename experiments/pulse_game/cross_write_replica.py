"""Repeat both practice objectives over paired tapes from the one frozen birth 732."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import subprocess
import sys

import numpy as np
import torch

from . import cross_write_practice as practice, cross_write_practice_eval as evaluation


BIRTH = 732
TAPES = tuple(range(34701, 34709))
KINDS = ("separate", "joint")
BOOTSTRAP_SEED = 5621519
DIR = practice.DATA / "replica"
PLAN = practice.EVIDENCE / "replica-plan.md"
REGISTRATION = practice.EVIDENCE / "replica-protocol.json"
PARENT = practice.prior.path(BIRTH, "independent_mixed")
DIGEST = practice.prior.digest
STATE_DIGEST = practice.prior.state_digest


def path(tape, kind):
    return DIR / f"{kind}-{tape}.pt"


def tape_audit():
    batches, draws_only = set(), set()
    digests = {}
    for key in (*practice.BIRTHS, *TAPES):
        aggregate = sha256()
        for step in range(1, practice.STEPS + 1):
            pre, post, order, shown, draws, visual, reward = practice.episode(key, step)
            tensors = (pre.goals, pre.best, pre.site_flip, pre.room_flip, post.best, order, shown, draws, visual, reward)
            contents = sha256()
            for tensor in tensors:
                value = np.asarray(tensor)
                contents.update(repr((value.shape, value.dtype.str)).encode("ascii"))
                contents.update(value.tobytes())
            token = contents.digest()
            draw_token = sha256(draws.numpy().tobytes()).digest()
            if token in batches or draw_token in draws_only:
                raise ValueError(f"Duplicate batch {key}/{step}")
            batches.add(token)
            draws_only.add(draw_token)
            aggregate.update(token)
        digests[key] = aggregate.hexdigest()
    return dict(steps_checked=len(batches), hashes=digests)


def frozen_inputs():
    sources = (practice, practice.prior, practice.world, practice.world.stream, evaluation, evaluation.ev)
    return dict(code=DIGEST(__file__), plan=DIGEST(PLAN), checkpoint=DIGEST(PARENT), birth=BIRTH, tapes=list(TAPES),
                kinds=list(KINDS), steps=practice.STEPS, batch=practice.BATCH, visits=6, threads=1,
                lr=practice.prior.LR, exploration=practice.prior.EXPLORATION, bootstrap_seed=BOOTSTRAP_SEED,
                sources={x.__name__: DIGEST(x.__file__) for x in sources},
                torch=str(torch.__version__), numpy=np.__version__)


def register():
    inputs = frozen_inputs()
    if not REGISTRATION.exists():
        model, head = practice.start(BIRTH)
        initial = dict(body=STATE_DIGEST(model.state_dict()), head=STATE_DIGEST(head.state_dict()),
                       inherited=STATE_DIGEST(head.inherited.state_dict()))
        practice.store._write_json(REGISTRATION, dict(inputs=inputs, initial=initial, tape_audit=tape_audit()))
    spec = json.loads(REGISTRATION.read_text(encoding="utf8"))
    if spec["inputs"] != inputs:
        raise ValueError("Frozen replication inputs differ")
    return spec, DIGEST(REGISTRATION)


def start(spec):
    model, head = practice.start(BIRTH)
    if STATE_DIGEST(model.state_dict()) != spec["initial"]["body"]:
        raise ValueError("The starting body differs from the one registered for birth 732")
    if STATE_DIGEST(head.state_dict()) != spec["initial"]["head"]:
        raise ValueError("The starting head differs from the one registered for birth 732")
    return model, head


def verify_frozen(model, head, spec):
    if STATE_DIGEST(model.state_dict()) != spec["initial"]["body"]:
        raise ValueError("Frozen body changed")
    if STATE_DIGEST(head.inherited.state_dict()) != spec["initial"]["inherited"]:
        raise ValueError("Frozen inherited head changed")


def train(tape, kind):
    spec, registration = register()
    model, head = start(spec)
    opt = practice.prior.new_optimizer(head)
    first, ledger, logs = 1, [], []
    destination = path(tape, kind)
    key = dict(registration=registration, tape=tape, kind=kind, body=BIRTH)
    if destination.exists():
        checkpoint = torch.load(destination, weights_only=True, map_location="cpu")
        if checkpoint["key"] != key:
            raise ValueError(f"Checkpoint identity differs for {kind}/{tape}")
        head.load_state_dict(checkpoint["head"], strict=True)
        opt.load_state_dict(checkpoint["opt"])
        first, ledger, logs = checkpoint["step"] + 1, checkpoint["ledger"], checkpoint["logs"]
        verify_frozen(model, head, spec)
    for step in range(first, practice.STEPS + 1):
        raw, metrics = practice.update(model, head, opt, tape, step, kind)
        ledger.append(raw)
        logs.append(metrics)
        if step % practice.INTERVAL == 0:
            verify_frozen(model, head, spec)
            contents = dict(key=key, step=step, head=head.state_dict(), opt=opt.state_dict(), ledger=ledger, logs=logs)
            practice.store._atomic(destination, lambda temporary: torch.save(contents, temporary))
            print(kind, tape, step, np.mean(logs[-practice.INTERVAL:], axis=0).round(4).tolist(), flush=True)


def load(tape, kind, spec, registration):
    destination = path(tape, kind)
    checkpoint = torch.load(destination, weights_only=True, map_location="cpu")
    key = dict(registration=registration, tape=tape, kind=kind, body=BIRTH)
    if checkpoint["key"] != key or checkpoint["step"] != practice.STEPS:
        raise ValueError(f"Unfinished or incompatible checkpoint {kind}/{tape}")
    model, head = start(spec)
    head.load_state_dict(checkpoint["head"], strict=True)
    verify_frozen(model, head, spec)
    return model, head.eval().requires_grad_(False), checkpoint, DIGEST(destination)


def audit(tape, checkpoint):
    ledger = checkpoint["ledger"]
    if len(ledger) != practice.STEPS:
        raise ValueError(f"Wrong training length for {tape}")
    for step, raw in enumerate(ledger, 1):
        pre, post, order, shown, *_ = practice.episode(tape, step)
        site, door, room, end, visible, pay = raw.long().unbind(2)
        torch.testing.assert_close(site, order)
        good = torch.cat((pre.best.T.gather(0, site[:3]), post.best.T.gather(0, site[3:])))
        torch.testing.assert_close(room, door ^ pre.room_flip)
        torch.testing.assert_close(pay, 2 * (door == good).long() - 1)
        torch.testing.assert_close(pre.goals.T.gather(0, end), pay.float())
        torch.testing.assert_close(pre.goals.T.gather(0, visible), (2 * (door == shown.T.gather(0, site)).long() - 1).float())
    return dict(steps=len(ledger), visits=len(ledger) * practice.BATCH * 6,
                final45=np.mean(checkpoint["logs"][-practice.INTERVAL:], axis=0).tolist())


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--tape", type=int, choices=TAPES)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DIR.mkdir(parents=True, exist_ok=True)
    register()
    if args.register:
        return
    if args.tape and args.kind:
        train(args.tape, args.kind)
        return
    if args.tape or args.kind:
        parser.error("Use --tape and --kind together")

    def run(case):
        tape, kind = case
        with (DIR / f"{kind}-{tape}.log").open("a", encoding="utf8") as log:
            subprocess.run([sys.executable, "-m", __spec__.name, "--tape", str(tape), "--kind", kind],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, product(TAPES, KINDS)))


if __name__ == "__main__":
    cli()
