"""Continue the existing on-policy branching task with only address or gate trainable."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import subprocess
import sys

import numpy as np
import torch

from . import cross_write_practice as practice, interleave_revisit_train as store


ROOT, DATA, EVIDENCE = practice.ROOT, practice.DATA, practice.EVIDENCE
DIR = DATA / "selective-fit"
PLAN = EVIDENCE / "selective-plan.md"
REGISTRATION = EVIDENCE / "selective-protocol.json"
FIT = EVIDENCE / "selective-fit.json"
BIRTHS = practice.BIRTHS
PARAMETERS = {"address": ("address.weight", "address.bias"), "gate": ("when.weight", "when.bias")}
COUNTS = {"address": 18, "gate": 19}
BASELINE = "separate"
DIGEST = practice.prior.digest
STATE_DIGEST = practice.prior.state_digest


def path(birth, kind):
    return DIR / f"{kind}-{birth}.pt"


def frozen(head, kind):
    return {name: tensor for name, tensor in head.state_dict().items() if name not in PARAMETERS[kind]}


def start(birth, kind):
    model, head = practice.start(birth)
    head.requires_grad_(False)
    for name in PARAMETERS[kind]:
        head.get_parameter(name).requires_grad_(True)
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == COUNTS[kind]
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert not head.inherited.training
    return model, head


def specification():
    _, head = start(BIRTHS[0], "address")
    optimizer = practice.prior.new_optimizer(head)
    official = {birth: practice.protocol(birth, BASELINE) for birth in BIRTHS}
    return dict(plan=DIGEST(PLAN), source=DIGEST(__file__), official_separate=official,
                starts=practice.world.STARTS, span=practice.world.WINDOW, visits=practice.world.VISITS,
                steps=practice.STEPS, batch=practice.BATCH, interval=practice.INTERVAL,
                trainable={kind: dict(names=names, count=COUNTS[kind]) for kind, names in PARAMETERS.items()},
                optimizer=type(optimizer).__name__, adam=optimizer.defaults, gradient_clip=2., device="cpu",
                torch=str(torch.__version__), numpy=np.__version__, threads_per_worker=1)


def register():
    payload = json.dumps(specification(), indent=2, allow_nan=False) + "\n"
    if REGISTRATION.is_file():
        if REGISTRATION.read_text(encoding="utf8") != payload:
            raise ValueError("The selective training registration differs from the current inputs")
    else:
        store._atomic(REGISTRATION, lambda tmp: tmp.write_text(payload, encoding="utf8"))
    return DIGEST(REGISTRATION)


def validate_snapshot(saved, kind, birth, model, head, registration):
    if (saved["registration"], saved["arm"], saved["birth"]) != (registration, kind, birth):
        raise ValueError("The recorded selective run has different metadata")
    assert saved["native"] == STATE_DIGEST(model.state_dict())
    before = frozen(head, kind)
    after = {name: saved["head"][name] for name in before}
    assert saved["frozen"] == STATE_DIGEST(before) == STATE_DIGEST(after)
    for name, expected in before.items():
        torch.testing.assert_close(after[name], expected, rtol=0, atol=0)
    assert 0 < saved["step"] <= practice.STEPS
    assert len(saved["ledger"]) == len(saved["logs"]) == saved["step"]


def load(birth, kind):
    model, head = start(birth, kind)
    registration = DIGEST(REGISTRATION)
    saved = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
    validate_snapshot(saved, kind, birth, model, head, registration)
    if saved["step"] != practice.STEPS:
        raise ValueError(f"Selectively trained {kind}/{birth} is incomplete")
    head.load_state_dict(saved["head"], strict=True)
    return model, head.eval().requires_grad_(False), DIGEST(path(birth, kind))


def train(birth, kind):
    if not REGISTRATION.is_file():
        raise ValueError("Register both arms before launching a worker")
    registration = register()
    model, head = start(birth, kind)
    optimizer = practice.prior.new_optimizer(head)
    native, fixed = STATE_DIGEST(model.state_dict()), STATE_DIGEST(frozen(head, kind))
    destination = path(birth, kind)
    step, ledger, logs = 0, [], []
    if destination.exists():
        saved = torch.load(destination, weights_only=True, map_location="cpu")
        validate_snapshot(saved, kind, birth, model, head, registration)
        head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["opt"])
        step, ledger, logs = saved["step"], saved["ledger"], saved["logs"]
    while step < practice.STEPS:
        step += 1
        routes, metrics = practice.update(model, head, optimizer, birth, step, BASELINE)
        ledger.append(routes)
        logs.append(metrics)
        if step % practice.INTERVAL == 0 or step == practice.STEPS:
            assert STATE_DIGEST(model.state_dict()) == native
            assert STATE_DIGEST(frozen(head, kind)) == fixed
            result = dict(registration=registration, arm=kind, birth=birth, step=step,
                          head=head.state_dict(), opt=optimizer.state_dict(), native=native, frozen=fixed,
                          ledger=ledger, logs=logs)
            store._atomic(destination, lambda tmp: torch.save(result, tmp))
            print(kind, birth, step, np.mean(logs[-practice.INTERVAL:], axis=0).round(5).tolist(), flush=True)


def route_audit(birth, ledger):
    for step, recorded in enumerate(ledger, 1):
        pre, post, order, shown, *_ = practice.episode(birth, step)
        assert recorded.dtype == torch.int8 and recorded.shape == (6, practice.BATCH, 6)
        sites, door, room, endpoint, visible, pay = recorded.long().unbind(2)
        assert ((door == 0) | (door == 1)).all()
        torch.testing.assert_close(sites, order)
        good = torch.cat((pre.best.T.gather(0, sites[:3]), post.best.T.gather(0, sites[3:])))
        torch.testing.assert_close(room, door ^ pre.room_flip)
        torch.testing.assert_close(pay, 2 * (door == good).long() - 1)
        torch.testing.assert_close(pre.goals.T.gather(0, endpoint), pay.float())
        shown_pay = 2 * (door == shown.T.gather(0, sites)).float() - 1
        torch.testing.assert_close(pre.goals.T.gather(0, visible), shown_pay)


def audit():
    results = {}
    for birth, kind in product(BIRTHS, PARAMETERS):
        model, head = start(birth, kind)
        optimizer = practice.prior.new_optimizer(head)
        saved = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
        _, _, digest = load(birth, kind)
        assert np.isfinite(saved["logs"]).all()
        baseline = torch.load(practice.path(birth, BASELINE), weights_only=True, map_location="cpu")
        assert baseline["protocol"] == practice.protocol(birth, BASELINE)
        route_audit(birth, saved["ledger"])
        for i in (1, 2):
            routes, metrics = practice.update(model, head, optimizer, birth, i, BASELINE)
            torch.testing.assert_close(routes, saved["ledger"][i - 1], atol=0, rtol=0)
            np.testing.assert_allclose(metrics, saved["logs"][i - 1], atol=1e-7, rtol=1e-6)
            if i == 1:
                torch.testing.assert_close(routes, baseline["ledger"][0], atol=0, rtol=0)
                np.testing.assert_allclose(metrics[:3], baseline["logs"][0][:3], atol=1e-7, rtol=1e-6)
        _, parent = start(birth, kind)
        differences = [saved["head"][n] - parent.get_parameter(n) for n in PARAMETERS[kind]]
        optimizer.load_state_dict(saved["opt"])
        assert len(optimizer.state) == len(PARAMETERS[kind])
        assert all(state["step"].item() == practice.STEPS for state in optimizer.state.values())
        results[f"{kind}/{birth}"] = dict(
            checkpoint=digest, from_parent=practice.protocol(birth, BASELINE)["parent"],
            official_separate=DIGEST(practice.path(birth, BASELINE)),
            frozen_body=saved["native"], frozen_head=saved["frozen"],
            changed_scalars=sum(torch.count_nonzero(d).item() for d in differences),
            largest_scalar_change=max(float(d.detach().abs().max()) for d in differences),
            updates=practice.STEPS, verified_routes=practice.STEPS * practice.BATCH * 6,
            exact_first_routes_with_full_controller=True, independently_replayed_updates=2,
            last45_training_metrics=np.mean(saved["logs"][-practice.INTERVAL:], axis=0).tolist(),
        )
        print(kind, birth, "verified", flush=True)
    store._write_json(FIT, dict(registration=DIGEST(REGISTRATION), by_arm_birth=results))


def run(case):
    birth, kind = case
    with (DIR / f"{kind}-{birth}.log").open("a", encoding="utf8") as log:
        subprocess.run([sys.executable, "-m", __spec__.name, "--birth", str(birth), "--kind", kind],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--kind", choices=PARAMETERS)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--stage", choices=("register", "fit", "audit", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DIR.mkdir(parents=True, exist_ok=True)
    if (args.birth is None) != (args.kind is None):
        parser.error("--birth and --kind must be paired")
    if args.birth is not None:
        train(args.birth, args.kind)
        return
    registration = register()
    print("registration", registration, flush=True)
    if args.stage in ("fit", "all"):
        with ThreadPoolExecutor(args.jobs) as executor:
            list(executor.map(run, product(BIRTHS, PARAMETERS)))
    if args.stage in ("audit", "all"):
        audit()


if __name__ == "__main__":
    main()
