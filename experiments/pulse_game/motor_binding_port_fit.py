"""Train the supplementary motor interfaces by closed-loop physical return only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import motor_binding_port as port, interleave_revisit_train as store


STEPS, BATCH = 512, 48
LR, EXPLORE = .025, .12
DOMAIN = port.DATA / "port-fit"


def path(birth, kind):
    return DOMAIN / f"{kind}-{birth}.pt"


def protocol(birth, kind):
    digest = port.sites.previous.digest
    return dict(birth=birth, kind=kind, plan=digest(port.PLAN), code=digest(__file__),
                port=digest(port.__file__), parent=digest(port.parent.path(birth)), steps=STEPS,
                batch=BATCH, lr=LR, exploration=EXPLORE)


def initial(birth, kind):
    model = port.parent.load(birth)[0]
    head = port.MotorPort(kind, port.features(model.start(1)).shape[1], birth)
    return model, head


def load(birth, kind):
    model, head = initial(birth, kind)
    ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
    if ck["protocol"] != protocol(birth, kind) or ck["step"] != STEPS:
        raise ValueError(f"Incompatible {kind}-{birth}")
    head.load_state_dict(ck["head"], strict=True)
    return model, head.requires_grad_(False).eval(), port.sites.previous.digest(path(birth, kind))


def fit(birth, kind):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, head = initial(birth, kind)
    spec = protocol(birth, kind)
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    logs, ledger, start = [], [], 0
    if path(birth, kind).exists():
        ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
        if ck["protocol"] != spec:
            raise ValueError("Existing checkpoint protocol differs")
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        logs, ledger, start = ck["logs"], ck["ledger"], ck["step"]
    for step in range(start + 1, STEPS + 1):
        game, order, draws = port.sample_body(birth, step, BATCH)
        state = model.start(BATCH)
        memory = torch.zeros(BATCH, 2)
        scores, rewards, actual = [], [], []
        for site, tape in zip(order, draws, strict=True):
            state, memory, outcome, logp, _ = port.visit(model, head, state, memory, game, site, tape, EXPLORE)
            scores.append(logp)
            rewards.append(outcome.paid)
            actual.append(torch.stack((site, outcome.door, outcome.room, outcome.endpoint, outcome.paid.long()), 1).to(torch.int8))
        paid = torch.stack(rewards)
        returns = paid.flip((0,)).cumsum(0).flip((0,))
        advantage = (returns - returns.mean(1, keepdim=True)) * (BATCH / (BATCH - 1))
        loss = -(torch.stack(scores) * advantage).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        logs.append([paid.mean().item(), loss.item(), grad.item()])
        ledger.append(torch.stack(actual))
        if step % 64 == 0:
            port.sites.previous.atomic(path(birth, kind), lambda tmp: torch.save(
                dict(step=step, protocol=spec, head=head.state_dict(), opt=opt.state_dict(),
                     logs=logs, ledger=ledger), tmp))
            print(kind, birth, step, round(np.mean([row[0] for row in logs[-64:]]), 4), flush=True)


def audit():
    report = {}
    for kind, birth in product(port.KINDS, port.sites.previous.BIRTHS):
        _, head, sha = load(birth, kind)
        ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
        for step, log in enumerate(ck["ledger"], 1):
            game, order, _ = port.sample_body(birth, step, BATCH)
            site, door, room, end, pay = log.long().unbind(2)
            torch.testing.assert_close(site, order)
            torch.testing.assert_close(room, door ^ game.room_flip)
            torch.testing.assert_close(pay, 2 * (door == game.best.T.gather(0, site)).long() - 1)
            torch.testing.assert_close(pay.float(), game.goals.T.gather(0, end))
        keys = head.key(torch.eye(2))
        evidence = dict(checkpoint=sha, protocol=ck["protocol"], actual_routes=STEPS * BATCH * 6,
                        coefficients=sum(v.numel() for v in head.parameters()), key_dot=float(keys[0] @ keys[1]),
                        native_gain=float(head.native_gain), last64_pay=float(np.mean(np.array(ck["logs"])[-64:, 0])))
        if kind != "state":
            event = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
            evidence.update(rate=float(head.rate.sigmoid()), write_values=(torch.tanh(
                torch.nn.functional.linear(event, head.value_in, head.value_bias)) @ head.value_out).tolist())
        report[f"{kind}/{birth}"] = evidence
    store._write_json(port.EVIDENCE / "port-fit.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=port.KINDS)
    parser.add_argument("--birth", type=int, choices=port.sites.previous.BIRTHS)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    DOMAIN.mkdir(parents=True, exist_ok=True)
    if args.birth and args.kind:
        fit(args.birth, args.kind)
    else:
        def launch(case):
            birth, kind = case
            with (DOMAIN / f"{kind}-{birth}.log").open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-m", __spec__.name, "--kind", kind, "--birth", str(birth)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(launch, product(port.sites.previous.BIRTHS, port.KINDS)))
        audit()
