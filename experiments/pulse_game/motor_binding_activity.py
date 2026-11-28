"""Infer a read and a receipt address from the frozen circuit's own neural responses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import motor_binding_port as port, motor_binding_port_fit as fit
from . import interleave_revisit_train as store


KINDS = ("latch", "rekey")
DOMAIN = port.DATA / "activity-fit"
PLAN = port.EVIDENCE / "activity-plan.md"


class ActivityPort(port.MotorPort):
    def __init__(self, birth, kind):
        super().__init__("plastic", 0, birth)
        rng = torch.Generator().manual_seed(6127971 + birth)
        self.key_map = torch.nn.Parameter(torch.randn(40, 2, generator=rng) * .1)
        self.latch = kind == "latch"
        if not self.latch:
            self.receipt_map = torch.nn.Parameter(torch.randn(40, 2, generator=rng) * .1)


def visit(model, head, state, memory, game, site, tape, *, hidden=False, integrate=False):
    with torch.no_grad():
        marked = model.advance(state, port.sites.world.senses(state, room=site ^ game.site_flip), port.sites.SITE_TICKS)
        ready = model.advance(marked, port.sites.world.senses(marked, goal=game.goals), port.sites.world.GOAL_TICKS)
        ready = model.advance(ready, port.sites.world.senses(ready), port.sites.world.PREPARATION_TICKS)
        query = port.sites.world.select(model, ready, tape[:, 0], 0.)
        trial = port.sites.body.try_side(model, ready, query.side)
    key = head.key(marked.h - state.h)
    logit = head.logit(state, model.logit(trial.final), key, memory)
    exploration = 0. if integrate else fit.EXPLORE
    choice, probability, logp = port.pick(logit, tape[:, 1], exploration)
    exact = None
    if integrate:
        other = port.sites.body.try_side(model, ready, 1 - query.side)
        alternative = head.logit(state, model.logit(other.final), key, memory).sigmoid()
        weight = torch.where(query.side.bool(), query.probability, 1 - query.probability)
        exact = weight * probability + (1 - weight) * alternative
    with torch.no_grad():
        final, receipt = port.sites.physical(trial.final, game, site, choice, model, hide=hidden)
    address = key if head.latch else F.normalize(final.h @ head.receipt_map, dim=1)
    taste = torch.zeros_like(receipt.paid) if hidden else receipt.paid
    return final, head.write(memory, address, receipt.door, taste), receipt, logp, exact


def spec(birth, kind):
    digest = port.sites.previous.digest
    return fit.protocol(birth, "plastic") | dict(kind=kind, activity_code=digest(__file__), activity_plan=digest(PLAN))


def path(birth, kind):
    return DOMAIN / f"{kind}-{birth}.pt"


def load(birth, kind):
    model = port.parent.load(birth)[0]
    head = ActivityPort(birth, kind)
    ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
    if ck["protocol"] != spec(birth, kind) or ck["step"] != fit.STEPS:
        raise ValueError("Incomplete or incompatible activity checkpoint")
    head.load_state_dict(ck["head"], strict=True)
    return model, head.requires_grad_(False).eval(), port.sites.previous.digest(path(birth, kind))


def train(birth, kind):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = port.parent.load(birth)[0]
    head = ActivityPort(birth, kind)
    opt = torch.optim.Adam(head.parameters(), lr=fit.LR)
    protocol = spec(birth, kind)
    logs, ledger, start = [], [], 0
    if path(birth, kind).exists():
        ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
        if ck["protocol"] != protocol:
            raise ValueError("Incompatible existing activity fit")
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        logs, ledger, start = ck["logs"], ck["ledger"], ck["step"]
    for step in range(start + 1, fit.STEPS + 1):
        game, order, draws = port.sample_body(birth, step, fit.BATCH)
        state, mem = model.start(fit.BATCH), torch.zeros(fit.BATCH, 2)
        scores, rewards, routes = [], [], []
        for site, tape in zip(order, draws, strict=True):
            state, mem, result, score, _ = visit(model, head, state, mem, game, site, tape)
            scores.append(score)
            rewards.append(result.paid)
            routes.append(torch.stack((site, result.door, result.room, result.endpoint, result.paid.long()), 1).to(torch.int8))
        paid = torch.stack(rewards)
        returns = paid.flip((0,)).cumsum(0).flip((0,))
        advantage = (returns - returns.mean(1, keepdim=True)) * (fit.BATCH / (fit.BATCH - 1))
        loss = -(torch.stack(scores) * advantage).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        ledger.append(torch.stack(routes))
        logs.append((paid.mean().item(), loss.item(), grad.item()))
        if step % 64 == 0:
            port.sites.previous.atomic(path(birth, kind), lambda tmp: torch.save(dict(protocol=protocol,
                step=step, head=head.state_dict(), opt=opt.state_dict(), ledger=ledger, logs=logs), tmp))
            print(kind, birth, step, np.mean(np.array(logs)[-64:, 0]), flush=True)


def audit():
    report = {}
    for birth, kind in product(port.sites.previous.BIRTHS, KINDS):
        _, head, sha = load(birth, kind)
        ck = torch.load(path(birth, kind), weights_only=True, map_location="cpu")
        for step, rows in enumerate(ck["ledger"], 1):
            game, order, _ = port.sample_body(birth, step, fit.BATCH)
            site, door, room, end, paid = rows.long().unbind(2)
            torch.testing.assert_close(site, order)
            torch.testing.assert_close(room, door ^ game.room_flip)
            torch.testing.assert_close(paid, 2 * (door == game.best.T.gather(0, site)).long() - 1)
            torch.testing.assert_close(paid.float(), game.goals.T.gather(0, end))
        report[f"{kind}/{birth}"] = dict(protocol=ck["protocol"], checkpoint=sha,
                         coefficients=sum(p.numel() for p in head.parameters()), rate=float(head.rate.sigmoid()),
                         routes=fit.STEPS * fit.BATCH * 6, last64_pay=float(np.mean(np.array(ck["logs"])[-64:, 0])))
    store._write_json(port.EVIDENCE / "activity-fit.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--birth", type=int, choices=port.sites.previous.BIRTHS)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    DOMAIN.mkdir(parents=True, exist_ok=True)
    if args.kind and args.birth:
        train(args.birth, args.kind)
    else:
        def run(case):
            b, k = case
            with (DOMAIN / f"{k}-{b}.log").open("a", encoding="utf8") as stream:
                subprocess.run([sys.executable, "-m", __spec__.name, "--birth", str(b), "--kind", k],
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, product(port.sites.previous.BIRTHS, KINDS)))
        audit()
