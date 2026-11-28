"""Train a continuous two-site body solely on its own physical returns."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

import numpy as np
import torch

from . import running_start_sites as game
from . import interleave_revisit_train as storage


STEPS, BATCH = 384, 32
EXPLORATION = 0.12
DOMAIN = game.DATA / "two-site-fit"


def path(birth):
    return DOMAIN / f"body-{birth}.pt"


def specification(birth):
    return {"birth": birth, "code": game.previous.digest(__file__), "game": game.previous.digest(game.__file__),
            "plan": game.previous.digest(game.PLAN), "parent": game.previous.digest(game.previous.destination(birth, "wide")),
            "steps": STEPS, "batch": BATCH, "round_ticks": game.ROUND_TICKS, "exploration": EXPLORATION}


def load(birth):
    data = torch.load(path(birth), weights_only=True, map_location="cpu")
    if data["protocol"] != specification(birth) or data["step"] != STEPS:
        raise ValueError("Incomplete or incompatible two-site checkpoint")
    model = game.previous.load_final(birth, "wide")[0]
    model.load_state_dict(data["weights"], strict=True)
    return model.eval().requires_grad_(False), data["protocol"], game.previous.digest(path(birth))


def train(birth):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol = specification(birth)
    model = game.previous.load_final(birth, "wide")[0].requires_grad_(True).train()
    optimizer = game.previous.new_optimizer(model)
    start = 0
    logs = []
    ledger = []
    if path(birth).exists():
        ck = torch.load(path(birth), weights_only=True, map_location="cpu")
        if ck["protocol"] != protocol:
            raise ValueError("Incompatible resume checkpoint")
        model.load_state_dict(ck["weights"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        start, logs, ledger = ck["step"], ck["logs"], ck["ledger"]
    for step in range(start + 1, STEPS + 1):
        scene, sequence, draws = game.train_sample(birth, step, BATCH)
        state = model.start(BATCH)
        scores, rewards, routes = [], [], []
        for site, pair in zip(sequence, draws, strict=True):
            state, receipt, query, action = game.visit(model, state, scene, site, pair, EXPLORATION)
            scores.append(query.loglikelihood + action.loglikelihood)
            rewards.append(receipt.paid)
            routes.append(torch.stack((site, query.side, action.side, receipt.room,
                                       receipt.endpoint, receipt.paid.long()), 1).to(torch.int8))
        paid = torch.stack(rewards)
        returns = paid.flip((0,)).cumsum(0).flip((0,))
        advantage = (returns - returns.mean(1, keepdim=True)) * (BATCH / (BATCH - 1))
        objective = -(torch.stack(scores) * advantage).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), game.previous.prior.CLIP, error_if_nonfinite=True)
        optimizer.step()
        logs.append([paid.mean().item(), objective.item(), norm.item()])
        ledger.append(torch.stack(routes))
        if step % 64 == 0:
            game.previous.atomic(path(birth), lambda tmp: torch.save(
                dict(protocol=protocol, weights=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                     logs=logs, ledger=ledger), tmp))
            print(birth, step, round(float(np.mean([row[0] for row in logs[-64:]])), 4), flush=True)


def audit():
    results = {}
    for birth in game.previous.BIRTHS:
        _, protocol, sha = load(birth)
        ck = torch.load(path(birth), weights_only=True, map_location="cpu")
        ledger = torch.stack(ck["ledger"])
        for i, step in enumerate(ledger):
            scene, order, _ = game.train_sample(birth, i + 1, BATCH)
            site, _, door, room, end, paid = step.long().unbind(2)
            torch.testing.assert_close(site, order)
            torch.testing.assert_close(room, door ^ scene.room_flip)
            physical_best = scene.best.T.gather(0, site)
            true_end = torch.where(door == physical_best, scene.goals.argmax(1), scene.goals.argmin(1))
            torch.testing.assert_close(end, true_end)
            torch.testing.assert_close(paid.float(), scene.goals.T.gather(0, end))
        results[str(birth)] = dict(protocol=protocol, checkpoint=sha, receipts=STEPS * 6 * BATCH,
                                   initial64=ledger[:64, :, :, -1].float().mean().item(),
                                   final64=ledger[-64:, :, :, -1].float().mean().item())
    storage._write_json(game.EVIDENCE / "two-site-fit.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--birth", type=int, choices=game.previous.BIRTHS)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    DOMAIN.mkdir(exist_ok=True, parents=True)
    if args.birth:
        train(args.birth)
    else:
        def run(birth):
            with (DOMAIN / f"progress-{birth}.log").open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-m", __spec__.name, "--birth", str(birth)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, game.previous.BIRTHS))
        audit()
