"""Matched outer teaching control using the body's last real receipt at the same site."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import torch
from torch.nn import functional as F

from . import running_start_sites as game, running_start_sites_fit as direct
from . import interleave_revisit_train as store


DOMAIN = game.DATA / "receipt-credit-fit"
PLAN = game.EVIDENCE / "receipt-credit-plan.md"


def path(birth):
    return DOMAIN / f"body-{birth}.pt"


def specification(birth):
    return direct.specification(birth) | {"credit_plan": game.previous.digest(PLAN),
                                         "credit_code": game.previous.digest(__file__)}


def load(birth):
    ck = torch.load(path(birth), weights_only=True, map_location="cpu")
    if ck["protocol"] != specification(birth) or ck["step"] != direct.STEPS:
        raise ValueError("Incomplete or incompatible receipt teaching control")
    model = game.previous.load_final(birth, "wide")[0]
    model.load_state_dict(ck["weights"], strict=True)
    return model.eval().requires_grad_(False), ck["protocol"], game.previous.digest(path(birth))


def train(birth):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = game.previous.load_final(birth, "wide")[0].requires_grad_(True).train()
    opt = game.previous.new_optimizer(model)
    protocol = specification(birth)
    logs, ledger, start = [], [], 0
    if path(birth).exists():
        ck = torch.load(path(birth), weights_only=True, map_location="cpu")
        if ck["protocol"] != protocol:
            raise ValueError("Incompatible receipt teaching checkpoint")
        model.load_state_dict(ck["weights"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        logs, ledger, start = ck["logs"], ck["ledger"], ck["step"]
    rows = torch.arange(direct.BATCH)
    for step in range(start + 1, direct.STEPS + 1):
        scene, sequence, draws = game.train_sample(birth, step, direct.BATCH)
        prior_good = torch.full_like(scene.best, -1)
        state = model.start(direct.BATCH)
        logp, earned, routes, teaching = [], [], [], []
        for site, pair in zip(sequence, draws, strict=True):
            target = prior_good[rows, site]
            state, receipt, query, action = game.visit(model, state, scene, site, pair, direct.EXPLORATION)
            valid = target >= 0
            teaching.append(F.binary_cross_entropy_with_logits(action.logit[valid], target[valid].float(),
                                                                reduction="sum"))
            prior_good[rows, site] = torch.where(receipt.paid > 0, receipt.door, 1 - receipt.door)
            logp.append(query.loglikelihood + action.loglikelihood)
            earned.append(receipt.paid)
            routes.append(torch.stack((site, query.side, receipt.door, receipt.room, receipt.endpoint,
                                       receipt.paid.long(), target), 1).to(torch.int8))
        paid = torch.stack(earned)
        returns = paid.flip((0,)).cumsum(0).flip((0,))
        advantage = (returns - returns.mean(1, keepdim=True)) * (direct.BATCH / (direct.BATCH - 1))
        policy = -(torch.stack(logp) * advantage).mean()
        # Six rounds visit both sites, leaving four eligible revisits in each life.
        credit = torch.stack(teaching).sum() / (4 * direct.BATCH)
        objective = policy + credit
        opt.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), game.previous.prior.CLIP, error_if_nonfinite=True)
        opt.step()
        logs.append([paid.mean().item(), policy.item(), credit.item(), norm.item()])
        ledger.append(torch.stack(routes))
        if step % 64 == 0:
            game.previous.atomic(path(birth), lambda tmp: torch.save(dict(
                protocol=protocol, weights=model.state_dict(), optimizer=opt.state_dict(), logs=logs,
                ledger=ledger, step=step), tmp))
            print(birth, step, torch.tensor(logs[-64:]).mean(0).tolist(), flush=True)


def audit():
    result = {}
    for birth in game.previous.BIRTHS:
        _, protocol, sha = load(birth)
        ck = torch.load(path(birth), weights_only=True, map_location="cpu")
        booked = 0
        for n, episode in enumerate(ck["ledger"], 1):
            scene, order, _ = game.train_sample(birth, n, direct.BATCH)
            site, _, door, room, end, paid, target = episode.long().unbind(2)
            torch.testing.assert_close(order, site)
            torch.testing.assert_close(room, door ^ scene.room_flip)
            torch.testing.assert_close(paid, 2 * (door == scene.best.T.gather(0, site)).long() - 1)
            torch.testing.assert_close(paid.float(), scene.goals.T.gather(0, end))
            last = torch.full_like(scene.best.T, -1)
            for t in range(6):
                ix = site[t, None]
                torch.testing.assert_close(last.gather(0, ix).squeeze(0), target[t])
                last.scatter_(0, ix, torch.where(paid[t:t + 1] > 0, door[t:t + 1], 1 - door[t:t + 1]))
            booked += (target >= 0).sum().item()
        assert booked == 4 * direct.BATCH * direct.STEPS
        result[str(birth)] = dict(checkpoint=sha, protocol=protocol, verified_prior_receipt_labels=booked)
    store._write_json(game.EVIDENCE / "receipt-credit-fit.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=game.previous.BIRTHS)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    DOMAIN.mkdir(parents=True, exist_ok=True)
    if args.birth:
        train(args.birth)
    else:
        def run(b):
            with (DOMAIN / f"progress-{b}.log").open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-m", __spec__.name, "--birth", str(b)], check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, game.previous.BIRTHS))
        audit()
