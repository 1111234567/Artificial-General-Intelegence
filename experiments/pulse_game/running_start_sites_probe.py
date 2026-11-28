"""Can a fixed linear reader recover both private doors from the same pre-cue body?"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import running_start_sites_eval as ev


DOMAIN = ev.sites.DATA / "site-probe"
STEPS = (0, 1, 4, 8)
KINDS = ("parent", "two-site", "credit")
PLAN = ev.sites.EVIDENCE / "site-probe-plan.md"


def kernel_read(parts, target, train):
    xx = np.zeros((len(train), train.sum()), dtype=np.float64)
    for part in parts:
        x = part.reshape(len(train), -1).astype(np.float64)
        x -= x[train].mean(0)
        size = np.square(x[train]).sum(1).mean()
        if size > 1e-14:
            xx += x @ x[train].T / size
    xx /= len(parts)
    center = target[train].mean(0)
    return (xx[~train] @ np.linalg.solve(xx[train] + .01 * np.eye(train.sum()), target[train] - center)
            + center)


@torch.inference_mode()
def collect(birth, kind):
    torch.set_num_threads(1)
    model, _, checksum = ev.frozen(birth, kind)
    full, table, draws = ev.sites.panel()
    observations = {}
    for ix in np.array_split(np.arange(len(full)), 4):
        game = full.select(ix)
        a = torch.zeros(len(game), dtype=torch.long)
        b = a + 1
        state = model.start(len(game))
        for n in range(4):
            state = ev.sites.visit(model, state, game, a, draws[0, n, ix])[0]
        for label in ("live", "hidden"):
            current = state
            for n in range(9):
                if n in STEPS:
                    for field in ("h", "trace", "fast", "candidate"):
                        key = f"{label}/{n}/{field}"
                        observations.setdefault(key, []).append(getattr(current, field).numpy())
                if n < 8:
                    current = ev.sites.visit(model, current, game, b, draws[1, n, ix], hide=label == "hidden")[0]
    target = 2 * table[:, 1:3] - 1.
    train = np.isin(table[:, 0], (0, 3, 4))
    out = {}
    for n, mode in product(STEPS, ("live", "hidden")):
        prefix = f"{mode}/{n}/"
        raw = {k: np.concatenate(observations[prefix + k]) for k in ("h", "trace", "fast", "candidate")}
        for name, fields in (("all", tuple(raw)), ("activity", ("h", "trace")), ("synapses", ("fast", "candidate"))):
            predicted = kernel_read([raw[field] for field in fields], target, train)
            out[prefix + name] = predicted
            if mode == "hidden" or n == 0:
                # Opposing latent B maps are physically identical before feedback.
                ordered = predicted[:, 1].reshape(3, 2, 2, 2, 2, 4)
                np.testing.assert_allclose(ordered[:, :, 0], ordered[:, :, 1], atol=3e-5, rtol=0)
    ev.store._write_raw(DOMAIN / f"{kind}-{birth}.npz", **out, test_design=table[~train], checkpoint=checksum,
                        plan=ev.sites.previous.digest(PLAN), source=ev.sites.previous.digest(__file__))


def summarize():
    rows = {}
    hashes = {}
    for kind, birth in product(KINDS, ev.sites.previous.BIRTHS):
        path = DOMAIN / f"{kind}-{birth}.npz"
        hashes[path.name] = ev.sites.previous.digest(path)
        with np.load(path) as z:
            assert str(z["checkpoint"]) == ev.frozen(birth, kind)[2]
            assert str(z["source"]) == ev.sites.previous.digest(__file__) and str(z["plan"]) == ev.sites.previous.digest(PLAN)
            target = z["test_design"][:, 1:3].astype(bool)
            for n, mode, group in product(STEPS, ("live", "hidden"), ("all", "activity", "synapses")):
                key = f"{mode}/{n}/{group}"
                score = z[key]
                # Count indecision as one half to preserve chance on balanced, uninformative labels.
                probs = np.where(np.abs(score) < 1e-7, .5, (score > 0).astype(float))
                correct = np.where(target, probs, 1. - probs)
                for site, value in (("A", correct[:, 0]), ("B", correct[:, 1]), ("both", correct.prod(1))):
                    rows.setdefault(f"{kind}/{key}/{site}", []).append(float(value.mean()))
    idx = np.random.default_rng(91403807).integers(6, size=(20000, 6))
    summary = {k: [float(np.mean(v)), *np.quantile(np.array(v)[idx].mean(1), (.025, .975)).tolist()]
               for k, v in rows.items()}
    ev.store._write_json(ev.sites.EVIDENCE / "site-probe-results.json", dict(by_birth=rows, summary=summary, archives=hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--birth", type=int, choices=ev.sites.previous.BIRTHS)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    DOMAIN.mkdir(parents=True, exist_ok=True)
    if args.birth and args.kind:
        collect(args.birth, args.kind)
    else:
        cases = list(product((args.kind,) if args.kind else KINDS, ev.sites.previous.BIRTHS))
        def run(case):
            k, b = case
            subprocess.run([sys.executable, "-m", __spec__.name, "--kind", k, "--birth", str(b)], check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, cases))
        if not args.kind:
            summarize()
