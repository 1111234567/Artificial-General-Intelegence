"""Frozen continuous acquisition and return to the first private door assignment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import running_start_sites as sites, running_start_sites_fit as specialised, running_start_credit as credit
from . import running_start_fit as placement
from . import interleave_revisit_train as store


COUNTS = (0, 1, 2, 4, 8)
KINDS = ("parent", "late", "placed", "two-site", "credit")
PREFIXES = ("birth", "silence", "after_A")
DOMAIN = sites.DATA / "two-site-eval"


def frozen(birth, kind):
    if kind == "parent":
        return sites.previous.load_final(birth, "wide")
    if kind == "two-site":
        return specialised.load(birth)
    if kind == "credit":
        return credit.load(birth)
    return placement.load_final(birth, kind)


def path(birth, kind):
    return DOMAIN / f"{kind}-{birth}.npz"


def audit_visit(receipt, query, action, game, site, draws):
    torch.testing.assert_close(query.side, (draws[:, 0] < query.probability).long())
    torch.testing.assert_close(action.side, (draws[:, 1] < action.probability).long())
    torch.testing.assert_close(receipt.door, action.side)
    torch.testing.assert_close(receipt.room, action.side ^ game.room_flip)
    torch.testing.assert_close(receipt.paid, game.goals.gather(1, receipt.endpoint[:, None]).squeeze(1))
    best = game.best.gather(1, site[:, None]).squeeze(1)
    torch.testing.assert_close(receipt.paid, (2 * action.side.eq(best).float() - 1))
    return torch.stack((query.side, receipt.door, receipt.room, receipt.endpoint, receipt.paid.long()), 1).to(torch.int8)


@torch.inference_mode()
def collect(birth, kind):
    torch.set_num_threads(1)
    model, _, sha = frozen(birth, kind)
    full, table, draws = sites.panel()
    pieces = {}
    for idx in np.array_split(np.arange(len(full)), 4):
        game = full.select(idx)
        tape = draws[:, :, idx]
        a = torch.zeros(len(game), dtype=torch.long)
        b = a + 1
        initial = model.start(len(game))
        blank = model.advance(initial, sites.world.senses(initial), 4 * sites.ROUND_TICKS)
        after_a = initial
        out = {}
        for n in range(4):
            after_a, paid, query, action = sites.visit(model, after_a, game, a, tape[0, n])
            out[f"A/{n}/receipt"] = audit_visit(paid, query, action, game, a, tape[0, n])
        blank_elapsed = after_a
        for n in range(9):
            if n in COUNTS:
                out[f"blank_after_A/{n}/probe_A"] = sites.probe(model, blank_elapsed, game, a)
            if n != 8:
                blank_elapsed = model.advance(blank_elapsed, sites.world.senses(blank_elapsed), sites.ROUND_TICKS)
        for prefix, state in zip(PREFIXES, (initial, blank, after_a), strict=True):
            for mode in ("live", "hidden"):
                current = state
                for n in range(9):
                    label = f"{prefix}/{mode}/{n}"
                    if n in COUNTS:
                        out[label + "/probe_B"] = sites.probe(model, current, game, b)
                        if prefix == "after_A":
                            out[label + "/probe_A"] = sites.probe(model, current, game, a)
                    if n == 8:
                        break
                    current, paid, query, action = sites.visit(model, current, game, b, tape[1, n], hide=mode == "hidden")
                    out[label + "/receipt"] = audit_visit(paid, query, action, game, b, tape[1, n])
        for label, value in out.items():
            pieces.setdefault(label, []).append(value.numpy())
    packed = {k: np.concatenate(rows) for k, rows in pieces.items()}
    # Full factorial table is in lexicographic order; index 2 is the unobserved B mapping.
    for prefix, n in product(PREFIXES, COUNTS):
        label = f"{prefix}/hidden/{n}/probe_B"
        grid = packed[label].reshape(6, 2, 2, 2, 2, 4)
        np.testing.assert_allclose(grid[:, :, 0], grid[:, :, 1], atol=3e-6, rtol=0)
        if n == 0:
            np.testing.assert_array_equal(packed[label], packed[f"{prefix}/live/0/probe_B"])
    np.testing.assert_array_equal(packed["blank_after_A/0/probe_A"], packed["after_A/live/0/probe_A"])
    store._write_raw(path(birth, kind), **packed, design=table, draws=draws.numpy(), checkpoint=sha,
                     code=sites.previous.digest(__file__), game=sites.previous.digest(sites.__file__),
                     protocol=sites.previous.digest(sites.PLAN))


def per_birth(birth, kind):
    measures = {}
    with np.load(path(birth, kind)) as data:
        if (str(data["checkpoint"]) != frozen(birth, kind)[2] or str(data["code"]) != sites.previous.digest(__file__)
                or str(data["protocol"]) != sites.previous.digest(sites.PLAN)
                or str(data["game"]) != sites.previous.digest(sites.__file__)):
            raise AssertionError("Stale frozen site evaluation")
        table = data["design"]
        masks = {"all": np.ones(len(table), bool), "conflict": table[:, 1] != table[:, 2],
                 "agree": table[:, 1] == table[:, 2]}
        for label in data.files:
            if "/probe_" in label:
                best = table[:, 1 if label.endswith("_A") else 2]
                correct = np.where(best, data[label], 1 - data[label]).astype(float)
            elif label.endswith("/receipt"):
                correct = (data[label][:, -1] + 1) / 2
            else:
                continue
            for stratum, selection in masks.items():
                measures[label + "/" + stratum] = float(correct[selection].mean())
    for n, stratum in product(COUNTS, masks):
        for prefix in PREFIXES:
            measures[f"{prefix}/feedback_gain/{n}/{stratum}"] = (
                measures[f"{prefix}/live/{n}/probe_B/{stratum}"] - measures[f"{prefix}/hidden/{n}/probe_B/{stratum}"])
        measures[f"after_A/revisit_change/{n}/{stratum}"] = (
            measures[f"after_A/live/{n}/probe_A/{stratum}"] - measures[f"after_A/live/0/probe_A/{stratum}"])
        measures[f"after_A/revisit_vs_silence/{n}/{stratum}"] = (
            measures[f"after_A/live/{n}/probe_A/{stratum}"] - measures[f"blank_after_A/{n}/probe_A/{stratum}"])
        measures[f"after_A/both_above_chance/{n}/{stratum}"] = min(
            measures[f"after_A/live/{n}/probe_A/{stratum}"], measures[f"after_A/live/{n}/probe_B/{stratum}"]) - .5
    return measures


def summarize():
    births = sites.previous.BIRTHS
    bank, digests = {}, {}
    for kind in KINDS:
        rows = [per_birth(b, kind) for b in births]
        for key in rows[0]:
            bank[kind + "/" + key] = [r[key] for r in rows]
        digests[kind] = {str(b): sites.previous.digest(path(b, kind)) for b in births}
    for n, stratum in product(COUNTS, ("all", "conflict", "agree")):
        for group, control in (("placed", "late"), ("two-site", "parent"), ("credit", "two-site")):
            for endpoint in (f"after_A/live/{n}/probe_B", f"after_A/live/{n}/probe_A"):
                suffix = f"/{endpoint}/{stratum}"
                bank[group + "-" + control + suffix] = (np.array(bank[group + suffix]) - bank[control + suffix]).tolist()
    idx = np.random.default_rng(91403663).integers(len(births), size=(20000, len(births)))
    summary = {}
    for label, values in bank.items():
        arr = np.asarray(values)
        summary[label] = [float(arr.mean()), *np.quantile(arr[idx].mean(1), (.025, .975)).tolist()]
    store._write_json(sites.EVIDENCE / "two-site-results.json",
                      dict(by_birth=bank, summary=summary, archives=digests, births=births,
                           probability="native current query and action integrated; earlier actual draws sampled"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--birth", choices=sites.previous.BIRTHS, type=int)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    DOMAIN.mkdir(parents=True, exist_ok=True)
    if args.birth and args.kind:
        collect(args.birth, args.kind)
    elif args.kind:
        def run(birth):
            subprocess.run([sys.executable, "-m", __spec__.name, "--kind", args.kind, "--birth", str(birth)], check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, sites.previous.BIRTHS))
    else:
        summarize()
