"""Test body-generated addresses on the same closed-loop tapes as the sensory motor ports."""

import argparse
from itertools import product
import json

import numpy as np
import torch

from . import motor_binding_activity as activity, motor_binding_port_eval as other
from . import interleave_revisit_train as store


DOMAIN = activity.port.DATA / "activity-eval"


def path(kind, birth):
    return DOMAIN / f"{kind}-{birth}.npz"


@torch.inference_mode()
def collect(kind, birth):
    torch.set_num_threads(1)
    model, head, checksum = activity.load(birth, kind)
    full, table, draws = other.panel(birth)
    orders = set(other.prior.ORDERS) | {block + (s,) for block in other.BLOCKS for s in (0, 1)}
    prefixes = {order[:n] for order in orders for n in range(1, len(order) + 1)}
    rows = {}
    for ix in np.array_split(np.arange(len(table)), 4):
        scene, tape = full.select(ix), draws[:, :, ix]
        sites = [torch.full((len(ix),), s, dtype=torch.long) for s in (0, 1)]
        for hidden in (False, True):
            mode = "hidden" if hidden else "natural"
            def walk(previous, state, mem):
                for s, site in enumerate(sites):
                    sequence = previous + (s,)
                    if sequence not in prefixes:
                        continue
                    pair = tape[s, previous.count(s)]
                    final, written, receipt, _, p = activity.visit(model, head, state, mem, scene, site, pair,
                                                                  integrate=True, hidden=hidden)
                    true = scene.best[:, s]
                    torch.testing.assert_close(receipt.paid, 2 * (receipt.door == true).float() - 1)
                    torch.testing.assert_close(receipt.room, receipt.door ^ scene.room_flip)
                    torch.testing.assert_close(receipt.paid, scene.goals.gather(1, receipt.endpoint[:, None]).squeeze(1))
                    measured = torch.column_stack((p, receipt.door, receipt.room, receipt.endpoint, receipt.paid))
                    rows.setdefault(f"{mode}/{other.encode(sequence)}", []).append(measured.numpy())
                    walk(sequence, final, written)
            walk((), model.start(len(ix)), torch.zeros(len(ix), 2))
    arr = {key: np.concatenate(v) for key,v in rows.items()}
    for seq in prefixes:
        s = seq[-1]
        for mode in ("natural", "hidden"):
            if mode == "hidden" or seq.count(s) == 1:
                grid = arr[f"{mode}/{other.encode(seq)}"][:, 0].reshape(6, 2, 2, 2, 2, 4)
                np.testing.assert_allclose(np.take(grid, 0, axis=1+s), np.take(grid, 1, axis=1+s),
                                           atol=4e-6, rtol=0)
    store._write_raw(path(kind,birth), **arr, design=table, tape=draws.numpy(), checkpoint=checksum,
                     code=activity.port.sites.previous.digest(__file__), plan=activity.port.sites.previous.digest(activity.PLAN))


def summarize():
    hashes, values = {}, {}
    for kind, birth in product(activity.KINDS, activity.port.sites.previous.BIRTHS):
        one = {}
        name = path(kind,birth)
        hashes[name.name] = activity.port.sites.previous.digest(name)
        def save(key, array):
            one.setdefault(key, []).append(float(array.mean()))
        with np.load(name, allow_pickle=False) as z:
            assert str(z["checkpoint"]) == activity.load(birth, kind)[2]
            assert str(z["code"]) == activity.port.sites.previous.digest(__file__)
            _, table, tape = other.panel(birth)
            np.testing.assert_array_equal(z["design"], table)
            np.testing.assert_array_equal(z["tape"], tape)
            best = table[:, 1:3]
            conflict = best[:, 0] != best[:, 1]
            for mode in ("natural", "hidden"):
                for order in other.prior.ORDERS:
                    for i, s in enumerate(order):
                        row = z[f"{mode}/{other.encode(order[:i+1])}"]
                        p = row[:, 0]
                        mean = np.where(best[:, s], p, 1-p)
                        previous = order[:i].count(s)
                        save(f"{mode}/previous{previous}", mean)
                        if previous and order[i-1] != s:
                            save(f"{mode}/switch_conflict", mean[conflict])
                            save(f"{mode}/switch_conflict_sample", (row[conflict, 4] + 1) / 2)
                            save(f"{mode}/switch_agree", mean[~conflict])
                for block in other.BLOCKS:
                    probs = [z[f"{mode}/{other.encode(block+(s,))}"][:, 0] for s in (0, 1)]
                    correct = [np.where(best[:, s], p, 1-p) for s, p in enumerate(probs)]
                    old, new = correct[block[0]], correct[block[-1]]
                    for label, v in (("earlier", old), ("recent", new), ("both", old*new),
                                     ("signed_switch", old+new-1)):
                        save(f"{mode}/block_conflict/{label}", v[conflict])
        for key, group in one.items():
            values.setdefault(kind + "/" + key, []).append(float(np.mean(group)))
    baseline = json.loads((activity.port.EVIDENCE / "port-results.json").read_text(encoding="utf8"))
    for key in ("natural/switch_conflict", "natural/block_conflict/both"):
        for left, right in (("latch", "rekey"), ("latch", "plastic"), ("rekey", "plastic")):
            label = right + "/" + key
            control = values[label] if right in activity.KINDS else baseline["by_birth"][label]
            values[f"{left}-{right}/{key}"] = (np.array(values[f"{left}/{key}"]) - control).tolist()
    draw = np.random.default_rng(77109456).integers(6, size=(20000, 6))
    summary = {k:[np.mean(v).item(), *np.quantile(np.asarray(v)[draw].mean(1), (.025,.975)).tolist()]
               for k,v in values.items()}
    store._write_json(activity.port.EVIDENCE / "activity-results.json", dict(by_birth=values, summary=summary, archives=hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=activity.KINDS)
    p.add_argument("--birth", type=int, choices=activity.port.sites.previous.BIRTHS)
    args = p.parse_args()
    DOMAIN.mkdir(parents=True, exist_ok=True)
    if args.kind and args.birth:
        collect(args.kind, args.birth)
    else:
        summarize()
