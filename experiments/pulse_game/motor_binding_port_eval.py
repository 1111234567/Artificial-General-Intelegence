"""Real closed-loop visits, counterbalanced recall and unsignalled single-site reversals."""

import argparse
from dataclasses import replace, fields
from itertools import product

import numpy as np
import torch

from . import motor_binding_port as port, motor_binding_port_fit as fit
from . import running_start_site_order as prior
from . import interleave_revisit_train as store


DATA = port.DATA / "port-eval"
REVERSAL_PLAN = port.EVIDENCE / "reversal-plan.md"
KINDS = ("parent", *port.KINDS)
BLOCKS = ((0,) * 4 + (1,) * 4, (1,) * 4 + (0,) * 4)
PAST = (0, 1, 2, 4)


def body(birth, kind):
    if kind == "parent":
        model, head = fit.initial(birth, "state")
        return model, head.eval().requires_grad_(False), port.sites.previous.digest(port.parent.path(birth))
    return fit.load(birth, kind)


def panel(birth):
    scene, table, _ = port.sites.panel()
    _, group = np.unique(table[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
    rng = np.random.default_rng([81237149, birth])
    draws = rng.random((2, 9, group.max() + 1, 2), dtype=np.float32)[:, :, group]
    return scene, table, torch.from_numpy(draws)


def path(kind, birth):
    return DATA / f"{kind}-{birth}.npz"


def step(model, head, state, mem, scene, site, tape, mode, *, audit=False):
    sensory = port.marker(state, scene, site)
    key = head.key(sensory)
    ready = port.sites.prepare(model, state, scene, site)
    q = port.sites.evaluation.motor_p(model, ready)
    branches = port.sites.evaluation.run_pair(model, ready)
    p = torch.stack([head.logit(state, model.logit(t.final), key, mem).sigmoid() for t in branches], dim=1)
    query = (tape[:, 0] < q).long()
    actual = (tape[:, 1] < p.gather(1, query[:, None]).squeeze(1)).long()
    selected = port.sites.evaluation.reroute.select_state(query, [t.final for t in branches])
    out, receipt = port.sites.physical(selected, scene, site, actual, model, hide=mode == "hidden")
    taste = torch.zeros_like(receipt.paid) if mode == "hidden" else receipt.paid
    write_key = head.key(sensory.flip(1)) if mode == "swap_write" else key
    next_mem = head.write(mem, write_key, actual, taste, off=mode == "off")
    exact = (1 - q) * p[:, 0] + q * p[:, 1]
    if audit:
        ref, ref_mem, ref_receipt, _, ref_p = port.visit(model, head, state, mem, scene, site, tape,
                                                         mode=mode, integrate=True)
        for field in fields(ref):
            torch.testing.assert_close(getattr(ref, field.name), getattr(out, field.name), atol=2e-6, rtol=0)
        for field in fields(receipt):
            torch.testing.assert_close(getattr(ref_receipt, field.name), getattr(receipt, field.name), atol=0, rtol=0)
        torch.testing.assert_close(ref_mem, next_mem)
        torch.testing.assert_close(ref_p, exact, atol=4e-7, rtol=0)
    torch.testing.assert_close(receipt.room, actual ^ scene.room_flip)
    true_best = scene.best.gather(1, site[:, None]).squeeze(1)
    torch.testing.assert_close(receipt.paid, 2 * (actual == true_best).float() - 1)
    torch.testing.assert_close(receipt.paid, scene.goals.gather(1, receipt.endpoint[:, None]).squeeze(1))
    info = torch.column_stack((q, p[:, 0], p[:, 1], query, actual, receipt.room, receipt.endpoint, receipt.paid))
    return out, next_mem, info.numpy()


def encode(seq):
    return "".join("AB"[v] for v in seq)


def native_right(row):
    q, p0, p1 = row[:, :3].astype(np.float64).T
    return (1 - q) * p0 + q * p1


@torch.inference_mode()
def collect(kind, birth):
    torch.set_num_threads(1)
    model, head, sha = body(birth, kind)
    full, table, draws = panel(birth)
    modes = ("natural", "hidden", "off", "swap_write") if kind == "plastic" else ("natural", "hidden")
    wanted = set(prior.ORDERS) | {seq + (s,) for seq in BLOCKS for s in (0, 1)}
    prefixes = {seq[:n] for seq in wanted for n in range(1, len(seq) + 1)}
    collected = {}
    for ix in np.array_split(np.arange(len(table)), 4):
        scene, tape = full.select(ix), draws[:, :, ix]
        identities = [torch.full((len(ix),), s, dtype=torch.long) for s in (0, 1)]
        for mode in modes:
            def walk(past, state, mem):
                for s, site in enumerate(identities):
                    seq = past + (s,)
                    if seq not in prefixes:
                        continue
                    pair = tape[s, past.count(s)]
                    after, next_mem, info = step(model, head, state, mem, scene, site, pair, mode,
                                                 audit=(ix[0] == 0 and seq in ((0,), (1, 0), BLOCKS[0])))
                    collected.setdefault(f"{mode}/{encode(seq)}", []).append(info)
                    walk(seq, after, next_mem)
            walk((), model.start(len(ix)), torch.zeros(len(ix), 2))

        for first in (0, 1):
            last = 1 - first
            state, mem = model.start(len(ix)), torch.zeros(len(ix), 2)
            for s in (first, last):
                for n in range(3):
                    state, mem, _ = step(model, head, state, mem, scene, identities[s], tape[s, n], "natural")
            for flip in (0, 1):
                best = scene.best.clone()
                best[:, last] ^= flip
                trial_scene = replace(scene, best=best)
                temp, temp_mem = state, mem
                for n in range(5):
                    tape_now = tape[last, n + 3]
                    after, next_mem, info = step(model, head, temp, temp_mem, trial_scene, identities[last],
                                                 tape_now, "natural")
                    if n in PAST:
                        tag = f"change/{first}/{flip}/{n}"
                        collected.setdefault(tag + "/new", []).append(info)
                        _, _, old = step(model, head, temp, temp_mem, trial_scene, identities[first], tape[first, 3], "natural")
                        collected.setdefault(tag + "/old", []).append(old)
                    temp, temp_mem = after, next_mem
    arrays = {label: np.concatenate(v) for label, v in collected.items()}
    for first in (0, 1):
        for site in ("new", "old"):
            np.testing.assert_array_equal(arrays[f"change/{first}/0/0/{site}"][:, :5], arrays[f"change/{first}/1/0/{site}"][:, :5])
    for mode, seq in product(modes, prefixes):
        s = seq[-1]
        if mode == "hidden" or seq.count(s) == 1:
            pair = arrays[f"{mode}/{encode(seq)}"].reshape(6, 2, 2, 2, 2, 4, 8)
            np.testing.assert_allclose(np.take(pair, 0, axis=1 + s)[..., :3], np.take(pair, 1, axis=1 + s)[..., :3],
                                       atol=3e-6, rtol=0)
    store._write_raw(path(kind, birth), **arrays, design=table, tape=draws.numpy(), checkpoint=sha,
                     source=port.sites.previous.digest(__file__), plan=port.sites.previous.digest(port.PLAN),
                     reversal=port.sites.previous.digest(REVERSAL_PLAN))


def score_birth(kind, birth):
    data = {}
    with np.load(path(kind, birth)) as z:
        if str(z["source"]) != port.sites.previous.digest(__file__) or str(z["checkpoint"]) != body(birth, kind)[2]:
            raise ValueError("Stale behavioral run")
        scene, table, draws = panel(birth)
        np.testing.assert_array_equal(table, z["design"])
        np.testing.assert_array_equal(draws.numpy(), z["tape"])
        best = table[:, 1:3]
        conflict = best[:, 0] != best[:, 1]
        def add(label, vals):
            data.setdefault(label, []).append(np.asarray(vals).mean())
        modes = sorted({key.split("/")[0] for key in z.files if key.endswith("/A") and "/" in key})
        for mode in modes:
            for order in prior.ORDERS:
                for i, s in enumerate(order):
                    seq = order[:i + 1]
                    info = z[f"{mode}/{encode(seq)}"]
                    p = native_right(info)
                    good = np.where(best[:, s], p, 1 - p)
                    previous = order[:i].count(s)
                    pair = draws[s, previous].numpy()
                    q = pair[:, 0] < info[:, 0]
                    door = pair[:, 1] < np.where(q, info[:, 2], info[:, 1])
                    np.testing.assert_array_equal(door, info[:, 4])
                    sampled = (info[:, 7] + 1) / 2
                    np.testing.assert_array_equal(sampled, door == best[:, s])
                    add(f"{mode}/previous{previous}", good)
                    if previous and order[i-1] != s:
                        add(f"{mode}/switch_conflict", good[conflict])
                        add(f"{mode}/switch_conflict_sample", sampled[conflict])
                        add(f"{mode}/switch_agree", good[~conflict])
            for order in BLOCKS:
                probs = []
                for s in (0, 1):
                    p = native_right(z[f"{mode}/{encode(order + (s,))}"])
                    probs.append(np.where(best[:, s], p, 1 - p))
                old, new = probs[order[0]], probs[order[-1]]
                for name, values in (("earlier", old), ("recent", new), ("both", old * new),
                                     ("signed_switch", old + new - 1)):
                    add(f"{mode}/block_conflict/{name}", values[conflict])
        for first, flip, n, role in product((0, 1), (0, 1), PAST, ("new", "old")):
            s = first if role == "old" else 1 - first
            p = native_right(z[f"change/{first}/{flip}/{n}/{role}"])
            truth = (best[:, s] ^ flip) if role == "new" else best[:, s]
            add(f"change/{flip}/{n}/{role}", np.where(truth, p, 1 - p))
    return {key:float(np.mean(v)) for key, v in data.items()}


def summarize():
    bank, shas = {}, {}
    for kind in KINDS:
        group = [score_birth(kind, birth) for birth in port.sites.previous.BIRTHS]
        for key in group[0]:
            bank[f"{kind}/{key}"] = [row[key] for row in group]
        for birth in port.sites.previous.BIRTHS:
            shas[path(kind, birth).name] = port.sites.previous.digest(path(kind, birth))
    for kind in ("pooled", "state", "parent"):
        for key in ("natural/switch_conflict", "natural/block_conflict/both", "change/1/1/new"):
            bank[f"plastic-{kind}/{key}"] = (np.asarray(bank[f"plastic/{key}"]) - bank[f"{kind}/{key}"]).tolist()
    for mode in ("off", "swap_write", "hidden"):
        for key in ("switch_conflict", "block_conflict/both"):
            bank[f"plastic/natural-{mode}/{key}"] = (np.asarray(bank[f"plastic/natural/{key}"]) -
                                                   bank[f"plastic/{mode}/{key}"]).tolist()
    ix = np.random.default_rng(77109456).integers(6, size=(20000, 6))
    summary = {key:[np.mean(v).item(), *np.quantile(np.asarray(v)[ix].mean(1), (.025,.975)).tolist()]
               for key, v in bank.items()}
    store._write_json(port.EVIDENCE / "port-results.json", dict(by_birth=bank, summary=summary, archives=shas))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--birth", type=int, choices=port.sites.previous.BIRTHS)
    p.add_argument("--kind", choices=KINDS)
    args = p.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.kind and args.birth:
        collect(args.kind, args.birth)
    else:
        summarize()
