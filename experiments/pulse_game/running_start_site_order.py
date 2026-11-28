"""Replay all six-round training-support orders with frozen native two-site bodies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import running_start_sites_eval as ev


sites = ev.sites
digest = sites.previous.digest
DOMAIN = sites.DATA / "site-order"
PLAN = sites.EVIDENCE / "site-order-plan.md"
PROTOCOL = sites.EVIDENCE / "site-order-protocol.json"
RESULTS = sites.EVIDENCE / "site-order-results.json"
KINDS = ("parent", "two-site", "credit")
BIRTHS = sites.previous.BIRTHS
ROUNDS = 6
ORDERS = tuple(tuple(int(i not in a) for i in range(ROUNDS)) for a in combinations(range(ROUNDS), ROUNDS // 2))
MODES = ("live", "hidden")
BOOT_SEED, BOOT_COUNT = 91404221, 20000
CASES = tuple(product(KINDS, BIRTHS))
RECEIPT_FIELDS = ("query", "door", "room", "endpoint", "paid")
PROBABILITY_FIELDS = ("query_right", "action_right_if_query_left", "action_right_if_query_right")


def checkpoint_path(kind, birth):
    if kind == "parent":
        return sites.previous.destination(birth, "wide")
    return (ev.specialised if kind == "two-site" else ev.credit).path(birth)


def path(kind, birth):
    return DOMAIN / f"{kind}-{birth}.npz"


def register():
    fingerprints = sites.evaluation.fingerprint(sites.body.__file__, sites.previous.__file__)
    sources = [PLAN, Path(__file__), Path(ev.__file__), Path(sites.__file__), Path(ev.specialised.__file__),
               Path(ev.credit.__file__), sites.PLAN, ev.credit.PLAN]
    protocol = {
        "status": "registered after the A4-B8 result and before these frozen replays",
        "checkpoint_sha256": {f"{kind}-{birth}": digest(checkpoint_path(kind, birth)) for kind, birth in CASES},
        "source_sha256": fingerprints | {p.name: digest(p) for p in sources},
        "births": BIRTHS, "orders": ORDERS, "modes": MODES,
        "receipt_fields": RECEIPT_FIELDS, "probability_fields": PROBABILITY_FIELDS,
        "scene_panel": "running_start_sites.panel, all 384 rows, tape indexed by site and local visit 0..2",
        "native_round_ticks": sites.ROUND_TICKS, "exploration": 0.,
        "bootstrap_seed": BOOT_SEED, "bootstrap_replicates": BOOT_COUNT,
        "backend": "CPU", "threads_per_worker": 1, "torch": str(torch.__version__), "numpy": np.__version__,
    }
    payload = json.dumps(protocol, indent=2, allow_nan=False) + "\n"
    if not PROTOCOL.exists():
        sites.previous.atomic(PROTOCOL, lambda tmp: tmp.write_text(payload, encoding="utf8"))
    if PROTOCOL.read_text(encoding="utf8") != payload:
        raise ValueError("The site-order run no longer matches the registered protocol")
    return protocol, digest(PROTOCOL)


def same_state(actual, expected):
    if not sites.evaluation.reroute.equal_state(actual, expected):
        raise AssertionError("A split-query trajectory differs from the native visit")


def next_round(model, state, scene, site, tape, *, hide, audit):
    ready = sites.prepare(model, state, scene, site)
    query = sites.world.select(model, ready, tape[:, 0], 0.)
    trials = sites.evaluation.run_pair(model, ready)
    action_probs = torch.stack([sites.evaluation.motor_p(model, trial.final) for trial in trials], dim=1)
    branch = sites.evaluation.reroute.select_state(query.side, [trial.final for trial in trials])
    action = sites.world.select(model, branch, tape[:, 1], 0.)
    torch.testing.assert_close(action.probability, action_probs.gather(1, query.side[:, None]).squeeze(1), rtol=0, atol=0)
    state_after, receipt = sites.physical(branch, scene, site, action.side, model, hide=hide)
    actual = ev.audit_visit(receipt, query, action, scene, site, tape)
    inferred = receipt.door ^ (receipt.paid < 0).long()
    torch.testing.assert_close(inferred, scene.best.gather(1, site[:, None]).squeeze(1), rtol=0, atol=0)
    probs = torch.column_stack((query.probability, action_probs))
    if not torch.isfinite(probs).all():
        raise AssertionError("Nonfinite frozen policy")
    if audit:
        native_state, native_receipt, native_query, native_action = sites.visit(model, state, scene, site, tape, hide=hide)
        same_state(state_after, native_state)
        torch.testing.assert_close(query.probability, native_query.probability, rtol=0, atol=0)
        torch.testing.assert_close(action.probability, native_action.probability, rtol=0, atol=0)
        torch.testing.assert_close(actual, ev.audit_visit(native_receipt, native_query, native_action, scene, site, tape), rtol=0, atol=0)
    return state_after, probs.numpy(), actual.numpy()


def interventions(model, scene, tape, mode):
    """Work through a trie so every repeated schedule prefix uses the same physical history."""
    prefixes = {order[:n] for order in ORDERS for n in range(1, ROUNDS + 1)}
    audit_orders = ((0, 0, 0, 1, 1, 1), (0, 1, 0, 1, 0, 1))
    audit_prefixes = {order[:n] for order in audit_orders for n in range(1, ROUNDS + 1)}
    options = {
        prefix: tuple(prefix + (label,) for label in (0, 1) if prefix + (label,) in prefixes)
        for prefix in prefixes | {()}
    }
    observations = {}
    site_ports = (torch.zeros(len(scene), dtype=torch.long), torch.ones(len(scene), dtype=torch.long))

    def roll(prefix, state):
        for child in options[prefix]:
            label = child[-1]
            local = prefix.count(label)
            updated, probabilities, receipts = next_round(model, state, scene, site_ports[label], tape[label, local],
                                                           hide=mode == "hidden", audit=child in audit_prefixes)
            observations[child] = probabilities, receipts
            roll(child, updated)

    roll((), model.start(len(scene)))
    if set(observations) != prefixes:
        raise AssertionError("Some six-round physical histories were not evaluated")
    return tuple(np.stack([[observations[order[:n]][channel] for n in range(1, ROUNDS + 1)] for order in ORDERS])
                 for channel in range(2))


def event_layout():
    local = np.array([[order[:r].count(site) for r, site in enumerate(order)] for order in ORDERS])
    transition = np.array([["start" if r == 0 else "same" if site == order[r - 1] else "switch"
                            for r, site in enumerate(order)] for order in ORDERS])
    return local, transition


def audit_data(arrays, table, tape):
    local, _ = event_layout()
    order_data = np.array(ORDERS)
    flipped = [np.ravel_multi_index(tuple((1 - table[:, j] if i == j else table[:, i]) for i in range(table.shape[1])),
                                   (6, 2, 2, 2, 2, 4)) for j in (1, 2)]
    # Pairing must change only the audited private door, and never that row's random draws.
    for j, flip in enumerate(flipped, 1):
        expected = table.copy()
        expected[:, j] = 1 - table[:, j]
        np.testing.assert_array_equal(table[flip], expected)
        np.testing.assert_array_equal(tape[:, :, flip], tape)
    worst_error = 0.
    for mode, r in product(MODES, range(ROUNDS)):
        probs = arrays[f"{mode}/probabilities"][:, r]
        receipt = arrays[f"{mode}/receipts"][:, r]
        for index, site in enumerate(order_data[:, r]):
            q, a0, a1 = probs[index].T
            draws = tape[site, local[index, r]]
            try_right = draws[:, 0] < q
            door = draws[:, 1] < np.where(try_right, a1, a0)
            np.testing.assert_array_equal(receipt[index, :, 0], try_right)
            np.testing.assert_array_equal(receipt[index, :, 1], door)
            if mode == "hidden" or local[index, r] == 0:
                paired = flipped[site]
                diff = np.max(np.abs(probs[index] - probs[index, paired]))
                worst_error = max(worst_error, float(diff))
                np.testing.assert_allclose(probs[index], probs[index, paired], rtol=0, atol=3e-6)
                np.testing.assert_array_equal(receipt[index, :, :3], receipt[index, paired, :3])
            if mode == "hidden":
                alternate = flipped[1 - site]
                np.testing.assert_allclose(probs[index], probs[index, alternate], rtol=0, atol=3e-6)
                np.testing.assert_array_equal(receipt[index, :, :3], receipt[index, alternate, :3])
    for key in ("probabilities", "receipts"):
        np.testing.assert_array_equal(arrays[f"live/{key}"][:, 0], arrays[f"hidden/{key}"][:, 0])
    return worst_error


@torch.inference_mode()
def collect(kind, birth, protocol_sha):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(PROTOCOL) != protocol_sha:
        raise ValueError("Registered site-order protocol changed during evaluation")
    specification = json.loads(PROTOCOL.read_text(encoding="utf8"))
    model, _, sha = ev.frozen(birth, kind)
    if (specification["checkpoint_sha256"][f"{kind}-{birth}"] != sha or model.training or model.source != "live"
            or any(param.requires_grad for param in model.parameters())):
        raise ValueError("The frozen body differs from the registered live reader")
    target = path(kind, birth)
    if target.exists():
        with np.load(target, allow_pickle=False) as prior:
            if (str(prior["checkpoint"]), str(prior["protocol"])) == (sha, protocol_sha):
                return
    scene, table, draws = sites.panel()
    tape = draws[:, :3]
    if len(scene) != 384 or len(ORDERS) != 20 or any(order.count(0) != 3 for order in ORDERS):
        raise ValueError("New site-order support differs from the registered support")
    raw = {}
    for mode in MODES:
        prob, receipt = interventions(model, scene, tape, mode)
        raw[f"{mode}/probabilities"], raw[f"{mode}/receipts"] = prob, receipt
    leakage = audit_data(raw, table, tape.numpy())
    ev.store._write_raw(target, **raw, design=table, orders=ORDERS, draws=tape.numpy(), checkpoint=sha,
                        protocol=protocol_sha, kind=kind, birth=birth, max_hidden_map_probability_error=leakage)
    print(f"{kind} {birth}: all 20 site orders verified", flush=True)


def report_values(data, layout, scene_strata):
    local, transition = layout
    order_sites = np.array(ORDERS)
    best = data["design"][:, 1:3].T[order_sites].astype(bool)
    out, n_events = {}, {}
    strata = {"all": np.ones_like(local, dtype=bool), "some": local > 0}
    strata.update({str(n): local == n for n in range(3)})
    transitions = {"all": np.ones_like(local, dtype=bool)} | {name: transition == name for name in ("start", "same", "switch")}
    overall_rounds = {"all": np.ones_like(local, dtype=bool)}
    overall_rounds.update({str(r + 1): np.broadcast_to(np.arange(ROUNDS) == r, local.shape) for r in range(ROUNDS)})
    for mode in MODES:
        q, p0, p1 = data[f"{mode}/probabilities"].astype(float).transpose(3, 0, 1, 2)
        right = (1. - q) * p0 + q * p1
        expected_correct = np.where(best, right, 1. - right)
        actual_correct = (data[f"{mode}/receipts"][..., -1] + 1.) / 2.
        for (prior, have_prior), (label, trans), (step, round_mask) in product(strata.items(), transitions.items(), overall_rounds.items()):
            events = have_prior & trans & round_mask
            if not events.any():
                continue
            for maps, selected in scene_strata.items():
                cell = f"prior{prior}/{label}/{maps}/round{step}"
                n_events[cell] = int(events.sum() * selected.sum())
                out[f"integrated/{mode}/{cell}"] = float(expected_correct[events][:, selected].mean())
                out[f"sample/{mode}/{cell}"] = float(actual_correct[events][:, selected].mean())
        if mode == "hidden":
            np.testing.assert_allclose(expected_correct.mean(2), .5, rtol=0, atol=3e-6)
            np.testing.assert_array_equal(actual_correct.mean(2), .5)
        else:
            np.testing.assert_allclose(expected_correct[local == 0].mean(1), .5, rtol=0, atol=3e-6)
            np.testing.assert_array_equal(actual_correct[local == 0].mean(1), .5)
    for key in tuple(out):
        if "/live/" in key:
            out[key.replace("/live/", "/feedback_gain/")] = out[key] - out[key.replace("/live/", "/hidden/")]
    return out, n_events


def summarize(specification, protocol_sha):
    _, table, draws = sites.panel()
    maps_agree = table[:, 1] == table[:, 2]
    layout = event_layout()
    strata = {"all": np.ones(len(table), dtype=bool), "agree": maps_agree, "conflict": ~maps_agree}
    bank, manifest = {}, {}
    for kind, birth in CASES:
        archive = path(kind, birth)
        with np.load(archive, allow_pickle=False) as data:
            model_sha = specification["checkpoint_sha256"][f"{kind}-{birth}"]
            if (str(data["protocol"]), str(data["checkpoint"]), str(data["kind"]), int(data["birth"])) != (
                    protocol_sha, model_sha, kind, birth):
                raise ValueError(f"Stale registered output in {archive}")
            np.testing.assert_array_equal(data["orders"], ORDERS)
            np.testing.assert_array_equal(data["design"], table)
            np.testing.assert_array_equal(data["draws"], draws[:, :3].numpy())
            measures, counts = report_values(data, layout, strata)
            for key, value in measures.items():
                bank.setdefault(f"{kind}/{key}", []).append(value)
            manifest[archive.name] = {"archive_sha256": digest(archive), "checkpoint_sha256": model_sha,
                                      "max_hidden_map_probability_error": float(data["max_hidden_map_probability_error"])}
    for top, bottom in (("two-site", "parent"), ("credit", "two-site")):
        for key in measures:
            bank[f"{top}-minus-{bottom}/{key}"] = (np.asarray(bank[f"{top}/{key}"]) - bank[f"{bottom}/{key}"]).tolist()
    bootstrap = np.random.default_rng(BOOT_SEED).integers(len(BIRTHS), size=(BOOT_COUNT, len(BIRTHS)))
    intervals = {}
    for key, values in bank.items():
        arr = np.asarray(values)
        intervals[key] = [float(arr.mean()), *np.quantile(arr[bootstrap].mean(1), (.025, .975)).tolist()]
    ev.store._write_json(RESULTS, {"protocol_sha256": protocol_sha, "births": BIRTHS, "archives": manifest,
                                  "counts_per_birth": counts, "by_birth": bank, "summary": intervals})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--jobs", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        collect(args.kind, args.birth, args.worker)
        return
    spec, protocol_sha = register()
    print(f"Site-order protocol {protocol_sha}", flush=True)
    if args.register:
        return
    if args.summarize:
        summarize(spec, protocol_sha)
        return
    cases = product((args.kind,) if args.kind else KINDS, (args.birth,) if args.birth else BIRTHS)

    def run(case):
        kind, birth = case
        subprocess.run([sys.executable, "-m", __spec__.name, "--kind", kind, "--birth", str(birth),
                        "--worker", protocol_sha], check=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, cases))
    if not (args.kind or args.birth):
        summarize(spec, protocol_sha)


if __name__ == "__main__":
    main()
