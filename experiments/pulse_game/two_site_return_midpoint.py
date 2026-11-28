"""Audit and score the saved step-192 return-schedule checkpoints."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import islice, product
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_order_probe as probe
from . import two_site_return_eval as evaluation
from . import two_site_return_fresh as fresh
from . import two_site_return_train as training


FORMAT = "pulse-game-two-site-return-midpoint-v1"
PANEL_SHA256 = "3b01a0c9d373783590832cbb105aa1c74cfae38d9adb0ef815a08eecb6888ccd"
PANEL_COUNTS = (852, 852, 213)
SCORES = ("new_site_expected", "old_site_expected", "both_sites_expected")
STEP = training.MIDPOINT
BATCH_SIZE = training.BATCH_SIZE


def registered_start(birth, initialization):
    if initialization == "fresh":
        model, head, init = fresh.initialize(birth)
        kind, source = fresh.INITIALIZATION, init["inherited_source_sha256"]
    else:
        model, head, source = bench.fit.load_final(birth, bench.WARM_START)
        kind, init = bench.WARM_START, {}
    return dict(kind=bench.WARM_START, initialization=kind, sha256=source,
                frozen_body_sha256=bench.fit.state_digest(model.state_dict()),
                frozen_inherited_sha256=bench.fit.state_digest(head.inherited.state_dict()),
                initial_head_sha256=bench.fit.state_digest(head.state_dict())), init


def native_prefix(dataset, seed):
    order, site = sha256(), sha256()
    by_scenario = Counter()
    for batch in islice(dataset.batches("train", BATCH_SIZE, shuffle_seed=seed), STEP):
        order.update(np.asarray(batch["case_id"], dtype="<u8").tobytes())
        site.update(batch["site"].tobytes())
        by_scenario[batch["scenario"]] += len(batch["case_id"])
    if sum(by_scenario.values()) != STEP * BATCH_SIZE:
        raise ValueError(f"Incomplete original training prefix for seed {seed}")
    return dict(ordered_case_ids_sha256=order.hexdigest(), native_sites_sha256=site.hexdigest(),
                lives_by_scenario=dict(sorted(by_scenario.items())))


def checkpoint(dataset, path, *, birth, seed, arm, start, step):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    ledger = saved["training"]
    expected = ("train", seed, arm, step, BATCH_SIZE, step * BATCH_SIZE, step * BATCH_SIZE * 12,
                step * BATCH_SIZE * 12 * 37, training.LR, training.EXPLORATION, 526)
    observed = tuple(ledger[k] for k in ("split", "seed", "arm", "updates", "batch_size", "lives", "visits",
                                         "body_ticks", "lr", "exploration", "trainable_parameters"))
    if ((saved["format"], saved["manifest_sha256"], saved["birth"], saved["warm_start"]) !=
            (bench.CHECKPOINT_FORMAT, dataset.manifest_sha256, birth, start) or observed != expected):
        raise ValueError(f"Checkpoint provenance, initialization or training budget differs: {path}")

    inherited = {name.removeprefix("inherited."): tensor for name, tensor in saved["head"].items()
                 if name.startswith("inherited.")}
    hashes = (bench.fit.state_digest(saved["body"]), bench.fit.state_digest(inherited),
              bench.fit.state_digest(saved["head"]))
    if hashes != (start["frozen_body_sha256"], start["frozen_inherited_sha256"], saved["head_sha256"]):
        raise ValueError(f"Frozen body, inherited interface or saved head differs from its digest: {path}")
    if step == 0 and hashes[2] != start["initial_head_sha256"]:
        raise ValueError(f"Actual initial head differs from its registered prototype: {path}")
    return ledger, dict(sha256=bench.fit.digest(path), head_sha256=hashes[2])


def score_one(dataset, panel, data, relative, birth, seed, arm, start, prefix):
    directory = data / relative
    initial, _ = checkpoint(dataset, directory / "initial.pt", birth=birth, seed=seed, arm=arm, start=start, step=0)
    if initial["changed_visits"] or initial["changed_lives"]:
        raise ValueError(f"Initial checkpoint has training experiences: {directory}")
    source = directory / f"step{STEP}.pt"
    ledger, checkpoint_hashes = checkpoint(dataset, source, birth=birth, seed=seed, arm=arm, start=start, step=STEP)
    if any(ledger[key] != value for key, value in prefix.items()):
        raise ValueError(f"Training case prefix differs from the original registered shuffle: {source}")
    changed = ledger["changed_lives"]
    if ((arm == "immediate") != (changed > 0) or ledger["changed_visits"] != 2 * changed
            or (ledger["effective_sites_sha256"] != ledger["native_sites_sha256"]) != (changed > 0)):
        raise ValueError(f"Training route differs from its registered arm: {source}")

    model, head, loaded_birth = bench.load_checkpoint(source, dataset)
    if loaded_birth != birth or bench.fit.state_digest(head.state_dict()) != checkpoint_hashes["head_sha256"]:
        raise ValueError(f"Restored midpoint differs from its validated checkpoint: {source}")
    scores = probe.score_panel(model, head, panel, probe=bench.probe_sites, columns=SCORES, keep_snapshots=True)
    return dict(birth=birth, shuffle_seed=seed, arm=arm, checkpoint=dict(path=source.relative_to(data).as_posix(),
                **checkpoint_hashes), training={key: ledger[key] for key in (
                    "updates", "lives", "visits", "body_ticks", "changed_lives", "changed_visits",
                    "ordered_case_ids_sha256", "native_sites_sha256", "effective_sites_sha256",
                )}, probe={key: scores[key] for key in ("snapshots", "lives", "families", *SCORES)})


def evaluate(dataset, data, wait_seconds):
    evaluation.ensure_manifest(dataset)
    panel = probe.prepare_panel(dataset)
    if (panel.snapshots, panel.lives, panel.families) != PANEL_COUNTS or panel.sample_sha256 != PANEL_SHA256:
        raise ValueError("Midpoint probe does not contain the registered validation snapshots")
    starts, prefixes = {}, {seed: native_prefix(dataset, seed) for seed in training.SEEDS}
    pending = {}
    for initialization, births, seeds in (("warm", training.BIRTHS, training.SEEDS),
                                          ("fresh", fresh.BIRTHS, (fresh.SEED,))):
        for birth in births:
            expected, metadata = registered_start(birth, initialization)
            start_name = f"{initialization}/{birth}"
            starts[start_name] = {**expected, **metadata}
            if initialization == "fresh" and any(expected[key] != starts[f"warm/{birth}"][key] for key in (
                "sha256", "frozen_body_sha256", "frozen_inherited_sha256",
            )):
                raise ValueError(f"Fresh and warm controllers use different frozen parameters for birth {birth}")
            for seed, arm in product(seeds, training.ARMS):
                name = f"{birth}-{seed}-{arm}" if initialization == "warm" else f"fresh/{birth}-{arm}"
                pending[name] = (start_name, birth, seed, arm, expected)

    paths = {}
    total = len(pending)
    deadline = monotonic() + wait_seconds
    while pending:
        for relative, (start_name, birth, seed, arm, expected) in list(pending.items()):
            if not (data / relative / f"step{STEP}.pt").is_file():
                continue
            result = score_one(dataset, panel, data, relative, birth, seed, arm, expected, prefixes[seed])
            paths[relative] = dict(start=start_name, **result)
            del pending[relative]
            joint = result["probe"]["both_sites_expected"]
            print(f"{len(paths)}/{total} {relative}: joint={joint:.5f}", flush=True)
        if pending:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Missing step-{STEP} checkpoints: {', '.join(pending)}")
            sleep(min(10, remaining))

    groups = {}
    for name, result in sorted(paths.items()):
        key = f"{result['start']}/{result['shuffle_seed']}"
        groups.setdefault(key, {})[result["arm"]] = name
    pairs = {}
    for key, pair in groups.items():
        immediate, native = (paths[pair[arm]]["probe"] for arm in ("immediate", "native"))
        pairs[key] = dict(**pair, immediate_minus_native={score: immediate[score] - native[score] for score in SCORES})
    return dict(format=FORMAT, status="passed", manifest_sha256=dataset.manifest_sha256, training_step=STEP,
                counts={"controllers": len(paths), "pairs": len(pairs)},
                panel=dict(split="validation", snapshots=panel.snapshots, lives=panel.lives,
                           families=panel.families, sample_sha256=panel.sample_sha256,
                           lived_visits_through_snapshot=panel.lived_visits, replay_batching="compact"),
                protocol="Each checkpoint replays the original validation choices under its own policy through the first changed receipt. Two independent site probes use copies of that post-receipt state, on the registered snapshots with opposite correct doors.",
                starts=starts, paths=dict(sorted(paths.items())), pairs=pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=evaluation.DATA)
    parser.add_argument("--output", type=Path, default=evaluation.EVIDENCE / "midpoint.json")
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    args = parser.parse_args(argv)
    if args.output.exists() or args.wait_seconds < 0:
        parser.error("Use a new output path and a nonnegative wait")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    dataset = bench.Dataset(args.root)
    evaluation.write_json(args.output, evaluate(dataset, args.data, args.wait_seconds))
    print(args.output)


if __name__ == "__main__":
    main()
