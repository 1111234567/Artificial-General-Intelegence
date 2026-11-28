"""Verify the archived fixed-W01/m01 controls and fill the four primary step-224 scores."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import two_site_adam_reference as reference
from . import two_site_adam_swap as swap
from . import two_site_benchmark as bench
from . import two_site_order_fork as fork
from . import two_site_order_probe as probe
from . import two_site_order_replay as replay


FORMAT = "pulse-game-two-site-v-window-controls-v1"
DATA = replay.ROOT / "data/two-site-v-window-v1/controls"
OUTPUT = replay.ROOT / "docs/evidence/two-site-v-window-v1/controls.json"
ORDERS = (None, *swap.PERMUTATION_SEEDS)
STEPS = (208, 240, 384)
MIDDLE = 224
PRIMARY = ORDERS[:2]
TAPE_FIELDS = ("future_seed", "original_one_based_steps", "ordered_block_ids_sha256", "ordered_suffix_ids_sha256")
verify = reference.verify


def check_head(state, saved, path):
    live = state.head.state_dict()
    head = saved["head"]
    verify(live.keys() == head.keys() and all(
        isinstance(head[name], torch.Tensor) and value.shape == head[name].shape
        and value.dtype == head[name].dtype and torch.isfinite(head[name]).all()
        for name, value in live.items()), f"Invalid registered head tensors: {path}")
    state.head.load_state_dict(head, strict=True)
    swap.assert_frozen(state)


def measure(state, names, panel, path, saved, step, archived):
    verify(saved["step"] == step, f"Wrong checkpoint step: {path}")
    checkpoint = swap.hash_path(path)
    if archived is not None:
        verify(checkpoint["sha256"] == archived["head_checkpoint_sha256"], f"Checkpoint SHA changed: {path}")
    check_head(state, saved, path)
    optimizer = saved["optimizer"]
    swap.validate_adam(optimizer, state.optimizer.state_dict()["param_groups"], names, saved["head"], step)
    head_sha = bench.fit.state_digest(saved["head"])
    adam_sha = reference.optimizer_digest(optimizer)
    result = probe.score_panel(state.model, state.head.eval(), panel)
    row = dict(step=step, head_checkpoint_path=checkpoint["path"], head_checkpoint_sha256=checkpoint["sha256"],
               head_sha256=head_sha, optimizer_sha256=adam_sha, probe=result)
    if archived is not None:
        old = archived["probe"]
        verify(result.keys() == old.keys() and all(result[key] == old[key] for key in ("snapshots", "lives", "families")),
               f"Archived validation denominator differs: {path}")
        delta = max(abs(result[key] - old[key]) for key in probe.PROBE_COLUMNS)
        verify(delta <= 1e-6, f"Archived validation score differs ({delta}): {path}")
        verify(archived.get("head_sha256", head_sha) == head_sha and archived.get("optimizer_sha256", adam_sha) == adam_sha,
               f"Archived head or Adam tensor digest differs: {path}")
        row["archived_probe_max_absolute_difference"] = delta
    return row


def natural_control(dataset, arm, proof):
    original = {entry["step"]: entry for entry in proof["checkpoints"]}
    checkpoints = {}
    for row in arm["measures"]:
        step = row["step"]
        path = replay.checkpoint_path(swap.FUTURE_SEED, step)
        verify(row["head_checkpoint_path"] == path.relative_to(replay.ROOT).as_posix()
               and row["head_checkpoint_sha256"] == original[step]["sha256"], f"Archive replay source mismatch: {path}")
        saved = replay._read_step(dataset, swap.FUTURE_SEED, step, replay.DEFAULT_REPLAY_ROOT)
        verify(saved["warm_start"] == proof["warm_start"]
               and saved["updates"] == proof["updates"][step - replay.SAVE_EVERY:step],
               f"Replay checkpoint metadata differs: {path}")
        checkpoints[step] = (path, saved, row)
    updates = {update["step"]: update for update in proof["updates"]}
    return checkpoints, updates, []


def permuted_control(dataset, arm, seed, tape, metadata, anchor):
    directory = replay.ROOT / fork.case_directory(swap.START, swap.FUTURE_SEED, swap.FUTURE_SEED, False, seed)
    run_path, score_path = directory / "run.json", directory / "scores.json"
    run, scores = swap.read_json(run_path), swap.read_json(score_path)
    window = tape[:swap.END - swap.START]
    spec = dict(start=swap.START, end=swap.END, receiver=swap.FUTURE_SEED, donor=swap.FUTURE_SEED, reverse=False,
                manifest_sha256=dataset.manifest_sha256, anchor_sha256=anchor,
                ordered_block_ids_sha256=metadata["ordered_block_ids_sha256"], repeated_lives_if_completed_epoch=0,
                missing_lives_if_completed_epoch=0, scenarios=dict(Counter(batch["scenario"] for _, batch in window)),
                permutation_seed=seed, original_one_based_steps=metadata["original_one_based_steps"])
    agenda = dict(spec, checkpoints=list(STEPS))
    verify({key: value for key, value in run.items() if key != "updates"} == agenda
           and scores["training"] == agenda and scores["validation_panel_sha256"] == swap.PANEL_SHA256,
           f"Changed archived order fork: {directory}")
    updates = {}
    for step, ((_, batch), log) in enumerate(zip(tape, run["updates"], strict=True), swap.START + 1):
        recorded_step, scenario, successes, loss = log
        verify((recorded_step, scenario) == (step, batch["scenario"]), f"Wrong fork batch at {directory}/{step}")
        updates[step] = dict(step=step, scenario=scenario, successes=successes, loss=loss)
    checkpoints = {}
    for row, old in zip(arm["measures"], scores["measures"], strict=True):
        step = row["step"]
        path = swap.checkpoint_path(directory, step)
        verify((step, row["head_checkpoint_sha256"], row["archived_probe"]) ==
               (old["step"], old["head_checkpoint_sha256"], old["probe"])
               and row["head_checkpoint_path"] == path.relative_to(replay.ROOT).as_posix(), f"Fork archive source mismatch: {path}")
        saved = reference.read_checkpoint(path)
        verify(saved["spec"] == spec, f"Fork checkpoint specification mismatch: {path}")
        checkpoints[step] = (path, saved, row)
    return checkpoints, updates, [swap.hash_path(run_path), swap.hash_path(score_path)]


def transplanted_control(case, state, tape, spec, names):
    directory = swap.DATA_ROOT / case.slug
    run_path, score_path = directory / "run.json", swap.EVIDENCE_ROOT / f"{case.slug}.json"
    run, scores = swap.read_json(run_path), swap.read_json(score_path)
    verify(run == scores["training"] and swap.hash_path(run_path) == scores["training_record"]
           and run["spec"] == spec and scores["validation_panel_sha256"] == swap.PANEL_SHA256
           and tuple(row["step"] for row in run["checkpoints"]) == swap.CHECKPOINT_STEPS,
           f"Archived transplant provenance differs: {case.slug}")
    swap.validate_updates(run["updates"], tape, swap.STOP)
    checkpoints = {}
    for checkpoint, old in zip(run["checkpoints"], scores["measures"], strict=True):
        step = checkpoint["step"]
        path = swap.checkpoint_path(directory, step)
        verify(dict(step=step, **swap.hash_path(path)) == checkpoint
               and (step, checkpoint["sha256"]) == (old["step"], old["head_checkpoint_sha256"]),
               f"Transplant archive source mismatch: {path}")
        saved = swap.read_checkpoint(path, state, spec, names, tape, step)
        verify(saved["runtime"] == run["runtime"] and saved["updates"] == run["updates"][:step - swap.START],
               f"Transplant checkpoint training history differs: {path}")
        if step == swap.START:
            verify(fork.exact(saved["head"], state.head.state_dict())
                   and fork.exact(saved["optimizer"], state.optimizer.state_dict()),
                   f"Transplant starting tensors differ from W01/m01/v02: {path}")
        else:
            checkpoints[step] = (path, saved, old)
    return checkpoints, {row["step"]: row for row in run["updates"]}, [swap.hash_path(run_path), swap.hash_path(score_path)]


def replay_middle(state, names, panel, case, tape, checkpoints, historical, data_root):
    start_path, start, _ = checkpoints[STEPS[0]]
    end_path, end, _ = checkpoints[STEPS[1]]
    state.head.train()
    state.head.inherited.eval()
    check_head(state, start, start_path)
    state.optimizer.load_state_dict(deepcopy(start["optimizer"]))
    verify(fork.exact(state.optimizer.state_dict(), start["optimizer"]), f"Restore changed Adam state: {start_path}")
    state.step = STEPS[0]
    updates = []
    source = dict(step=state.step, **swap.hash_path(start_path))
    target = dict(step=STEPS[1], **swap.hash_path(end_path))
    for step, batch in tape[STEPS[0] - swap.START:STEPS[1] - swap.START]:
        result = replay.train_step(state, batch)
        verify(step == state.step, f"Adam and suffix clocks differ: {case.slug}/{step}")
        row = dict(step=step, original_step=step, scenario=batch["scenario"], case_ids_sha256=replay.batch_identity(batch),
                   **asdict(result))
        verify(all(row[key] == value for key, value in historical[step].items()),
               f"Replayed update differs from archived training: {case.slug}/{step}")
        updates.append(row)
        if step == MIDDLE:
            saved = dict(format=FORMAT, slug=case.slug, step=step, manifest_sha256=state.manifest_sha256,
                         warm_start=state.warm_start, source=source, verified_terminal=target,
                         head=deepcopy(state.head.state_dict()), optimizer=deepcopy(state.optimizer.state_dict()),
                         updates=list(updates))
    verify(all(fork.exact(actual, end[key]) for key, actual in (
        ("head", state.head.state_dict()), ("optimizer", state.optimizer.state_dict()))),
        f"Replaying 209–240 changed the archived head or Adam tensors: {case.slug}")
    path = swap.checkpoint_path(data_root / case.slug, MIDDLE)
    if path.exists():
        verify(fork.exact(reference.read_checkpoint(path), saved), f"Previously written step 224 differs: {path}")
    else:
        fork.state_output(path, saved)
    measured = measure(state, names, panel, path, saved, MIDDLE, None)
    measured.update(replay_verification=dict(source=source, terminal=target, replayed_updates=len(updates),
                                            head_and_adam_bitwise_equal=True, archived_update_log_equal=True))
    return measured


def extension(dataset, case, terminal, original_terminal, archive):
    if case.permutation_seed not in PRIMARY:
        return None
    path = swap.EVIDENCE_ROOT / f"extension-{case.slug}.json"
    checkpoint_path = replay.ROOT / terminal["head_checkpoint_path"]
    checkpoint_sha = terminal["head_checkpoint_sha256"]
    if case.permutation_seed is None and case.second == "01":
        path = replay.ROOT / "docs/evidence/two-site-training-v1/extension-732-37927101.json"
        checkpoint_path = replay.ROOT / original_terminal["path"]
        checkpoint_sha = original_terminal["sha256"]
    scoring = swap.read_json(path)
    info = scoring["checkpoint"]
    all_scores = scoring["overall"]["all"]
    dual_scores = scoring["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    verify((scoring["split"], scoring["manifest_sha256"], info["birth"], info["sha256"], info.get("arm", case.slug),
            all_scores["visits"], dual_scores["snapshots"], dual_scores["lives"], dual_scores["families"]) ==
           ("extension", dataset.manifest_sha256, replay.BIRTH, checkpoint_sha, case.slug, 276480, 3468, 2868, 169),
           f"Extension outcome source differs: {path}")
    result = dict(**swap.hash_path(path), checkpoint_path=checkpoint_path.relative_to(replay.ROOT).as_posix(),
                  checkpoint_sha256=checkpoint_sha, overall=all_scores, probe=dual_scores)
    if archive is not None:
        verify(archive["report"] == result["path"] and archive["sha256"] == result["sha256"]
               and archive["probe"] == dual_scores and archive["successes"] == all_scores["successes"]
               and archive["actual"] == all_scores["actual"], f"Archived extension summary differs: {path}")
    return result


def controls(dataset, data_root):
    panel = probe.prepare_panel(dataset)
    verify(panel.sample_sha256 == swap.PANEL_SHA256 and (panel.snapshots, panel.lives, panel.families) == (852, 852, 213),
           "Validation panel differs from the registered panel")
    archive = swap.read_json(reference.OUTPUT)
    verify(archive["validation_panel_sha256"] == panel.sample_sha256 and archive["manifest_sha256"] == dataset.manifest_sha256,
           "Archived reference uses a different panel or dataset")
    natural_arms = {arm["slug"]: arm for arm in archive["reference_arms"]}
    extension_results = {row["arm"]: row for row in swap.read_json(swap.EVIDENCE_ROOT / "extension-results.json")["rows"]}
    proof_path = replay.DEFAULT_EVIDENCE_ROOT / f"replay-{swap.FUTURE_SEED}.json"
    proof = swap.read_json(proof_path)
    rows = []
    for seed in ORDERS:
        transplant = swap.Case("01", "01", "02", seed)
        state, tape, spec, names = swap.setup(dataset, transplant, replay.DEFAULT_REPLAY_ROOT, replay.DEFAULT_EVIDENCE_ROOT)
        tape_meta = {key: spec[key] for key in TAPE_FIELDS}
        order = "original" if seed is None else f"perm{seed}"
        original_terminal = reference.natural_terminal(dataset, swap.FUTURE_SEED, state, proof) if seed is None else None
        for second in ("02", "01"):
            case = swap.Case("01", "01", second, seed)
            sources = dict(head=spec["sources"][case.head], first=spec["sources"][case.first], second=spec["sources"][second])
            if second == "02":
                checkpoints, updates, records = transplanted_control(case, state, tape, spec, names)
            else:
                old = natural_arms[case.slug]
                expected = dict(**asdict(case), **tape_meta, manifest_sha256=dataset.manifest_sha256,
                                source_anchor_sha256=sources["head"]["sha256"], ordered_future_ids_sha256=reference.ids_sha(
                                    np.concatenate([batch["case_id"] for _, batch in tape])))
                verify(old["training"]["spec"] == expected and old["validation_panel_sha256"] == panel.sample_sha256,
                       f"Reference control source or tape differs: {case.slug}")
                if seed is None:
                    checkpoints, updates, records = natural_control(dataset, old, proof)
                    records.append(swap.hash_path(proof_path))
                else:
                    checkpoints, updates, records = permuted_control(dataset, old, seed, tape, tape_meta, sources["head"]["sha256"])
                records.append(swap.hash_path(reference.OUTPUT))
            verify(tuple(checkpoints) == STEPS, f"Missing archived control checkpoints: {case.slug}")
            measures = [measure(state, names, panel, path, saved, step, archived)
                        for step, (path, saved, archived) in checkpoints.items()]
            if seed in PRIMARY:
                measures.insert(1, replay_middle(state, names, panel, case, tape, checkpoints, updates, data_root))
            scored = extension(dataset, case, measures[-1], original_terminal, extension_results.get(case.slug))
            rows.append(dict(slug=case.slug, order=order, **asdict(case), sources=sources, tape=tape_meta,
                             training_records=records, measures=measures, extension=scored))
            print(case.slug, " ".join(f"{m['step']}:{m['probe']['both_sites_expected']:.6f}" for m in measures), flush=True)
    return dict(format=FORMAT, manifest_sha256=dataset.manifest_sha256, validation_panel_sha256=panel.sample_sha256,
                panel=dict(snapshots=panel.snapshots, lives=panel.lives, families=panel.families, lived_visits=panel.lived_visits,
                           batch_size=256, preserve_batches=False),
                runtime=dict(torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                             interop_threads=torch.get_num_interop_threads()),
                controls=sorted(rows, key=lambda row: (ORDERS.index(row["permutation_seed"]), row["second"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Evidence already exists: {args.output}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    swap.write_json(args.output, controls(bench.Dataset(bench.DEFAULT_ROOT), args.data_root.resolve()))


if __name__ == "__main__":
    main()
