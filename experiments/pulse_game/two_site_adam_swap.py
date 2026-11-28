"""Train two-site branches with independently sourced head weights and Adam moments."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_order_fork as fork
from . import two_site_order_probe as probe
from . import two_site_order_replay as replay


FORMAT = "pulse-game-two-site-adam-swap-v1"
DATA_ROOT = replay.ROOT / "data" / "two-site-adam-v1"
EVIDENCE_ROOT = replay.ROOT / "docs" / "evidence" / "two-site-adam-v1"
SEEDS = dict(zip(("01", "02"), replay.SEEDS[:2], strict=True))
PERMUTATION_SEEDS = tuple(range(37927501, 37927509))
START, END, FOLLOWUP, STOP = 192, 208, 240, 384
CHECKPOINT_STEPS = (START, END, FOLLOWUP, STOP)
FUTURE_SEED = SEEDS["01"]
PANEL_SHA256 = "3b01a0c9d373783590832cbb105aa1c74cfae38d9adb0ef815a08eecb6888ccd"
ADAM_FIELDS = {"step", "exp_avg", "exp_avg_sq"}


@dataclass(frozen=True)
class Case:
    head: str
    first: str
    second: str
    permutation_seed: int | None = None

    def __post_init__(self):
        if any(source not in SEEDS for source in (self.head, self.first, self.second)):
            raise ValueError("Head and moment sources must be 01 or 02")
        if self.permutation_seed is not None and self.permutation_seed not in PERMUTATION_SEEDS:
            raise ValueError("Permutation seed must be one of the eight existing orders")

    @property
    def slug(self):
        order = "original" if self.permutation_seed is None else f"perm{self.permutation_seed}"
        return f"h{self.head}-m{self.first}-v{self.second}-{order}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    encoded = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    bench.new_output(path, lambda stream: stream.write(encoded))


def hash_path(path):
    display = path.relative_to(replay.ROOT) if path.is_relative_to(replay.ROOT) else path
    return dict(path=display.as_posix(), sha256=bench.fit.digest(path))


def training_tape(dataset, case):
    """Return the fixed 01 future, with only the sixteen whole batches permutable."""
    future = list(replay.step_batches(dataset, FUTURE_SEED, start=START, stop=STOP))
    width = END - START
    block, suffix = future[:width], future[width:]
    if case.permutation_seed is not None:
        order = np.random.default_rng(case.permutation_seed).permutation(width)
        block = [block[index] for index in order]
    if any(len(batch["case_id"]) != replay.BATCH_SIZE for _, batch in future):
        raise ValueError("Every future batch must contain 128 complete lives")
    ids = np.concatenate([batch["case_id"] for _, batch in future])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("The shared future must contain disjoint batches")
    metadata = dict(
        future_seed=FUTURE_SEED,
        original_one_based_steps=[step for step, _ in block],
        ordered_block_ids_sha256=replay.batch_identity({"case_id": np.concatenate(
            [batch["case_id"] for _, batch in block])}),
        ordered_suffix_ids_sha256=replay.batch_identity({"case_id": np.concatenate(
            [batch["case_id"] for _, batch in suffix])}),
    )
    return block + suffix, metadata


def assert_frozen(state):
    if (bench.fit.state_digest(state.model.state_dict()) != state.warm_start["frozen_body_sha256"]
            or bench.fit.state_digest(state.head.inherited.state_dict())
            != state.warm_start["frozen_inherited_sha256"]):
        raise ValueError("Frozen body or inherited controller differs from the replay")


def optimizer_names(state):
    """Map the replay constructor's live parameter order to serialized Adam IDs."""
    names = {id(parameter): name for name, parameter in state.head.named_parameters()}
    live = [parameter for group in state.optimizer.param_groups for parameter in group["params"]]
    if [id(p) for p in live] != [id(p) for p in state.live]:
        raise ValueError("Optimizer parameter order differs from the replay constructor")
    param_ids = [index for group in state.optimizer.state_dict()["param_groups"] for index in group["params"]]
    return dict(zip(param_ids, (names[id(parameter)] for parameter in live), strict=True))


def validate_adam(saved, expected_groups, names, head, step):
    if saved.keys() != {"state", "param_groups"} or not fork.exact(saved["param_groups"], expected_groups):
        raise ValueError("Adam group mapping or hyperparameters differ from the replay")
    if saved["state"].keys() != names.keys():
        raise ValueError("Adam state IDs do not match the trainable parameters")
    for index, name in names.items():
        values = saved["state"][index]
        if (values.keys() != ADAM_FIELDS or not isinstance(values["step"], torch.Tensor)
                or values["step"].shape != torch.Size([]) or values["step"].item() != step):
            raise ValueError(f"Invalid Adam state fields or age for {name} at step {step}")
        for field in ("exp_avg", "exp_avg_sq"):
            moment = values[field]
            if (not isinstance(moment, torch.Tensor) or moment.shape != head[name].shape
                    or moment.dtype != head[name].dtype or not torch.isfinite(moment).all()):
                raise ValueError(f"Invalid Adam {field} for {name}")
        if (values["exp_avg_sq"] < 0).any():
            raise ValueError(f"Negative Adam second moment for {name}")


def load_anchor(dataset, state, source, names, replay_root, replay_evidence):
    seed = SEEDS[source]
    path = replay.checkpoint_path(seed, START, replay_root)
    source_record = hash_path(path)
    proof_path = replay_evidence / f"replay-{seed}.json"
    proof = read_json(proof_path)
    matching = [entry for entry in proof["checkpoints"] if entry["step"] == START]
    if (len(matching) != 1 or matching[0]["sha256"] != source_record["sha256"]
            or matching[0]["path"].replace("\\", "/") != path.relative_to(replay_root).as_posix()
            or proof["format"] != replay.FORMAT or proof["birth"] != replay.BIRTH or proof["seed"] != seed
            or proof["manifest_sha256"] != dataset.manifest_sha256 or proof["warm_start"] != state.warm_start
            or proof["verified"] is not True or not all(proof["matches"].values())):
        raise ValueError(f"Verified replay provenance differs for source {source}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(payload[key] for key in ("format", "birth", "seed", "step", "manifest_sha256", "warm_start")) != (
        replay.FORMAT, replay.BIRTH, seed, START, dataset.manifest_sha256, state.warm_start
    ):
        raise ValueError(f"Replay checkpoint provenance differs for source {source}")
    saved, target = payload["head"], state.head.state_dict()
    if list(saved) != list(target) or any(
        not isinstance(saved[name], torch.Tensor) or saved[name].shape != value.shape
        or saved[name].dtype != value.dtype or not torch.isfinite(saved[name]).all()
        for name, value in target.items()
    ):
        raise ValueError(f"Head parameter names, order, shape or dtype differs for source {source}")
    inherited = {name.removeprefix("inherited."): value for name, value in saved.items()
                 if name.startswith("inherited.")}
    if not fork.exact(inherited, state.head.inherited.state_dict()):
        raise ValueError(f"Frozen inherited tensors differ for source {source}")
    validate_adam(payload["optimizer"], state.optimizer.state_dict()["param_groups"], names, saved, START)
    return payload, dict(**source_record, seed=seed, proof=hash_path(proof_path)), proof["updates"]


def verify_historical_tape(tape, history):
    recorded = [row for row in history if START < row["step"] <= STOP]
    if [row["step"] for row in recorded] != list(range(START + 1, STOP + 1)):
        raise ValueError("Verified replay lacks the declared future steps")
    for step, batch in tape:
        row = recorded[step - START - 1]
        if row["scenario"] != batch["scenario"] or row["case_ids_sha256"] != replay.batch_identity(batch):
            raise ValueError(f"Batch differs from verified path 01 at original step {step}")


def setup(dataset, case, replay_root, replay_evidence):
    state = replay.initialize(dataset, FUTURE_SEED)
    names = optimizer_names(state)
    loaded = {source: load_anchor(dataset, state, source, names, replay_root, replay_evidence) for source in SEEDS}
    head = loaded[case.head][0]["head"]
    first = loaded[case.first][0]["optimizer"]
    second = loaded[case.second][0]["optimizer"]
    ages = [payload["optimizer"]["state"] for payload, _, _ in loaded.values()]
    for index, name in names.items():
        if not fork.exact(ages[0][index]["step"], ages[1][index]["step"]):
            raise ValueError(f"Adam step tensors differ for {name}")
    selected = dict(state={index: dict(step=first["state"][index]["step"].clone(),
                                       exp_avg=first["state"][index]["exp_avg"].clone(),
                                       exp_avg_sq=second["state"][index]["exp_avg_sq"].clone())
                           for index in names}, param_groups=first["param_groups"])
    state.head.load_state_dict(head, strict=True)
    state.optimizer.load_state_dict(selected)
    state.step = START
    assert_frozen(state)
    if not fork.exact(state.head.state_dict(), head) or not fork.exact(state.optimizer.state_dict(), selected):
        raise ValueError("Loaded head or Adam tensors differ from the selected sources")
    tape, future = training_tape(dataset, case)
    verify_historical_tape(tape, loaded["01"][2])
    spec = dict(format=FORMAT, birth=replay.BIRTH, slug=case.slug, **asdict(case),
                start=START, end=END, stop=STOP, **future, batch_size=replay.BATCH_SIZE,
                exploration=replay.EXPLORATION, gradient_clipping_max_norm=2.,
                warm_start=state.warm_start, manifest_sha256=dataset.manifest_sha256,
                sources={source: record for source, (_, record, _) in loaded.items()},
                optimizer_parameters=[dict(id=index, name=name, shape=list(head[name].shape),
                                           dtype=str(head[name].dtype)) for index, name in names.items()],
                optimizer_groups=json.loads(json.dumps(selected["param_groups"])))
    return state, tape, spec, names


def checkpoint_path(directory, step):
    return directory / f"step-{step:03d}.pt"


def validate_updates(updates, tape, step):
    if len(updates) != step - START:
        raise ValueError("Checkpoint update log does not reach its declared step")
    for update, (expected_step, (original_step, batch)) in zip(
        updates, enumerate(tape[:step - START], START + 1), strict=True
    ):
        if (update["step"] != expected_step or update["original_step"] != original_step
                or update["scenario"] != batch["scenario"] or update["case_ids_sha256"] != replay.batch_identity(batch)
                or update["lives"] != len(batch["case_id"]) or update["visits"] != batch["site"].size
                or not 0 <= update["successes"] <= update["visits"]
                or not np.isfinite(update["loss"]) or not np.isfinite(update["gradient_norm"])
                or update["gradient_norm"] < 0):
            raise ValueError(f"Invalid batch provenance or training totals at step {expected_step}")


def save_checkpoint(directory, state, spec, names, updates, runtime):
    assert_frozen(state)
    head, optimizer = state.head.state_dict(), state.optimizer.state_dict()
    if json.loads(json.dumps(optimizer["param_groups"])) != spec["optimizer_groups"]:
        raise ValueError("Adam group mapping or hyperparameters changed during training")
    validate_adam(optimizer, optimizer["param_groups"], names, head, state.step)
    path = checkpoint_path(directory, state.step)
    fork.state_output(path, dict(spec=spec, step=state.step, head=head, optimizer=optimizer,
                                 updates=updates, runtime=runtime))
    return dict(step=state.step, **hash_path(path))


def training_totals(updates):
    lives_by_scenario = Counter()
    for update in updates:
        lives_by_scenario[update["scenario"]] += update["lives"]
    return dict(updates=len(updates), lives_by_scenario=dict(sorted(lives_by_scenario.items())),
                **{key: sum(update[key] for update in updates) for key in ("successes", "visits", "lives")})


def read_checkpoint(path, state, spec, names, tape, step):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["spec"] != spec or record["step"] != step:
        raise ValueError(f"Checkpoint case provenance differs: {path}")
    validate_updates(record["updates"], tape, step)
    validate_adam(record["optimizer"], state.optimizer.state_dict()["param_groups"], names, record["head"], step)
    return record


def train(dataset, case, directory, replay_root, replay_evidence):
    run_path = directory / "run.json"
    if run_path.exists():
        raise FileExistsError(run_path)
    state, tape, spec, names = setup(dataset, case, replay_root, replay_evidence)
    runtime = dict(torch_version=str(torch.__version__), numpy_version=np.__version__,
                   torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
    checkpoints, updates = [], []
    available = [step for step in CHECKPOINT_STEPS if checkpoint_path(directory, step).exists()]
    if available != list(CHECKPOINT_STEPS[:len(available)]):
        raise ValueError(f"Missing intermediate checkpoints in {directory}")
    for step in available:
        path = checkpoint_path(directory, step)
        record = read_checkpoint(path, state, spec, names, tape, step)
        if record["runtime"] != runtime or record["updates"][:len(updates)] != updates:
            raise ValueError(f"Checkpoint runtime or previous updates differ: {path}")
        if step == START and (not fork.exact(state.head.state_dict(), record["head"])
                              or not fork.exact(state.optimizer.state_dict(), record["optimizer"])):
            raise ValueError(f"Checkpoint does not reproduce the selected initial tensors: {path}")
        state.head.load_state_dict(record["head"], strict=True)
        state.optimizer.load_state_dict(record["optimizer"])
        state.step, updates = step, record["updates"]
        assert_frozen(state)
        checkpoints.append(dict(step=step, **hash_path(path)))
    if not available:
        checkpoints.append(save_checkpoint(directory, state, spec, names, updates, runtime))
    print(f"{case.slug} start={state.step} torch={runtime['torch_version']}", flush=True)
    for step, (source_step, batch) in enumerate(tape[state.step - START:], state.step + 1):
        result = replay.train_step(state, batch)
        if state.step != step:
            raise RuntimeError(f"Adam update and branch step disagree at {step}")
        updates.append(dict(step=step, original_step=source_step, scenario=batch["scenario"],
                            case_ids_sha256=replay.batch_identity(batch), **asdict(result)))
        if step in CHECKPOINT_STEPS:
            validate_updates(updates, tape, step)
            checkpoints.append(save_checkpoint(directory, state, spec, names, updates, runtime))
            print(f"{case.slug} step={step} batch_successes={result.successes}", flush=True)
    totals = dict(fork=training_totals(updates[:END - START]),
                  suffix=training_totals(updates[END - START:]),
                  full_future=training_totals(updates))
    write_json(run_path, dict(spec=spec, runtime=runtime, checkpoints=checkpoints, updates=updates, totals=totals))


def measure(dataset, case, directory, evidence, replay_root, replay_evidence):
    if evidence.exists():
        raise FileExistsError(evidence)
    run_path = directory / "run.json"
    run = read_json(run_path)
    state, tape, spec, names = setup(dataset, case, replay_root, replay_evidence)
    if run["spec"] != spec or [row["step"] for row in run["checkpoints"]] != list(CHECKPOINT_STEPS):
        raise ValueError(f"Training case provenance differs: {run_path}")
    panel = probe.prepare_panel(dataset)
    if panel.sample_sha256 != PANEL_SHA256 or (panel.snapshots, panel.lives, panel.families) != (852, 852, 213):
        raise ValueError("Validation panel differs from the prior two-site study")
    measures = []
    for checkpoint in run["checkpoints"]:
        step = checkpoint["step"]
        path = checkpoint_path(directory, step)
        if hash_path(path) != {key: checkpoint[key] for key in ("path", "sha256")}:
            raise ValueError(f"Training checkpoint has changed: {path}")
        record = read_checkpoint(path, state, spec, names, tape, step)
        if record["runtime"] != run["runtime"] or record["updates"] != run["updates"][:step - START]:
            raise ValueError(f"Checkpoint disagrees with the recorded training: {path}")
        if step == START and (not fork.exact(state.head.state_dict(), record["head"])
                             or not fork.exact(state.optimizer.state_dict(), record["optimizer"])):
            raise ValueError(f"Checkpoint does not reproduce the selected initial tensors: {path}")
        state.head.load_state_dict(record["head"], strict=True)
        assert_frozen(state)
        metrics = probe.score_panel(state.model, state.head.eval(), panel)
        measures.append(dict(step=step, head_checkpoint_sha256=checkpoint["sha256"], probe=metrics))
        print(f"{case.slug} step={step} both_sites={metrics['both_sites_expected']:.6f}", flush=True)
    if run["totals"] != dict(fork=training_totals(run["updates"][:END - START]),
                             suffix=training_totals(run["updates"][END - START:]),
                             full_future=training_totals(run["updates"])):
        raise ValueError(f"Training totals disagree with complete update log: {run_path}")
    write_json(evidence, dict(training=run, training_record=hash_path(run_path),
                              validation_panel_sha256=panel.sample_sha256, measures=measures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "measure"))
    for component in ("head", "first", "second"):
        parser.add_argument(f"--{component}", choices=tuple(SEEDS), required=True)
    parser.add_argument("--permutation-seed", type=int, choices=PERMUTATION_SEEDS)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--evidence-root", type=Path, default=EVIDENCE_ROOT)
    parser.add_argument("--replay-root", type=Path, default=replay.DEFAULT_REPLAY_ROOT)
    parser.add_argument("--replay-evidence", type=Path, default=replay.DEFAULT_EVIDENCE_ROOT)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    case = Case(args.head, args.first, args.second, args.permutation_seed)
    dataset = bench.Dataset(args.root)
    directory = args.data_root.resolve() / case.slug
    sources = args.replay_root.resolve(), args.replay_evidence.resolve()
    if args.action == "train":
        train(dataset, case, directory, *sources)
    else:
        measure(dataset, case, directory, args.evidence_root.resolve() / f"{case.slug}.json", *sources)


if __name__ == "__main__":
    main()
