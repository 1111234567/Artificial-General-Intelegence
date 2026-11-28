"""Materialized event plans for the two-site closed-loop receipt task.

The environment reads hidden maps and clocks to produce receipts for sampled
doors. The policy sees only the sensory stream produced by the runner. Uniform
tapes specify randomness for its query and actual choice. They contain no
preselected actions or counterfactual feedback.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import combinations, permutations, product
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "two-site-v1"
DATASET_ID = "two-site-v1"
SCHEMA_VERSION = 1
SHARD_SIZE = 2048
ROUTE_PREFIX = 6
PULSE_TICKS = 2
SHORT_OFFSETS = (0, 6, 12)
LONG_OFFSETS = (0, 20, 46)
SEEDS = {"train": 2925876143, "validation": 3465162991, "extension": 1974077361}
PROFILES = {
    "full": {"train": 32, "validation": 4, "extension": 1},
    "tiny": {"train": 1, "validation": 1, "extension": 1},
}
ARRAY_SCHEMA = {
    "case_id": {"dtype": "<u8", "shape": ["N"]},
    "family_id": {"dtype": "<u8", "shape": ["N"]},
    "goal": {"dtype": "|u1", "shape": ["N"]},
    "site_flip": {"dtype": "|u1", "shape": ["N"]},
    "room_flip": {"dtype": "|u1", "shape": ["N"]},
    "site": {"dtype": "|u1", "shape": ["N", "T"]},
    "best": {"dtype": "|u1", "shape": ["N", "T", 2]},
    "visual_best": {"dtype": "|u1", "shape": ["N", "T", 2]},
    "starts": {"dtype": "<u2", "shape": ["N", "T", 2]},
    "draws": {"dtype": "<f4", "shape": ["N", "T", 2]},
}
DESIGN = np.asarray(list(product(range(6), range(2), range(2), range(2), range(2))), dtype=np.uint8)
HIDDEN_MAPS = np.asarray(list(product(range(2), repeat=2)), dtype=np.uint8)
CLOCK_PAIRS = tuple(
    np.asarray([p for p in product(SHORT_OFFSETS, repeat=2) if compare(*p)], dtype="<u2")
    for compare in (lambda e, t: e == t, lambda e, t: e < t, lambda e, t: e > t)
)
LONG_CLOCK = np.zeros(max(SHORT_OFFSETS) + 1, dtype="<u2")
LONG_CLOCK[list(SHORT_OFFSETS)] = LONG_OFFSETS


@dataclass(frozen=True)
class Scenario:
    name: str
    visits: int
    window: int
    treatment: str


def _scenarios(split):
    if split != "extension":
        return tuple(Scenario(treatment, 12, 16, treatment) for treatment in (
            "stable_truthful", "stable_fixed_misleading", "reversal_truthful", "reversal_stale",
        ))
    return tuple(
        Scenario(f"{prefix}_{visits}_{treatment}", visits, window, treatment)
        for visits, (prefix, window), treatment in product(
            (24, 48), (("horizon", 16), ("long_wait", 48)),
            ("stable_truthful", "stable_fixed_misleading", "repeated_truthful", "repeated_stale",
             "repeated_persistent_conflict"),
        )
    )


def _specification(profile):
    replicas = PROFILES[profile]
    splits = {}
    for split in SEEDS:
        scenarios = {}
        shards = []
        families_per_panel = len(DESIGN) * replicas[split]
        for scenario in _scenarios(split):
            lives = families_per_panel * len(HIDDEN_MAPS)
            scenarios[scenario.name] = {
                "lives": lives, "families": families_per_panel, "visits": scenario.visits,
                "window": scenario.window, "treatment": scenario.treatment,
                "distribution": "ood" if split == "extension" else "id",
                "paired_panel": f"{split}_{scenario.visits}",
            }
            for part, first in enumerate(range(0, lives, SHARD_SIZE)):
                shards.append({
                    "path": f"{split}/{scenario.name}-{part:03d}.npz",
                    "scenario": scenario.name,
                    "lives": min(SHARD_SIZE, lives - first),
                    "visits": scenario.visits,
                    "window": scenario.window,
                })
        splits[split] = {
            "lives": sum(shard["lives"] for shard in shards),
            "families": families_per_panel * len({item.visits for item in _scenarios(split)}),
            "scenarios": scenarios,
            "shards": shards,
        }
    return {
        "dataset_id": DATASET_ID,
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "array_schema": ARRAY_SCHEMA,
        "route_prefix_ticks": ROUTE_PREFIX,
        "event_pulse_ticks": PULSE_TICKS,
        "goal_orders": [list(goal) for goal in permutations((-1, 0, 1))],
        "generator": {
            "rng": "numpy.PCG64",
            "seeds": SEEDS,
            "replicas_per_stratum": replicas,
            "short_offsets": list(SHORT_OFFSETS),
            "long_offsets": list(LONG_OFFSETS),
            "family_key": "SHA-256 of site XOR first site, then little-endian E/T starts, in C order",
            "family_id": "first eight bytes of base-window family key read as unsigned little-endian",
            "draw_channels": ["query_uniform", "actual_door_uniform"],
            "start_channels": ["displayed_endpoint", "true_taste"],
            "array_hash": "SHA-256 of C-order raw array bytes",
            "rule_switches": {
                "id": "one site before a visit between indices 4 and 8 inclusive",
                "ood": "same site before each quarter boundary with an offset of -1, 0 or 1 visit",
                "phase_constraint": "two visits to the changing site with a visit elsewhere between them",
            },
        },
        "splits": splits,
    }


def _rngs(seed, visits):
    children = np.random.SeedSequence([seed, visits]).spawn(4)
    return tuple(np.random.Generator(np.random.PCG64(child)) for child in children)


@lru_cache(maxsize=None)
def _order_bank(length):
    orders = []
    for indices in combinations(range(length), length // 2):
        order = np.zeros(length, dtype=np.uint8)
        order[list(indices)] = 1
        if np.count_nonzero(order[1:] != order[:-1]) >= 3:
            orders.append(order)
    return np.stack(orders)


def _switch_options(order, target, extension):
    """Require a departure and return to the treated site in every latent rule phase."""
    if extension:
        quarter = len(order) // 4
        candidates = product(*(range(k * quarter - 1, k * quarter + 2) for k in range(1, 4)))
    else:
        candidates = ((tick,) for tick in range(4, 9))
    valid = []
    positions = np.flatnonzero(order == target)
    for change in candidates:
        edges = (0, *change, len(order))
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            visits = positions[(a <= positions) & (positions < b)]
            if len(visits) < 2 or visits[-1] - visits[0] == len(visits) - 1:
                break
        else:
            valid.append(change)
    return valid


def _clock_tape(rng, visits):
    clock = np.empty((visits, 2), dtype="<u2")
    picks = rng.integers(0, 3, size=visits)
    for first in range(0, visits, 3):
        for j, category in enumerate(rng.permutation(3)):
            tick = first + j
            clock[tick] = CLOCK_PAIRS[category][picks[tick]]
    return clock


def _schedule_key(site, starts):
    return sha256((site ^ site[0]).tobytes() + starts.tobytes()).digest()


@dataclass(frozen=True)
class FamilyBank:
    design: np.ndarray
    family_id: np.ndarray
    site: np.ndarray
    starts: np.ndarray
    draws: np.ndarray
    switches: np.ndarray


def _families(split, visits, replicas, schedule_keys, draw_keys, family_ids):
    extension = split == "extension"
    assignment, schedule, change, uniform = _rngs(SEEDS[split], visits)
    design = assignment.permutation(np.tile(DESIGN, (replicas, 1)))
    count = len(design)
    identity = np.empty(count, dtype="<u8")
    site = np.empty((count, visits), dtype=np.uint8)
    starts = np.empty((count, visits, 2), dtype="<u2")
    draws = np.empty((count, visits, 2), dtype="<f4")
    phases = 4 if extension else 2
    switches = np.empty((count, phases - 1), dtype=np.uint8)
    orders = _order_bank(visits // phases)
    for row, (_, _, _, first, target) in enumerate(design):
        # Reject by physical itinerary and both clocks before hidden maps and uniforms are assigned.
        for _ in range(1024):
            blocks = orders[schedule.integers(len(orders), size=phases)].copy()
            blocks[0] ^= blocks[0, 0] ^ first
            itinerary = blocks.ravel()
            clock = _clock_tape(schedule, visits)
            key = _schedule_key(itinerary, clock)
            keys = (key, _schedule_key(itinerary, LONG_CLOCK[clock])) if extension else (key,)
            if schedule_keys.isdisjoint(keys):
                break
        else:
            raise ValueError("Could not allocate a new physical schedule")
        schedule_keys.update(keys)
        identifier = int.from_bytes(key[:8], "little")
        if identifier in family_ids:
            raise ValueError("Family identifier collision")
        family_ids.add(identifier)

        tape = uniform.random((visits, 2), dtype=np.float32)
        draw_key = sha256(tape.tobytes()).digest()
        if draw_key in draw_keys:
            raise ValueError("Unexpected uniform tape reuse")
        draw_keys.add(draw_key)
        valid = _switch_options(itinerary, target, extension)
        if not valid:
            raise ValueError("No switch schedule with a local revisit in every phase")
        switches[row] = valid[change.integers(len(valid))]
        identity[row], site[row], starts[row], draws[row] = identifier, itinerary, clock, tape
    return FamilyBank(design, identity, site, starts, draws, switches)


def _case_id(family, scenario, doors):
    fields = int(family).to_bytes(8, "little") + scenario.encode("ascii") + doors.tobytes()
    return int.from_bytes(sha256(fields).digest()[:8], "little")


def _scenario_arrays(bank, scenario):
    def repeat(array):
        return np.repeat(array, len(HIDDEN_MAPS), axis=0)

    family_id = repeat(bank.family_id)
    doors = np.tile(HIDDEN_MAPS, (len(bank.family_id), 1))
    goal, site_flip, room_flip, _, target = repeat(bank.design).T
    ticks = np.arange(scenario.visits)
    initial = np.repeat(doors[:, None, :], scenario.visits, axis=1)
    best = initial.copy()
    rows = np.arange(len(family_id))
    treatment = scenario.treatment
    if treatment.startswith(("reversal_", "repeated_")):
        phase = ((ticks[None, :, None] >= repeat(bank.switches)[:, None, :]).sum(2) % 2).astype(np.uint8)
        best[rows[:, None], ticks, target[:, None]] ^= phase
    shown = best.copy()
    if treatment.endswith("_stale"):
        shown = initial
    if treatment in {"stable_fixed_misleading", "repeated_persistent_conflict"}:
        shown[rows[:, None], ticks, target[:, None]] ^= 1
    case_id = np.asarray([_case_id(family, scenario.name, pair)
                          for family, pair in zip(family_id, doors, strict=True)], dtype="<u8")
    starts = LONG_CLOCK[bank.starts] if scenario.window == 48 else bank.starts
    return {
        "case_id": case_id, "family_id": family_id, "goal": goal, "site_flip": site_flip,
        "room_flip": room_flip, "site": repeat(bank.site), "best": best, "visual_best": shown,
        "starts": repeat(starts), "draws": repeat(bank.draws),
    }


def _planned_shards(spec):
    schedules, draws, family_ids, case_ids = set(), set(), set(), set()
    for split, fields in spec["splits"].items():
        banks = {
            visits: _families(split, visits, PROFILES[spec["profile"]][split], schedules, draws, family_ids)
            for visits in sorted({item.visits for item in _scenarios(split)})
        }
        records = iter(fields["shards"])
        for scenario in _scenarios(split):
            arrays = _scenario_arrays(banks[scenario.visits], scenario)
            identities = set(map(int, arrays["case_id"]))
            if len(identities) != len(arrays["case_id"]) or not case_ids.isdisjoint(identities):
                raise ValueError("Case identifier collision")
            case_ids.update(identities)
            for first in range(0, len(arrays["case_id"]), SHARD_SIZE):
                record = next(records)
                yield record, {name: array[first:first + record["lives"]] for name, array in arrays.items()}


def _json_bytes(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _array_hashes(arrays):
    return {name: sha256(array.tobytes(order="C")).hexdigest() for name, array in arrays.items()}


def _read_shard(path, record):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Shard must be a real file inside the dataset: {path}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"Shard byte hash differs: {path}")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        if len(archive.files) != len(ARRAY_SCHEMA) or set(archive.files) != set(ARRAY_SCHEMA):
            raise ValueError(f"Shard fields differ: {path}")
        arrays = {name: archive[name] for name in ARRAY_SCHEMA}
    dims = {"N": record["lives"], "T": record["visits"]}
    for name, obj in arrays.items():
        fields = ARRAY_SCHEMA[name]
        shape = tuple(dims.get(part, part) for part in fields["shape"])
        if obj.dtype.str != fields["dtype"] or obj.shape != shape:
            raise ValueError(f"Invalid dtype or shape for {path}:{name}")
    if _array_hashes(arrays) != record["array_sha256"]:
        raise ValueError(f"Shard array hash differs: {path}")
    return arrays


def _npz_bytes(arrays):
    """Fix serialization order, NPY version and ZIP metadata for repeatable output."""
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name in ARRAY_SCHEMA:
            item = ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            item.create_system = 0
            data = BytesIO()
            np.lib.format.write_array(data, np.ascontiguousarray(arrays[name]), version=(1, 0), allow_pickle=False)
            archive.writestr(item, data.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=6)
    return buffer.getvalue()


def _atomic_file(path, temp_dir, write):
    with NamedTemporaryFile(dir=temp_dir, prefix=".two-site-v1-", suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temp.unlink()
            raise
    try:
        if path.exists() or path.is_symlink():
            raise ValueError(f"Refusing to replace {path}")
        temp.rename(path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def _build_lock(path):
    # Locking a byte lets an interrupted process release its lock without a stale PID file.
    if path.is_symlink():
        raise ValueError(f"Refusing to use a symlinked build lock: {path}")
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Another builder is active for {path}") from error
        yield


def _manifest(root):
    file = root / "manifest.json"
    if root.is_symlink() or file.is_symlink():
        raise ValueError(f"Dataset root and manifest must be real paths: {root}")
    raw = file.read_bytes()
    result = json.loads(raw)
    if result.get("profile") not in PROFILES:
        raise ValueError(f"Unsupported dataset build profile: {file}")
    expected = _specification(result["profile"])
    if set(result) != set(expected) or set(result["splits"]) != set(expected["splits"]):
        raise ValueError(f"Unexpected manifest fields: {file}")
    for field in expected.keys() - {"splits"}:
        if result[field] != expected[field]:
            raise ValueError(f"Unexpected manifest field {field}: {file}")
    for split, fields in expected["splits"].items():
        actual = result["splits"][split]
        if set(fields) != set(actual) or len(actual["shards"]) != len(fields["shards"]):
            raise ValueError(f"Unexpected manifest split {split}: {file}")
        for field in fields.keys() - {"shards"}:
            if fields[field] != actual[field]:
                raise ValueError(f"Unexpected manifest split field {split}:{field}: {file}")
        for need, got in zip(fields["shards"], actual["shards"], strict=True):
            details = {key: value for key, value in got.items() if key not in {"sha256", "array_sha256"}}
            if details != need or set(got.get("array_sha256", {})) != set(ARRAY_SCHEMA):
                raise ValueError(f"Unexpected shard entry {need['path']}: {file}")
            for digest in (got.get("sha256"), *got["array_sha256"].values()):
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError(f"Invalid digest for {need['path']}: {file}")
    return result, sha256(raw).hexdigest()


def _check_inventory(root, manifest, *, staging=False):
    expected = {"manifest.json"}
    expected.update(record["path"] for split in manifest["splits"].values() for record in split["shards"])
    if staging:
        expected.add(".build-spec.json")
    actual = set()
    allowed_dirs = set(SEEDS)
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink() or (path.is_dir() and relative not in allowed_dirs):
            raise ValueError(f"Unexpected dataset entry: {path}")
        if not path.is_dir():
            actual.add(relative)
    if actual != expected:
        raise ValueError(f"Unexpected dataset inventory: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")


def verify(root=DEFAULT_ROOT):
    """Validate the published files and replay the split, family and draw assignment."""
    root = Path(root)
    manifest, _ = _manifest(root)
    _check_inventory(root, manifest)
    expected = _specification(manifest["profile"])
    records = (item for split in SEEDS for item in manifest["splits"][split]["shards"])
    for (record, arrays), actual in zip(_planned_shards(expected), records, strict=True):
        hashes = _array_hashes(arrays)
        if actual["array_sha256"] != hashes:
            raise ValueError(f"Shard differs from its deterministic event plan: {record['path']}")
        _read_shard(root / actual["path"], actual)
    return manifest


def build(root=DEFAULT_ROOT, *, profile="full"):
    """Prepare the complete tree beside its destination, then publish with one rename."""
    root = Path(root)
    spec = _specification(profile)
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = root.with_name(f".{root.name}.building")
    lock = root.with_name(f".{root.name}.build.lock")
    with _build_lock(lock):
        if root.exists() or root.is_symlink():
            prior = verify(root)
            if prior["profile"] != profile:
                raise ValueError(f"Refusing to replace the published {prior['profile']} dataset at {root}")
            return prior

        marker = stage / ".build-spec.json"
        encoded = _json_bytes(spec)
        if stage.is_symlink() or marker.is_symlink():
            raise ValueError(f"Refusing to reuse a symlinked staging path: {stage}")
        if stage.exists():
            if not marker.exists():
                if any(stage.iterdir()):
                    prior = verify(stage)
                    if prior["profile"] != profile:
                        raise ValueError(f"Refusing to replace an incompatible staged build: {stage}")
                _atomic_file(marker, root.parent, lambda file: file.write(encoded))
            if marker.read_bytes() != encoded:
                raise ValueError(f"Refusing to replace an incompatible staged build: {stage}")
        else:
            stage.mkdir()
            _atomic_file(marker, root.parent, lambda file: file.write(encoded))

        for split in SEEDS:
            folder = stage / split
            if folder.is_symlink():
                raise ValueError(f"Refusing to stage through a symlink: {folder}")
            folder.mkdir(exist_ok=True)
        for record, arrays in _planned_shards(spec):
            path = stage / record["path"]
            if path.is_symlink():
                raise ValueError(f"Refusing to reuse symlinked shard: {path}")
            record["array_sha256"] = _array_hashes(arrays)
            archive = _npz_bytes(arrays)
            if path.exists():
                if path.read_bytes() != archive:
                    raise ValueError(f"Refusing to replace an incompatible staged shard: {path}")
            else:
                _atomic_file(path, root.parent, lambda handle: handle.write(archive))
            record["sha256"] = sha256(archive).hexdigest()
        manifest_path = stage / "manifest.json"
        manifest_bytes = _json_bytes(spec)
        if manifest_path.is_symlink():
            raise ValueError(f"Refusing to reuse a symlinked manifest: {manifest_path}")
        if manifest_path.exists():
            if manifest_path.read_bytes() != manifest_bytes:
                raise ValueError(f"Refusing to replace an incompatible staged manifest: {manifest_path}")
        else:
            _atomic_file(manifest_path, root.parent, lambda file: file.write(manifest_bytes))
        _check_inventory(stage, spec, staging=True)
        # Keep the resumable protocol marker until immediately before publication.
        if root.exists() or root.is_symlink():
            raise ValueError(f"Refusing to replace {root}")
        marker.unlink()
        try:
            stage.rename(root)
        except OSError:
            _atomic_file(marker, root.parent, lambda file: file.write(encoded))
            raise
    return spec


class Dataset:
    """Read verified records in homogeneous visit-count, window and scenario batches.

    Shuffling traverses all selected shards, with four passes through each
    scenario's families. Each pass contributes one case per family and keeps
    every family's matched hidden maps in separate batches.
    """

    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)
        self.manifest, self.manifest_sha256 = _manifest(self.root)

    def batches(self, split, batch_size, *, shuffle_seed=None, scenarios=None):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        fields = self.manifest["splits"][split]
        if isinstance(scenarios, str):
            scenarios = (scenarios,)
        selected = set(fields["scenarios"] if scenarios is None else scenarios)
        if selected - fields["scenarios"].keys():
            raise ValueError(f"Unknown scenarios for {split}: {sorted(selected - fields['scenarios'].keys())}")
        rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        panels, batches = {}, {}
        order = []
        for scenario in fields["scenarios"]:
            if scenario not in selected:
                continue
            records = [row for row in fields["shards"] if row["scenario"] == scenario]
            shards = [_read_shard(self.root / row["path"], row) for row in records]
            arrays = {name: np.concatenate([shard[name] for shard in shards]) for name in ARRAY_SCHEMA}
            _, row_family, counts = np.unique(arrays["family_id"], return_inverse=True, return_counts=True)
            if len(counts) != fields["scenarios"][scenario]["families"] or np.any(counts != len(HIDDEN_MAPS)):
                raise ValueError(f"Uneven family sizes in {split}:{scenario}")
            family_rows = np.argsort(row_family, kind="stable").reshape(-1, len(HIDDEN_MAPS))
            if rng is not None:
                family_rows = rng.permuted(family_rows, axis=1)
            # Four passes each visit one hidden map per family, keeping batch baselines independent.
            choices = []
            for column in family_rows.T:
                column = rng.permutation(column) if rng is not None else column
                choices.extend(column[first:first + batch_size] for first in range(0, len(column), batch_size))
            batches[scenario] = iter(choices)
            panels[scenario] = arrays
            order.extend([scenario] * len(choices))
        if rng is not None:
            rng.shuffle(order)
        for scenario in order:
            indices = next(batches[scenario])
            yield {
                **{name: array[indices] for name, array in panels[scenario].items()},
                "scenario": scenario, "window": fields["scenarios"][scenario]["window"],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--profile", choices=PROFILES)
    args = parser.parse_args()
    if args.action == "verify" and args.profile is not None:
        parser.error("--profile applies only to build")
    manifest = build(args.root, profile=args.profile or "full") if args.action == "build" else verify(args.root)
    print(json.dumps({
        "root": str(args.root.resolve()),
        "manifest_sha256": sha256((args.root / "manifest.json").read_bytes()).hexdigest(),
        "profile": manifest["profile"],
        "splits": {split: {key: data[key] for key in ("lives", "families")} for split, data in manifest["splits"].items()},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
