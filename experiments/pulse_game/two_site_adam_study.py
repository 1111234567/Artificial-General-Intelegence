"""Run the registered two-site Adam transplants and summarize matched validation orders."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/two-site-adam-v1"
EVIDENCE = ROOT / "docs/evidence/two-site-adam-v1"
ORDERS = (None, *range(37927501, 37927509))


@dataclass(frozen=True)
class Arm:
    head: str
    first: str
    second: str
    order: int | None

    @property
    def name(self):
        order = f"perm{self.order}" if self.order is not None else "original"
        return f"h{self.head}-m{self.first}-v{self.second}-{order}"

    def arguments(self):
        args = ["--head", self.head, "--first", self.first, "--second", self.second]
        if self.order is not None:
            args.extend(["--permutation-seed", str(self.order)])
        return args


def new_arms():
    for order in ORDERS:
        for head, first, second in (("01", "02", "02"), ("02", "01", "01"), ("02", "02", "02")):
            yield Arm(head, first, second, order)
        if order in ORDERS[:3]:
            for head in ("01", "02"):
                for first, second in (("01", "02"), ("02", "01")):
                    yield Arm(head, first, second, order)


def execute(arm):
    logdir = DATA / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    for action, artifact in (("train", DATA / arm.name / "run.json"), ("measure", EVIDENCE / f"{arm.name}.json")):
        if artifact.exists():
            continue
        cmd = [sys.executable, "-u", "-m", "experiments.pulse_game.two_site_adam_swap", action, *arm.arguments()]
        log = logdir / f"{arm.name}.{action}.log"
        with log.open("ab") as output:
            subprocess.run(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)
        if not artifact.is_file():
            raise RuntimeError(f"{action} did not write {artifact}")
    print(arm.name, "finished", flush=True)


def dispatch(workers):
    if workers < 1:
        raise ValueError("Use at least one worker")
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        submitted = [(arm, pool.submit(execute, arm)) for arm in new_arms()]
        for arm, future in submitted:
            try:
                future.result()
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                failures.append(f"{arm.name}: {exc}")
    if failures:
        raise RuntimeError("\n".join(failures))


def supplement_arms():
    return [Arm("01", "01", "02", order) for order in ORDERS[3:]]


def extension(arm):
    import torch
    from . import two_site_benchmark as bench
    from . import two_site_order_fork as fork

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ds = bench.Dataset(bench.DEFAULT_ROOT)
    model, head, source = bench.fit.load_final(732, bench.WARM_START)
    digest = bench.fit.state_digest(head.inherited.state_dict())
    reference = arm.head == arm.first == arm.second == "01"
    if reference and arm.order is None:
        file = ROOT / "docs/evidence/two-site-training-v1/extension-732-37927101.json"
        previous = json.loads(file.read_text(encoding="utf8"))
        if (previous["manifest_sha256"] != ds.manifest_sha256 or previous["checkpoint"]["sha256"] !=
                bench.fit.digest(ROOT / "data/two-site-training-v1/732-37927101.pt")):
            raise ValueError("Original extension score or checkpoint has changed")
        return file
    path = (fork.case_directory(192, 37927101, 37927101, False, arm.order) if reference
            else DATA / arm.name) / "step-384.pt"
    output = EVIDENCE / f"extension-{arm.name}.json"
    file_hash = bench.fit.digest(path)
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf8"))
        if saved["checkpoint"]["sha256"] != file_hash or saved["manifest_sha256"] != ds.manifest_sha256:
            raise ValueError(f"Extension source mismatch for {arm.name}")
        return output
    ck = torch.load(path, weights_only=True, map_location="cpu")
    spec = ck["spec"]
    if (spec["manifest_sha256"] != ds.manifest_sha256 or ck["step"] != 384
            or spec["permutation_seed"] != arm.order or (not reference and spec["slug"] != arm.name)):
        raise ValueError(f"Incomplete checkpoint at {path}")
    head.load_state_dict(ck["head"], strict=True)
    if bench.fit.state_digest(head.inherited.state_dict()) != digest:
        raise ValueError("Frozen motor parameters changed")
    scored = bench.evaluate(ds, "extension", model, head, batch_size=128, dual_probe=True)
    if scored["overall"]["all"]["visits"] != 276480 or scored["dual_probe"]["true_map_agreement"]["opposite_best_doors"]["snapshots"] != 3468:
        raise ValueError("Incomplete extension panel")
    scored["checkpoint"] = dict(birth=732, sha256=file_hash, warm_start_sha256=source, arm=arm.name)
    bench.new_output(output, lambda f: f.write((json.dumps(scored, indent=2, allow_nan=False) + "\n").encode()))
    return output


def summarize():
    import numpy as np
    from . import two_site_benchmark as bench

    def read(path):
        return json.loads(path.read_text(encoding="utf8"))

    reference = read(EVIDENCE / "reference.json")
    known = {entry["slug"]: entry for entry in reference["reference_arms"]}
    rows = {}
    checkpoint_hashes = {}
    block_hashes = {}
    suffix_hashes = set()
    panels = set()
    eligible = []
    for arm in [*(Arm("01", "01", "01", order) for order in ORDERS), *new_arms()]:
        report = known.get(arm.name) or read(EVIDENCE / f"{arm.name}.json")
        spec = report["training"]["spec"]
        suffix_hashes.add(spec["ordered_suffix_ids_sha256"])
        block_hashes.setdefault(arm.order, set()).add(spec["ordered_block_ids_sha256"])
        panels.add(report["validation_panel_sha256"])
        identity = Arm(spec["head"], spec["first"], spec["second"], spec["permutation_seed"])
        if (identity != arm or report.get("slug", spec.get("slug")) != arm.name
                or spec["manifest_sha256"] != reference["manifest_sha256"] or spec["future_seed"] != 37927101):
            raise ValueError(f"Incorrect source combination for {arm.name}")
        expected_steps = np.arange(193, 209)
        if arm.order is not None:
            expected_steps = expected_steps[np.random.default_rng(arm.order).permutation(len(expected_steps))]
        if spec["original_one_based_steps"] != expected_steps.tolist():
            raise ValueError(f"Unexpected training order in {arm.name}")
        scores = {}
        trained_files = {}
        if arm.name not in known:
            run = report["training_record"]
            if bench.fit.digest(ROOT / run["path"]) != run["sha256"]:
                raise ValueError(f"Training log changed for {arm.name}")
            trained_files = {v["step"]: v for v in report["training"]["checkpoints"]}
        measured_anchor = False
        for point in report["measures"]:
            step = point["step"]
            if arm.name in known:
                path = ROOT / point["head_checkpoint_path"]
            else:
                entry = trained_files[step]
                if entry["sha256"] != point["head_checkpoint_sha256"]:
                    raise ValueError(f"Evaluation points to different training weights for {arm.name}/{step}")
                path = ROOT / entry["path"]
            if bench.fit.digest(path) != point["head_checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed for {arm.name}/{step}")
            if step == 384:
                checkpoint_hashes[arm.name] = point["head_checkpoint_sha256"]
            metric = point["probe"]
            if (metric["snapshots"], metric["lives"], metric["families"]) != (852, 852, 213):
                raise ValueError("Validation denominators changed")
            if point["step"] == 192:
                anchor = reference["source_anchors"][f"379271{arm.head}"]["probe"]
                for key, value in metric.items():
                    tol = .001 if key.endswith("_degrees") else 1e-6
                    if abs(value - anchor[key]) > tol:
                        raise ValueError(f"Optimizer swap changed the starting policy for {arm.name}")
                measured_anchor = True
            else:
                scores[point["step"]] = metric
        if arm.name not in known and not measured_anchor:
            raise ValueError(f"Missing pre-intervention probe for {arm.name}")
        if set(scores) != {208, 240, 384}:
            raise ValueError(f"Missing end points for {arm.name}")
        rows[arm.name] = scores

    if (len(rows) != 48 or panels != {reference["validation_panel_sha256"]} or len(suffix_hashes) != 1
            or any(len(shas) != 1 for shas in block_hashes.values())
            or len(set.union(*block_hashes.values())) != len(ORDERS)):
        raise ValueError("The crossed conditions must share the same nine batch orders, suffix, and validation panel")

    key = "both_sites_expected"
    primary = {}
    for head in ("01", "02"):
        for adam in ("01", "02"):
            arms = [Arm(head, adam, adam, order) for order in ORDERS]
            vals = np.array([rows[arm.name][384][key] for arm in arms[1:]])
            above = int(np.count_nonzero(vals > .5))
            primary[f"W{head}_Adam{adam}"] = dict(
                original=rows[arms[0].name][384][key], random_order_values=vals.tolist(),
                median=float(np.median(vals)), minimum=float(vals.min()), maximum=float(vals.max()),
                above_half=above)
            if above >= 4:
                chosen = sorted(zip(vals, ORDERS[1:]), key=lambda x: (x[0], x[1]))[3][1]
                matched = "02" if adam == "01" else "01"
                eligible.extend((Arm(head, adam, adam, chosen).name, Arm(head, matched, matched, chosen).name))

    def paired(x, y):
        delta = np.asarray(primary[x]["random_order_values"]) - np.asarray(primary[y]["random_order_values"])
        return dict(by_order=delta.tolist(), mean=float(delta.mean()), median=float(np.median(delta)),
                    minimum=float(delta.min()), maximum=float(delta.max()), wins=int((delta > 0).sum()))

    contrasts = {f"Adam01_minus_02_at_W{w}": paired(f"W{w}_Adam01", f"W{w}_Adam02") for w in ("01", "02")}
    contrasts.update({f"W01_minus_02_at_Adam{a}": paired(f"W01_Adam{a}", f"W02_Adam{a}") for a in ("01", "02")})
    result = dict(orders=list(ORDERS), panel_sha256=panels.pop(), common_suffix_ids_sha256=suffix_hashes.pop(),
                  plan_sha256=bench.fit.digest(EVIDENCE / "plan.md"), primary=primary, paired=contrasts,
                  additional_extension_arms=sorted(set(eligible)), endpoint_sha256=checkpoint_hashes, scores=rows)
    bench.new_output(EVIDENCE / "summary.json",
                     lambda f: f.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode()))
    return result


def extension_row(arm, expected_hash):
    from . import two_site_benchmark as bench
    args = ["--head", arm.head, "--first", arm.first, "--second", arm.second]
    if arm.order is not None:
        args.extend(("--permutation-seed", str(arm.order)))
    cmd = [sys.executable, "-m", "experiments.pulse_game.two_site_adam_study", "extension", *args]
    scored = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    path = Path(scored.stdout.strip())
    raw = json.loads(path.read_text(encoding="utf8"))
    if raw["checkpoint"]["sha256"] != expected_hash:
        raise ValueError(f"Extension checkpoint differs from the validated endpoint for {arm.name}")
    all_visits = raw["overall"]["all"]
    probe = raw["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    if all_visits["visits"] != 276480 or probe["snapshots"] != 3468:
        raise ValueError(f"Incomplete extension run for {arm.name}")
    return dict(arm=arm.name, report=path.relative_to(ROOT).as_posix(), sha256=bench.fit.digest(path),
                successes=all_visits["successes"], actual=all_visits["actual"], probe=probe)


def finish_extensions(workers):
    from . import two_site_benchmark as bench
    selection = json.loads((EVIDENCE / "summary.json").read_text(encoding="utf8"))
    candidates = [Arm(w, a, a, order) for order in ORDERS for w in ("01", "02") for a in ("01", "02")]
    extra = set(selection["additional_extension_arms"])
    chosen = [arm for arm in candidates if arm.order is None or arm.name in extra]
    if not extra.issubset({arm.name for arm in chosen}):
        raise ValueError("Unrecognized validation selection")

    def score(arm):
        expected_hash = selection["endpoint_sha256"][arm.name]
        if arm.name == "h01-m01-v01-original":
            old = json.loads((EVIDENCE / "reference.json").read_text(encoding="utf8"))
            source = old["original_terminal_checks"]["37927101"]
            if not source["body_and_head_bitwise_verified"]:
                raise ValueError("Original extension weights were not reconciled with the replay")
            expected_hash = source["sha256"]
        return extension_row(arm, expected_hash)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(score, chosen))
    result = dict(validation_selection_sha256=bench.fit.digest(EVIDENCE / "summary.json"), visits=276480,
                  additional_extension_arms=sorted(extra), rows=rows)
    bench.new_output(EVIDENCE / "extension-results.json",
                     lambda f: f.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode()))


def scale_followup(workers):
    from . import two_site_benchmark as bench

    def read(path):
        return json.loads(path.read_text(encoding="utf8"))

    summary = read(EVIDENCE / "summary.json")
    rows = []
    for order in ORDERS:
        native, swapped = (Arm("01", "01", v, order) for v in ("01", "02"))
        record = read(EVIDENCE / f"{swapped.name}.json")
        entry = record["measures"][-1]
        spec = record["training"]["spec"]
        original_arm = read(EVIDENCE / "reference.json")["reference_arms"][ORDERS.index(order)]
        if (entry["step"] != 384 or spec["slug"] != swapped.name or original_arm["slug"] != native.name
                or spec["ordered_block_ids_sha256"] != original_arm["training"]["spec"]["ordered_block_ids_sha256"]
                or spec["ordered_suffix_ids_sha256"] != summary["common_suffix_ids_sha256"]
                or record["validation_panel_sha256"] != summary["panel_sha256"]
                or bench.fit.digest(DATA / swapped.name / "step-384.pt") != entry["head_checkpoint_sha256"]):
            raise ValueError(f"Scale confirmation does not match its control at {order}")
        old = summary["scores"][native.name]["384"]["both_sites_expected"]
        new = entry["probe"]["both_sites_expected"]
        rows.append(dict(order=order, v01=old, v02=new, difference=new - old))
    extra = rows[3:]
    best = max(extra, key=lambda row: (row["v02"], -row["order"]))
    selected = [None, ORDERS[1]]
    if best["v02"] > .5:
        selected.append(best["order"])
    arm_names = [Arm("01", "01", v, order).name for order in selected for v in ("01", "02")]
    result = dict(plan_sha256=bench.fit.digest(EVIDENCE / "scale-followup-plan.md"), rows=rows,
                  additional_six_above_half=sum(row["v02"] > .5 for row in extra),
                  additional_six_improved=sum(row["difference"] > 0 for row in extra), extension=arm_names)
    def score(arm):
        if arm.second == "02":
            expected = read(EVIDENCE / f"{arm.name}.json")["measures"][-1]["head_checkpoint_sha256"]
        elif arm.order is None:
            expected = read(EVIDENCE / "reference.json")["original_terminal_checks"]["37927101"]["sha256"]
        else:
            expected = summary["endpoint_sha256"][arm.name]
        return extension_row(arm, expected)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        result["extension_scores"] = list(pool.map(score, [Arm("01", "01", v, order)
                                                          for order in selected for v in ("01", "02")]))
    bench.new_output(EVIDENCE / "scale-followup.json",
                     lambda f: f.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "extension", "summarize", "finish-extensions", "train-scales", "scale-followup"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--head", choices=("01", "02"))
    parser.add_argument("--adam", choices=("01", "02"))
    parser.add_argument("--first", choices=("01", "02"))
    parser.add_argument("--second", choices=("01", "02"))
    parser.add_argument("--permutation-seed", type=int, choices=ORDERS[1:])
    args = parser.parse_args()
    if args.action == "run":
        dispatch(args.workers)
    elif args.action == "summarize":
        print(json.dumps(summarize()["primary"], indent=2))
    elif args.action == "finish-extensions":
        finish_extensions(args.workers)
    elif args.action == "train-scales":
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(execute, supplement_arms()))
    elif args.action == "scale-followup":
        scale_followup(args.workers)
    else:
        if not args.head or (args.adam and (args.first or args.second)):
            parser.error("Use --head and either --adam or the two individual moment sources")
        first, second = args.adam or args.first, args.adam or args.second
        if not first or not second:
            parser.error("Both moment sources are required")
        print(extension(Arm(args.head, first, second, args.permutation_seed)))


if __name__ == "__main__":
    main()
