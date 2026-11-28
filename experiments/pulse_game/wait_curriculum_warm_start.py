"""Post hoc frozen 2x2 test of the state accumulated before the first observation."""

from dataclasses import replace
from itertools import product

import numpy as np
import torch

from . import wait_curriculum_transfer as transfer


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    ev, world, fit = transfer.ev, transfer.world, transfer.fit
    panel = ev.panel()
    critical = panel.pairs["first_only_changes"]
    rows = critical.ravel()
    measures = {}
    manifest = {}
    for kind, birth in product(transfer.KINDS, fit.BIRTHS):
        model, _, checkpoint = transfer.load(kind, birth)
        prefix = f"{kind}-{birth}"
        archive = transfer.DATA / f"{prefix}.npz"
        tables = {}
        with np.load(archive, allow_pickle=False) as native:
            if str(native["checkpoint"]) != checkpoint:
                raise ValueError("Transfer comparison must use identical weights")
            tape = torch.from_numpy(native["tape"])
            for ids in np.array_split(rows, 3):
                batch = panel.episode[ids]
                _, history = world.history(model, batch, return_receipts=True)
                born = model.start(len(batch))
                warm = model.advance(born, world.senses(born), 48)
                for activity_age, weight_age in product((0, 48), repeat=2):
                    neural = warm if activity_age else born
                    synaptic = warm if weight_age else born
                    state = replace(neural, fast=synaptic.fast, candidate=synaptic.candidate)
                    observed = transfer.advance_tape(model, state, history.inputs)
                    ready = world.prepare(model, batch, shared=observed)
                    trials = ev.run_pair(model, ready)
                    routes = transfer.record(model, batch, ready, trials, tape[:, ids])
                    if activity_age == weight_age:
                        place = "before" if activity_age else "zero"
                        for key in ("query_p", "action_p"):
                            np.testing.assert_allclose(routes[key], native[f"place/{place}/{key}"][ids],
                                                       rtol=0, atol=3e-6)
                    transfer.extend(tables, f"act{activity_age}_syn{weight_age}", routes)
        packed = {key: np.concatenate(parts) for key, parts in tables.items()}
        destination = transfer.DATA.parent / "warm-start" / f"{prefix}.npz"
        transfer.store._write_raw(destination, **packed, critical=critical, checkpoint=checkpoint)
        manifest[prefix] = {"observations": fit.digest(destination), "transfer_archive": fit.digest(archive),
                            "checkpoint": checkpoint}
        for tag in sorted({key.split("/")[0] for key in packed}):
            packed["tape"] = tape.numpy()
            values = transfer.metrics(packed, tag, np.arange(len(rows)).reshape(-1, 2), rows, None)
            measures.setdefault(kind, {}).setdefault(tag, []).append((1 + values["direction"]) / 2)
            del packed["tape"]
    boot = np.random.default_rng(880613).integers(len(fit.BIRTHS), size=(20000, len(fit.BIRTHS)))
    results = {}
    for kind, cells in measures.items():
        effects = {key: np.array(values) for key, values in cells.items()}
        for key in ("act0_syn0", "act0_syn48", "act48_syn0"):
            effects[f"{key}_minus_fully_warm"] = effects[key] - effects["act48_syn48"]
        results[kind] = {key: transfer.scoring.point_interval(values, boot) for key, values in effects.items()}
    transfer.store._write_json(fit.EVIDENCE / "warm-start-results.json", {
        "status": "exploratory after first four paired placement results", "source": fit.digest(__file__),
        "births": fit.BIRTHS, "raw_sha256": manifest, "by_birth": measures, "summary": results})
    print(results, flush=True)


if __name__ == "__main__":
    main()
