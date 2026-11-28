import json
from hashlib import sha256
from itertools import product

import numpy as np
import pytest

from experiments.pulse_game import two_site_adam_study as study


def test_registered_arms_cover_crossed_states_and_share_orders():
    arms = list(study.new_arms())
    assert len(arms) == len(set(arms)) == 39
    for order in study.ORDERS:
        observed = {(a.head, a.first, a.second) for a in arms if a.order == order}
        expected = (set(product(("01", "02"), repeat=3)) if order in study.ORDERS[:3]
                    else {(h, m, m) for h, m in product(("01", "02"), repeat=2)})
        assert observed == expected - {("01", "01", "01")}


def test_summary_keeps_order_pairs_when_selecting_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "EVIDENCE", tmp_path)
    (tmp_path / "plan.md").write_text("test plan")
    fixture = tmp_path / "checkpoint"
    fixture.write_bytes(b"weights")
    artifact = dict(path=str(fixture), sha256=sha256(b"weights").hexdigest())
    anchor = dict(snapshots=852, lives=852, families=213, both_sites_expected=.1)
    reference = dict(manifest_sha256="dataset", validation_panel_sha256="panel", reference_arms=[],
                     source_anchors={str(s): dict(probe=anchor) for s in (37927101, 37927102)})
    arms = [*(study.Arm("01", "01", "01", order) for order in study.ORDERS), *study.new_arms()]
    for arm in arms:
        idx = study.ORDERS.index(arm.order)
        order = np.arange(193, 209)
        if arm.order is not None:
            order = np.random.default_rng(arm.order).permutation(order)
        # Reverse the scores across orders so that the correct lower median is order five.
        rate = 1 - idx / 12 if arm.head == "01" and arm.first == arm.second == "02" else .01 * idx
        metric = dict(snapshots=852, lives=852, families=213, both_sites_expected=rate)
        spec = dict(head=arm.head, first=arm.first, second=arm.second, permutation_seed=arm.order,
                    manifest_sha256="dataset", future_seed=37927101, original_one_based_steps=order.tolist(),
                    ordered_suffix_ids_sha256="shared", ordered_block_ids_sha256=str(idx))
        row = dict(training=dict(spec=spec), validation_panel_sha256="panel",
                   measures=[dict(step=t, probe=metric) for t in (208, 240, 384)])
        if arm.head == arm.first == arm.second == "01":
            row["slug"] = arm.name
            for point in row["measures"]:
                point.update(head_checkpoint_path=artifact["path"], head_checkpoint_sha256=artifact["sha256"])
            reference["reference_arms"].append(row)
        else:
            spec["slug"] = arm.name
            row["measures"].insert(0, dict(step=192, probe=anchor))
            row["training_record"] = artifact
            row["training"]["checkpoints"] = [dict(step=x["step"], **artifact) for x in row["measures"]]
            for point in row["measures"]:
                point["head_checkpoint_sha256"] = artifact["sha256"]
            (tmp_path / f"{arm.name}.json").write_text(json.dumps(row))
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    result = study.summarize()
    assert result["additional_extension_arms"] == ["h01-m01-v01-perm37927505", "h01-m02-v02-perm37927505"]
    assert result["paired"]["Adam01_minus_02_at_W01"]["wins"] == 0
    ref = tmp_path / "h01-m02-v02-perm37927504.json"
    changed = json.loads(ref.read_text())
    changed["training"]["spec"]["ordered_block_ids_sha256"] = "different"
    ref.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="same nine batch orders"):
        study.summarize()
