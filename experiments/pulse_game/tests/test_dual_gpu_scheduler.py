"""Tests for dual-GPU LPT work-stealing scheduler, crash recovery, framed worker I/O, and NVRTC CUBIN disk cache."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.pulse_game.self_evolving_cuda import (
    _NVRTCBackend,
    _rollout_kernel_source,
)
from scripts.dual_gpu import (
    WorkerChannelError,
    emit_framed_msg,
    parse_framed_line,
    run_work_stealing_pool,
)


class _SimulatedWorker:
    """Fake heterogeneous worker for testing work stealing, crashes, and load balance."""

    def __init__(self, worker_id: str, speed: float = 1.0, crash_on_call: int | None = None) -> None:
        self.worker_id = worker_id
        self.speed = float(speed)
        self.crash_on_call = crash_on_call
        self.calls = 0

    def run_task(self, task: dict) -> dict:
        self.calls += 1
        if self.crash_on_call is not None and self.calls == self.crash_on_call:
            raise WorkerChannelError(f"{self.worker_id} simulated crash on call {self.calls}")
        work = float(task["params"]["work"])
        time.sleep(work / self.speed)
        return {"task_id": task["task_id"], "worker": self.worker_id, "work": work}

    def close(self) -> None:
        pass


def test_lpt_work_stealing_balances_heterogeneous_workers():
    """Fast worker steals proportionally ~3x more tasks with zero misses/duplicates and high balance."""
    works = [0.12, 0.12, 0.08, 0.08, 0.06, 0.06, 0.04, 0.04, 0.03, 0.03, 0.02, 0.02]
    tasks = [
        {"task_id": f"t_{i:02d}", "kind": "sim", "est_cost": w, "params": {"work": w}}
        for i, w in enumerate(works)
    ]
    w_fast = _SimulatedWorker("fast", speed=3.0)
    w_slow = _SimulatedWorker("slow", speed=1.0)
    out = run_work_stealing_pool(tasks, [w_fast, w_slow])

    res = out["results"]
    stats = out["scheduler_stats"]
    assert [r["task_id"] for r in res] == [t["task_id"] for t in tasks]
    assert stats["total_tasks"] == len(tasks)
    assert stats["executed_tasks"] == len(tasks)
    assert stats["workers"]["fast"]["tasks"] > stats["workers"]["slow"]["tasks"]
    assert stats["balance_efficiency"] >= 0.80, f"Low balance efficiency: {stats}"


def test_worker_crash_requeues_inflight_task_and_completes():
    """If one worker crashes mid-flight, its in-flight task is automatically requeued and finished."""
    tasks = [
        {"task_id": f"t_{i}", "kind": "sim", "est_cost": 0.04, "params": {"work": 0.03}}
        for i in range(6)
    ]
    w_ok = _SimulatedWorker("local", speed=2.0)
    w_flaky = _SimulatedWorker("remote", speed=2.0, crash_on_call=2)
    out = run_work_stealing_pool(tasks, [w_ok, w_flaky], retry_failed=1)

    res = out["results"]
    stats = out["scheduler_stats"]
    assert len(res) == 6
    assert sorted(r["task_id"] for r in res) == sorted(t["task_id"] for t in tasks)
    assert stats["workers"]["remote"]["status"] == "crashed"
    assert stats["workers"]["local"]["status"] == "alive"
    assert stats["workers"]["local"]["tasks"] >= 5


def test_checkpoint_resume_skips_completed_tasks(tmp_path: Path):
    """Resume skips tasks already saved in .ckpt.jsonl and merges everything in original order."""
    ckpt = tmp_path / "run.ckpt.jsonl"
    tasks = [
        {"task_id": f"item_{i}", "kind": "sim", "est_cost": float(5 - i), "params": {"work": 0.02}}
        for i in range(5)
    ]
    pre_rows = [
        {"status": "ok", "task_id": "item_0", "worker": "prev", "result": {"task_id": "item_0", "resumed": True}},
        {"status": "ok", "task_id": "item_3", "worker": "prev", "result": {"task_id": "item_3", "resumed": True}},
    ]
    ckpt.write_text("\n".join(json.dumps(r) for r in pre_rows) + "\n", encoding="utf-8")

    w1 = _SimulatedWorker("local", speed=10.0)
    out = run_work_stealing_pool(tasks, [w1], checkpoint_path=ckpt)
    stats = out["scheduler_stats"]
    res = out["results"]

    assert stats["resumed_skipped"] == 2
    assert stats["executed_tasks"] == 3
    assert [r["task_id"] for r in res] == [f"item_{i}" for i in range(5)]
    assert res[0]["resumed"] is True and res[3]["resumed"] is True
    assert res[1]["worker"] == "local"
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 5


def test_framed_protocol_tolerates_noisy_stdout():
    """Ordinary print() lines and JSON noise must not interfere with framed worker protocol."""
    import io

    buf = io.StringIO()
    buf.write("Compiling NVRTC kernel...\n")
    buf.write('{"partial_noise": 123}\n')
    emit_framed_msg({"task_id": "job_1", "status": "ok", "result": {"acc": 0.995}}, stream=buf)
    buf.write("Trailing log line\n")

    parsed = [parse_framed_line(line) for line in buf.getvalue().splitlines()]
    msgs = [m for m in parsed if m is not None]
    assert len(msgs) == 1
    assert msgs[0]["task_id"] == "job_1"
    assert msgs[0]["result"]["acc"] == pytest.approx(0.995)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for NVRTC disk cache test")
def test_nvrtc_disk_cubin_cache_hit_and_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """First NVRTC load writes .cubin/.ptx to disk; fresh backend instance hits disk cache with zero local spill."""
    monkeypatch.setenv("AGI_NVRTC_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("AGI_NVRTC_DISABLE_CACHE", raising=False)

    dev = torch.device("cuda", 0)
    src = _rollout_kernel_source(16, 1, 1, 1, 0, 2, 0)
    names = (b"fused_two_site_rollout", b"fused_multi_era_rollout")

    b1 = _NVRTCBackend()
    mod1, fn_ts1, _ = b1._compile_and_load(0, src, b"cache_test.cu", names)
    assert mod1.value is not None
    assert b1.cache_misses == 1
    assert b1.cache_hits == 0
    cached_files = [p for p in tmp_path.iterdir() if p.is_file() and p.suffix in (".cubin", ".ptx")]
    assert len(cached_files) == 1, f"Expected 1 cached kernel binary, got {cached_files}"
    attrs1 = b1.kernel_attributes(fn_ts1)
    assert attrs1["local_spill_bytes"] == 0

    # Simulate brand-new Python process with empty in-memory module dict
    b2 = _NVRTCBackend()
    mod2, fn_ts2, _ = b2._compile_and_load(0, src, b"cache_test.cu", names)
    assert mod2.value is not None
    assert b2.cache_hits == 1
    assert b2.cache_misses == 0
    attrs2 = b2.kernel_attributes(fn_ts2)
    assert attrs2 == attrs1
    assert torch.device(dev).type == "cuda"
