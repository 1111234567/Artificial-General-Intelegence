"""Line-oriented JSON framed worker IPC, checkpointing, and LPT work-stealing pool."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable, Protocol

ROOT = Path(__file__).resolve().parents[2]
MSG_PREFIX = "__DUAL_GPU_MSG__:"


class WorkerChannelError(RuntimeError):
    """Raised when a persistent worker process crashes or drops communication."""


class WorkerChannel(Protocol):
    """Protocol implemented by persistent local/remote or simulated task workers."""

    worker_id: str

    def run_task(self, task: dict[str, Any]) -> dict[str, Any]: ...

    def close(self) -> None: ...


def parse_framed_line(raw_line: str) -> dict[str, Any] | None:
    """Parse a JSON message from stdout only if it carries our unique frame prefix."""
    stripped = raw_line.rstrip("\r\n")
    if stripped.startswith(MSG_PREFIX):
        return json.loads(stripped[len(MSG_PREFIX) :])
    return None


def emit_framed_msg(payload: dict[str, Any], stream: Any = None) -> None:
    """Write and flush a framed JSON message line to `stream` (default stdout)."""
    import sys

    out = sys.stdout if stream is None else stream
    out.write(MSG_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


class ProcessWorkerChannel:
    """Persistent subprocess worker communicating over line-buffered JSON frames."""

    def __init__(self, worker_id: str, cmd: list[str], *, cwd: Path | None = None) -> None:
        self.worker_id = worker_id
        self.cmd = cmd
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        self._io_lock = threading.Lock()
        self._recent_lines: deque[str] = deque(maxlen=30)

    def run_task(self, task: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        with self._io_lock:
            payload = (json.dumps(task, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except OSError as exc:
                raise WorkerChannelError(f"[{self.worker_id}] write failed: {exc}") from exc

            while True:
                raw_bytes = self._proc.stdout.readline()
                if not raw_bytes:
                    rc = self._proc.poll()
                    tail = "\n".join(self._recent_lines)
                    raise WorkerChannelError(f"[{self.worker_id}] closed stream unexpectedly (rc={rc})\n{tail}")
                line = raw_bytes.decode("utf-8", errors="replace")
                msg = parse_framed_line(line)
                if msg is None:
                    self._recent_lines.append(line.rstrip("\r\n"))
                    continue
                if msg.get("task_id") != task.get("task_id"):
                    raise WorkerChannelError(
                        f"[{self.worker_id}] task_id mismatch: got {msg.get('task_id')!r}, expected {task.get('task_id')!r}"
                    )
                if msg.get("status") != "ok":
                    raise RuntimeError(
                        f"[{self.worker_id}] task {task.get('task_id')} failed: {msg.get('error')}\n{msg.get('traceback', '')}"
                    )
                return dict(msg["result"])

    def close(self) -> None:
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(b'{"task_id":"__shutdown__","kind":"shutdown"}\n')
                    self._proc.stdin.flush()
                except OSError:
                    pass
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except OSError:
                pass


def load_checkpoint(checkpoint_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load completed task results from a `.ckpt.jsonl` resume file."""
    completed: dict[str, dict[str, Any]] = {}
    if checkpoint_path is None or not checkpoint_path.is_file():
        return completed
    for line in checkpoint_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("status") == "ok" and "task_id" in obj and "result" in obj:
            completed[str(obj["task_id"])] = dict(obj["result"])
    return completed


def run_work_stealing_pool(
    tasks: list[dict[str, Any]],
    workers: list[WorkerChannel],
    *,
    checkpoint_path: Path | None = None,
    retry_failed: int = 1,
    on_complete: Callable[[dict[str, Any], str, float, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute LPT-sorted dynamic work-stealing pool across heterogeneous workers."""
    if not workers:
        raise ValueError("At least one worker is required")

    t_start = time.perf_counter()
    preloaded = load_checkpoint(checkpoint_path) if checkpoint_path is not None else {}
    results_by_id: dict[str, dict[str, Any]] = {}
    pending_tasks: list[dict[str, Any]] = []
    skipped_count = 0

    for t in tasks:
        tid = str(t["task_id"])
        if tid in preloaded:
            results_by_id[tid] = preloaded[tid]
            skipped_count += 1
        else:
            pending_tasks.append(t)

    # Longest Processing Time first (LPT): heaviest tasks pulled first
    pending_tasks.sort(key=lambda item: (-float(item.get("est_cost", 1.0)), str(item["task_id"])))
    task_deque: deque[dict[str, Any]] = deque(pending_tasks)
    attempts: dict[str, int] = {str(t["task_id"]): 0 for t in pending_tasks}
    task_order = [str(t["task_id"]) for t in tasks]

    lock = threading.Lock()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_file = checkpoint_path.open("a", encoding="utf-8") if checkpoint_path is not None else None

    worker_stats: dict[str, dict[str, Any]] = {
        w.worker_id: {"tasks": 0, "busy_sec": 0.0, "status": "alive"} for w in workers
    }
    fatal_errors: list[Exception] = []

    def worker_loop(w: WorkerChannel) -> None:
        wid = w.worker_id
        while True:
            with lock:
                if fatal_errors or not task_deque:
                    return
                cur_task = task_deque.popleft()
                tid = str(cur_task["task_id"])
                attempts[tid] += 1
            t0 = time.perf_counter()
            try:
                res = w.run_task(cur_task)
            except Exception as exc:
                dt = time.perf_counter() - t0
                is_channel_err = isinstance(exc, WorkerChannelError)
                with lock:
                    worker_stats[wid]["busy_sec"] += dt
                    if is_channel_err:
                        worker_stats[wid]["status"] = "crashed"
                    if attempts[tid] <= retry_failed:
                        # Requeue in-flight task to front so healthy worker steals immediately
                        task_deque.appendleft(cur_task)
                    else:
                        fatal_errors.append(exc)
                        return
                if is_channel_err:
                    return
                continue

            dt = time.perf_counter() - t0
            with lock:
                worker_stats[wid]["tasks"] += 1
                worker_stats[wid]["busy_sec"] += dt
                results_by_id[tid] = res
                if ckpt_file is not None:
                    ckpt_file.write(
                        json.dumps(
                            {"status": "ok", "task_id": tid, "worker": wid, "wall_s": round(dt, 4), "result": res},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    ckpt_file.flush()
            if on_complete is not None:
                on_complete(cur_task, wid, dt, res)

    threads = [threading.Thread(target=worker_loop, args=(w,), daemon=True) for w in workers]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if ckpt_file is not None:
        ckpt_file.close()

    wall_sec = time.perf_counter() - t_start
    if fatal_errors:
        raise RuntimeError(f"Work-stealing pool failed: {fatal_errors[0]}") from fatal_errors[0]
    missing = [tid for tid in task_order if tid not in results_by_id]
    if missing:
        raise RuntimeError(f"All workers exited leaving incomplete tasks: {missing[:5]}")

    ordered_results = [results_by_id[tid] for tid in task_order]
    busy_vals = [float(worker_stats[w.worker_id]["busy_sec"]) for w in workers]
    sum_busy = sum(busy_vals)
    eff_wall = max(wall_sec, 1e-9)
    stats_out = {
        "total_tasks": len(tasks),
        "executed_tasks": len(tasks) - skipped_count,
        "resumed_skipped": skipped_count,
        "wall_sec": round(wall_sec, 3),
        "tail_wait_sec": round(max(busy_vals) - min(busy_vals), 3) if len(busy_vals) > 1 else 0.0,
        "balance_efficiency": round(sum_busy / (len(workers) * eff_wall), 4),
        "workers": {
            wid: {
                "tasks": st["tasks"],
                "busy_sec": round(st["busy_sec"], 3),
                "utilization": round(st["busy_sec"] / eff_wall, 4),
                "status": st["status"],
            }
            for wid, st in worker_stats.items()
        },
    }
    return {"results": ordered_results, "scheduler_stats": stats_out}
