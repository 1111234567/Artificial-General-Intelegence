# `scripts/tests` — 调度器与工具单元测试

本目录包含本机 / 双机调度器的核心离线单元测试：

- [test_scheduler.py](test_scheduler.py)：覆盖 LPT 异构工作窃取均衡、崩溃在途任务重入队、`.ckpt.jsonl` 断点续跑、带噪 stdout 帧协议解析、现行主线同步白名单校验（确认零 `pulse_game` / `src` 残留与 `data/ssh/desk-t3c3gmf-known-hosts` 路径），以及本地常驻 Worker 的 `ping` 与 `python_callable` 执行回环。
