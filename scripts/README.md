# 维护工具与双机调度说明

2026-12-01 全仓深度精简后，`scripts/` 只保留**现行必需的基础设施工具**（早期的旧 LIF 入口 `run.py`、`align_layers.py`、Debian CPU 打包脚本与 `historical/` 检查器均已封存至 Git Tag `archive/pre-v3-2026-12-01`）。

| 工具 / 目录 | 用途与说明 |
|---|---|
| [check_docs.py](check_docs.py) | 全仓 Markdown 的 UTF-8 编码、本地链接、标题锚点与必备文件校验器；仅依赖 Python 标准库，默认自动扫描全仓除 `.venv` / `.tools` / `.git` / 缓存外的全部 `.md` 文件。 |
| [dual_gpu.py](dual_gpu.py) | 本机 / 双机调度 CLI 门面（默认 `--workers local` 与 `pytest --mode local` 单机安全模式）；支持 `--suite continual_benchmark` 与 `--suite manifest` 的 LPT 最重优先动态工作窃取及 `.ckpt.jsonl` 断点续跑。 |
| [scheduler/](scheduler/__init__.py) | 调度器底层模块化实现：[protocol.py](scheduler/protocol.py)（帧协议 IPC 与动态工作窃取池）、[remote_ssh.py](scheduler/remote_ssh.py)（基于 `data/ssh/desk-t3c3gmf-known-hosts` 的增量 ZIP 同步与 SHA-256 校验，仅同步 `genomic_agent`、`continual_benchmark` 与 `scripts/`）、[worker_runtime.py](scheduler/worker_runtime.py)（常驻 Worker 执行 `ping` / `continual_benchmark` / `pytest_node` / `python_callable`）、[suite_builders.py](scheduler/suite_builders.py)（任务构建与统一 `pytest -p no:cacheprovider` 测试目标）。 |
| [tests/](tests/README.md) | 调度器核心单元测试（[test_scheduler.py](tests/test_scheduler.py)），涵盖工作窃取均衡、崩溃重试、断点续跑、同步白名单校验与本地 Worker 执行回环。 |

## 常用校验与调度命令

```powershell
# 全仓文档与本地链接自动检查（覆盖全仓所有 .md）
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose

# 本地运行全仓六套活跃单测（genomic_agent v1/v2/v3/minimal_graph + continual_benchmark + scheduler）
.\.venv\Scripts\python.exe -B scripts/dual_gpu.py pytest --mode local

# 查看双机算力与待同步状态（仅在需连副机协同运行时使用）
.\.venv\Scripts\python.exe -B scripts/dual_gpu.py status
```
