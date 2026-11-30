# `continual_benchmark` 单元测试

验证外部公开持续学习统一基准（`continual-standard-v1`）与 `continual-stats-v1` 统计引擎的离线单元测试（无需网络下载）：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q experiments/continual_benchmark
```

- [test_continual_benchmark.py](test_continual_benchmark.py)：校验 $m=20$ 精确配对符号置换底噪 `2 / 2^20`、Holm-Bonferroni / BH-FDR 单调校正、Cohen's $d_z$、`audit_flags` 警报、双隔室序列学习双端置换等价以及无反传前向对照隔离口径。
