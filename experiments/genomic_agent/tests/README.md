# `genomic_agent` 单元测试

验证短基因发育异构体（`v1` 与严格同参数量 `v2`）的CPU 离线回归测试：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q experiments/genomic_agent
```

| 文件 | 测什么 | 测试文件 |
|---|---|---|
| `v2` 同参数量与演化发育测试（7 项） | 检验 `140 / 280 / 560` 精确整数参数一致与 `6,332` 新生突触、全参数非零有限梯度、成年 `torch.no_grad()` 隔离、零延迟/盲窗/6 时代流双端置换等变（`< 1e-5`）、`N=48..96` 零样本跨体量发育、黑窗遮蔽机制及 `detach_pred_from_h` | [test_genomic_agent_v2.py](test_genomic_agent_v2.py) |
| `v1` 原型基线测试（6 项，只读基线） | 检验 `v1` 四段流双置换等变、生内可塑性因果性、置乱阴性对照、无反传独活与开发/留出规则分割 | [test_genomic_agent.py](test_genomic_agent.py) |
