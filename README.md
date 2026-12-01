<a id="agi"></a>

# agi · 持续学习研究

我们想搞清楚一个核心问题：**一个从简单结构出发的智能体，能不能在连续时间里不断电活着，边行动边猜下一步会发生什么，靠自己长出的神经分工记住老本事、同时越学越快？**

> **找任何核心设计、死规矩、代码“人工拐杖”和下一步怎么推进，直接看项目唯一核心活文档：[docs/design.md](docs/design.md)。**  
> 2026-12-01 之前的十月–十一月全部淘汰旧框架（`src/`、`test/`、`pulse_game` 及早期历史实验/旧单轮报告）均已完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`，`main` 分支仅保留清晰清爽的现行活跃主线。

<a id="目前测到了什么"></a>

## 我们在追什么，现在走到哪一步

早期我们试过很多手工局部补丁（正交投影防覆盖、硬编码惊奇度开关、双隔室树突与无回放睡眠），但补丁越叠越繁琐、此消彼长难以继续泛化。现在的主线已聚焦为**“严格同参数基因发育异构体”（`genomic-agent-v2` -> 下一步 `v3`）**：全部模型成年后都长成**一模一样的 `64` 节点稀疏循环神经图 + `6,332` 条单迹局域突触**（不是前馈 MLP），在**严格相等的整数基因参数量（`140 / 280 / 560`）**下检验“细胞角色分化”到底比“全同质复杂局部公式 / 去分化”强在哪里，并在成年期彻底关闭反向传播。

| 阶段与定位 | 做了什么与实测边界 | 入口 |
|---|---|---|
| **当前唯一核心设计** | 6 条红线不能破、`v2 / v3` 动力学与拐杖拆解（`C1–C3` 阶段 1.5 已拆通、`C4` 待推进）与仓库分工 | [**docs/design.md**](docs/design.md) |
| **主线进展**：`genomic-agent-v3`（阶段 1.5 通过）& `v2` | **`v3` 阶段 1.5 无拐杖全面过关**：保留 `12` 步无坐标 GRN、`280p` 同参与 `(81, 81)` 单图（`6,332` 槽位），实装单胞体 Dale 纯 GABA 分流与 `H_e=6` 非线性边解码，在 `exp1`（`+0.1407`, 回访 `64.79%`, 掌握 `72.08` 步）、纯黑窗 `exp2`（`+0.0769`, `70.98%`）与 `N=32..128` 全尺度以 **`p_holm <= 1.3e-5`** 碾压双同质对照，`dual_perm = 0.0`（如实记录 `no_turnover` 在 `N=64` 仍统计打平、抑群保留 13 颗冗余）。<br>**`v2` 冻结基线（`2,420` 次）**：保留早先有门控条件下的对照参考 | [v3 阶段 1.5 报告](docs/evidence/genomic-agent-v3/README.md) · [v2 证据报告](docs/evidence/genomic-agent-v2/README.md) · [v1 原型归档](docs/evidence/genomic-agent-v1/README.md) · [主线代码](experiments/genomic_agent/README.md) |
| **当前外标基准**：`continual-standard-v1` & `v6` | 三条外部公开序列（Fashion/PMNIST 延迟与 RotMNIST 旋转）`n=20` 隔离评测：`v6` 消除了 `A=8` 掌握期负迁移、并在高干扰 `seq_pmnist_delay` 跑赢同骨架 BPTT；但零延迟旋转仍落后全反传天际线 | [外标基准代码](experiments/continual_benchmark/README.md) · [评测标准 v1](docs/benchmark-standard-v1.md) · [v6 证据报告](docs/evidence/self-evolving-v6/README.md) · [8 臂基线报告](docs/evidence/continual-standard-v1/README.md) |
| **历史档案**：10 月–11 月全套旧实验 | 早期 LIF/GRU/RTRL、`two-site-v1`、`self-evolving-v1~v5` 及旧单轮报告 | Git Tag `archive/pre-v3-2026-12-01`（历史脉络摘要见 [实验总索引](docs/experiments.md)） |

<a id="文档与目录"></a>

## 精简后仓库怎么找东西

| 你想看什么 | 入口 |
|---|---|
| **核心设计与演进地图** | [核心活文档 `docs/design.md`](docs/design.md) · [研究目标与当前判断](agi.md) · [实验总索引](docs/experiments.md) · [文档目录](docs/README.md) |
| **活跃实验代码包** | [实验代码目录](experiments/README.md) · [基因发育 `genomic_agent`](experiments/genomic_agent/README.md) · [外部持续学习基准 `continual_benchmark`](experiments/continual_benchmark/README.md) |
| **正式证据与文献边界** | [证据目录](docs/evidence/README.md) · [参考文献核验](docs/reference.md) · [图模型参数术语](docs/graph-parameter-terms.md) · [变更记录](CHANGELOG.md) |
| **维护脚本与本机数据** | [工具与调度器说明](scripts/README.md) · [本机数据索引](data/README.md) |

<a id="最少命令"></a>

## 本机查看与校验

在仓库根目录运行以下命令，分别校验全仓文档链接、运行全套活跃单元测试（5 组全部离线/快速校验），或通过调度器查看工作模式：

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q
.\.venv\Scripts\python.exe -B scripts/dual_gpu.py pytest --mode local
# 如需检出 2026-12-01 精简前的全套历史目录：
git checkout archive/pre-v3-2026-12-01
```
