<a id="agi"></a>

# agi · 持续学习研究

我们想搞清楚一个核心问题：**一个从简单结构出发的智能体，能不能在连续时间里不断电活着，边行动边猜下一步会发生什么，靠自己长出的神经分工记住老本事、同时越学越快？**

> **找任何核心设计、死规矩、代码“人工拐杖”和下一步怎么推进，直接看项目唯一核心活文档：[docs/design.md](docs/design.md)。**  
> 2026-12-01 之前的十月–十一月全部淘汰旧框架（`src/`、`test/`、`pulse_game` 及早期历史实验/旧单轮报告）均已完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`，`main` 分支仅保留清晰清爽的现行活跃主线。

<a id="目前测到了什么"></a>

## 我们在追什么，现在走到哪一步

早期我们做过手写局部规则与高维生物拟真基因组（`self-evolving-v1~v6`、`genomic-agent-v1/v2`），在 `2026-12-02` 全面清理 `8` 项隐性拐杖（同时将 `v3` 阶段 1.5 标为历史作废归档）后，主线在 `2026-12-03` 沿着**极简基因 · 稀疏有向循环图 · 成年局部自修改 · 零反传 · 零样本可扩容**完成了四级递进实证（全部缩写/符号/变量完整定义见 [术语与符号字典](docs/graph-parameter-terms.md)）：

| 阶段与定位 | 做了什么与实测边界 | 入口 |
|---|---|---|
| **当前唯一纯净设计** | 五词极简范式、七条死规矩、拐杖清零台账与**无读出统一空间组织（`readout-free`）**数学定义（不含实验跑分表） | [**docs/design.md**](docs/design.md) · [**术语符号总表**](docs/graph-parameter-terms.md) |
| **主线前沿：`spatial-readout-free-v1`** | 先用 Route-B 空间高斯蓝图 + `mirror_s` 揭露“特权独立读出层 `W_MI` 截胡内部塑形”及“`mirror_a/b` `2/4` 动作盲排除漏洞”；随后**彻底砍掉 `W_MI`** 构建 $N_{\text{tot}}=60 I + 4 M$ 无读出统一空间组织 + 正半波稀疏侧抑制 `u_rms_pos` + 逐边 `Edge-RMS`：`RF_Blueprint_NP` 在严密 4 动作 `mirror_s` (`0.6605`) 与 `mirror_s_long` (`0.8430`, `N=128` 扩至 `0.8853`) 超越 `RF_MotorOnly` 与 `V2_Full_18`（`mirror_s`），而**纯局域 `RF_Blueprint_Hebb`** 在 13/16 高噪 `mirror_b4` 上以 `0.3778` 击败 `RF_MotorOnly`（`p_holm=0.00002`）并将内部 `SNR` 拉到 `2.30×`（反超对称回传 `V2_Full_18` 的 `2.14×`） | [**spatial-readout-free-v1 证据报告**](docs/evidence/spatial-readout-free-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **照妖镜与减法基线：`minimal-graph-v1 / v2`** | `v1` 三轮受控减法确立 `5` 根承重墙并由 `NoRec_8_diag` 暴露旧任务与旧律极限；`v2` 建立照妖镜 `mirror_a / mirror_b` 并证 `V2_Full_18`（1 跳对称回传 `Q-TD`）在 `mirror_b` 达 `0.8167` 碾压无循环 `0.4338`，同时确立为有回传参照天际线；早先 `v3` 阶段 1.5 已标作废归档 | [v2 证据报告](docs/evidence/minimal-graph-v2/README.md) · [v1 证据报告](docs/evidence/minimal-graph-v1/README.md) · [v3 历史归档](docs/evidence/genomic-agent-v3/README.md) · [v2 生物等参](docs/evidence/genomic-agent-v2/README.md) |
| **当前外标基准**：`continual-standard-v1` & `v6` | 三条外部公开序列（Fashion/PMNIST 延迟与 RotMNIST 旋转）`n=20` 隔离评测：`v6` 消除了 `A=8` 掌握期负迁移、并在高干扰 `seq_pmnist_delay` 跑赢同骨架 BPTT；但零延迟旋转仍落后全反传天际线 | [外标基准代码](experiments/continual_benchmark/README.md) · [评测标准 v1](docs/benchmark-standard-v1.md) · [v6 证据报告](docs/evidence/self-evolving-v6/README.md) · [8 臂基线报告](docs/evidence/continual-standard-v1/README.md) |
| **历史档案**：10 月–11 月全套旧实验 | 早期 LIF/GRU/RTRL、`two-site-v1`、`self-evolving-v1~v5` 及旧单轮报告 | Git Tag `archive/pre-v3-2026-12-01`（历史脉络摘要见 [实验总索引](docs/experiments.md)） |

## 当前开放问题

结合 `2026-12-03` 从减法基线 (`minimal-graph-v1`) 到无读出统一空间组织 (`readout-free-probe`) 的实证结果，当前最核心的三大开放科学挑战为（详尽公式与剖析见 [docs/design.md](docs/design.md)）：

1. **怎么把“纯局域 `Hebb` 高噪去噪能力”与“`NP` 精密边界组合”稳健融合并消除种子方差？**  
   无读出框架下，`RF_Blueprint_NP` 在 `mirror_s_long` 稳居 `0.8430`，却在 `13/16` 高噪海 `mirror_b4` 因微扰方差崩盘输给冻结内部的 `RF_MotorOnly`（`0.2730 vs 0.2894`）；反过来，`RF_Blueprint_Hebb` 虽无需微扰即可把 `mirror_b4` 内部子空间 `SNR` 拉到 `2.30×`（超对称回传 `2.14×`），但整体精度（`0.3778` vs `V2 0.4525`）与 `mirror_s_long` 分种子稳定性（`0.6079` vs `0.8780`）仍待解决。
2. **怎么让智能体真正在突袭回访前 4 拍（`rev4`）守住旧规则，而不是一律演化成快删重学？**  
   即便是无读出与对称 `V2` 最强模型，在 `mirror_s_long (T=3600)` 与 `mirror_b4` 的 `rev4` 也普遍只有 `0.02–0.25`：演化的单目标总回报促使疲劳衰变 `lambda_th` 自动收束在 `~0.068–0.095`（半衰期仅 ~12 拍），为在新规则下更快刷分宁愿洗掉老规则。如何在零任务边界提示与非拼盘损失前提下逼出真正长效保护亚群是核心难点。
3. **跨全套严苛基准综合胜过对称回传天际线并正式替代 `v3_*.py` 的最终落库门槛**：  
   只有当新一代完全无对称回传、无独立 `W_MI` 读出拐杖的空间组织同时在 `mirror_s / mirror_b4 / rev4` 与原有全系列因果、$N=32..128$ 扩容检验上追平或击败 `V2_Full_18`，且严守纯 FP32 `dual_perm_max_diff == 0.0` 时，才正式重构 `v3_*.py`。

<a id="文档与目录"></a>

## 精简后仓库怎么找东西

| 你想看什么 | 入口 |
|---|---|
| **核心设计与演进地图** | [核心活文档 `docs/design.md`](docs/design.md) · [实验总索引](docs/experiments.md) · [文档目录](docs/README.md) |
| **活跃实验代码包** | [实验代码目录](experiments/README.md) · [基因发育 `genomic_agent`](experiments/genomic_agent/README.md) · [外部持续学习基准 `continual_benchmark`](experiments/continual_benchmark/README.md) |
| **正式证据与文献边界** | [证据目录](docs/evidence/README.md) · [参考文献核验](docs/reference.md) · [图模型参数术语](docs/graph-parameter-terms.md) · [变更记录](CHANGELOG.md) |
| **维护脚本与本机数据** | [工具与调度器说明](scripts/README.md) · [本机数据索引](data/README.md) |

<a id="最少命令"></a>

## 本机查看与校验

在仓库根目录运行以下命令，分别校验全仓文档链接、运行全套活跃单元测试（6 组全部离线/快速校验），或通过调度器查看工作模式：

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q
.\.venv\Scripts\python.exe -B scripts/dual_gpu.py pytest --mode local
# 如需检出 2026-12-01 精简前的全套历史目录：
git checkout archive/pre-v3-2026-12-01
```
