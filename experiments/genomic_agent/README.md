# `experiments/genomic_agent`（`genomic-agent-v1` & `genomic-agent-v2`）

基因发育异构体实验包：验证压缩发育基因组长出异构神经细胞群后，在不断电、无阶段提示的连续因果世界中**关闭全部反向传播、靠局部自我改写适应新环境与保留旧能力**，并在 `v2` 中对不同架构施行**严格整数同参数量对齐（`140 / 280 / 560` 基因参数，统一 `6,332` 突触槽）**。

## 模块结构

- **`genomic-agent-v2`（严格同参数量版本与完整消融缩放套件；全员成年脑均为 `64` 节点稀疏循环神经图 + `6,332` 单迹突触，非前馈 MLP）**：
  - `iso_genome.py`：`MorphogenHeteroGenome`（仅出生时算一次连续 4D 空间坐标解码器，成年完全不用）、`DiscreteLowRankHeteroGenome`（`K=6` 离散低秩原型）、`CollapsedMorphogenHomoGenome`（同结构仅强行把隐向量取全脑均值、直接检验“分化”本身净贡献）、`IsoParamHomoRichRuleGenome`（`homo_rich_rule`，全脑同质循环图、把多余基因参数全花在非线性局部突触改写与调质公式上）。四者在 `"base"` 档均严格等于 **`280` 基因参数**，`Morphogen` / `Collapsed` / `HomoRichRule` 在 `"small" / "base" / "large"` 均精确对齐 **`140 / 280 / 560`**，开发时均按 `birth_seed` 从零重抽 **`6,332`** 突触槽。
  - `v2_organism.py`：单迹局部突触 `W_rec_delta / W_act_delta`（移除 `v1` 隐藏快慢双迹）、精度归一化端口等变惊奇标量、`detach_pred_from_h` 预测头梯度隔离选项、`zero_h_on_delay` 与细胞敲除 `lesion_mask` 因果钩子。
  - `multi_scale_world.py`：共享 `_BaseMultiEraCausalWorld` 基座与 `MultiScaleCausalWorld`（5 时代 `840` 拍，带随机 `(1, 2, 4)` 拍黑窗工作记忆检验）及 `ContinualRevisit6EraWorld`（`555` 拍 6 时代无重置反复回访流 `r0 -> r1 -> r0 -> r2 -> r1 -> r0`）。
  - `v2_evolve.py` / `v2_evaluate.py` / `v2_ablate_and_scale.py`：零深拷贝张量复用胚胎期混合训练（`DEV_WORLD_SEEDS = 5101..5105`）、`EVAL_WORLD_SEEDS = 5201..5220` 全盲 `n=20` 评测、`exp2a~exp3b` 一键复现驱动，正式汇总见 [genomic-agent-v2 证据报告](../../docs/evidence/genomic-agent-v2/README.md)。
  - [单元测试说明](tests/README.md)（[test_genomic_agent_v2.py](tests/test_genomic_agent_v2.py) + 只读 [test_genomic_agent.py](tests/test_genomic_agent.py)）。
- **`genomic-agent-v1`（已冻结首轮原型基线，保持只读不改动）**：
  - `world.py` / `genome.py` / `organism.py` / `evolve.py` / `evaluate.py` / `tests/test_genomic_agent.py`：首轮 `674` vs `69` 参数原型，正式结果见 [genomic-agent-v1 证据报告](../../docs/evidence/genomic-agent-v1/README.md)。

## 常用运行命令

```powershell
# 运行 genomic_agent v1 + v2 全部离线单测
.\.venv\Scripts\python.exe -B -m pytest -q experiments/genomic_agent/tests/test_genomic_agent.py experiments/genomic_agent/tests/test_genomic_agent_v2.py

# 运行 v2 基础主线评测（Compositional 或 MultiScale）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind v1_compositional --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind multiscale --device cuda

# 运行 v2 Stage 2+3 全套消融、亚群敲除、6 时代回访与跨体量缩放（exp2a~exp3b）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_ablate_and_scale --exp all --device cuda
```
