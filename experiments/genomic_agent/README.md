# `experiments/genomic_agent`（`genomic-agent-v1` / `v2` / `v3`）

基因发育异构体实验包：验证压缩发育基因组长出异构神经细胞群后，在不断电、无阶段提示的连续因果世界中**关闭全部反向传播、靠局部自我改写适应新环境与保留旧能力**，并在 `v2` / `v3` 中对不同架构施行**严格整数同参数量对齐**与**统一 `6,332` 突触槽位**检验。

## 模块结构

- **`2026-12-05` 极简非对称 3D 层流矢量场与 18D Speciated SHADE 前沿套件（`laminar-fluid-18d-v1`，证据报告见 [laminar-fluid-18d-v1](../../docs/evidence/laminar-fluid-18d-v1/README.md)）**：
  - `laminar_fluid_kernel.py`：彻底砍除标量密度 `rho`、质量守恒平流、压力梯度 `c_p`、对称流体图 `fl_nb` 与 `0.05` 截断，重构 `TPN=4` sub-warp 寄存器常驻 NVRTC 内核（`3D_Laminar_{Pl,NP}_{Fast,Diag}` 在 `sm_89` 与 `sm_120` 均达 `regs=72, 0B spill`, `dual_perm_max_diff=0.0`, `s_to_m_shortcuts=0`），实现有向层流黏性混合、无界带符号正/抑双驱动与流速门控可塑性。
  - `highres_fluid_genetics.py`：18D 3 物理连锁块正交参数化、Speciated SHADE（`n_pop=48`, `evo_gens=80`, `era_len=2400`）、动态重抽 `dev` + 静态 `VAL_DEV_SEEDS` 选冠、双轨盲测（`3×2400` 与 `3×1200`）与 `scripts.scheduler` 双卡 LPT 动态工作窃取。
- **`2026-12-05` 无界演化高分辨率 3D 稀疏空间流场前序对照套件（`highres-fluid-v1`，证据报告见 [highres-fluid-v1](../../docs/evidence/highres-fluid-v1/README.md)）**：
  - `highres_fluid_kernel.py`：纯 FP32（`allow_tf32=False`、`dual_perm_max_diff = 0.0`）高分辨率组织（`N_mid=192, K_SYN=32, K_FL<=32, s_to_m_shortcuts=0`）、全自然数学域无上下界参数与每体自适应微步深 `d_ticks >= 1`、8 个零溢出（`0B spill`）高速 v2 NVRTC 内核（严格守恒 `sum rho_i == N_tis`）。
  - `highres_fluid_probe.py`：`mirror_s_long` 与 `mirror_b4` 双世界 `5` 臂对照（`3D_Fluid_Matched` vs `2D_Fluid_HighRes / 2D_NoFluid_HighRes / 2D_Fluid_MultiNuclei / 2D_Fluid_EvolvedNoise`），支持 `--worlds` 分卡并行、预检、因果控制与端口置换验证。
  - `kernel_fluid_kernel.py` / `kernel_fluid_probe.py`：Stage-1 固定浅深 `D=8, N_mid=64` 流形原型（提供无坐标边界周期几何原语给 `highres_fluid_kernel.py` 复用；`7` 臂断点留存于 `data/kernel-fluid-probe/`，详情见 `highres-fluid-v1` 附录）。
- **`2026-12-04` 零补丁三方程流场证伪玩具与真步进稠密有向图基线（[minimal-flow-toy-v1](../../docs/evidence/minimal-flow-toy-v1/README.md) / [true-step-act-wb-v1](../../docs/evidence/true-step-act-wb-v1/README.md)）**：
  - `minimal_flow_toy.py`：单文件自包含三方程守恒流场 + `DelayedVetoRevisitWorld`（`D_TRIAL=6, 2700` 拍，奇偶置换隔离）9 臂对比（5 支纯零反传 + 4 支 `BPTTBoot` 初权预热）。
  - `unified_tissue_kernel.py` / `unified_tissue_probe.py`：稠密全连无自环 `act(W h + b)` + 全局 Rademacher 节点微扰真步进（$D \in \{1, 4, 8\}$、`RewTick / AllTick`、`PosTanh / BiTanh`）`6/6` 零溢出核与双世界 6 臂及 `freeze_middle` 因果定位基准。
- **`2026-12-03` 无读出统一空间组织与空间高斯蓝图前沿套件（`spatial-readout-free-v1`，证据全表见 [spatial-readout-free-v1 证据报告](../../docs/evidence/spatial-readout-free-v1/README.md)，理论公式见 [设计主文档](../../docs/design.md)，全量符号定义见 [参数与符号总定义表](../../docs/graph-parameter-terms.md)）**：
  - `readout_free_kernel.py`：纯 FP32（`allow_tf32=False`、`dual_perm_max_diff = 0.0`）统一阵列 `N_tot = N_int + A` 全融合 NVRTC 步核与 L2 滚动核（`readout_free_rollout_fused_kernel`，彻底废除 `W_MI` 与 `Q-head`、实装正半波稀疏侧抑制 `u_rms_pos`、`k_inner=2` 微步竞赛、内星归一化 `keep_inst`、逐边 `Edge-RMS` 及 `NP` / 纯局域 `Hebb` 双机制）。
  - `readout_free_probe.py`：包含严密 4 动作均衡 `3 信号 + 13 噪` 重试金石 `RotatingSubspace4ClassWorld`（`mirror_b4`），统筹 `mirror_s`、`mirror_s_long` 与 `mirror_b4` 六臂全自动 Oracle 门禁、预检、演化、因果控制、缩放及跨世界迁移评测。
  - `spatial_local_kernel.py`：Route-B 2D 圆柱坐标 $(z_i, c_i) \in [0, 1] \times S^1$、$G=4$ 有序高斯蓝图 / $G=6$ 随机斑块发育、32 位边位图与 L2 常驻全融合核（`spatial_local_rollout_fused_kernel`，提速 ~`6.4×`）。
  - `spatial_local_probe.py`：包含 4 动作平衡 `StructuredRevisitWorld`（`mirror_s`），用于 Route-B 空间局域探针六臂对比（实证揭穿特权 `W_MI` 读出拐杖与旧 `mirror_a/b` 盲猜漏洞）。
- **`2026-12-03` 照妖镜世界 A/B 与 1 跳对称 `Q-TD` 参考底盘套件（`minimal-graph-v2`，证据全表见 [minimal-graph-v2 证据报告](../../docs/evidence/minimal-graph-v2/README.md)）**：
  - `litmus_worlds.py`：实现时序分心异或 `TemporalXORDistractorWorld`（`mirror_a`）与高维噪海子空间漂移 `SubspaceDriftWorld`（`mirror_b`）及全自动化 Oracle 天花板标定脚本。
  - `minimal_v2_kernel.py`：纯 FP32 5 步严格因果步核（纯线性泄漏 `W + b + tanh` + `tanh(prev_delta)` 反馈 + 零偏置 `Q-TD` + 1 跳对称信用 `m_i` + 0 新增参解析迹 `e_ij` + 逐边一二阶矩元可塑性）。
  - `minimal_v2_benchmark.py`：`V2_Full_18` 等 5 支微调消融臂与 `ReadoutOnly_12 / NoRec_8_diag` 在 `mirror_a` 与 `mirror_b` 的完整对照评测与 `N=32..128` 零样本扩容驱动。
- **`2026-12-03` 去生物化极简图减法与底牌实证套件（`minimal-graph-v1`，证据全表见 [minimal-graph-v1 证据报告](../../docs/evidence/minimal-graph-v1/README.md)）**：
  - `minimal_cuda_kernel.py`：纯 FP32（`allow_tf32=False`）单遍因果 NVRTC 融合步核（`minimal_step_fused_kernel` + `mixed_revisit_world_step_kernel`，无多余生物模拟、全 `(P+N+A)` 有向图 `W_eff = W_init + W_d`、感官幅度门控 `|s_sum_i|`、去直流 `h_ema`、零参纯突触自价值 `V_t + v_0`、`sorted_sum` 双端精确置换等变）。
  - `minimal_ablation_study.py`：Study 1 — 10 臂逐项减法消融（`Full_21` vs `Sub_no_gate19 / Sub_no_elig20 / Sub_no_ema20 / Sub_no_temp20 / Sub_v0_only21 / Sub_single_W21 / Sub_homo21 / Bare_16 / Ctrl_random`），确定 `5` 根承重墙并证实资格迹 `E` 与 `1D z_i` 可删。
  - `minimal_compact_study.py`：Study 2 — 6 臂 × 5 种子压缩与水库对照（`Combo_homo_noE_20 -> Compact_16 -> Compact_15_fixT -> Compact_14_noDec -> ReadoutOnly_12 -> Ultra_9_shared`），含完整 9 项活体控制组，发现 `ReadoutOnly_12` 与 `Compact_15_fixT` 打平及 `rho_0` 长程防饱和价值。
  - `minimal_floor_study.py`：Study 3 — 8 参严格无循环基线 `NoRec_8_diag`（`valid[I<-I]=valid[I<-M]=0`、`W_init[M<-I]=0`、`lr[I<-*]=0`）头对头对比 Study 2 `ReadoutOnly_12` 与 `Compact_15_fixT`，含 Exp 1 盲测、9 项因果控制、零样本 Exp 2、4× 长寿命饱和分析与 `N=32..128` 扩容曲线。
  - `tests/test_minimal_graph.py`：5 项极简图核心不变式与 NVRTC 等价离线/GPU 单测。
- **`genomic-agent-v3`（`2026-12-02` 四方程生物 RC 重建，待接替；阶段 1.5 历史报告已标作废）**：
  - `v3_genome.py` / `v3_organism.py` / `v3_cuda_kernel.py` / `v3_run_experiments.py`：保留 `280p` 无坐标 `L=12` GRN、单胞体 `K=12` Dale 分流 ODE、`H_e=6` 边 MLP 与 NVRTC 融合核（对应阶段 1.5 历史快照见 [genomic-agent-v3 历史归档](../../docs/evidence/genomic-agent-v3/README.md)）。
- **`genomic-agent-v2`（严格同参数量版本与完整消融缩放套件；全员成年脑均为 `64` 节点稀疏循环神经图 + `6,332` 单迹突触，非前馈 MLP）**：
  - `iso_genome.py`：`MorphogenHeteroGenome`（仅出生时算一次连续 4D 空间坐标解码器，成年完全不用）、`DiscreteLowRankHeteroGenome`（`K=6` 离散低秩原型）、`CollapsedMorphogenHomoGenome`（同结构仅强行把隐向量取全脑均值、直接检验“分化”本身净贡献）、`IsoParamHomoRichRuleGenome`（`homo_rich_rule`，全脑同质循环图、把多余基因参数全花在非线性局部突触改写与调质公式上）。四者在 `"base"` 档均严格等于 **`280` 基因参数**，`Morphogen` / `Collapsed` / `HomoRichRule` 在 `"small" / "base" / "large"` 均精确对齐 **`140 / 280 / 560`**，开发时均按 `birth_seed` 从零重抽 **`6,332`** 突触槽。
  - `v2_organism.py`：单迹局部突触 `W_rec_delta / W_act_delta`（移除 `v1` 隐藏快慢双迹）、精度归一化端口等变惊奇标量、`detach_pred_from_h` 预测头梯度隔离选项、`zero_h_on_delay` 与细胞敲除 `lesion_mask` 因果钩子。
  - `multi_scale_world.py`：共享 `_BaseMultiEraCausalWorld` 基座与 `MultiScaleCausalWorld`（5 时代 `840` 拍，带随机 `(1, 2, 4)` 拍黑窗工作记忆检验）及 `ContinualRevisit6EraWorld`（`555` 拍 6 时代无重置反复回访流 `r0 -> r1 -> r0 -> r2 -> r1 -> r0`）。
  - `v2_evolve.py` / `v2_evaluate.py` / `v2_ablate_and_scale.py`：零深拷贝张量复用胚胎期混合训练（`DEV_WORLD_SEEDS = 5101..5105`）、`EVAL_WORLD_SEEDS = 5201..5220` 全盲 `n=20` 评测、`exp2a~exp3b` 一键复现驱动，正式汇总见 [genomic-agent-v2 证据报告](../../docs/evidence/genomic-agent-v2/README.md)。
  - [单元测试说明](tests/README.md)（[test_highres_fluid_genetics.py](tests/test_highres_fluid_genetics.py) + [test_fluid_and_tissue_probes.py](tests/test_fluid_and_tissue_probes.py) + [test_minimal_graph.py](tests/test_minimal_graph.py) + [test_genomic_agent_v3.py](tests/test_genomic_agent_v3.py) + [test_genomic_agent_v2.py](tests/test_genomic_agent_v2.py) + 只读 [test_genomic_agent.py](tests/test_genomic_agent.py)）。
- **`genomic-agent-v1`（已冻结首轮原型基线，保持只读不改动）**：
  - `world.py` / `genome.py` / `organism.py` / `evolve.py` / `evaluate.py` / `tests/test_genomic_agent.py`：首轮 `674` vs `69` 参数原型，正式结果见 [genomic-agent-v1 证据报告](../../docs/evidence/genomic-agent-v1/README.md)。

## 常用运行命令

```powershell
# 运行 genomic_agent 全套离线单测（6 套共 40 项）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent

# 运行 2026-12-05 18D 极简非对称 3D 层流预检与双卡 LPT 演化（laminar-fluid-18d-v1）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers local --no-resume
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers both --no-resume

# 运行 2026-12-05 无界高分辨率 3D 稀疏空间流场预检与双世界运行（highres-fluid-v1）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --preflight-only --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --device cuda --no-resume
# （前导 Stage-1 原型内核等价与探针）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.kernel_fluid_kernel --verify --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.kernel_fluid_probe --preflight --run --device cuda

# 运行 2026-12-04 零补丁三方程玩具流场与真步进稠密图基线
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --verify --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --run --device cuda --out data/minimal-flow-toy/minimal_flow_toy_results.json
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_kernel --verify --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_probe --preflight --run --device cuda --no-resume

# 运行 2026-12-03 无读出统一空间组织（mirror_s / mirror_s_long / mirror_b4；--preflight 仅预检，完整运行勿加 --preflight）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_kernel --verify
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_probe --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_probe --device cuda --no-resume

# 运行 Route-B 空间高斯蓝图探针与 minimal-graph-v2 照妖镜基准（--preflight / --verify 仅预检，full run 默认走 CUDA）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_kernel --verify
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_probe --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_probe --device cuda --no-resume
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_benchmark --verify
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_benchmark --world both --seeds 0,1,2 --no-resume

# 运行 2026-12-03 三轮去生物化极简减法与底牌受控研究（CUDA，纯 FP32）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_ablation_study --verify --run --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_compact_study --verify --run --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_floor_study --verify --run --device cuda

# 运行 v2 基础主线评测（Compositional 或 MultiScale）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind v1_compositional --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind multiscale --device cuda

# 运行 v2 Stage 2+3 全套消融、亚群敲除、6 时代回访与跨体量缩放（exp2a~exp3b）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_ablate_and_scale --exp all --device cuda
```
