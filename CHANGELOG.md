# Changelog

> 本文件保留当时的判断与旧路径。历史条目中的结论、阶段状态和“必须”约束，以[核心设计主文档](docs/design.md)、[项目首页](README.md)及[现行实验文档](docs/experiments.md)为准（2026-12-01 之前的十月–十一月旧版档案均封存于 Git Tag `archive/pre-v3-2026-12-01`）。

> 倒序，只追加。历史变更记录在这里；设计推演过程不进本文件。

## 2026-12-05 — 极简非对称 3D 层流矢量场（`laminar-fluid-18d-v1`）、高分辨率流场（`highres-fluid-v1`）等 4 套证据晋级与全仓整合

- **极简层流矢量场减法重构与 18D 解耦 Speciated SHADE 突破（[laminar_fluid_kernel.py](experiments/genomic_agent/laminar_fluid_kernel.py) · [highres_fluid_genetics.py](experiments/genomic_agent/highres_fluid_genetics.py) · [laminar-fluid-18d-v1](docs/evidence/laminar-fluid-18d-v1/README.md)）**：
  - 彻底砍除标量密度 `rho`、质量守恒、压力梯度 `c_p`、对称无向流体图 `fl_nb`、`l_field`、`h_bar / lam_bar`、`cov_mix`、`r_floor` 与 `0.05` 硬下限；实装 `TPN=4` 寄存器常驻 NVRTC 内核（`3D_Laminar_{Pl,NP}_{Fast,Diag}` 于 `sm_89` 与 `sm_120` 全员 `regs=72, 0B spill`，`dual_perm_max_diff = 0.0`, `s_to_m_shortcuts = 0`, 混合 `+/-/0` 等价偏差 `<= 6.94e-5`）+ **18D 三块正交基因组**（`beta_neg, c_f_pos_ss, c_f_neg_ss, c_alpha in R` 无界带符号、`mu_visc` 独立黏性混合、`lam_th_trial / lam_c_trial / lam_e_trial` 按 $D_b$ 正交折算）；
  - 通过 **Speciated SHADE**（80 代、`n_pop=48`、`era_len=2400 (T=7200)`、每代动态隔离 `dev` + `VAL_DEV_SEEDS` 选冠）及双卡 LPT 动态工作窃取（`1475.66 s`, `balance_efficiency=0.8799`）完成 `EVAL=5201..5220` 双轨盲测：**彻底消除 `mirror_b4` 种子分化**，在 `mirror_b4`（`3×2400`: `-0.37578 / 0.31211`, 对齐 `3×1200` `0.28585` 胜前序 `0.26166`）与 `mirror_s_long`（`3×2400`: `-0.15244 / 0.42378`, `s0` E2 峰 `0.5187`, 对齐 `3×1200` `0.37680` 胜前序 `0.32733`）双双超过稠密直连 `true-step-act-wb-v1`（`sat90%=0.00%`），并通过 5 项因果控制；三维度收敛诊断验证 80 代演化与 `2400` 试次寿命均过拐点、200 试次平均流场 `E[v]` 跨 Era `cos=0.67–0.84`，同时精密定位沿深度 `x > 0.6` 至 `motor` 层因半波衰减与 `O(h⁴)` 马太效应造成的“深度断流坍缩”。
  - 新增 9 项单元/双机等价测试 [test_highres_fluid_genetics.py](experiments/genomic_agent/tests/test_highres_fluid_genetics.py) 接入调度器（全仓扩展至 `8` 组 `52` 项单测）并晋级第 `12` 套正式证据 JSON（`59,288` B，SHA-256 `be01c31928f3f8c0dd8702eef49ee5b566efadebbe3c324b7b94b02f60dc04b1`）。
- **前序三大证据包正式晋级并补全独立复现报告**：
  - [highres-fluid-v1](docs/evidence/highres-fluid-v1/README.md)（`265,887` B，NVRTC v2 八核 `0B spill`、全自然数学域零上下界、$N_{\text{mid}}=192, K_{\text{SYN}}=32, K_{\text{FL}}=32$、`s_to_m_shortcuts=0`、`dual_perm_max_diff=0.0`）：双卡并行（主机 RTX 4060 Ti `mirror_s_long 4475.01 s` + 副机 RTX 5070 Ti `mirror_b4 1485.53 s`）证实 `3D_Fluid_Matched`（演化微步 $D \in [18, 54]$）在 `mirror_s_long`（`-0.34534 / 0.32733`）与 `mirror_b4`（`-0.47668 / 0.26166`）显著超越 `2D_Fluid_HighRes`、`2D_NoFluid_HighRes` 与可演化白噪 `2D_Fluid_EvolvedNoise`，并通过全部破坏性对照及端口置换检验；附录归档 Stage-1 前导原型 `kernel_fluid_probe.py`。
  - [minimal-flow-toy-v1](docs/evidence/minimal-flow-toy-v1/README.md)（`79,197` B，RTX 4060 Ti `222.68 s`）：严实归档无补丁三方程流场在 `DelayedVetoRevisitWorld` 上“纯零反传 5 臂停在随机线 `0.240..0.252`”的阴性结果与 `BPTTBoot` 初权记忆穿帮证伪。
  - [true-step-act-wb-v1](docs/evidence/true-step-act-wb-v1/README.md)（`471,527` B，RTX 4060 Ti `1295.29 s`）：完整归档极简 `3D/4D` 真步进有向图 `act(W h + b)` 六臂基线（`mirror_s_long` 最高 `0.40834`，`mirror_b4` 最高 `0.30004`），并以 `freeze_middle` 对照揭示全连允许 `S->M` 直连时学习集中于表层读出端。
- **全仓 `12` 项实验文档统一与校验修复**：
  - 为既有五期证据报告（`genomic-agent-v2`、`genomic-agent-v3`、`minimal-graph-v1`、`minimal-graph-v2`、`spatial-readout-free-v1`）补全含逐文件 SHA-256 与有效 CLI 的完整复现章节，修正 `experiments/` 与 `minimal-graph-v2` 等处失效的 `--run` / `--device` 参数示例；
  - 新增纯 CPU 离线回归单测 [test_fluid_and_tissue_probes.py](experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py)（3 项测试全过，校验 4 份新晋级证据 JSON）并与 [test_highres_fluid_genetics.py](experiments/genomic_agent/tests/test_highres_fluid_genetics.py) 一并接入 `scripts/scheduler/suite_builders.py` 与 `scripts/check_docs.py`；全量同步 5 层文档、术语总表、实验与数据索引。

## 2026-12-03 — 照妖镜 `minimal-graph-v2`、空间蓝图证伪 `W_MI`、无读出统一空间组织及全量符号术语字典

- **照妖镜基准 A/B 与 1 跳对称 `Q-TD` 底盘验证（[litmus_worlds.py](experiments/genomic_agent/litmus_worlds.py) · [minimal_v2_kernel.py](experiments/genomic_agent/minimal_v2_kernel.py) · [minimal_v2_benchmark.py](experiments/genomic_agent/minimal_v2_benchmark.py) · [docs/evidence/minimal-graph-v2/README.md](docs/evidence/minimal-graph-v2/README.md)）**：在纯 FP32（`allow_tf32=False`, `dual_perm_max_diff = 0.0`, `EVAL 5201..5220 × 4` × `3` 种子）下，于 `mirror_a (TemporalXORDistractorWorld, P=12, A=4, T=2160)` 验证 `V2_Full_18 (0.5858)` / `V2_NoAdapt_16 (0.5957)` 显著跑赢 `NoRec_8_diag (0.4759)` 与 `ReadoutOnly_12 (0.4874)`（`p_holm=0.00002`）及无解析迹消融 `V2_NoTrace_18 (0.5342, p_holm=0.00002)`（无动量 `V2_RMSOnly_17` 崩至 `0.4604`）；于 `mirror_b (SubspaceDriftWorld, P=16, A=4, T=1800)` 验证 `V2_Full_18` 达 **`0.8167`**（`SNR=2.10/1.74×`）全面碾压三大冻结内部靶子（`0.4338–0.5041`, `p_holm=0.00002`）与 `V2_NoAdapt_16`（`0.7559, p_holm=0.00002`）；同时检出 `mirror_a/b` 存在每时代仅用 2/4 动作引起的 `omit_sensory = 0.43–0.49` 漏洞，并定位 `V2_Full_18` 依赖 `W_MI^T` 对称回传。
- **Route-B 空间高斯蓝图全融合加速与“特权读出 `W_MI` 拐杖”证伪（[spatial_local_kernel.py](experiments/genomic_agent/spatial_local_kernel.py) · [spatial_local_probe.py](experiments/genomic_agent/spatial_local_probe.py)）**：实装 `2D` 圆柱流形 $(z_i, c_i) \in [0, 1] \times S^1$、黄金分割 `PHI_GOLD` 交错防敲除、32 位边位图 `__ffs` 遍历与 L2 常驻全融合 NVRTC 滚动核（`num_regs=96`, `T=1800, B=330` 提速 ~`6.4×` 至 `0.212 s/gen`），并构建严格 4 动作平衡世界 `mirror_s`（`StructuredRevisitWorld`, `omit_sensory=0.2500`）。盲测暴露 `SpatialB_Blueprint_G4` 与冻结内部可塑性 `SpatialB_FrozenInternal` 在三世界全面统计打平（`mirror_s 0.4437 vs 0.4403`, `p_holm=0.803`; `SNR ≈ 1.00×`），彻底实证独立高学率读出层 `W_MI` 会让演化彻底放弃内部塑性。
- **彻底废除 `W_MI` 的无读出统一空间组织突破（[readout_free_kernel.py](experiments/genomic_agent/readout_free_kernel.py) · [readout_free_probe.py](experiments/genomic_agent/readout_free_probe.py) · [docs/evidence/spatial-readout-free-v1/README.md](docs/evidence/spatial-readout-free-v1/README.md)）**：将内部与边界运动单元并入统一 $N_{\text{tot}} = 60 I + 4 M$、装入尺度不变稀疏正半波侧抑制 `u_rms_pos`（`act=8%–16%`）、内星除法归一化 `keep_inst` 与逐边 `Edge-RMS`，同时推出 4 动作严格均衡 `3 信号 + 13 噪` 重试金石 `mirror_b4 (RotatingSubspace4ClassWorld, T=3600)`（全员 `no_plasticity / shuffled_reward / omit_sensory` 严格 `0.246–0.252`）：
  1. `mirror_s (T=1080)` 准确率从 `0.44` 跃至 **`0.6605` (`RF_Blueprint_NP`) / `0.6795` (`RF_Blueprint_NoFatigue`)**，显著胜过 `RF_MotorOnly (0.6428)` 与 `V2_Full_18 (0.5558)`；`mirror_s_long (T=3600)` 达 **`0.8430`**（`N=128` 扩至 `0.8853`）显著击败 `RF_MotorOnly` 与无空间 `RF_Uniform_NP`（`RF_Blueprint_Hebb seed=1` 拿下全场最高单种子 `0.8780`）。
  2. 在 `13/16` 高噪 `mirror_b4` 上，`RF_Blueprint_NP` 因微扰方差跌落 `0.2730`（逊于 `RF_MotorOnly 0.2894`），而**纯局域无微扰、无回传 `RF_Blueprint_Hebb`** 取得 **`0.3778`**（超越 `RF_MotorOnly +0.0884, p_holm=0.00002`）且**内部子空间去噪比 `SNR = 2.30× / 2.22×` 反超对称回传 `V2_Full_18 (2.14× / 2.13×)`**；同时如实记录 `Hebb` 种子方差、`mirror_b4` 与 `V2` 绝对精度差及全员 `rev4` 短视遗忘未突破三大开放瓶颈。
- **全仓术语/缩写/符号总辞典扩建与证据归档（[docs/graph-parameter-terms.md](docs/graph-parameter-terms.md) · [docs/design.md](docs/design.md) · 全索引同步）**：将三份经过 SHA-256 校验的 `*_20seed.json` 迁入正式证据目录（`minimal-graph-v2/` 与 `spatial-readout-free-v1/`，`.pt` 留存 `data/`），把 `docs/graph-parameter-terms.md` 扩建为覆盖全部 `8` 大类别、无遗漏定义所有缩写/数学符号/变量/实验臂/控制指标的权威总表，并同步全仓 `README`、`CHANGELOG`、`experiments`、`data` 与 `check_docs.py`。

## 2026-12-03 — 去生物化极简减法实证（`21 -> 15 -> 8` 参底牌）、双重硬伤定位与禁用感官预测拐杖定调

- **主线转向“五词非拟真极简框架”**：在 `2026-12-02` 清除 `v3` 阶段 1.5 残留的 `8` 项隐性拐杖并重建四方程之后，进一步彻底放弃生物拟真与无根据对称假设，收束为**极简基因 · 稀疏有向循环图 · 成年局部自修改 · 零反传 · 零样本可扩容**，构建纯 FP32（`allow_tf32=False`, `dual_perm_max_diff = 0.0`, 零禁用词）NVRTC 极简步核 [minimal_cuda_kernel.py](experiments/genomic_agent/minimal_cuda_kernel.py)，在不动 `v3_*.py` 的前提下完成三轮严格受控消融（全部经隔离 `DEV 5101..5105` 演化并在盲测 `EVAL 5201..5220` × 4 出生评估）：
  1. **Study 1（10 臂逐项减法，[minimal_ablation_study.py](experiments/genomic_agent/minimal_ablation_study.py)）**：实证确立 `5` 根承重墙（感官门控 `Sub_no_gate19 -0.13475`, `p_holm=1.6e-5`；去直流 `Sub_no_ema20 -0.15189`；锐利温标 `Sub_no_temp20 -0.15295`；双层骨架 `Sub_single_W21 -0.10868`, `p_holm=4.6e-5`；零参突触自价值 `Sub_v0_only21` 探针跌至 `+0.0415`），并证明 `E` 资格迹（`Sub_no_elig20 -0.07684`）与 `1D z_i`（`Sub_homo21 -0.06581`）在当前架构下反而拖累表现（`p_holm=1.6e-5`）。
  2. **Study 2（6 臂 × 5 种子压缩，[minimal_compact_study.py](experiments/genomic_agent/minimal_compact_study.py)）**：`Compact_15_fixT`（固定 `T=0.05`, `-0.05962`, `5/5`）与 `Compact_16`（`-0.05924`, `5/5`）统计打平（`p_holm=0.895`），`Ultra_9_shared` 因块尺度冲突 `0/5` 崩盘（`-0.13819`, `p_holm=1e-5`），而冻结内部学习的 `ReadoutOnly_12`（`-0.05821`, `5/5`）直接打平 `Compact_15_fixT`（`Compact_14_noDec` 在 `4×` 长寿命 `4/5` 触顶饱和掉分，确认 `rho_0` 防爆价值）。
  3. **Study 3（`NoRec_8_diag` 底牌战，[minimal_floor_study.py](experiments/genomic_agent/minimal_floor_study.py)）**：将 `I<-I / I<-M`、出生读出及全部内部学习率物理清零（`zero_leak_max=0.0`），`NoRec_8_diag`（8 参）`5/5` 全收敛，在 Exp 1（`-0.05677` vs `Compact_15_fixT -0.05963`, `p_holm=0.214`）、全部 9 项因果控制、Exp 2 零样本（`-0.03786` vs `-0.03793`, `p=0.967`）、4× 长寿命 `T=3,060`（`+0.02771` vs `+0.02376`, `p_holm=0.0455`, 但读出 `4/5` 种子触 `3.0` 截断上限 vs `Compact_15_fixT 0/5`）与 `N=32..128` 扩容（`-0.06968 -> -0.04986`, `N=96 p_holm=0.0241`）上打平或微幅胜出循环图。
- **双重诊断与文档深度分流重构（[docs/design.md](docs/design.md) · [docs/evidence/minimal-graph-v1/README.md](docs/evidence/minimal-graph-v1/README.md) · [README.md](README.md) · [docs/experiments.md](docs/experiments.md)）**：定位“现有世界太简单 + 模型机制三硬伤（感官门控在静默期锁死循环时钟、`h_ema` 抹平慢上下文且 `h` 对奖惩失明、内部塑形缺节点级局部信用方向盘）”，正式将**显式感官预测头 / 预测误差损失**列入禁用拐杖清单，定稿下一阶段**“照妖镜世界 A/B + 无预测拐杖三手术”**候选蓝图（待验证通过后再正式重构 `v3_*.py`）；同步移除冗余文档 `agi.md`、将 `docs/design.md` 彻底精炼为不含跑分表的纯净设计文档，把三轮 `minimal_*_20seed.json` 经 SHA-256 校验迁入正式证据包 `docs/evidence/minimal-graph-v1/`（删除 `data/` 重复副本），并补充离线/CUDA 单元测试 [test_minimal_graph.py](experiments/genomic_agent/tests/test_minimal_graph.py) 接入调度器。

## 2026-12-01 — `genomic-agent-v3` 阶段 1.5：单胞体 Dale 分流与非线性多尺度读出全面通过 `n=20` 硬验收

- **机制定点修复与严格防作弊（[v3_genome.py](experiments/genomic_agent/v3_genome.py) · [v3_organism.py](experiments/genomic_agent/v3_organism.py) · [test_genomic_agent_v3.py](experiments/genomic_agent/tests/test_genomic_agent_v3.py)）**：在不新增任何基因参数（严格 `280 == 280 == 280`、统一 `(81, 81)` 图 `6,332` 槽位、`0` 拐杖）的前提下：1）在 `step_v3_organism` 引入严格 `I->I` Dale 极性、纯 GABA 能分流电导与单胞体快速时间门槛 `fast_rc = (1 - tau_i)^2`（封堵慢速全抑 `0E/64I` 作弊），将 RPE 唤醒门改为奖惩耦合 `rpe_sal = |rew| * |rpe_in|` 以消除无奖惩 `WAIT/READY` 误清记忆，并以群体平滑方差 `0.25 * h_rew_var + 0.75 * var_pop` 抑制静默抑神经元噪声放大；2）升级 `GRNHeteroGenome` 为 `H_e=6` 非线性边 MLP + 反相关快慢读出轴（恢复 `im_decay_span`），公平限缩 `const_teach_gain` 至 `post == S`；3）强化成年 `U_struct` 共激活萌发与完整 Dale 初值，并对极小端口接口 `p=12 / a=5` 规约采用 FP64 累加消除排列序漂移，全 `32` 项活跃单测全通。
- **三组严格隔离留出盲测（`5201..5220`，全程 `torch.no_grad()`，0 非有限值，`dual_perm_max_diff = 0.0`）全面通过硬验收（[v3 证据报告](docs/evidence/genomic-agent-v3/README.md)）**：
  - **`exp1`（[exp1_mixed_revisit_280p_20seed.json](docs/evidence/genomic-agent-v3/exp1_mixed_revisit_280p_20seed.json)）**：`v3_grn_hetero`（`35E/29I`）取得 `post_switch_return = +0.1407 ± 0.0106`、掌握 `72.08` 步、回访 `64.79%`、`zero_delay = 82.84%`、`long_delay = 81.01%`，以 **`p_holm = 1.3e-5`** 大幅击败 `v3_collapsed_homo`（`-0.0185`, $d_z=+6.50$）与 `v3_homo_rich_rule`（`-0.0489`, $d_z=+6.88$），`competitor_beats_or_ties_focal = []`。
  - **`exp2`（[exp2_multiscale_no_crutch_280p_20seed.json](docs/evidence/genomic-agent-v3/exp2_multiscale_no_crutch_280p_20seed.json)）**：无 `outcome_clear_gate` 纯盲窗上，`v3_grn_hetero`（`36E/28I`, `im_decay_span = 0.1578`）以 `+0.0769` / 延迟准确 `70.98%` **同时击败 `v3_collapsed_homo`（`+0.0272`, `p_holm=1.3e-5`）与 `v3_homo_rich_rule`（`+0.0043`, `p_holm=1.3e-5`）**。
  - **`exp3`（[exp3_lesion_and_zeroshot_scale_20seed.json](docs/evidence/genomic-agent-v3/exp3_lesion_and_zeroshot_scale_20seed.json)）**：25% 敲除证实 `drop_fast_plast`（`-0.1140`, `p_holm=8e-6`）与 `drop_scaffold`（`-0.0587`, `p_holm=8e-6`）因果必需性；`N=32..128` 零重训扩展全五尺度排名第一（`p_holm=4e-6`, `N=128` 回访升至 `72.71%`）。如实保留：`no_turnover`（`p_holm=0.837 / 0.293`）与 `drop_inhibitory`（`13` 颗残余抑细胞冗余 `p_holm=0.398`）在 `N=64` 上未显现独立惩罚；已同步更新 [docs/design.md](docs/design.md) 放行后续 `C4` 拆解。

## 2026-12-01 — `genomic-agent-v3` 阶段 1：拆除 `C1 + C2 + C3`、三组 `n=20` 盲测与核心文档同步

- **无拐杖协同发育底座上线（[v3_genome.py](experiments/genomic_agent/v3_genome.py) · [v3_organism.py](experiments/genomic_agent/v3_organism.py) · [v3_run_experiments.py](experiments/genomic_agent/v3_run_experiments.py)）**：一次性拆除 `v2` 中的 `C1`（4D 空间坐标查表 -> `12` 步无坐标 Turing/Notch-Delta GRN 自分化 + 成年每 40 拍恒边数 `topk` 结构更新）、`C2`（外部 `outcome_clear_gate` -> 无符号显著性触发的三相皮层 $\gamma$ 内生 `W_rec_ii` 分流抑制重置）与 `C3`（分立矩阵公式 -> 全脑 `S/I/M` 合入 `(81, 81)` 单一有向图 `6,332` 槽位 + 单套通用局部可塑性与感官回投预测误差）。`v3_grn_hetero`、`v3_homo_rich_rule` 与 `v3_collapsed_homo` 三臂严格保持 **`280 == 280 == 280`** 整数基因参数量（含 `279` 项全非零 Meta-TBPTT 参数与 `1` 项 SNES `struct_turnover_logit`），新增 `7` 项 CPU 离线单测 [test_genomic_agent_v3.py](experiments/genomic_agent/tests/test_genomic_agent_v3.py) 并纳入 `DEFAULT_PYTEST_TARGETS`（活跃单测扩至 `32` 项），训练出 `6` 个 `.pt` 基因检查点（`data/genomic-agent-v3/checkpoints/`）。
- **三组严格隔离留出盲测（`5201..5220`，全程 `torch.no_grad()`，0 非有限值）归档至 [docs/evidence/genomic-agent-v3/README.md](docs/evidence/genomic-agent-v3/README.md)**：
  - **结构分化与因果控制全部成立**：`v3_grn_hetero` 无坐标稳定分化出 `35E/29I`（`τ∈[0.0969, 0.8743]`, `exp1`）与 `48E/16I`（`τ∈[0.0793, 0.9109]`, `exp2`），`dual_perm_max_diff <= 7.63e-6`，全部阴性对照（`shuffled_feedback`、`static_freeze`、`zero_h_delay`、`handcrafted`）以 $p_{\text{holm}}=1.3\times 10^{-5}$ 崩盘；`exp1` 中 `v3_grn_hetero` 在 0 延迟即时切换显著超越 `v3_collapsed_homo` **`+10.61 pp`**（`0.4206 vs 0.3145`, `p_exact=2.1e-5`）与新规则学步（`123.56 vs 135.51`, `p=0.00122`），`exp3` 定向静默 `drop_scaffold` 导致显著伤害（`-0.0382`, `p_holm=0.000664`）。
  - **如实记录阶段 1 未达预期项**：在 `exp1`、`exp2` 与 `N=32..128` 上，等参数同质非线性规则对照 **`v3_homo_rich_rule`（`0E/64I` + 170 维规则 MLP）在主回报 `post_switch_return` 上显著击败 `v3_grn_hetero`**（`exp1`: `+0.0173 vs -0.0077`, `p_holm=6.3e-5`；`exp2`: `+0.0238 vs -0.0199`, `p_holm=1.3e-5`）；原因定位为全局线性边界编码压缩了输出衰减谱 `im_decay_span`（`0.0060 / 0.0023`）以及感官预测收敛（`+0.8039`）挤占同图容量，且 `no_turnover`（`p_holm=0.277 / 0.217`）与 `drop_inhibitory`（`p_holm=0.308`）未现统计伤害。已同步更新 [docs/design.md](docs/design.md) 台账（`C1–C3` 标记阶段 1 已拆、`C4` 待阶段 1.5 修复后再推进）与全仓导航索引。

## 2026-12-01 — 全仓六大目录深度精简与归档 Tag 封存

- **永久封存历史后大瘦身（Tag `archive/pre-v3-2026-12-01` -> `main` 收口至 102 文件）**：先在 `788a288` 创建并推送远端附注标签 `archive/pre-v3-2026-12-01` 完整保留 10 月–11 月全套实验与数据，随后从 `main` 分支安全删除全部淘汰目录（总计清理 `6,629` 个文件、`4,046.54 MB`），覆盖旧 `src/`、`test/`、Legacy `scripts/`、`experiments/pulse_game/` 及 37 个旧实验子目录、`docs/reports/`、`docs/archived/`、55+ 旧单轮报告、~68 个历史证据包与 ~934 MB 旧 `data/`。
- **跨包彻底解耦与零漂移验证（[continual_benchmark](experiments/continual_benchmark/README.md) · [scripts/dual_gpu.py](scripts/dual_gpu.py)）**：将 [models.py](experiments/continual_benchmark/models.py) 与 [tasks.py](experiments/continual_benchmark/tasks.py) 对旧 `pulse_game` 模块的 2 处跨包依赖无损内联（确定性张量 SHA-256 校验 100% 零漂移，`test_continual_benchmark.py` 6 项全通）；重构精简 [scripts/scheduler/](scripts/scheduler/__init__.py) 与 [check_docs.py](scripts/check_docs.py)（全仓 `.md` 自动遍历零死链），迁移 `data/ssh/desk-t3c3gmf-known-hosts`（SHA-256 一致），并新增 [test_scheduler.py](scripts/tests/test_scheduler.py) 6 项单测；保留 `data/genomic-agent-v2/checkpoints/`（21 `.pt`）与 `data/standard-cl/`（11 IDX 缓存文件）。
- **核心活文档与全局导航同步（[docs/design.md](docs/design.md)）**：补充精简后全仓目录职责表与“改代码必须同步更新 `docs/design.md`”硬规矩，全面更新 [README.md](README.md)、`agi.md`、[docs/README.md](docs/README.md)、[docs/experiments.md](docs/experiments.md)、[docs/evidence/README.md](docs/evidence/README.md)、[experiments/README.md](experiments/README.md)、[scripts/README.md](scripts/README.md) 与 [data/README.md](data/README.md)。

## 2026-12-01 — 严格同参数量基因发育研究 `genomic-agent-v2`（7 组 `n=20` 盲测 `2,420` 次）

- **项目核心主文档重整（[docs/design.md](docs/design.md) · `docs/archived/design-2026-11-30.md`）**：将 10 月–11 月历史机制假设复核表完整归档至 `docs/archived/design-2026-11-30.md`，并把 [docs/design.md](docs/design.md) 重写为项目唯一现行核心主文档（汇总“六条死规矩”、`genomic-agent-v2` 出生到逐拍演化完整原理、代码现存四根人工拐杖 `C1–C4` 台账及 `genomic-agent-v3` 三步验收路线），同步置顶于 [README.md](README.md)、`agi.md` 与 [docs/README.md](docs/README.md)。
- **代码与等参数基座落地（[experiments/genomic_agent/](experiments/genomic_agent/README.md)）**：新增 [iso_genome.py](experiments/genomic_agent/iso_genome.py)、[v2_organism.py](experiments/genomic_agent/v2_organism.py)、[multi_scale_world.py](experiments/genomic_agent/multi_scale_world.py)、[v2_evolve.py](experiments/genomic_agent/v2_evolve.py)、[v2_evaluate.py](experiments/genomic_agent/v2_evaluate.py)、[v2_ablate_and_scale.py](experiments/genomic_agent/v2_ablate_and_scale.py) 与单测 [test_genomic_agent_v2.py](experiments/genomic_agent/tests/test_genomic_agent_v2.py)（纳入 `DEFAULT_PYTEST_TARGETS`，全仓测试目标增至 21 个），保持 `v1` 原文件与证据只读不变。所有可训臂在 `small / base / large` 均精确对齐 `140 / 280 / 560` 整数基因参数（全部非零梯度）并统一编译为 `64` 节点稀疏循环神经图（`6,332` 单迹新生突触，非前馈 MLP），消除 `v1` `674` vs `69` 规模偏差、隐藏快慢双迹及固定误差矩阵直连扰动。
- **7 组隔离留出盲测（`5201..5220`，全无反传，0 非有限值）归档至 [docs/evidence/genomic-agent-v2/README.md](docs/evidence/genomic-agent-v2/README.md)**：
  - **`exp1a` & `exp1b`（`280p` 基准）**：`morphogen_hetero` 在 0 延迟与变长黑窗上均显著超越把同等基因参数花在复杂局部突触改写公式上的同质循环图对照 `homo_rich_rule`（`exp1a` `29.20 vs 38.23` 步、`p_holm=0.00729`；`exp1b` 延迟准确率 `70.85% vs 59.94%`、`p=0.00003`），`zero_h_on_delay` 跌至 `26.93%`（`p<1e-6`）；但因外部 `outcome_clear_gate` 清零捷径，去分化对照 `collapsed_homo` 靠全脑慢整合（`τ=0.912`）在 `exp1b` 步数显著反超（`88.75 vs 114.08`, `p_holm=0.00747`），同时 `no_world_pred` 获最高多时代回访（`55.00%`）。
  - **`exp2a` 预测梯度分离**：截断 `loss_pred` 向 `h_new` 求导后，带世界预测的 `morphogen_hetero_clean_pred` 改善为 `109.85` 步 / `old3 38.33%`（`p_holm=0.03698` 胜 `homo_rich_rule`），但仍落后 `collapsed_homo`（`88.75`, `p_holm=0.03034`）。
  - **`exp2b` & `exp2c`（因果分工与 6 时代反复回访）**：在 6 时代无重置连续流 `exp2c` 中，`280p` `morphogen_hetero` 分化出 `act_decay ∈ [0.7195, 0.9982]`，以 **`77.92%`** 回访准确率显著击败 `collapsed_homo`（`55.00%`, `p_exact=0.00384`, $d_z=+0.73$）与 `homo_rich_rule`（`27.08%`, `p<1e-5`）；25% 亚群敲除实证慢骨架（回访 `-13.75 pp`, `p=0.0115`）与快可塑群（新学 `+29.57` 步, `p=0.0005`）双重因果分离。
  - **`exp3a` & `exp3b`（`140/280/560` 缩放与 `N=32..128` 零样本迁移）**：验证 `280p` 为当前固定演化预算甜点（`560p` 反退化至 `36.67` 步）；将 `N=64` 练成的 `280p` 形态发生素基因组 0 重训放大到 `N=128`（`20,796` 突触），0 延迟回访保持单调升至 `76.67%`（领先 `collapsed_homo +30.00 pp`, `p=0.0041`），并在多尺度黑窗任务上以 `92.58 vs 95.75` 步完成对 `collapsed_homo` 的反超。

## 2026-11-30 — 全仓文档整理与基因发育异构体原型 `genomic-agent-v1`（`n=20` 五臂盲测 `140` 次）

- **全仓大白话主线重组与结构同步**：用通俗中文重写 [README.md](README.md)、`agi.md` 与 [docs/design.md](docs/design.md)，明确区分当前主线 `genomic-agent-v1` 与已封存规则补丁实验；同步 [data/README.md](data/README.md)、[docs/evidence/README.md](docs/evidence/README.md)、[scripts/README.md](scripts/README.md) 与 `experiments/pulse_game/INDEX.md` 以反映双 GPU 调度器默认本地模式、5 个 V4/V5 CUDA 模块合流至 `cuda_kernels/` 以及过期中间目录清理。
- **基因发育原型 `genomic-agent-v1` 首轮盲测落地**：在连续 4 段 `CompositionalCausalWorld` 上完成 `n=20` 五臂 + 双对称/阴性对照（`140` 次，全 `torch.no_grad()`，0 非有限值），详见 [docs/evidence/genomic-agent-v1/README.md](docs/evidence/genomic-agent-v1/README.md)。
  - `genomic_hetero_full`（`K=6`，`674` 基因参数，分化出全部 `6` 类细胞、`tau_span=0.7374`）主指标 `novel_steps_to_mastery = 57.25 ± 7.9368` 步，大幅优于冻结可塑性（`100.0` 步，`p_holm=1.5e-05`）与固定三因子手工基线（`96.925` 步，`p_holm=1.5e-05`），通过 `dual_perm` 精确等变（`0.0`）并在 `shuffled_feedback`（`98.0` 步）下崩盘。
  - **公开记录两项未赢消融**：同等开发预算下 `69` 维同质 `K=1` 显著反超全配（`44.8` 步，`p_holm=0.008404`），砍掉感官预测注入（`51.075` 步，`p_holm=0.228357`）在探查与总收益上更高。

## 2026-11-30 — 自主演化 `self-evolving-v6`：PoU 顶树突选择性解锁（`A=8` `320` 次）与外部三轨 9 臂扩展（`540` 次）

- **Part I：PoU 顶树突选择性解锁消除 V5 掌握期负迁移死锁（`experiments/pulse_game/self_evolving_v6_selective_unlock.py`）**：在无 `era_id` 与全 `torch.no_grad()`（Akrout et al. 2019 权重镜像）下，以 Partition-of-Unity 互补门控与外奖赏负惊奇局部招募 + 二阶矩定向衰减在 `TransferA8World` 完成 `n=20`（`4601..4620`）`320` 次留出评测（[a8_selective_unlock_20seed.json](docs/evidence/self-evolving-v6/a8_selective_unlock_20seed.json)）。`pou_related` 将 `era1_ep_to_70` 由 `978.0 / 1173.0` 压低至 `397.0 / 399.0`（`p_holm=4.6e-5 / 1.3e-5`）、`ret_era0_unique_acc` 由 `56.43% / 62.29%` 升至 `93.20% / 94.36%`（纯慢 `zF_u` `83.81% / 85.21%`），去惊奇与去正交消融均显著劣化；同时如实披露其 `era1_ep_to_70` 相对冷启动（`399.0 / 466.0`）与无关前史（`374.0 / 391.0`）持平（`positive_transfer_vs_cold_holm=False`），优势体现为前 12 块热启动（`47.77% / 45.85%` vs `31.08% / 29.58%`）与高保持并存。新增 5 项单测 `experiments/pulse_game/tests/test_self_evolving_v6_selective_unlock.py` 并纳入 `DEFAULT_PYTEST_TARGETS`（增至 19 个测试文件）。
- **Part II：`continual-standard-v1` 9 臂同台扩展 `local_pou_dendrite`（[models.py](experiments/continual_benchmark/models.py) · [runner.py](experiments/continual_benchmark/runner.py)）**：新增零额外参数联结读出 `pou_conj_rollout_train`、零空间混合反馈与层级正交投影 `build_hier_orth_projectors`（FP64 `_cap_eigs_f64`），经 `DEV_SEEDS_V1`（`1901..1905`）标定并回填锁定 `LOCKED_HPARAMS_V1`（`β_orth = 75.0 / 6.0 / 24.0`），与只读锁定 8 臂基线（`480` 次）合并为 `540` 次同台存档 [continual_standard_v1_9arms_20seed.json](docs/evidence/self-evolving-v6/continual_standard_v1_9arms_20seed.json)。`local_pou_dendrite` 在全部 3 轨显著优于 `local_wm_dendrite`（`0.8942 / 0.4510 / 0.5774` vs `0.8607 / 0.4266 / 0.5552`）且三轨 `ablation_beats_primary=[]`，`seq_pmnist_delay` 居全场第一并超越 `bptt_owm / bptt_agi_orth`，`seq_fashion_delay` 胜全 BPTT 并与 `soma_only / dfa` 持平，`seq_rotmnist` 缩半差距至 `-2.15 pp` 仍落后于 `bptt_agi_orth`（`0.5989`, `p_holm=0.0061`）。
- **全库报告与索引同步**：发布 [v6 证据报告](docs/evidence/self-evolving-v6/README.md) 并同步更新 `experiments/pulse_game/{INDEX,tests/README}.md`、`experiments/continual_benchmark/README.md`、`docs/evidence/README.md`、`data/README.md`、`docs/README.md`、`docs/experiments.md`、`README.md` 与 `agi.md`。

## 2026-11-30 — 跨版本外部持续学习基准 `continual-standard-v1` 上线、480 次 `n=20` 评测与 CUDA 大文件模块化拆分

- **跨版本外部持续学习套件与统计规范（`continual-standard-v1`）**：新建 [experiments/continual_benchmark/](experiments/continual_benchmark/README.md) 独立代码包（`tasks.py / models.py / stats.py / runner.py`）并发布 [docs/benchmark-standard-v1.md](docs/benchmark-standard-v1.md) 与 [证据报告](docs/evidence/continual-standard-v1/README.md)。在三条外部公开 Domain-IL 序列轨道（`seq_fashion_delay / seq_pmnist_delay / seq_rotmnist`）× 同架构 `8` 臂（`26,498 / 27,530` 参数）上先经 `m=5` 开发集（`1901..1905`）等宽度校准后回填锁定 `LOCKED_HPARAMS_V1`，再于 `n=20` 隔离留出种子（`2001..2020`）完成 `480` 次正式运行（共 `780` 次运行，0 NaN/Inf，输出存档 `continual_standard_v1_20seed.json`），严格应用单主指标 `ACC` + $2^{20}$ 精确配对置换 + Holm-Bonferroni + BH-FDR + `audit_flags` 审计。实测如实分离出：`seq_pmnist_delay` 上顶树突与正交均为必需因果且无反传局部规则追平 `bptt_owm / bptt_agi_orth`（`0.4266` vs `0.4189 / 0.4095`），而 `seq_fashion_delay` 上触发 `ablation_beats_primary`（`soma_only 0.8958 / dfa 0.8981` 胜 `0.8607`）、`seq_rotmnist` 上全反传天际线领先（`bptt_agi_orth 0.5989` vs `0.5552`, `p_holm=1.3e-5`）并触发 `plasticity_stability_tradeoff = True`，且三轨中权重镜像均未胜过固定随机 DFA（0 胜 1 负 2 平）。
- **巨型 CUDA 模块拆分与 V4/V5 boilerplate 零漂移去重**：将 `9,932` 行的 `experiments/pulse_game/self_evolving_cuda.py` 拆分为 `48` 行兼容重导出门面与 `experiments/pulse_game/cuda_kernels/{__init__,nvrtc_runtime,v1_v2_runners,v3_modular_runners,v3_pillars_runners}.py`；抽提共享基类 `V4FusedRunnerBase`、共享归约块与 NVRTC 缓存加载器，消除 `self_evolving_v4*.py` / `v5_cuda.py` 重复样板代码，16 个 NVRTC 核源码与拆分前基准保持 100% SHA-256 字节一致；同步将 `test_continual_benchmark.py` 纳入 `DEFAULT_PYTEST_TARGETS`（增至 18 个测试文件）。

## 2026-11-30 — v5 外部评审复核：外标 CL 全方法同口径重测（含单头 Domain-IL）、权重镜像归属纠偏与证据口径收紧

- **外标 CL 同口径重测与非饱和单头基准**：在 `experiments/pulse_game/standard_cl_benchmark.py` 拉平全部 `agi_orth_*` 调参网格并新增单头共享输出基准 `split_fashion_domain` / `synthetic_domain`，于主机 RTX 4060 Ti 上对全部 `7` 方法统一执行 `seed=100` `--dev-tune` 并完成 `10` 种子（`101..110`、共 `210` 次运行）评测，同步写回 `FROZEN_HYPERPARAMS` 与 `docs/evidence/self-evolving-v5/standard_cl_v5_10seed.json`：`Permuted-MNIST` 呈精确序列 `OWM 96.12% / agi_orth_subspace 96.00% > agi_orth_local_wm 95.66% > DFA 93.84%`；单头 `Split-Fashion Domain-IL` 上正交岭投影族（`95.41%–96.11%`）大幅领先 `Adam/EWC（~77%）` 与 `GPM（94.03%）`；多头 `Task-IL` 饱和于 `~99%`。
- **文献归属与 Holm-Bonferroni 校正**：在 `experiments/pulse_game/self_evolving_online.py` 新增 `holm_bonferroni_adjust` 并向全部 7 份 `v5` 证据 JSON 的 `paired_vs_baseline` 无损补充 `p_holm_vs_arms`；将 `experiments/pulse_game/self_evolving_v5_transfer_scale.py`、`experiments/pulse_game/standard_cl_benchmark.py` 与相关单测/文档中前向微扰权重镜像方法的误标文献统一更正为 **Akrout et al. (2019) Weight Mirroring**。
- **文档口径收紧与测试扩展**：重写 v5 证据报告（`docs/evidence/self-evolving-v5/README.md`）、[README.md](README.md)、`agi.md` 与 [docs/experiments.md](docs/experiments.md)，明确区分顶树突正效益（`no_sleep 58.32%`）与无回放睡眠净负效应（`49.54%`）、`A=8` 共有 4D 流形早期热启动与掌握期正交锁定负迁移（`ep_to_70` `888 vs 434`），区分构造等变与固定初值外部重接 `dual_perm`，并于 `experiments/pulse_game/tests/test_standard_cl_benchmark.py` 新增单头 Domain-IL 与 Holm 统计单测（主机全量 17 文件 `113` 项单测与全仓文档链接校验通过）。

## 2026-11-30 — 自主演化 v5：双隔室睡眠巩固、A=8 与 2D 局部反馈镜像及外部 CL 无反传闭环

- 完成 `self-evolving-v5` 三大支柱端到端设计、严格超参冻结、未见 `holdout` 盲测（共 `580` 次 `n=10` 运行，`0` NaN/Inf）与 NVRTC/PyTorch 测试落盘：P1 双隔室+自发睡眠去噪（`experiments/pulse_game/self_evolving_v5_sleep_dendrite.py`）、P1 CUDA 核（`experiments/pulse_game/self_evolving_v5_cuda.py`）、P2 `A=8` 与连续 `2D` 控制（`experiments/pulse_game/self_evolving_v5_transfer_scale.py`）、外部标准 CL `agi_orth_local_wm`（`experiments/pulse_game/standard_cl_benchmark.py`）与 v5 证据报告（`docs/evidence/self-evolving-v5/README.md`）。
- **核心进展与真实边界**：1）P1 双隔室+睡眠相对无树突将跨时代延时保持提至 `54.45% / 48.91%`（Delay A）与 `57.15% / 47.15%`（Delay B, `p=0.00195`）并恢复自由容量（`free_cap_h_mean=0.8615 / 0.8632`），但折损 `Era 0` 慢保持（`28.54% vs 68.93%`）；2）P2 `A=8`（`4,168` 参数）在相同预算下相对“等经历无关前史”实现 `+20.38 pp / +23.67 pp` 早期正迁移（`p=0.00195`）且保住旧独有规则（`56.13% / 61.29%` vs `23.20% / 21.68%`），但终局渐近低于冷启动；连续 `2D`（`3,138` 参数，`O(2)` 等变）在零泄漏冻结评测均分 `0.3761 / 0.3739`（vs 无镜像 `0.2393 / 0.2290`），但长静默 `Era 3` 仍接近零；3）P3 无反传 `agi_orth_local_wm` 在 `Permuted-MNIST` 取得 `95.66% ± 0.06%`、`Split-FashionMNIST` 取得 `99.02% ± 0.04%`，在全无反向传播下超越 `agi_orth_local_dfa`（`90.74% / 97.65%`）并接近/追平 `OWM / GPM`。
- 主机测试门禁扩展至全部 `17` 个测试文件（新增 `v5` 两套共 `12` 项及 `standard_cl` 新增 `2` 项测试），并更新 `README.md`、`agi.md` 与各级索引。

## 2026-11-30 — 自主演化 v4：统一局部自演化有机体、10 种子留出盲测与容量瓶颈定位

- **共享模块化局部基座（`experiments/pulse_game/v4_core.py`）**：统一采用 `4×16=64` 神经元模块化架构（`P=20`, `A=4`, `3,204` 参数，`D_CROSS=8` 跨模块桥、感官+动作双置换原语与特征值封顶增广正交投影），严格剥离一切 `era_id` 边界输入。
- **B1–B4 冻结调优与 `n=10` 双盲实测（640 次运行 `0` NaN/Inf）**：每轮均先在 `standard` 开发种子（`4001..4004`）冻结超参再单次测试未见 `holdout`（Student-t 95% CI + `p_exact`），并全部配备 `local_spill_bytes == 0` 的 NVRTC 融合算子与 `23` 项单元测试（全套 `15` 个目标 `98 passed`）：
  - **B1（`experiments/pulse_game/self_evolving_v4_continuous.py` / `experiments/pulse_game/self_evolving_v4_cuda.py`）**：`temporal_lp` 标准/盲测均分 `83.39% ± 3.80% / 81.94% ± 2.80%`，主动探针 `56.09% / 47.83%`，破除 `pred_gain` 枯燥电视陷阱（`lp_boring_end = 98.98% / 100.00%`, `probe = 0.09% / 0.03%`, `p=0.00391`）。
  - **B2（`experiments/pulse_game/self_evolving_v4_compress.py` / `experiments/pulse_game/self_evolving_v4_compress_cuda.py`）**：20 时代连续序列上，硬截断谱压缩 `compress_orth` 在未见盲测被更简单的平滑全局衰减 `uniform_decay_orth` 显著超越（`67.58% vs 75.85%`, `p=0.02539`；最差时代 `24.03% vs 37.46%`, `p=0.01953`），明确证伪了硬谱截断设想并转用平滑衰减。
  - **B3（`experiments/pulse_game/self_evolving_v4_seq.py` / `experiments/pulse_game/self_evolving_v4_seq_cuda.py`）**：跨步骤资格迹与快权重共同支撑双步未见 OOD 组合（`57.46% / 44.60%` vs `single_step_elig 22.64% / 28.57%`）与 $H=3$ 延迟反转（`48.93% / 40.01%` vs `no_fast 7.35% / 7.37%`, `p=0.00195`）。
  - **B4（`experiments/pulse_game/self_evolving_v4_unified.py` / `experiments/pulse_game/self_evolving_v4_unified_cuda.py`）**：单一 `3,204` 参数有机体全 6 时代无标签运行盲测总分 `68.36% ± 4.79%`（探针 `79.79%`, TV `3.31%`, 冲突保持 `94.64%`, `H=3` `31.97% vs zF_opp 11.86%`, `shuffled_reward 26.36%`）；同时如实定位到单隔室长延时衰退及 `cov_h` 容量竞争（标准组 `no_curiosity` 因较少巩固 Era 0 而在总分取高 `71.06% vs 66.00%`, `p=0.04883`），直接引导下阶段 `v5` 研发。v4 盲测证据报告（`docs/evidence/self-evolving-v4/README.md`）

## 2026-11-29 — 科学严谨性审计加固：V3 公平克隆对照（`n=10`）、标准外部 CL 基准（OWM/GPM/EWC）与文档口径纠偏

- **公平多克隆复核（`v3_online_fair`、`n=10`、`9101–9110`）**：在 `experiments/pulse_game/self_evolving_online.py` 与 [dual_gpu.py](scripts/dual_gpu.py) 新增与 `K=1` 配平相同局部可塑性规则与正交巩固的 `Baldwinian K=8/16`、独立 `dev` 种子调参冻结的 `20` 代 `tuned_es_k16` 及精确 Student-t 95% CI / 全枚举符号置换检验 `compute_ci95_and_paired_stats`。`n=10` 等访（`25,600`）双 GPU 实测修正了原仅跑 5 代纯黑盒 `K=64` 带来的夸大差值：`Baldwinian K=8` 达 `zF_sem3 = 82.73% ± 2.24%`、`tuned_es_k16` 达 `69.64% ± 11.92%`，`K=1`（`95.09% ± 1.90%`）优势主要来自在延迟非线性 XOR 上保持较长单生命连续积累（`zF_e2_xor = 91.51%` vs `56.43%`, `+35.08 pp`, `p = 0.00195`；总体 `zF_sem3` 领先 `+12.36 ± 3.87 pp, p = 0.00195`）。v3 证据与第 4.2 节复核（`docs/evidence/self-evolving-v3/README.md`）
- **外部标准持续学习基准横向对比**：新增 `experiments/pulse_game/standard_cl_benchmark.py` 与 `experiments/pulse_game/tests/test_standard_cl_benchmark.py`，在 `Permuted-MNIST`（10 任务）与 `Split-FashionMNIST`（5 任务）上用统一 `784->256->256` 骨干、统一 pre+post Adam 正交防护步及 `seed=100` 调优冻结对比 `adam_naive`、`ewc`、`owm`、`gpm`、`agi_orth_subspace` 与无反传 `agi_orth_local_dfa`。`agi_orth_subspace` 获 `96.03% ± 0.09% / 99.02% ± 0.10%`，与同源满血 `OWM`（`96.11% / 99.06%`）整体并驾齐驱且在 10 任务上将 `BWT` 压低至 `-0.54%`（最差历史任务 `95.07%` vs OWM `92.88%`、GPM `93.11%`、EWC `90.94%`），`agi_orth_local_dfa` 达 `93.82% / 98.21%`。外部标准基准报告（`docs/evidence/standard-cl-audit/README.md`）
- **术语纠偏与首页瘦身**：明确区分 `v2/v3` 中 `zs_*` 的“同分布无复训保持率”含义，修正 `v3_noisy_tv` `lp_pos` 公式与外层 ES 适应度定位，将 [README.md](README.md) 重构为冷静可读的结论卡片并更新 `agi.md` 与全仓索引。

## 2026-11-29 — 自主演化 v3：模块化扩容、抗噪声电视好奇心、多步序列组合与单生命周期在线巩固

- **支柱一（`v3_modular` 块模块化稀疏扩容与 10 时代长链）**：新增 `self_evolving_modular.py` 与零溢出 `FusedModularMultiEraRunner`（`B=4/8` × `16` 节点模块、`D_cross=8` 桥、无标签惊喜招募与 `block_orth_subspace` 分块巩固）。`10` 时代长链实测（`5` 种子 `6101–6105`）中 `modular_n128_orth` 将 `dense_n24_orth` 的历史最差时代下界 `zs_min` 从 `49.93%`（最低 `34.01%`）稳固升至 `71.05%`（方差降 `3.4×`、`zs_all10 = 85.25%`、`Era 9b` 洗牌 `79.39%`），伪奖励对照实奖前统计为零。
- **支柱二（`v3_noisy_tv` 动作条件学习进度好奇心）**：新增 `self_evolving_curiosity.py` 与 `FusedNoisyTVInquiryRunner`，基于外部物理输入动作流运行在线 NLMS 预测器并计算非负预测进展 `lp_pos`，彻底免疫内部混沌与高方差“噪声电视”干扰。`lp_curiosity` 与 `lp_curiosity_dual_perm` 均达到 `99.96%–99.97%` 探索探查与精调后 `93.79% / 93.21%` 相反门，显著区分陷于电视（`95.68%–97.59%`）的感官方差与预测误差基线（相反门 `49.67%–49.74%`）。
- **支柱三（`v3_sequence` 多步延迟序列组合与有界矩阵资格迹）**：新增 `self_evolving_sequence.py` 与 `FusedSequenceTraceRunner`，在严格二次亏格终步奖赏的 $H=3$ 延迟序列世界上通过 `(E, C_k)` 矩阵资格迹在异构序列严格全对率 `het_exact_acc` 获 `73.07% / 71.46%`（全序列 `71.34% / 69.48%`、`step0_opp` 达 `82.86%–83.46%`、局间清 `h` 保 `57.65%–64.84%`），超出 `single_step_elig`（`27.68%`）`+45.39` 个百分点。
- **支柱四（`v3_online` 单生命周期无外层克隆在线演进与巩固）**：新增 `self_evolving_online.py` 与 `FusedOnlineSingleLifeRunner`，在 `K=1` 单个不断裂个体上以稳态去均值键、零方差三因子传出+快到慢蒸馏、退火体细胞扰动和 `r_slow` 门控正交子空间巩固突破 5 冲突/延迟 XOR 时代（`zs_all5 = 87.36% / 83.93%`、纯慢 `zero_F` 保持 `95.94% / 89.47%`，同 `25,600` 访预算优于 `K=64` 外层克隆 `+43.33%`），全部 `10` 文件 `70` 项单元测试在双 GPU（RTX 4060 Ti `201.89 s` / RTX 5070 Ti `444.38 s`）同步通过。自主演化 v3 证据（`docs/evidence/self-evolving-v3/README.md`）

## 2026-11-29 — 自主演化 v2：峰值算力 NVRTC 内核、通用动作、正交子空间巩固与主动探究

- **阶段 4（寄存器常驻 NVRTC 与零同步演化）**：完成 `self_evolving_cuda.py` 五类寄存器常驻内核与全 GPU 零同步演化引擎（全部 `local_spill_bytes = 0`）：`two-site W=16` 单代 `fused_nes_step` 在 RTX 5070 Ti 降至 `1.266 ms/gen`（较 eager `1009.1×` / 较 CUDAGraph `37.7×`）、RTX 4060 Ti `L=128` 吞吐达 `6.24M lives/s`（等效 `3.79 TFLOP/s`，占实测 FP32 SGEMM 峰值 `31.6%`），5 种子 × 7 组 `run-multi-era` 从 `1169.82 s` 提速 `25.6×` 至 `45.73 s`。
- **阶段 2（通用 `A` 动作与连续 `2D` 传出 + 双端等变）**：新增 `self_evolving_multi_action.py`，实现分散中心化单纯形传出 `simplex_centered` 与连续 `2D S^1` 执行传出 `continuous_executed`，并通过感官端口 + 动作通道双洗牌全等变验证：`two-site` 达 `99.77%`，`A=4` 达 `99.72% / 99.66%`（清零 `h` 保持 `89.91%–98.36%`），`A=8` 双洗牌 `3/3` 全越过 `12.5%` 随机线达 `60.77%`，连续 `2D` 反转达 `+0.8922 / +0.8943` 余弦收益（清零 `F` 跌至负值，清零 `h` 保 `+0.7568–+0.8489`）。
- **阶段 1B（无回放正交子空间巩固）**：在 `SelfEvolvingLineage` 实现奖励门控、全周期输入协方差 `C_x (10,10)` 与全 `14` 拍仿射神经状态协方差 `C_h (N+1, N+1)`（将偏置 `b` 纳入常 `1` 维联合投影）、`_cap_sym_eigs` 特征值封顶与受保护巩固边（`self_evolving_consolidation.py`）。`orth_subspace` 10 种子（`5101–5110`）在零回放零任务 ID 下将 `Era 2 -> E1` 与 `Era 4 -> E1 / E2` 零样本保持分别提升至 `95.95%` 与 `83.24% / 78.17%`（`opp=76.48%`），`Era 3` `10/10` 平均 `8.2` 代达标、`Era 3b` 洗牌 `10/10` 达 `86.45%`，阴性随机回报对照协方差严格归零 `0.0`。
- **阶段 3（物种分化与感官好奇心探究）**：新增 `self_evolving_inquiry.py`，在等 `256,000` rollouts/seed、零验证偷看约束下通过 4 岛物种分化 Rank-NES 将 `two-site-v1` 冷启动从 `6/10` 推至 `10/10`（`94.98% / 95.42%`）；构造含 `-0.12` 探究谷、延迟与语境翻转的统一 `A=3` 任务 `ActiveInquiryWorld`，以端口不变的感官信息增益方差好奇心跨越单槽/延迟陷阱（`delayed_xor` `99.92%`，`context_reversal` 常规 `86.92% / opp 89.26%`、双洗牌 `86.92% / opp 90.04%`，双 GPU 全套 `45` 项单元测试通过）。自主演化 v2 证据（`docs/evidence/self-evolving-v2/README.md`）

## 2026-11-28 — 同质可塑图加速、去形式化自主演化与项目整理

- 消除外挂 8 单元 GRU 与冻结身体的拼接，构建全同质三因子 Delta 可塑图 `UnifiedPlasticGraph`；通过分块 WY 三角求解、`CUDAGraph` 整步捕获（`B=256` 提速 `83.4×`）、副机 `192.168.0.120` GPU+CPU 异构流水线及对数壁垒读键损失，实现两地点验证双对 `14/14` 零塌缩收敛（`99.49%–99.50%`）。v1 基线（`docs/evidence/unified-plastic-v1/README.md`） · v2 速度基准（`docs/evidence/unified-plastic-v2/README.md`） · v3 抗塌缩（`docs/evidence/unified-plastic-v3/README.md`）
- 围绕自主演化初衷彻底去形式化，构建全端口盲、无 BPTT、无任务辅助损失的 `MinimalPlasticGraphPop` + `SelfEvolvingLineage`：在 `two-site-v1` 纯标量 `±1` 奖励冷启动下 `536` 参数达成 `4/5` 常规与 `2/5` 全端口洗牌收敛（`96.87%–99.06%` 验证双对），在连续 4 时代无中断演化流中 `5/5` 种子正向迁移提速 `3.17×` 且全 10 端口洗牌仍达 `85.77%`。新增 `24` 项单元测试（`test_unified_plastic_graph.py` 与 `test_self_evolving_graph.py` 各 `12` 项）。自主演化证据（`docs/evidence/self-evolving-v1/README.md`）
- 补齐 `docs/evidence/unified-plastic-v2/README.md`，将 11 月 27–28 日全部代码、测试与证据统一接入首页、研究主文档、实验索引、证据索引、分主题报告、脚本导航与数据说明，并清理副机 `docs/evidence/` 中残留的扫描日志目录至 `C:\agi\data\`。[首页](README.md) · [实验总索引](docs/experiments.md) · 脚本导航（`experiments/pulse_game/INDEX.md`）
- 完成本机 `data/` 未追踪历史存档与冗余缓存瘦身（释放约 `666.1 GB`、F 盘余量升至 `900.2 GB`，完整保留全部 Git 追踪、文档引用及活跃线数据），同步更新 `data/README.md` 与证据存档边界说明，接入剩余 3 份孤立证据页实现全仓零孤立，并补齐 `docs/README.md`、`docs/design.md`、`docs/graph-parameter-terms.md` 与 `docs/experiments.md`。[数据说明](data/README.md) · [文档目录](docs/README.md) · [现行设计](docs/design.md)

## 2026-11-19 — 连续学习复验与项目整理

- 完成持续游戏、原符号任务、情境回访和同预算拓扑对照，发布冻结的 NumPy 参考个体。晨间报告与运行包（`docs/pulse-game-morning-2026-11-19.md`）
- 将分轮报告、游戏实验脚本和本机数据分别整理为独立入口。原首页的逐轮观察和研究文档的阶段判断收存于历史进展（`docs/archived/research-progress-through-2026-11-11.md`）。报告目录（`docs/reports/README.md`） · 脚本导航（`experiments/pulse_game/INDEX.md`） · [数据目录](data/README.md)

## 2026-11-11 — 大规模初始化搜索启动

- 按用户要求将4×4搜索保留为流程预试验，正式改为64候选×32代×3重复，与同预算随机搜索比较，共12,096个独立候选。新增可恢复队列、进程锁、完整流水线与审计后发布门禁；36项测试及2个子测试通过。正式搜索运行中，未宣称遗传有效。状态与恢复（`docs/reports/initialization/seed-evolution-experiment-2026-11-11.md`）
- 后续按用户要求优化执行：保留已提交候选，20进程CPU前缀完成后，按配对序号启用18 CPU＋2混合后端；加入逐位等价的冻结encoder缓存和按需数据加载，GPU仅承接冻结执行器。FP32与预算不变，CUDA舍入差异、恢复记录及后端审计单列。性能调整（`docs/reports/initialization/seed-evolution-performance-2026-11-11.md`）

## 2026-11-10 — 固定特征的读写学习对照

- 保留11/7两版失败结果，新增仅固定encoder参数的同状态/同更新预算对照，继续使用实际动作CE和自身回报；原z仍持续演化。另恢复项目Python3.14.5运行时、保留torch2.11并复核旧对照，系统拦截由用户处理。报告（`docs/reports/memory/frozen-trace-experiment-2026-11-10.md`）
- 三种子、64项测试与正式审计已完成。固定特征未取得可靠绑定：教师后严格19.75%、内容24.20%；手写soft参照严格84.37%。旧A尚未先可靠学会，不把低分解释成保持成功。

## 2026-11-07 — 学习绑定与自身行动回报

- 新增不调用手写绑定器的读写模型，完整动作CE后比较自身PG与同起点冻结分支，保留手写hard/soft。第一版未学会可靠关联使用；用独立审计和事后诊断区分可读信息、梯度可达与实际能力，并单列读写顺序后续。报告（`docs/reports/memory/learned-binding-experiment-2026-11-07.md`）

## 2026-11-07 — 公开回执驱动的关联快状态

- 新增固定执行器前的同状态容量记忆适配器，比较共激活累加、delta、递归状态及独立/共享地址。固定预算训练后用新随机映射、B 干扰、旧规则改写和读写消融测实际行动；手写绑定和在线参数范围明确披露。研究报告（`docs/associative-state-experiment-2026-11-07.md`）

## 2026-11-07 — 固定旧 A/B 复习与停止复习后的保持

- 从同一完整撤出前状态比较 none/replay_A/replay_B，配平旧片段掩码、顺序与监督量，当前权重重建前史且不覆盖主 h。旧 A 复习减轻平均遗忘；预先固定的 64 次纯 B 后缀使多数平均优势减弱。主终点、后缀终点及两个评价背景全部保留，额外前向成本单列。研究报告（`docs/reports/memory/episodic-review-experiment-2026-11-07.md`）

## 2026-11-07 — 完整状态接续的时长覆盖与规则保持

- 从原模型、Adam256、h 与完整世界接续三组同预算训练。宽时长组学到部分较长任务但损害旧范围；B-only 改善 B、降低 A。原世界无重置返回也出现旧能力损失，事后只读检查记录了更常给出另一规则答案的现象。研究报告（`docs/coverage-retention-experiment-2026-11-07.md`）

## 2026-11-06 — 实际结束示范时机的同预算对照

- 相同原策略和外部请求下，中点教师使动作组严格完成从首次合法教师的 50.8% 提高到 87.0%，三种子均改善；联合组为 87.5%。首次合法历史控制逐位复现，中点真实回执、负时间覆盖和边界截尾单列。更长等待仍弱，另有明确事后的同请求阶段读出。研究报告（`docs/teacher-timing-experiment-2026-11-06.md`）

## 2026-11-06 — 保留原策略的剩余时间辅助学习

- 完整复制原循环和动作头，加入仅用于监督的时间读出。比较只读、时间更新循环、动作监督和联合训练，验证只读组的原生轨迹逐位不变。时间误差可下降而真实完成下降，未取得可靠性或更长等待外推收益。完整报告（`docs/remaining-time-experiment-2026-11-06.md`）

## 2026-11-05 — 相同经历上分开学习时机与内容

- 完成仅训新读出/同时更新循环部分的同预算对照、教师与自主历史的只读诊断，以及一个明确事后选择的三类模式等权归一化补测。原配方漏发，补测减少漏发却大量抢答，未取得可靠性提升。新头从零开始、原策略参照与实际分母均分别记录。完整结果（`docs/reports/actions/action-split-experiment-2026-11-05.md`）

## 2026-11-04 — 冻结模型的时间边界与内容诊断

- 在新的持续 A/B 流上冻结三种训练终点和随机 GRU，分开拟合时间、内容读出，保留当前输入及随机翻转标签对照。4,040 对新请求中，训练后状态的时间分数通常朝正确方向变化，相邻两步却仍难以同时判断准确。另在自身行动历史上诊断，真实完成率单列。研究报告（`docs/reports/actions/timing-boundary-experiment-2026-11-04.md`）

## 2026-11-03 — 保留末步 WAIT 并移动 FINISH 监督

- 以同一批旧请求、相同学习预算比较首次合法与原教师结束监督，再单独检查两者之间的一个位置。区分新 B 的漏发、旧 A 提前结束、两次都普通完成及两次都无错。本轮报告（`docs/finish-position-experiment-2026-11-03.md`）

## 2026-11-03 — 固定请求后移动 WAIT 监督位置

- 在相同旧请求、模型、输入及训练预算上比较中点、随机、最大 FINISH 风险位置，另测固定末步。报告记录了抢答减少、新情境合法窗口漏发的代价及同槽两次无错完成。研究报告（`docs/reports/actions/wait-position-experiment-2026-11-03.md`）

## 2026-11-03 — 等预算复习选样与 A/B 冲突切换

- 从相同 A 存档出发，在相同 B 示范和复习预算下训练三种旧请求选法。在独立 B、随机交错 A/B 及同槽同符号的连续请求对上测实际行为，从原始回执区分时间和内容错误。研究报告（`docs/reports/memory/review-selection-experiment-2026-11-03.md`）

## 2026-11-03 — 未见规则的学习速度与工作状态的持续

- 对两个不同前史学习新规则及交换相关性后的目标做等预算对照，分开零点、早期曲线和回测旧情境的真实自由行动。另在相同公开输入上演化两个实际状态，再放开行动。结果和核验（`docs/reports/memory/experience-transfer-experiment-2026-11-03.md`）

## 2026-11-03 — 整理研究目标、历轮实验与复现入口

- 首页改为阅读入口，主文档集中解释研究目标、已有证据及待检验的问题。各轮的详细方法、计数和修订史仍从原报告查阅。`agi.md` · [实验总索引](docs/experiments.md)
- 按用途梳理实验代码，并区分可随仓库阅读的图表、汇总与本机运行产物。设计推演、外部线索和已完成实验分别标注来源。[代码索引](experiments/README.md) · [证据索引](docs/evidence/README.md) · [设计与来源](docs/design.md)
- 从六份本机结果文件摘录四项近期实验的 24 行逐种子计数，保留来源 SHA256。文档检查器的默认范围加入证据总索引。计数摘录（`docs/evidence/selected-counts-2026-11-03.json`） · [日常检查方式](scripts/README.md)

## 2026-11-03 — 长任务的实际习得、旧规则撤出与复习

- 测试原无向图的自主经历校正，另训练普通及循环连接双向共享的单层 GRU。按实际成熟请求分别记录完成、全程无错和空闲行动，核对旧规则独有部分的保持，并用等待中途的状态替换验证命令是否影响后续动作。研究报告（`docs/reports/memory/learn-remember-experiment-2026-11-03.md`）

## 2026-11-03 — 等预算比较结束期与等待期的内容监督

- 三个种子各继续训练两组原有无向连接和 FINISH 读出，按请求逐步配平内容标签及动作监督。用自由行动测长、短任务完成率与空闲误动作，另在相同历史上分开测八类内容排序和是否出手。研究报告（`docs/reports/actions/wait-content-experiment-2026-11-03.md`）

## 2026-11-03 — 跟踪真实请求从提示到合法结束的内容

- 重放三个种子的 24 个自由行动分叉，核对原动作、请求与结果，逐请求记录提示、处理中点和首次合法时刻的结束排序。另从同一真实状态配对改变原始符号与处理时长，使用跨 actor 的状态读出测量可恢复的内容。研究报告（`docs/reports/actions/content-timing-experiment-2026-11-03.md`）

## 2026-11-03 — 无向图内部状态驱动行动，旧任务撤出与返回

- 完成三个种子的自由行动测试，分开比较启动次序、结束动作和两种等预算的训练轨迹，记录实际执行及环境接受的动作。模型自己走过的训练轨迹改善长条件的启动和空闲控制，长任务的收尾仍然失败。研究报告（`docs/reports/actions/action-return-experiment-2026-11-03.md`）
- 从已有六个完整存档继续训练，撤出和返回同一个任务家族，保存各自真实的复习暴露、已取得的能力及配对变化。连续训练记录（`data/action-return/absence-v1/report.md`）

## 2026-11-02 — 启动经历、实际退出与 FP64 加速

- 完成 15 个继续训练分支、120 个新端点评估分叉和 24 个额外冻结消融分叉。保留实时启动帮助、独立版本读出、删边提交与候选排序各自的实验口径。研究结果（`docs/reports/structure/coverage-exit-experiment-2026-11-02.md`）
- 完整 RTRL 可选解析 Heun 块导数，历史窗口可复用每段固定参数的连接矩阵。真实存档已核对梯度、敏感度、Adam、动作和世界，记录了 GPU 显存成本和四核多作业吞吐。代码与复测入口（`experiments/coverage_exit/README.md`）

## 2026-11-02 — 无向图三种子实验完成

- 全部 42 个训练分支到达终点，1,680 个冻结评估和 42 份独立历史校验完成，中文结果表和 17 幅图已导出。正式结果（`docs/undirected-results-2026-10-30.md`）
- 回滚探测固定图在种子 0 偏离了预定的逐位一致性，训练与冻结评估的实际动作相同。报告修订保留原检查的失败状态，分别给出来源、计数和跨组比较的核验结果。逐块核验（`docs/evidence/undirected-2026-10-30/fixed-probe-pair-audit-2026-11-02.json`）

## 2026-11-01 — 无向图实验恢复与阶段诊断

- 复核 11 个已完成训练分支，按原协议、原检查点恢复，训练、评估和独立审计并行运行。窗口组只重建数值轨迹，不替没有保存的敏感度计算多余 JVP；完整 RTRL/reset 的投影核对不变。
- 四组接口的首个配对种子（`docs/evidence/undirected-2026-10-30/interim-interfaces-seed0-2026-11-01.md`）区分未启动与未在合法窗口结束。另对相同冻结存档补测单独延长处理时间或空档，结果不计入原定分叉数。
- 同预算结构核验（`docs/evidence/undirected-2026-10-30/interim-131072-seed0.md`）表明：本前缀中的 127 批结构探测有减弱、有生长、无实际退出；资格池中存在阈值内边，但排序未选中。该结果不证明弱边无用或任何新规则胜出。

## 2026-10-30 — 无向图与完整时间信用对照启动

- 新增 `experiments/undirected/`：每个无序 pair 共享一个边参数，比较保留可学习接口与全部端口节点参与同图反馈；加入同出生函数的方向解绑控制。
- 实现记录参数轨迹上的完整 block-RTRL，与 128/512 tick 及敏感度清空对照；保留全状态、世界、历史、优化器和敏感度的连续恢复。
- 统一候选构造和实际损失探测，分别允许生长、渐退、联合或都不接受。新旧边可共存，不要求等量替换。
- 126 项运行时测试、跨窗口机械信用和实际规模恢复校验通过；冻结 42 分支协议并启动训练。正式行为结果、独立全历史审计和图表仍待完成，状态见方法记录（`docs/undirected-experiment-2026-10-30.md`）。

## 2026-10-30 — 非线性回路组织与功能性生长／退出

- 新增 `experiments/organization/`：9 组只取消收缩的匹配习得控制；27 组同参数场组织与功能性结构策略。共 36 新训练、144 快照、864 新分叉，另借用 216 旧分叉。
- 实现两个对称状态部分上的 plain/parallel/coupled 场，不预分配记忆或计时职责；同出生函数、参数和主要矩阵 MAC，实际结果未显示复杂场整体优势。
- 生长与渐退按同一近期/历史损失复核并独立接受，支持共存和逐边事件记录。task 有普通完成局部收益，严格完成未显示清楚优势，实际退出为零；保留多数全删有害、部分历史损失上升等阴性证据。
- 完成原始研究核验、CPU/GPU独立吞吐重测、故障分支原状态恢复及全部训练评估；保留未执行机械计划、首轮测试夹具失败及恢复记录。
- 112 项新模块联合测试通过，双严格审计 1,649,206／7,413,293 项无错误；保存报告（`docs/organization-experiment-2026-10-30.md`）、全部种子表、三组科学图与完成清单（`docs/evidence/organization-2026-10-30/completion.json`），旧运行源码和证据不改写。

## 2026-10-30 — 原生交错、历史复习与长间隔

- 新增 `experiments/lifelong/`：四套显式条件规则，从相同随机出生函数开始，完整状态延续；交叉课程、历史/近期辅助训练与时间覆盖，加入原生 fixed/grow/open 对照。
- 完成 30 组训练、390 个完整检查点、1,380 个主评估及 480 个同 horizon 补充分叉。补充仅改变测量，原协议与轨迹保留；三种子是独立重复单位。
- 保留阴性结果：宽范围在撤出前即未可靠习得，不能称长期遗忘；窄范围普通完成较高但途中错误多，历史复习没有一致整体优势。新增分阶段错误与合法时刻读出诊断。
- 分开初始图外独立出生、旧位置恢复、实际非零与允许集合；grow 很快接近全图，更多边未解决能力获得。下一步先验证最小原生习得对照，不继续在地板分数上堆叠机制。
- 716 项联合测试与 15,338,593 项一致性检查通过；保留首轮两项测试夹具失败及修复证据。新增报告（`docs/lifelong-experiment-2026-10-29.md`）、三组图、种子表与完成清单（`docs/evidence/lifelong-2026-10-29/completion.json`），更新现行索引；旧冻结 runtime、报告和原始证据不改写。

## 2026-10-29 — 结构因素与可调空闲目标

- 新增 `experiments/factors/`：同一完整稀疏 B 存档上六种允许集合/收缩/更替策略，交叉三档额外空闲损失；保留 h、世界、Adam、候选历史及 RNG。
- 完成 54 组继续学习和 285 个冻结分叉。固定集合＋收缩已复现永久退出的主要保持表现；固定集合单独和候选再生长均未达到同样表现。
- 实现 `--idle-lambda`，只使用动作前真实空闲状态构造训练罚项。λ1 大幅降低空闲误动作，但普通完成下降，保留严格完成、普通完成与漏做的全部取舍。
- 核验 AI 评议中的 Adam 交接和候选归一化条件推导；主实验未混入额外年龄修复、混合经历或深层结构。
- 598 项联合测试通过，六进程完整审计 8,809,499 项无错误；三个 Rλ0 精确复现旧 A2。保存报告（`docs/factors-experiment-2026-10-29.md`）、所有表格、图表及完成清单（`docs/evidence/factors-2026-10-29/completion.json`）。

## 2026-10-28 — 持续循环网络的渐进连接增删

- 新增 `experiments/rewiring/`：完整继承控制器、h、世界、Adam 和随机历史；连接归零退出、候选独立出生，支持全过程保存恢复。
- 完成三种子、两个强度的 21 组 B→A 返回训练，42 个完整端点及 210 条 CPU 评估。定向生长没有超过同强度只退出对照，保留全部阴性结果。
- 强收缩只退出返回 A 后，B 稀疏条件严格完成 52.56%，基线 21.31%；空闲误动作同时增多，不据单一指标宣称全面提升。
- 完成 517 项联合测试和 5,302,688 项一致性检查；三个稠密 B 精确复现旧核心状态。记录双阶段评估队列适配、用户要求的 10/12 并发及完整断点恢复。
- 保存报告（`docs/rewiring-experiment-2026-10-28.md`）、全量表格、图表、协议和完成清单（`docs/evidence/rewiring-2026-10-28/completion.json`）；旧 runtime 与原始存档继续保留。

## 2026-10-28 — 既有回路与非线性连接

- 新增 `experiments/loops/`，确认九个旧稠密存档已有长度 2–128 的简单环；540 个冻结分叉比较仅自连接、去多节点环、匹配随机删边及温和插值。大幅干预有地板效应，未把损害单独归因于回路数量。
- 从三个完整 A 存档分别继续原模型、来源平方扩展、接收者/来源交互扩展，共九组 GPU 训练；新增项零初始化，保留 h、世界、时钟、旧 Adam 和随机历史，没有硬剪连接或增加隐藏状态。
- 完成 75 条统一 CPU 评估及消融。交互组新条件 78.13%，同参数平方组 65.84%，原模型 76.49%；旧条件降到 48.05%，更远等待仍只有 2.92%。新增项被实际使用，但没有全面能力或参数效率提升。
- 三个 baseline 的参数、Adam、h、动作/数据哈希精确复现旧 BP64；阶段名称元数据差异单列。两个汇总共 444,487 项一致性检查通过，完整测试与文件哈希见完成清单（`docs/evidence/loops-2026-10-28/completion.json`）。
- 新增报告（`docs/loops-experiment-2026-10-28.md`）、冻结协议、原始存档、种子级表格与图；现行索引更新，旧模型、运行代码、研究快照及原始数据继续保留。

## 2026-10-27 — 独立读出与前向时间信用

- 新增 `experiments/credit/`，完成 33 个主分支、15 个 A/B 连续复访分支；完整 h、世界、Adam、资格迹和随机状态跨阶段延续。
- 区分原动作头与独立线性内容读出，保存 75 条冻结轨迹及 actor 级划分、负对照；即时可读不作为长期保持证据。
- 对比 BPTT、只训读出、对称/随机反馈前向资格迹、清空和打乱对照。对称局部新条件 23.79%，BPTT 76.49%；持续对角迹未优于清空，保留全部阴性结果。
- 旧经历参与两种学习规则；复访中旧能力保持有局部改善，新条件主要平台或波动。固定表征统计量与批量岭回归数值等价，未推广为动态语义融合。
- 记录执行恢复和测量后端修订，统一重测 480 条 CPU 复访分叉，保留原 CUDA 数据；224 项联合测试、最终存档级审计通过。
- 新增完整报告（`docs/credit-experiment-2026-10-27.md`）、紧凑证据、图表与等参数结构后续方案；旧实验源码和协议保持冻结。

## 2026-10-27 — 连续状态诊断与新旧活动学习

- 新增 `experiments/integration/`，从旧完整检查点分出 12 个学习/覆盖对照，完成三种子共 36 组训练；保持实时状态、待办、时钟、回执和优化器连续。
- 180 个自主评估和 72 个额外诊断分支拆开内容可读性、阶段/计时、完成与取消后的动作；36 个重复基线只作一致性核验。记录配对读出分母、同时错误模式与普通/严格完成差异。
- 当前学习旧/新条件为 56.39/76.49%，监督重放为 89.39/65.82%；128 tick 梯度有局部收益，未解决更远等待。本次共激活混合新条件仅 1.45%，纯局部组始终 WAIT，保留全部阴性结果。
- 核对用户提供的 Nature 可塑性论文及官方代码。另行冻结只读终点观察定义，检测到共激活组高饱和与共同活动集中；未实施单元替换，也未将终点指标称为长期可塑性证明。
- 保存完整报告（`docs/integration-experiment-2026-10-27.md`）、冻结协议、三种子数据与图表。119 项联合测试、12 项只读观察测试及 243,590 项汇总审计通过；完整检查点、原有源码与旧经历库保持。长等待密集控制精确复现旧 B_current，不增加独立统计样本。

## 2026-10-27 — 完整连续状态、长等待与重放

- 新增 `experiments/continuity/`：无固定结束边界的四通道在线世界，完整保存时钟、待发生事件、回执、隐藏状态、Adam、随机状态与有限经历库；TBPTT 只截断梯度，重置保留为对照。
- 冻结协议后完成三种子、七个基础组共 21 次训练，以及从相同完整状态出发的四种适应方式共 12 次延续训练；315 次冻结分叉分开实际模型控制与教师内容读出。
- c128 配对跨边界严格完成率从连续的 94.44% 降到清空后的 2.59%；容量增加改善 IID，但状态连续性未自动解决长等待外推。
- B 当前学习旧/新条件为 60.09/82.09%，当前重复为 52.65/76.70%，旧经历重放为 91.97/63.82%。报告单列重放计算与 105 MiB 存储成本，以及稀疏条件的空闲误动作、普通完成与严格完成的差别。
- 保存完整报告（`docs/continuity-experiment-2026-10-27.md`）、协议、来源/配对审计、三种子原始计数和图表。55 项测试、真实训练检查点 CUDA 中断恢复、12 类汇总拒绝检查通过；所有最终检查点与冻结源码校验一致。旧实验和原始设计保持。

## 2026-10-26 — 持续动力学与时间控制

- 核验 2024–2026 年可塑循环、稳定与流动、局部活动调节及无全局时钟研究；区分内容保持、活动稳态、异步执行和学习，记录 PA 官方示例与三比特设置的复现边界。
- 新增 `experiments/dynamics/`：一次性命令的双任务时间环境、冻结/学习连续循环及时间感知 GRU，包含替换、取消和无输入期间自主完成。
- 两次预实验后冻结中点示范协议；完成三个种子、三种模型共九组训练，测试 2,688 条独立流、135,123 个可完成请求。
- IID 严格完成率冻结/学习循环/GRU 为 88.56/98.66/64.17%；学习循环的长等待结果降至 31.42%。配对状态干预、积分步长和时钟校准对照均单列，未声称持续知识积累或通用架构突破。
- 保存完整报告（`docs/dynamics-experiment-2026-10-26.md`）、协议、预实验、三种子证据和图表；52 项新测试通过，九个检查点的 IID 回放一致。事后内容诊断仅重读冻结模型，不训练或调参。

## 2026-10-26 — 消耗式规划与共享内部计算

- 新增 `experiments/planning/`：有限资源分配、精确求解、独立计划执行器及单层/共享循环/独立多层/反馈梯度截断模型。
- 废弃被简单策略 1,650 题全解的首版生成器；冻结随机分配任务，完成 620 题启发式与反事实审计。
- 两次验证集试跑后冻结主协议，完成三种子、四种结构共 12 组 GPU 训练、4,224 道测试题及 660 道配对搜索题。
- 配对子集浅层贪心 27.58%、共享四轮 21.82%、学习引导外部搜索 88.33%；无学习搜索的事后对照为 61.52%。共享模型额外迭代未形成稳定收益，报告区分参数、核心调用、模拟转移及耗时。
- 保存完整报告（`docs/planning-experiment-2026-10-26.md`）、机器可读证据、全部测试题与预测计划；293 项测试通过，打包后独立重放 58,872 条候选计划结果一致。原始设计草案及已有实验保持。

## 2026-10-26 — 交错经历与记忆巩固

- 新增 `experiments/consolidation/`：共享 MLP、有限真实经历库及重复/部分共享/上下文冲突/可观察规则修订环境。
- 完成三个种子、两种输入日程、三种更新方式共 18 组 GPU 训练；当前复习与历史重放按外界经历、初始化、更新次数及存储容量配对。
- 交替组历史 A0 从当前复习的 49.03% 提升到重放的 94.63%，当前三任务保持约 96%；记录早期新旧适应权衡及有限联合区域外推。
- 保存完整报告（`docs/reports/memory/consolidation-experiment-2026-10-26.md`）、源代码指纹、自包含证据、图表和检查点；三个新实验目录共 151 项测试通过。没有引入永久保护连接或声称学会自主重要性选择。

## 2026-10-26 — 持续流、局部学习与渐进连接

- 新增 `experiments/streaming/`：记录选择、共享读取、停止及有干扰和事实修订的连续流，保留强缓存规则与存储干预对照。
- 完成 43 万参数原型的三种子 GPU 训练。真实二值奖励训练写入后标准测试约 90.83%，8,384 个连续事件下约 89.89%，旧 A 回测仍仅约 40.85%。
- 实测活动相关局部更新与 A→B→A 遗忘；单层 delta 与 BP 等价，频率稳态未学会本任务，奖励局部更新可学习但仍遗忘。
- 结构实验扩大至 65,600 个潜在权重，允许新边出生而旧边逐步退出。预算硬剪有即时损害；自由组扩容至接近稠密，未显示优于相当容量静态组的长期保持。
- 新增总报告（`docs/streaming-experiment-2026-10-26.md`）、局部学习补充（`docs/streaming-local-notes-2026-10-26.md`）、机器可读证据、结果图与复现入口。原 LIF 执行逻辑和原始草案保持原有内容。

## 2026-10-26 — 持续记忆与循环训练原型

- 新增 `experiments/persistent/`：随机事实任务、显式存档与 GRU 对照、共享读取循环、跨步梯度截断、自评辅助和自评反馈；独立评估延迟、事实数量及循环步数。
- 使用项目独立 CUDA 环境，在 RTX 4060 Ti 上完成三组种子的监督训练、读取预算对照与真实二值奖励适应，保存最后检查点、配置、代码指纹及独立测试结果。
- 实测两条事实任务的 GRU 长间隔遗忘；显式存档保持性属于结构预设。补足读取预算后，简单循环达到同等成绩；联合循环和自评没有显示额外收益。
- 新任务通过二值奖励从约 55.40% 提升至 100%，所测旧任务保持 100%；结果限于监督预训练后的短期适应。未使用 SkyPile，未验证大型语言模型或终身学习。
- 新增完整报告（`docs/persistent-experiment-2026-10-26.md`）、机器可读证据与结果图；45 项任务和模型测试通过。历史 LIF 执行逻辑未在此实验中改变。

## 2026-10-26 — 文档与脚本整理

- 重写入口文档和现行三卷：明确经验持续改变同一个学习系统的目标，将架构假说、标定工作点与已验证能力分开；持续学习以外的子目标、迁移与泛化仍需独立验证。
- 收窄历史结论：65.8% 对应持续输入四分类接口学习，100% 对应特定小任务 RNN；201 项逐位对齐只支持历史移植一致性。修正当前 `rnn2snn.py` 为 166 节点的实现说明。
- 原三卷原文保存为 `docs/archived/design-2026-10-25.md`、`docs/archived/experiments-2026-10-25.md`、`docs/archived/reference-2026-10-25.md`，保留 2026-10-22 原草案与旧变更记录。
- 主入口统一为 `scripts/run.py`，`test/run.py` 保留兼容；脚本按历史实验、独立原型、诊断、基线和退役版本整理到 `experiments/`。
- 现行文档校验入口为 `scripts/check_docs.py`，旧三卷校验工具移入 `scripts/historical/`；`scripts/align_layers.py` 继续用于历史移植对齐。
- 框架说明补充 dataclass 默认值、配置指纹和结果辅助命令的限制，明确 `sig_episode`、`sig_scalar`、`ho_frozen` 的已知对照问题；本轮没有修复这些执行行为或新增机制有效性的实验结论。

## 0.21.1 — 2026-10-25

**文档一致性修复（零行为变化）：31 处不一致 / 残留 / 挂错节。**

起因：用户「现在有很多不一致，残留，还有各种东西。你都检查」——完整通读三卷 + 主文档 + README + CHANGELOG + CONSTANTS（约 7800 行），
再拿代码与目录实算核对文档里的每个数字。`check_docs.py` 全程 PASS，说明它只查结构、查不了这些。

### 会误导判断的（8 项）

- **阶段状态**：`agi.md` 顶部原写「阶段 0.5 未开始」，而同页表格已写「步 1/2 成立、步 3/4 不成立」→ 改为与表格一致。
- **「三条已稳定的结论」实为 5 条**，且文中有两个「第四条」→ 标题改「五条」，第二处改为编号 5。
- **`archived/` 脚本数**：正文 18、目录树与 README 17 → 统一 18（实算）。
- **「多吸引子 0 定义」已过时**：`reference.md` §12.5 已补正主（Clark & Abbott）→ 加注。
- **「工作记忆跨度 = τ」已被 §16.19 推翻**（形态分不开「记住多久」与「何时开口」）；78.6% 是 2 种子旧读数（8 种子复核 0.250）→ 该行重写。
- **§16.31 的「混沌」判定与结论 ③ 未撤**（§16.32 已撤回）→ 标题下加撤销块，写明哪部分仍成立。
- **`diff_volumes.py` 三处被称为「无损证明」**，而本文件 0.17.1 已说明它不能当这个用 → 改为「拆分对照」。
- **§11.6.9 仍用 `ε/(1−ρ)` 反推**，而 §16.29 已判该判据不成立 → 改为 `‖W3‖·ε·√N_H ≳ margin`。

### 内容挂错位置（2 项）

- **§16.8 末尾的「✅ 2026-10-24 晚复核：四个组全部逐位复现」整段（41 行）属于 §16.9**（teach 25.8→65.8 的复现），段内三处「本节」指代全错 → 整段移入 §16.9 末。
- **§16.7 第 1/2 项**（把预测误差 / 任务成败当 `m`）**已在 §16.13 执行且阴性** → 移出表、降为注；表重新编号 1–5。

### 过时数字 / 清单（13 项）

`src/` 8 个模块（目录树缺 `scan.py`）/ `test/` 30 个 `.py`（原写 24）/ run.py 9 个子命令（原列 7）/
align_layers 17 层（原写 6 或 10）/ §13.2 33 行（原写 24）/ §16 引言 18 个（原写 17）/ §16.17「后扩展到 71」（原写 35）/
CONSTANTS 第 4 节 17 个（原写 14）/ `T_ACT=5` `T_EP=240` `ACTIONS` 5 个（原写 20 / 120 / 4）/
`test/archived/README` 缺 5 个脚本 / `grow_stream` 仍被称「记忆跨度测量装置」（该线已撤）。

### 已死但仍在文档里（1 项）

**`scripts/check_claims.py` 硬编码已删路径**（`E:\pando\workspace\design-memory-learning-2026-10-22.md`），跑即崩。
重写为「实算 + 断言」式：从代码与目录算出配置数 / 模块数 / 脚本数 / 子命令数 / 层数 / flow 数，比对文档里的数字；
另加**重复标题**与 **§16 编号连续性**检查。
**负向验证**：改错一个数字 → FAIL 并精确到行；插一个重复标题 → FAIL。

### 结构瑕疵（4 项）

CHANGELOG 两行重复 `## 0.19.0` / CONSTANTS 两个 `## 6.` / `src/README`「三个不能再犯」实为 4 行、「八个流程」表缺 `hebb`。

### 验证

`check_docs.py` **PASS**（662 处引用 0 坏）；`check_draft.py` 三卷全绿；`check_claims.py` **PASS**
（14 处断言命中 + 重复标题 + §16 编号）；`run.py list` 71 个配置、`run.py check` 全过。

## 0.21.0 — 2026-10-25

**步 3/4 经四次形态全不成立；根因是我换错了本体、又用加机制补症状（`experiments.md` §16.32）。
同时：记忆跨度线撤销，世界模型材料入库。**

### 一、撤销记忆跨度线

用户：「我看不出做的理由，一个 rnn 记 1bit 的信息」+「衰减也测不出来，没有干扰信息来竞争这个存储空间」。

核对成立：那个任务每个提醒点最多 2.3 bits，且**无重建、无行动、无奖励、单变量**——
没有东西跟它抢容量，网络就没理由压缩，衰减无从观测。
外部对照（`reference.md` §12.12.8）：BSuite Memory Length 就是「记一个 bit」，
**DreamerV3 只到 ~30 步、R2I 到 ~100 步**（在完整世界模型 + 每步重建整帧的条件下）。
我们读数更高是因为任务更简单。

处置：`agi.md` 下一步第 1 项改成转 SNN；`§16.28` 加修订块。

### 二、世界模型材料入库

`E:\knowledge-base\raw\papers\world-models\`：7 篇 arXiv PDF + 3 份无 PDF 来源的转录 + INDEX（共 ~80 MB）。
`reference.md` 新增 §12.12.8（R2I 基准）/ §12.12.9（生成式三家）/ §12.12.10（材料库）。
**未入 RAG 索引**（本场按指示未调 KB MCP）。

### 三、步 3/4 四次形态

| 版 | 形态 | 结果 | 死因 |
|---|---|---|---|
| 一 | tanh 值上直接量化 | T≥5 零掉点 | 根本没有 LIF |
| 二 | 真 LIF + 瞬时放电×放大系数 | 50% | 单节拍只能是 ±4.6；负值表示不了 |
| 三 | 加差分对 | 53.1% | 仍是瞬时放电；且自己造的本体（无 E/I）|
| 四 | 改用现成 `core.Network` | 25~50% | 抑制比例跟着 N 走，166 维下抑制压倒一切 |

**两个被用户直接指出的错：**
- 「只接头核尾，一个环路怎么可能混沌」——核对：`grow_lif.py` 里根本没有 h2→h1 的边
- 「之前做过完整的 snn，然后你现在在重新设计」——核对：`src/core.py` 早就是完整实现（201 项逐位对齐）

**「混沌」判定也撤回**：`probe_g.py` 扫放大系数，判定在稳定→混沌→稳定之间来回跳——
那是二值系统对 1e-3 扰动敏感，不是混沌。

### 四、新增文件

| 文件 | 用途 | 状态 |
|---|---|---|
| `test/grow_snn_convert.py` | 量化误差与判据关系 | 保留（数学结论与时间切分无关）|
| `test/grow_loop.py` | 环路对记忆的作用 | 保留（定性）|
| `test/grow_lif.py` | 自己造的 LIF 本体 | **不再使用** |
| `test/probe_g.py` | 查「差异是真性质还是放大过头」 | **可复用** |
| `test/rnn2snn.py` | RNN→现成 SNN 的结构映射 | 映射对，差在抑制标定 |

### 五、下一步（未定，需拍板）

A 保持 32 维同构自己写 LIF 本体 / B 保持现成 SNN 改用教师-学生 / C 把 RNN 扩到 1000 维。
**三选一之前不做实现。**

## 0.20.0 — 2026-10-25

**记忆跨度重测：换了三次形态，前两个测出的都不是记忆（`experiments.md` §16.28）。**

**起因：** 用心理学 conditioning 测记忆。在这条线上走了五条错路，三个错形态的读数全部作废。

### 错形态与代价

| 形态 | 错在哪 | 怎么发现的 |
|---|---|---|
| `--blind`（`grow_rnn`） | blind 之前目标一直可见，网络可先把答案压进输出 | 自己复核（§16.27 已记） |
| 独立 trial（`grow_trace`，已退役）| **噪声在独立 16 通道**——BP 把权重压到 0 就绕开了 | 用户：「噪声和真输入甚至不在一个通道上，如何模型甚至还写不会」 |
| 同上 | **每 trial 只 1 个刺激 + 状态清零**——不是 conditioning，是独立分类 | 用户：「你刺激到底有几个？」 |

### 自加的三个机制（最贵的一段）

`clip=1.0` + 每 50 步缩放 `U1/U2` + silent 帧参与 loss → L≤40 从 100% 压到 50~84%，
而我把它当成「记忆边界」调了十几轮。去掉后 L=5 立刻 **100%（4/4 种子）**。

两个顺带读数：**ρ 自然停在 1.45~1.55（超临界）而任务满分**（我把 ρ>1 当故障去修，正好修坏）；
**τ_eff 只有 3.5~5.8 步，但能跨 50 步做对**（信息在「饱和到哪」，不在「衰减多久」）。

### 正确形态与结果

`test/grow_stream.py`：连续事件流，序列内多个「刺激 → 间隔 → 提醒」对；
**噪声与刺激同一批通道**（泊松背景全程，刺激是同通道额外脉冲）；孤立提醒须沉默；
间隔均值几何增长 + **短间隔永久保留 50%**（不保留就会被长间隔梯度冲掉——用户：「你只留长的不留短的当然忘」）。

3000 次更新 × 4 种子：

| 间隔 | 5 | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|---|
| N_H=32 | 98% | 90% | 87% | 87% | 84% | 70% |
| N_H=64 | 99% | 90% | 86% | 88% | 81% | **80%** |
| acc_sil | 98% | 100% | 98% | 98% | 100% | 100% |

**曲线单调下降**（形态正确的信号）且 **160 步未饱和**。旧形态 50~60 步就崩——差距来自形态，不是机制。

### 其他

- `grow_rnn.py` 的 `backward()` 加 `state_mask=` 参数（默认 `None` = 原行为，gradcheck 仍 1e-10）：
  可让某帧的输出误差只训输出层、不推动隐状态。
- 文档不一致已清：§16.11 的「23000 条边」全文改为复核值 ~13000；
  §16.27 的「blind 窗口在 0~60 之间」与本节表格矛盾，已重写为「没有一档达到 90%」。
- `test/grow_trace.py` → `test/archived/`（含退役理由）。

**未做（下一轮入口）：** 更长间隔（320/640）；逃逸机制（全程固定 lr、无重启，L=70 的 7% 就是局部最优的形态）；转 SNN。

## 0.19.0 — 2026-10-25

**阶段 0.5 步 1/2 完成（`experiments.md` §16.27；装置 `test/grow_rnn.py`）。**

**装置先过梯度校验：** `--gradcheck` 在 N_H=4 / T=4 下与中心差分比，8 个参数张量
相对误差 **1e-10 量级**。反向正确才允许跑实验。

**步 1（≥90%）：PASS。**

| 任务 | mode | succ 晚 | ρ |
|---|---|---|---|
| 固定 4 case（§16.16 原任务）| sup | **100%** | 0.938 ± 0.016 |
| 同上 | bandit（只知道朝没朝目标）| **100%** | 1.241 ± 0.045 |
| 随机 goal | sup | 89.8% | 0.976 ± 0.017 |
| 随机 goal + blind=60 | sup | 48.1% | 1.093 ± 0.122 |

`bandit` 的信息量与 `baseline_linear` 的 99.8% 相同——所以「等价信息下 RNN 不劣于线性读出」成立。
而 `bandit` 在任何任务上都把 ρ 推到超临界（1.18~1.35）：**只知道对错 → 用高增益补信用分配**。

**最重要的读数：ρ 是任务需求的函数，且有一个最优值。**
无需记忆 0.938 → 随机 goal 0.976 → 需记 180 步 1.093（单调）。
人为压回（`--renorm`）得到**倒 U**：

| rho_target | 实得 | succ 晚 | 变化 |
|---|---|---|---|
| 不压 | 1.093 | 48.1% | — |
| 0.95 | 0.970 | **54.7%** | **+6.6 pp** |
| 0.90 | 0.894 | 40.6% | −7.5 pp |
| 0.80 | 0.784 | 39.1% | −9.0 pp |

**峰值在 ρ≈0.97，正是 §11.6.2 从 `1/(1−ρ)` 推出的窗口 [0.95, 0.99]。**
且「1.093 压到 0.97 反而更好」说明**超临界是训练过冲，不是最优**。

**blind 扇扫（随机 goal）×= RNN 的记忆边界：**
blind 0 / 30 / 60 / 120 / 180 → 89.8% / **18.6%** / 48.1% / 81.4% / 86.7%，
对应 ρ 0.976 / 1.138 / 1.093 / 0.995 / 0.992。
除 blind=30 外严格单调；边界在盲 **60~120 步**，对应 ρ≈0.99~0.995，
**与 §11.6.2 的算术预测对得上**。blind=30 已 8 种子确认（不是方差）：卡在超临界。

**两个方法学教训（当场踩的）：**

1. **blind 变体首版有漏洞**——用 4 个固定 case，而 `st` 一直可见且初态唯一，
   **网络从 `st` 就能推出 goal**，于是把 ρ 压到 0.61 也保持 100%。加 `--random-goal` 后才正常。
   → 测「记忆」的任务，必须先确认目标不可从当前输入反推。
2. **假对照：参数没生效而四组输出逐字相同。** 我用 `Select-String` 过滤掉了 `renorm:` 行，
   四组打印的都是同一个 phase-1 结果。发现方式：四组连 `±` 都逐字相同。
   → 两组输出逐字相同，第一嫌疑是「参数没生效」。

**对 §11.6.3 的修正（已写进 §11.6 的步 1/2 行）：** 原任务不需要记忆 → 步 1 必须同时跑
「随机 goal + blind」变体，否则步 4 的 `probe_decay` 会误报。

**工具层面：** 向 `docs/experiments.md`（~200 KB）追加 6 KB 内容时，`edit` 连续 3 次
`path is required`（长 newText 生成破损）。改用「片段文件 + 原子替换脚本」一次成功
（写入前 `encode('utf-8')` 自检 + 临时文件回读比对 + `os.replace`，均按 AGENTS 2026-10-24）。

## 0.18.0 — 2026-10-25

**新增阶段 0.5：初始状态的构造与逐层开放（`experiments.md` §11.6）。**

起因：把 §16.16 修正任务参数后的五个读数并排看——none **5.9%** / random **20.6%** /
只学 bias **42.0%** / 全开 **36.2%** / linear（非脉冲，2 个参数）**99.8%**。
同一个任务，2 个参数到 99.8%，而 15000 条边加三层可塑性只有 36.2%。
→ 瓶颈不在学习规则，在**起点**。而 `design.md` §5.1 写的「阶段 1 反向」从未被实现
（§11.4 的阶段 A 是从稀疏随机结构开始长）。

**决定：接受「收缩」这个前置。**

线性递归里两个量由同一个因子 `1/(1−ρ)` 决定（ρ = 循环矩阵谱半径，即 §16.25 的 `g_eff`）：

| | ρ=0.9 | ρ=0.95 | ρ=0.99 | ρ=0.999 |
|---|---|---|---|---|
| 有效记忆 τ_eff ≈ −1/ln ρ | ~10 步 | ~20 步 | ~100 步 | ~1000 步 |
| 稳态量化误差放大 1/(1−ρ) | 10× | 20× | 100× | 1000× |

**记忆长度 × 量化误差放大 = 常数。** 所以「接受收缩」不等于「把记忆换掉」——
要 100 步记忆，就必须把每步转换量化误差压到 1% 以内。取 ρ ∈ [0.95, 0.99]。

（本节第一版写的是「收缩 ⟺ 记忆短，靠并联宽度换容量」，**当日当场修正**：
两边是同一个因子，不能分开算。）

**四步与判据（先写死，不达就不进下一步）：**

| 步 | 做什么 | 判据 |
|---|---|---|
| 1 | BP 训 2 层 Elman RNN 做 §16.16 的任务 | 成功率 **≥ 90%** |
| 2 | 测谱半径 ρ 与实测 τ_eff | ρ ∈ **[0.95, 0.99]**；两者偏差 < 2 倍 |
| 3 | 转 SNN（rate coding，T = 20/50/100） | 掉 **< 10%**（对标 2016 的 4.4%）；`ε/(1−ρ)` 可预测损失 |
| 4 | population（N=2/4/8）→ 首尾相连 → 开结构可塑性 | **`probe_decay` > 100 步** + 4 cue 相似度 **< 0.5** |

**直接先例（已入库引用）：** arXiv **1601.04187**（2016，Elman RNN → SNN）。三段损失拆开看：
权重离散化（最大）/ **隐藏状态→4bit（不降反升，因为离散化阻止状态漂移）** / 脉冲映射 **−4.4%**。
且循环层**不能靠「把样例呈现更久」换精度**（前馈可以）——要靠 delay，受轴突资源限制。

**三条实现约束（缺一条静默失效）：** 独立存储 / 独立边 id / 对称性破缺源。
第三条容易被忽略——`structural_homeo` 的「按共激活迹加权」是**确定性**的，
只提供选择性、不提供破缺（§16.11 那个 0.996→0.405 是**不同 cue 之间**的差异，不是同一簇内部）。

**明确不做：** 训整个深度网络再转（误差界 ‖W‖^T）/ 先推临界再转（ρ>1）/ 同一份权重复制阵列 /
L2 归一化聚合 population（丢掉 rate 的幅度）/ 在本步引入新常数（ρ、T 都从 1/(1−ρ) 推，只有 N 是 [拍]）。

**顺手补上的三处（不补就是悬空）：** `agi.md` 状态表新增「阶段 0.5」一行，下一步表第 1 项换成它
（原「移植线已收官」在引言里已有，不丢）；`§11.1` 的前置说明加一段；`§13.2` 框架修正记录加一行。

## 0.17.1 — 2026-10-25

**收尾：两个代码缺陷 + 文档口径与矛盾段（不改本体、不改任何实验配置）。**

### 1. `store.DEFAULT` 路径算错一层（真缺陷——结果登记是断的）

原来套了三层 `dirname`：`src/store.py` → `src` → `agi` → `F:\`，于是
`run.py run` 会把结果写进 **`F:\data\results.jsonl`（数据盘根）**，而 `results` / `gaps` / `align`
读的也是那里。项目内的 `data/results.jsonl` 是旧版本写的 22 条（base×20 + ga_goal_A×2，
指纹 `b207f2abee0e` 已与当前 `1be7fc62adc6` 不符）。**框架存在的理由之一（「哪些组合跑过」）
从建立起就没生效。** 改成两层；旧登记移到 `data/results-pre-2026-10-24.jsonl`（保留，不删）。

### 2. `run.py check` 的显示 bug

`teach` / `cond` / `homeo` / `hebb` 四个流程没有「目标可达性」概念，
但 `_feasible_msg` 的兜底分支会把 `check_feasible()` 的**失败文案**打出来
（表现为「OK … 最多移动 48 < 差距 80 × 1.2（需要 96）」）。补四个分支写「不适用」。

### 3. 口径统一

- 「35 个配置」→ **71**（`run.py list` 为准）。共 **3 处**：`agi.md` ×2 + `src/README.md` ×1。
- 「11/11」这个数从任何清点都得不到（9 个 grow 脚本 + 3 个工具 = **12 项**），且与「3/3 工具」并存
  而 9+3=12。统一为明写「9 个 grow 脚本 + 3 个工具」。涉 `agi.md` / `README.md` / `src/README.md` / §16.26。
- 「七命令」→ **9 个子命令**（实际：list / show / check / run / results / gaps / align / scan / bench）；
  `src/README.md` 的「七个命令」表补了 `scan` / `bench` 两行。

### 4. 主文档与实验记录对齐（结论级）

- `agi.md` 状态表原写「阶段 1/2 **两种形态都学到**（v2 75.0%）」，而 §16.10 复核已判
  「75.0% 不成立（8 种子 25%、分布双峰；`grow_talk.py` 写数字后又改过形态 +285/−67 行）」
  → 改为「**只有 v1（65.8%）站得住**」。
- 「工作记忆」格原写「50/100/150 全部 25%（无学习）」→ 改为「≥50 时 8 种子**全部抢答**
  （`buck_n = 0`），不是答错」——两者必须分开引用（§16.19）。
- §16.19 末尾「抢答…得**结构上禁止**」与本节前面的「不要用结构上禁止」直接相反 → 删，改为
  「跨度这个量在现有形态下测不出来，要测它得先解决『何时说』」。
- `README.md` 里 v0.8.0 时代的「⚠️ 行为尚未与旧脚本对齐（discrete 36.2% vs 框架 6.9~8%）；
  对齐前不能用来复现历史结论」整段删除（对齐早已完成）。同时修 `src/README.md` 移植覆盖度里
  的拼接残留（「三个工具已子命令化」与「后三个应做成子命令」互斥、「剩下 8 个」过时）。

### 5. 不改但要点明：`diff_volumes.py` 的用途变了

它现在报 **37 块差异（−45 / +2308 行）**——全部是拆分之后**新增的内容**（§16 整章、§11.4.0、
§15.6 撤销记录等），不是丢失。脚本没有区分「新增」与「丢失」的能力，所以它已不能当「无损证明」用；
要恢复那个用途需改成**子序列匹配**（归档的每一行按序出现在重建里）。本次未改代码。

### 验证

`align_layers.py verify` **9/9 逐位一致**（改后重跑）；`check_docs.py` **PASS**（579 处引用 0 坏）；
`run.py check` **71/71 全过**且文案正确；`run.py results` 读新路径（空）、旧 22 条已归档。

## 0.17.0 — 2026-10-24

**三个工具脚本收口：`run.py scan` / `run.py bench` —— 移植线 11/11 收官。**

做法（按「不重复实现本体」原则分两类）：
  `scan [homeo|calib]` — **用** 框架的 `_run_homeo`（它们本来就是「跑 N 步只看 rate」）
  `bench` — **不用**（它测的就是实现形态：稠密 vs 稀疏、前向 vs 可塑）
网格定义在新文件 `src/scan.py`（`experiments.py` 声明机制实验并登记；这里只生成网格看趋势）。

复现读数：
  scan homeo  W_I=-1.0/D_IE=0.05 -> E_rate 0.421% / 689 活跃  [§16.11: 0.41% / 692]
  scan calib  w_E=0.50/ratio=5.0/T_REF=20 -> 1.89%           [§11.4.0: 1.99%，差 5% 为窗口口径]
              w_E=0.50/ratio=1.0/T_REF=50 -> 1.98%           [旧脚本预言「T_REF=50 -> 上限 2%」]
              w_E=0.50/ratio=1.0/T_REF=20 -> 4.65%           [「T_REF=20 -> 上限 5%」]
  bench       稠密/稀疏交叉点在 5% 附近（N=1000: 5% 持平、10% 稠密反超 2.5 倍）
              可塑性开销 +80%~+110%；GPU 跳过（本机 torch 2.11.0+cpu 无 cuda）

拓出两处骨架差异（各加开关，否则 calib 全落在「死亡」区）：
  TaskSpec.bg_all（背景给全体 vs 只给 n_in 之后）与 theta_mode="static"（calib5 无阈值适应）
  —— 与 grow_teach 的「没有阈值适应」是同一类陷阱：名字相近、本体看似相同，
     但差两个常开常关的机制。

收官账：9/11 脚本、201 项逐位一致、3/3 工具子命令、71 个实验声明。
`test/` 下已无「应当移植但未移植」的脚本（`probe_*` 是一次性诊断，约定不移植）。

文档：§16.26、agi.md、README.md、src/README.md（均已改为 11/11 收官）

## 0.16.0 — 2026-10-24

**两个「待查 / 未修」处理完：一个抄写错误 + 两个根因的定量回答。**

① **§16.6 的 frozen `a-o = 0.114` 是抄写错误。** 逐种子重跑（50000 步 × 8 种子）：
  closed `0.507 0.369 0.559` …、open `0.082 0.100 0.041` …（两组精确对应「前 3 个种子」，
  所以表头「最大种子」实为「前 3 个」）；frozen 逐种子是 `0.322 0.306 0.508 0.428 0.386 0.560 0.317 0.519`
  ——**0.114 不在任何一个种子里**（最小 0.306）。已就地标注更正。
  主结论不变（closed 0.2386 vs open 0.0520，4.6 倍），但要注意 **frozen 实为三者最高**（0.4183）
  ——意味着 a-o 受活动强度影响很大，只能拿 closed vs open（同规模、rate 接近）做对比。

② **根因①（A 是纯偏置）：修正后效应完全消失，直接证实了诊断。**
  新增 `Plasticity.hebb_centered`（False = 旧 `cn = c/mean(c)` 恒 ≥ 0；
  True = `tanh((c-mean)/mean)` 可正可负）。实测（grow_steps=30000）：
    旧 r=0.40 pulse：tail 34566 / 周期 420 / a_neg **0.000**（确认 A 恒正）
    中心化同一档：tail **0** / a_pos 0.155 a_neg **0.073**（对称）
    旧 r=0.05 osc：  tail 30121 / 周期 380 / a_neg 0.000
    中心化同一档：tail 17942 / 周期 **0**（余波，非自持振荡）
  -> 旧实现测到的持续活动 **全部来自那个偏置成分**；去掉偏置，效应就没了。
     §16.12 那句「来自 A 把网络推过分岔点、不是记住了什么」现在有了直接证据。

③ **根因②（网络压在相变点）：锁的是 rate，不是 g_eff。** 扫 w_ee_init 并直接测：
    0.15 -> K 26.8/30.9、g_eff 0.777/0.834、rate 0.618%/0.617%
    0.20 -> g_eff 0.928/0.974、rate 0.626%/0.648%
    0.25 -> g_eff 1.037/1.049、rate 0.640%/0.657%   （g_eff≈1.03 就是这一档）
    0.30 -> g_eff 1.103/1.115
    0.40 -> K 9.0/9.6、g_eff 1.202/1.242、rate 0.696%/0.704%
  w 变 2.7 倍时 g_eff 只变 1.57 倍，因为 **K 反向补偿**（入度 26.8 -> 9.0）；而 **rate 几乎不动**。
  -> 准确表述：稳态锁 rate，g_eff 被 K 补偿压在 0.78~1.22；「g_eff≈1」是副作用，不是死结。

④ 组合实验（亚临界 + 涨落，已跑）：`hb_sub_osc` 尾段放电 **0**、无周期——
  「不过临界时涨落能不能记住频率」本次实现下是**不能**。但 A 的幅度同时小了 3.9 倍
  （tanh 压缩），两个因素混在一起，**不能单独归因**；下一版需两个对照（除以 std 保幅度 / 提高 r）。

文档：§16.25（新增）、§16.6 就地更正、agi.md / README（71 个实验声明）

## 0.15.0 — 2026-10-24

**移植 `grow_hebb`（第 9 个脚本，最后一个主要脚本）：8/8 逐位一致；§16.12 五个数字全部逐字复现。**

框架新增第 8 个 flow `flow="hebb"`（结构冻结 + Hebbian 慢变量 A + 三段式）：
`Plasticity.struct_kind="hebb"` + `hebb_r` / `tau_syn` / `tau_c` / `a_max_rel`；
`TaskSpec.grow_steps` / `warm_steps` / `input_mode`（pulse|osc）/ `osc_steps` / `osc_period` /
`osc_amp` / `obs_steps` / `bin_size`；`ReadoutSpec.a_shuffle`（A 重排对照）。
实现上 `_run_hebb` 先调一次 `_run_homeo` 拿结构（复用已有实现），再重置状态跑三段。

对齐：grow_steps=3000 → 8/8；grow_steps=30000 → 8/8（10 个量 + bins/head 逐格）。

§16.12 复核（grow_steps=30000）：
  r=0.40 pulse        34566 / 420   [记录同]
  r=0.40 pulse A 重排 34077 / 420   [记录同]
  r=0.05 osc          30121 / 380   [记录同]
  r=0.05 osc  A 重排  30042 /  40   [记录同]
  r=0.02 osc -> r=0.40 osc  31194 / 34596  [记录同]

两个结论有框架侧支撑：打乱 A 效果不变（差 1.4%）、r 差 20 倍效果几乎一样（差 11%）。
新读数（这次把 r 扫开）：同样 pulse，r=0.05 完全归零、r=0.40 自持 3.4 万次
  -> 「A 有没有用」取决于 r 是否过了分岔点，不是「Hebbian 是否可行」。

未做：§16.12 的两个根因（A 是纯偏置 / 网络压在相变点）一行未改，只做了移植。

工具：align_layers.py hebb
文档：§16.24、agi.md（9/11）、README.md、src/README.md（八流程）、CHANGELOG 0.15.0

## 0.14.0 — 2026-10-24

**移植 `grow_func`（第 8 个脚本）：21 项 × 4 模式逐位一致；§16.8 完全复现。**

做法：它的动力学与 `grow_world` **完全一致**（原文头注自述），所以**不新写流程**、
也不复制本体——给 `_run_world` 加测量开关 `ReadoutSpec.func_measure`
（+ `pred_lr` / `oseg` / `perturb`）。测量全部包在 `if meas:` 里，不改 v/s/w、不消耗 RNG。
验证：同配置开/关测量的 `a_obs_corr` 逐位相同（`ga_world_frozen` 与 `fu_frozen` 均 0.4183 / max 0.5597）。

对齐：run 8/8（3000 步，closed / open / frozen / --div × 2 seed，14 标量 + 7 序列）。

§16.8 复核（50000 步 × 8 种子，逐段）：
  closed pred/base 1.010 1.002 1.006 1.002 1.004  [记录 1.005 / 1.002~1.011]
  closed ls/base   1.10 1.10 1.16 1.13 1.17        [记录 1.10~1.17]
  closed R²        0.0058 -> 0.0115                [记录同]
  open   pred/base 1.006 恒定，R² 0.0000 -> 0.0002 [记录同]
  frozen R²        0.0161 -> 0.0169                [记录同]
前史因果也逐位复现：seed 1/5/7 的 d = 1286 / 341 / 418，5/8 种子偏差为 0
（记录：3/8 发散、5/8 完全同步）。

⚠️ 发现 §16.6 一处数字对不上：frozen 的 a-o 相关记录 0.114（最大种子），
  当前代码 8 种子均值 **0.4183** / 最大 **0.5597**（均值都比它大 3.7 倍，最大值不可能更小）。
  已排除测量副作用与版本漂移（grow_world.py 只 1 个提交）→ 标为待查。
  closed 的 0.559 对得上；主结论「closed 明显 > open」仍成立（均值 0.2386 vs 0.0520）。

工具：align_layers.py func
文档：§16.23、agi.md（8/11）、README.md、src/README.md、CHANGELOG 0.14.0

## 0.13.0 — 2026-10-24

**移植 `grow_teach`（第 7 个脚本）：11 项 × 4 模式逐位一致；拓出旧实现两处死代码。**

框架新增第 7 个流程 `flow="teach"`（阶段 1/2 v1：持续速率编码 + 末窗 argmax）：
`NetSpec.init_kind="teach"` + `n_out_link`（输出直连**输入区** 60 条，权重 0.05~0.35；
随机边**不过滤** post）——与 talk/cond 相反；
`TaskSpec.trial_steps` + `read_win` + `in_hi`；`Plasticity.only_out_edges`（只更接口边）；
`NetSpec.theta_mode="static"`（θ 恒 = v_th）。

**拓出 ①：`grow_teach` 根本没有阈值适应**——`vth` 只在初始化时设一次、从不更新
（`D_THETA`/`TAU_ADAPT`/`TH_MIN`/`TH_MAX` 四个常数定义了但没用）。
我误按其它脚本加了 `fire_adapt`，rate 1.9%→1.5%、conf 全错。新增 `theta_mode="static"`。

**拓出 ②：`bias` 是死变量**——前向用**常数** 0.05，`bias` 只更新不读、也不返回。
所以 §16.16「bias 是学习的全部贡献」是 **grow_agent** 的结论（那里 bias 真的进前向），
两个脚本名字相近但机制不同，不能串。

对齐：construct 3/3（29747 条边）、run 8/8（600 trial × 4 模式 × 2 seed）。
完整规模（框架内，10000 trial × 8 种子）完全复现 §16.9：
  teach 25.8±2.7 -> 65.8±3.4 (+40.0) / rand_m 26.4->24.5 / no_teach 24.4->24.2 / frozen 25.3->26.2
  rate 0.264% / conf 2.84 vs 3.05 / E 15000（frozen 29764）——每个数都对得上

工具：align_layers.py teach
文档：§16.22、agi.md（7/11）、README.md、src/README.md（七流程）、CHANGELOG 0.13.0

## 0.12.0 — 2026-10-24

**移植 `grow_cond`（第 6 个脚本）：22 项 × 2 模式逐位一致；§16.14 两个结论全部复现。**

框架新增第 6 个流程 `flow="cond"`（阶段 1/2 v3：经典条件作用 + VI 课程）：
`TaskSpec.var_delay` + `d_mean_start/d_mean_end/d_cv/d_min/d_max` + `answer_win`（变长呈现、Gamma 采样保持期）、
`SignalSpec.source="reward_only"` + `punish`（**只奖励正确**，错/抢答/沉默给 0）、
`ReadoutSpec.early_terminate=False`（抢答不终止，只记录）。

接口直接复用 talk 的**修正版**（grow_cond 的 nfan 本来就是 `(n_in+n_q)*fanout`，无偏移）——construct 3/3。

对齐：construct 3/3、run 4/4（200 呈现）、4/4（1200 呈现原规模，11 个统计窗口）。

8 种子重测（24 任务 / 20 进程）：
  co_teach   11.9±1.3 -> 12.2±1.1，抢答 0.500，rate 1.66%   [§16.14: 11.9->12.2 / 50.0% / 1.66%]
  co_punish   4.8±1.4 ->  0.0±0.0，抢答 0.000，rate 0.04%   [§16.14: 4.8->0.0 / 0% / 0.04%]
  co_frozen  13.4±1.5 -> 12.7±0.5，抢答 0.500，rate 1.37%   [新跑]
每个种子的抢答率精确 0.50（8/8）——结构性结果，不是随机。
frozen 也抢答 0.500：抢答由接口结构决定、与学习无关（根因的又一侧证）。

工具：align_layers.py cond
文档：§16.21、agi.md（6/11）、README.md、src/README.md（六流程）、CHANGELOG 0.12.0

## 0.11.0 — 2026-10-24

**移植 `grow_homeo`（第 5 个脚本）：12/12 逐位一致；同时拓出两件大事。**

框架新增第 5 个流程 `flow="homeo"`（PLOS CB 2022 形态）：`init_kind="homeo"`（初始无 E-E）、
`use_std/tau_rec/u_std`（STD）、`tau_rate` + `Net.rate_ema`（逐神经元放电率）、
`Plasticity.struct_kind="homeo"` + `r_target/tol/p_del/p_new`（按率偏差双向调）、
`TaskSpec.n_cue/enc_steps/enc_gap/bg_rate`（周期 cue）、`theta_out_adapt=False`（读出不当特殊神经元）。

对齐：construct 3/3（45356 条边，**E-E = 0**）、500 步纯模拟 7 个状态量 maxdiff=0、
run 2/2（6000 步 120 行 hist）+ 2/2（40000 步 800 行 hist）、probe 2/2（n_ee + 6 sims + 4 totals）。

**拓出 ①：旧 `grow_homeo` 每个 chunk 把网络状态清空**——`grow()` 调 `simulate()` **从不传 `start=`**，
每 50 步把 v/s/ref/θ/x_rec 清回零，只保留 rate_ema 与结构。与「一条永不重置的时间轴」直接矛盾，
也把 STD 与阈值适应这两个短时机制的短时记忆反复抹掉。加 `Plasticity.reset_state_per_chunk`：
`True` = 旧行为（`ho_*`，可复现）；`False` = 状态连续（设计要的，待跑）。

**拓出 ②：§16.11 的「23000 条边」不成立**——当前代码 40000 步只有 **13082 / 13726** 条（与 §16.12 重跑的 13156 一致），
率 0.676% / 0.685%（已在目标区间内，「率没到目标区」那条已知问题不再成立）；
而 **probe 那组逐位复现**（相似度 0.405 / 0.801，边数 13756 / 14095，总放电 205/148/162/162）。

文档：`docs/experiments.md` §16.20、`agi.md`（5/11）、`README.md`、`src/README.md`（五流程）。

## 0.10.1 — 2026-10-24

**两处口径问题处理（§16.19）：接口权重偏移加开关、两个时刻拆成两个参数。**

① `NetSpec.talk_legacy_offset`（默认 `False` = 修正）：旧实现把 `nfan` 算成 `n_in×fanout`，
而扇出实际插了 `(n_in+n_q)×fanout` 条 → `uniform(0.15~0.60)` 整体后移、从未落到接口边上。
实测：`ta_*`（`True`）接口权重 **0.500 恒定**；`tk_*`（`False`）**0.151~0.599 / mean 0.374 / std 0.135**。
两组并存（边数都是 31848），`align_layers.py talk` 始终跑 `ta_*`，对齐仍 4/4。

② `TaskSpec.delay` → `query_at`（何时提问），与 `answer_from`（何时允许回答）彻底分开；
新增派生量 `hold_steps` / `early_steps` / `answer_before_query`（不进指纹）；
`validate` 加 `query_at >= burst`。

**拆开后暴露的结构矛盾**（`tk_teach`，800 呈现 × 3 seeds）：
`answer_from = query_at` 并不能消除抢答（抢答窗仍有 `hold_steps` 长）→ `q ≥ 50` 三种子全部抢答；
`q = 20`（= `burst`）无抢答窗但**不跨保持期**。所以要真正扫跨度，必须**结构上禁止抢答**
（§16.14 的结论）——已记为下一轮入口。附带新读数：**抢答把网络活动压低 4 倍**（1.6% → 0.4%）。

修正接口权重本身没有明显改善（`q=20` 时 acc 仍 0.33~0.5、三种子分散）——
瓶颈在输出接口的可表达性，不在那几个权重值（与 §16.13 同向）。

## 0.10.0 — 2026-10-24

**移植 `grow_talk`（第 4 个脚本）：4 modes × 3 seeds × 19 项，全部逐位一致。**

框架新增第 4 个流程 `flow="talk"`（三段式时间轴 + 事件发射 + 教师 m）：
`NetSpec.init_kind="talk"` / `side_inh_edges` / `theta_mode="fire_adapt"`、
`TaskSpec` 的 talk 时间轴字段、`SignalSpec.source="teacher_word"|"constant"`、
`step(..., add_bias=False)`。三个旧流程一行未动，回归 20/20 仍全过。

两处口径发现（详见 `docs/experiments.md` §16.19，均待拍板）：
① 接口权重的 `uniform(0.15~0.60)` 因 `nfan` 少算 500 条而从未落到接口边上（实测全为 `w_e=0.5`）；
② `--delay` 只改回答窗起点、不改提问时刻，所以 §16.10 的 75% 出自 `answer_from=20`（回答窗紧接刺激末尾）。

工具：`python scripts/align_layers.py talk <seed> <n_present> <nproc>`。
文档：`agi.md` 现状/下一步、`README.md`、`src/README.md`（四流程 + 覆盖度）、§16.19。

## 0.9.1 — 2026-10-24

**包根从 `src/agi/` 改为 `src/`**（`src/` 自身即包；`src/__init__.py` 用相对导入）。

起因：`src/agi/` 下的 8 个文件被移到 `src/`（纯移动，blob 逐字节相同），但消费方仍按包名 `agi` 导入
→ `test/run.py` / `scripts/align_layers.py` 双双 `ModuleNotFoundError: No module named 'agi'`。

修法（选 B——保留 `src/` 作为包根）：

- `test/run.py`：`sys.path.insert(0, ROOT/src)` → `ROOT`；`from agi` → `from src`（2 处）
- `scripts/align_layers.py`：同上（`sys.path` 1 处 + `from agi` 24 处）
- 文档：`agi.md` / `README.md` / `src/README.md` / `docs/experiments.md` / 本文件共 15 处路径同步；
  `agi.md` 目录树去掉 `agi\` 一层，配置数 15 → 35

验收（行为不变）：construct 3/3、forward 3/3、`verify` 9/9、`goal` 6/6、`world` 5/5（20/20 项逐位）。
`test/run.py list` 正常（35 个实验）、`check` 全过。

## 0.9.0 — 2026-10-24

**移植旧脚本进框架（判据 = 行为一致）：3 个脚本 / 20 项，全部逐位一致。**

起因（用户）：「`F:\agi\test` 这里面的一堆你是否全部都移植过来了？」——核对结果：
**只对齐了 1 个 mode**（`grow_agent` 的 `discrete`），而且严格说是「给框架加开关让它能复现」，不是移植。

### 结果

| 脚本 | 行数 | mode | 结果 | 判据 |
|---|---|---|---|---|
| `grow_agent.py` | 710 | 13（4 别名）| **9/9** | 动作序列逐项（拦 `state.txt` 写入）|
| `grow_goal.py` | 403 | 6 | **6/6** | 16 字段逐位 |
| `grow_world.py` | 369 | 5 | **5/5** | 19 字段逐位 |

全套 28 秒。工具 `scripts/align_layers.py`（九层：construct / forward / run / seq / noop / modes / contrib / verify / goal / world）。

### 四层对齐法

construct（初始结构 + RNG 尾状态，3/3 逐位）→ forward（250 步逐位，3/3）→ run（编排差异量化）→ seq（动作序列逐项）。
**前两层先过是关键**——本体不等价时，后面的差异都会被它放大成噪声，无法归因。

`forward` 层的被测对象是**从 `grow_agent.py` 原文抽取**的 `net_step`（只换一行 `nonlocal`→`global`），不手抄。

### grow_agent 的九处差异与边际贡献（3 seeds × 200 ep）

| # | 差异 | Δ |
|---|---|---|
| 1 | 动作集（±1 vs ±1,±10） | **−29.3 pp** |
| 2 | ep0 是否更新拓扑（旧不更新） | **−14.0 pp** |
| 3 | `win_i` 跨 ep 是否重置（旧不重置） | **−10.0 pp** |
| 4 | 沉默时是否更新权重（旧更新） | **−5.2 pp** |
| 5 | `u_buf` 行数（16384 vs 65536） | −4.7 pp |
| 6-9 | 拓扑门槛 / tie_break / bridge / steady_gate | 0 pp（但有交互，见下）|

**两个交互：** bridge 与 topo_gate 耦合（`bridge>0` 让 `m_ep` 每 ep 为正 → “只在成功时更新拓扑”失效）；
**`u_buf_rows` 值 4.7 pp 但无任何机制含义**——这是系统的混沌噪声量级，**3 seed 的差异小于 5 pp 不能当机制结论**。

### 三个脚本的可塑性规则真的不同

| 脚本 | 归一化 | BCM | 更新方向 |
|---|---|---|---|
| `grow_agent` | `e=el·m` 后归一（m 被约掉）| 有 | 对称 |
| `grow_goal` | `el` 先归一再乘 m | 有 | 对称 |
| `grow_world` | `el` 先归一再乘 m | **无** | **非对称** |

所以 `core.py` 现在是三个原子操作（`apply_weight(norm=)` / `apply_weight_asym`），不是一套。

### 一个新发现：§16.15 的四个对照组是同一配置

`base` / `no_gate` / `no_bridge` / `no_isolation` 实测**逐位相同**（都只学 bias）——
开关根本没接到更新逻辑上。§16.15 据此写的两个「排除」无效。这是第四次「对照组自己错了」。

### 框架缺陷（4 个，已修）

1. `noop` 分支返回 `m_glob = −base`（非零）——「什么都不做」也在削弱全部边
2. `win_i` 在 ep 开头被重置（单独值 10 pp）
3. `apply_weight` 的归一化位置（两个旧脚本不同）
4. `Network.__init__` 硬编 `post >= N_IN`（`grow_world` 没有 → E 29501 vs 26594）

### 文档

`docs/experiments.md` §16.18（完整记录）/ `agi.md`（现状表 + 下一步表重写）/ `src/README.md`
（已知缺陷 → 移植覆盖度 + 三个流程表）/ `CHANGELOG`。中间台账 `docs/_porting-progress.md` 已并入 §16.18 并删除。

### 下一步

继续移植剩下 8 个脚本：`grow_talk` / `grow_cond` / `grow_func` / `grow_homeo` / `grow_teach` / `grow_hebb`
+ `bench` / `calib` / `scan` 子命令。`probe_*.py` 不移植（一次性诊断）；`baseline_linear.py` 不依赖 `Network`，不是移植对象。

## 0.8.0 — 2026-10-24

**建立统一框架 `src/`，替代 21 个各实现一遍本体的手写脚本。**

起因（用户）：「写一个统一的框架，这样才能真正统计做什么，不做什么，结果是什么。
test 目录下现在全是你手写的一堆东西，没有任何结构」。

这个判断被当天的事实完全支撑——同一天里我连续撞上**三个「对照组自己错了」**：
① 任务不可完成（6 个动作 vs 差距 40）；② `frozen` 名不副实（bias 还在学）；
③ 没有 `random` 基线。三个都不在「机制」那一层，而在「实验怎么组织」那一层。

**结构：** `config.py`（声明，无隐式默认）/ `core.py`（本体，唯一实现）/ `env.py`（本机真文件）/
`signal.py`（m 的来源与形态）/ `runner.py` / `store.py`（结果登记）/ `experiments.py`（唯一声明处，15 个配置）。
入口 `test/run.py` 七命令：`list / show / check / run / results / gaps / align`。

**三个「不能再犯」对应的机制：**
- 任务不可完成 -> `check_feasible()` + `run.py check` 硬拦（**实跑已拦下 2 个坏配置**）
- `frozen` 名不副实 -> `Plasticity` 三层独立开关 + `gaps` 自动列差异字段
- 各实现一遍本体 -> `core.py` 唯一实现；实验只能在 `experiments.py` 加 Config

**⚠️ 已知缺陷（已写进 `src/README.md`）：行为尚未与旧脚本对齐。**
旧 `grow_agent` 的 discrete 组 36.2%，框架 `base` 只有 6.9~8.0%，差 5 倍，差异未定位。
试过一次对齐（沉默时也更新权重），结果更差（5.0%），已回滚。
**所以对齐之前，框架不能用来自信复现任何历史结论**；它当前的价值是：结构、前置检查、对照表、登记。

**文档：** `experiments.md` §16.17（框架建立）；`agi.md` 当前状态表 / 下一步 / 目录全更新；
`README.md` 运行节改为「一律走框架」；`src/README.md`（为什么这么设计 + 已知缺陷）。

**下一步三件：** 逐模块对齐 / 把旧配置全抄进来复现 / 对齐后归档旧脚本。

## 0.7.0 — 2026-10-24

**找到一个覆盖全部历史结论的参数错误：任务在数学上不可完成。修后脉冲网络首次超过随机（20.6% → 36.2%）。**

- **错误：** `T_EP=120 / T_ACT=20` → 只有 **6 个动作**，而目标差距是 30~40 → **永远到不了**。
  `progress` 恆在 0.6~0.75 就是铁证，而我把它当成了「学得不够」。
- **怎么发现：** 连续 5 轮补丁（first-spike / 不动选项 / 偏置 / 立即反馈 / 沉默信号）
  每轮修一个真 bug、`basis` 始终 0.48~0.50 → 停下求机制，先做基线。
- **新装置 `test/baseline_linear.py`：** 把网络全拿掉，只学 2 维线性读出。三档 + 修正后：
  **random 20.9% / linear 99.8%（8 种子全部）/ greedy 100%**。
  `linear` 的 W 里 **±10 恒为 0**——它自己放弃了这两个动作（会走过头）。
- **修任务参数：** `T_EP=240 / T_ACT=5` → 47 个动作 × 1 = 47 ≥ 差距 40（17.5% 余量）。
  （中间试 `T_EP=200` → 39 个动作，`basis=1.000` 但成功率只有 25%——**余量必须 > 0**。）
- **修正后的脉冲网络：**

| 组 | 全程 | 相对 none | basis |
|---|---|---|---|
| **discrete_none**（什么都不学） | **5.9%** | — | 0.509 |
| random（无网络） | 20.6% | +14.7 | 0.535 |
| discrete（bias+权重+拓扑） | 36.2% | +30.3 | 0.598 |
| **discrete_bias**（只学 bias） | **42.0%** | **+36.1** | 0.604 |
| linear（上界） | 99.8% | — | 1.000 |

- **一个被术语掩盖的错误（已修）：** `discrete_frozen` 只关了权重+拓扑，**bias 还在学** →
  它实际是「只学 bias」，而真正的「什么都不学」根本不存在。后果：「frozen 42% > discrete 36%」
  曾被读成「不学更好」——**实际是「只学管用的那一层更好」**，差了一个完全相反的结论。
  修后（三层独立控制）才看清：**bias +36.1pp，权重/拓扑 −5.8pp**。
- **`none` 比 `random` 还差 3.5 倍（5.9% vs 20.6%）**：偏置恒 0 时输出基本不说话（放电占比 0.094），
  而「不放电 = 不动」→ **不学 = 学会沉默**。没有 `random` 基线时，这 5.9% 会被误读成「网络废了」。

**结论：bias 是学习的全部贡献；权重/拓扑是负贡献**（全局 `m` 作用在 15000 条边上，噪声远大于信号）
→ 下一步是 **per-neuron `m`**（TESS，IJCNN 2025：完全局部规则 ≈ BPTT，只差 1.4 个点），
而不是继续调全局 `m` 的幅度。

**写进准则的教训：** 实验前先算「物理上最多能做到多少」（本例：动作数 × 步长 vs 目标差距），
再确认它 ≥ 目标；先做 random 基线，再改机制。

**新增脚本：** `test/baseline_linear.py`；`grow_agent.py` 加 `random` 对照 + 任务参数修正。

## 0.6.0 — 2026-10-24

**12 条偏离全部处理（`test/grow_agent.py`）：环境换回本机真实文件，隔离从 0 补上。结果仍为阴性，但排除了「机制对齐」这个假设。**

起因：用户连续三次追问「上次会话提到的处理干净了没」。核对发现 12 条里只真正做了 1 条。

**逐条落地：**
- 门控三个：`m_gate(admit, correct, consistent) = admit × (correct × consistent)`
- **环境 = 本机真实文件**（`data/env/<mode>_<seed>/state.txt`）：IO 成功 **1.000**、1798 次真实读写
- **隔离 = 只写入本 episode 活跃过的两端**（原来全局 m = 无差别覆盖）
- **删掉 `T_S`**（每 20 步）——结构更新由 episode 计数触发（长期记忆只有次数）
- 过程四度量全实现；episode 间插 200 步无关输入（逼退隐状态，迫使依赖连接）；`--plast=w/topo/both` 三组

**五个实现错误（三个是同一个错的第二次）：**
① `t_glob` 从未递增 → 输入是固定模式 → rate 0.00%；
② 桥接判定用 `ep_detour > −1.0` 而 `detour` 未成功时是 nan → **桥接从未生效**；
③ **`m` 是标量**（§16.9 / §16.10 同一个错）→ 所有边同等更新；
④ **迹 τ=20 而 episode 120**（§16.10 同一个错）→ 奖励到达时已衰减到 0.007；
⑤ **输出用 `T_REF=20`**（§16.10 缺陷 6）→ 窗口内期望 0.3 次放电 → argmax 是噪声。

**结果（150 ep × 8 种子）：** base 4.8% / frozen 5.3% / no_gate（m≡1）4.7%，`依据密度` 均≈ 0.47（随机）。
→ **机制对齐不是瓶颈**；m 的稀疏与隔离都不是（对照排除）。剩下两个候选：**接口拓扑与任务的匹配**
（`grow_talk` 的 75% 靠拓扑偏置 = 把答案写进结构）与**样本量**（每任务一次更新 = 150 次，`grow_talk` 是 800 次）。

**文档：** `experiments.md` §16.15；`CONSTANTS.md` 第 4/6 节（12 条核对表全改）；`agi.md` 下一步重排。

## 0.5.1 — 2026-10-24

**`grow_goal` v2：把 4 个无用机制从代码里删掉 + 补上 `design.md` §7.3 漏掉的一项。结果仍为阴性，但定位换了。**

起因：用户追问「参数和机制处理有没有做彻底」——v1 只把「预测器 / 能动性 / 距离桥接 / 全局随机边」
记了账，代码里一行未动。

- **删：** 预测器（2×2 线性）、能动性 `corr(a,Δx)`、距离桥接、全局随机边、
  以及 `m` 里那个无依据的 `0.2` 基底。机制 6 → 3。本地参数 37 → 14。
- **补：** `Δw = η · m · trace[pre] · (trace[post] − θ)`——v1 的实现是
  `trace[pre] · trace[post]`（恒 ≥ 0，**只增不删**），漏了 BCM 滑动阈值项。
- **两个实现错误**（都是「稳定失败先查实现」拓出来的）：
  ① 消重复时漏传 `P_GLOBAL`/`T_GLOBAL` → `NameError`；
  ② **BCM 的 `theta` 算错了对象**——先做成 `s` 的慢平均（均值 0.006），
     而 `trace` 稳态约 0.1 → `trace − theta` 几乎恒正，**BCM 项等于没起作用**；
     改成 `trace` 的慢平均后均值 0.107，双向才生效。
- **结果：** A 组 11.0% → 11.0%（+0.0），`A_frozen` 8.0% → 13.3%，`align` −0.309，探针 0.733。
  第 3 步 `T_seq` 与 `T_fresh` 平局（均 14.4%）。
- **新事实（本轮最重要）：`m` 的合成值只有 0.015**——价值只在成功窗口为 1，成功率 ~10%
  → **m 非零时间占比约 2%**。所以就算机制删干净、公式写对，**学习信号本身几乎为零**。
  → 瓶颈不在「机制太多」，在两个：**接口**（探针 0.733 vs align −0.31）+ **m 太稀疏**
  （后者要 `design.md` §14.6 的桥接刺激，本实现没做）。

**文档：** `experiments.md` §16.13 新增 v2 小节；`test/CONSTANTS.md` 第 4/5 节改为
「已删的机制」（不再只是记账）；`agi.md` 下一步前两项改为「换接口」+「桥接刺激」。

## 0.5.0 — 2026-10-24

**闭环三步（`test/grow_goal.py`）：全部阴性，但根因被钉死——不是学不到，是接口接不上。**

起因是场次四的判定：`m` / 压力 / 隔离三个量全为 0。本场补前两个，按 `design.md` §3.4 的顺序分两步接
（先 C 预测误差，再 A 任务成败），然后测「第二次快多少」。

- **形态**：世界 = 位置 + 目标 + 扰动（有成败）；动作 = 4 个离散（两个输出的符号对，每 20 步一次）；
  `m = 稳态门 × (0.2 + 0.8 × 能动性 × 价值)`；能动性 = `corr(a, Δx)`（**不是动作方差**）。
- **步 1（C）不可判定**：`pred 比` 在**所有组都降**，包括完全不学的 `frozen`（−0.065）——下降来自 2×2 线性预测器自己在线学。
- **步 2（A）全阴性**：四组成功率 8~13%，无一提升；`align`（动作朝目标）**全部为负**（−0.31 ~ −0.45）。
- **定位**：把目标**固定**也学不会（8.7% → 6.2%）→ 不是泛化问题。
- **探针（关键）**：线性探针从 1000 维状态读 `(g−x)`，**符号准确率 73.5%**（0.5 = 无信息），而 `align` 是 −0.44
  → **信息在状态里，输出接口无法表达它**。
- **机制**：输入编码让 `r_out ≈ f(x)`，于是 `a ≈ sign(x)`（微分）；任务要 `sign(g−x)`（比例），
  需「g 通道 → 抑制神经元 → 输出」两跳通路，随机命中率约 5e-5。
- **步 3（T）**：`seq` 的第二次（11.7%）比 `fresh` 的第一次（15.3%）更差 → 无迁移。

**`grow_cond.py` v3（阶段 1/2，此前 0 处文档引用）跑通：形态不成立。**

- 不惩罚：**抢答率精确 50.0%**（一半呈现抢答、一半回答——`n_tot` 口径 + 阈值适应把回答期压住），
  正确率 11.9% ≈ 25% × 0.5。
- `--punish`：抢答压到 0%，但**网络死**（rate 0.04%、正确率 0%、σ=0.502）——v2 教训的复现。
- 需要第三条路：**结构上禁止抢答**（不是靠惩罚教它别说）。

**文档：** `experiments.md` 新增 §16.13（闭环三步 + 探针）/ §16.14（`grow_cond`）；
`agi.md` 状态表与下一步整表重排（第 1 项从「补闭环」改为「换输出接口」）。

**新增脚本：** `test/grow_goal.py`（mode 前缀：C_* / A_* / A_fixed / A_probe / T_*）。

## 0.4.0 — 2026-10-24

**阶段 1/2（教它说话）：正确率 25% → 65.8%。

起因是两句纠正：「你这奖励信号根本没给啊」+「我之前说过，分阶段，先教说话、思考，再让它去自己探索」。
合起来是一个路线错误：§16.6 / §16.8 做的是**阶段 3**（无任务、无教师、自反馈），而阶段 1/2 一步没做——
在没给学习信号的系统上测「有没有学到」，否定是必然的（§16.8 已加限定）。

- **形态：**4 个词 = 4 个输出神经元（one-hot）+ 侧抑制；教师信号按神经元分配（该说没说 +1 / 不该说却说了 −1 / 已对 0）；
  只更新接口边，淘汰时接口边受保护。
- **结果（8 种子 × 1 万 trial）：**

| 组 | 早期 | 晚期 | 提升 |
|---|---|---|---|
| **teach** | 25.8% | **65.8%** | **+40.0 pp** |
| rand_m | 26.4% | 24.5% | −1.8 |
| no_teach | 24.4% | 24.2% | −0.2 |
| frozen | 25.3% | 26.2% | +0.9 |

- **六个实现缺陷**（每个都把正确率钉在 25%，都有诊断数据）：输入率过高（rate 冲 89%）/ `m_wrong=−1` 全局削弱（入度崩到 5）/ `m` 是单一标量 / 自适应阈值（永远均匀分布）/ 2-bit 编码（只 +3 pp）/ 输出不应期 20（最大放电率 5%）。
- **转折点是诊断脚本而不是又一轮猜**：`test/probe_out.py` 一行输出（`spread=0.33 < 0.5` + `cnt 恒为 0.9`）就把问题钉死。**教训：怀疑「学不到」之前，先量「读得出吗」。**
- **下一步重排**：阶段 2（挤占 / 知道自己不会）→ 阶段 3（把 `m` 换成自反馈）→ 阶段 B。

**文档：** `experiments.md` 新增 §16.9（含六缺陷表与两个未解释观察）；§16.8 加「结论 trivial」限定；§16.7 与 `agi.md` / README 状态表与下一步全重排。

**新增脚本：** `test/grow_teach.py`（阶段 1/2）/ `test/probe_out.py`（读出能力诊断）。

## 0.3.3 — 2026-10-24

**功能测量首轮（`test/grow_func.py`，动力学一行未改）：否定。**

- 三项测量：① 预测误差（读出层 `s[t] → o[t+1]`，前半段在线学、后半段冻结，**零模型 = 猜不变**）；② 动作增益（`a[t-1]` 解释 `o[t]-o[t-1]` 的方差）；③ 前史因果（初始膜电位加 1e-3）。另加两项诊断：因果方向（`a[t]` vs `o[t+k]` 互相关）+ **离线最优读出**（正规方程，区分「没信息」与「在线没学好」）。
- **结果：`pred/base` 在所有组 >1（1.005~1.013），且离线最优更差（1.03~1.25）且随段上升** → 已排除「读出层没学好」，**状态里没有可线性读出的「下一步」**。无任何组出现下降趋势。
- **动作增益**：closed 0.0058→0.0115（上升），但 **frozen 更高（0.0165）且恒定** → 不能归因为「学到」。
- **前史因果**：3/8 种子持续发散（seed 1 偏差涨到 1286）、5/8 完全同步 → 只排除「输出仅由当前输入决定」，不等于学到。
- **诊断 A（新发现）**：闭环因果是双向的——正延迟侧（a 领先 o）0.4265 > 负侧 0.3395，但两侧都高 → **真正「a → o」的成分只有 ~0.09**；这解释了动作增益 R² 只有 1%（动作被外源周期淹没）。
- **结论**：三项中两项否定、一项仅作排除。三个层次：状态无可线性读出的下一步（最硬）/ 动作影响太弱 / 没有下降趋势。
- **下一步已重排**（§16.7 / `agi.md`）：先换预测目标（多步 / 累积 / 表征）→ 再加强动作影响（`K_PHASE`）→ 补测四条判活。

## 0.3.2 — 2026-10-24

**工具修复：`scripts/check_draft.py` 跑不了三卷（硬编码旧路径）。**

- 根因：`P = r"E:\pando\workspace\design-memory-learning-2026-10-22.md"` 硬编码，**不接受命令行参数**；而 README 与 TOOLS 都写 `python scripts/check_draft.py <path>`，实测直接 `FileNotFoundError`。后果：它的独有检查（表格列数 / 待定项编号 / 超长行 / 行尾）在三卷上根本跑不了。
- 修法四件：① 接受参数，第一个是目标卷、其余作为交叉引用底簿（章节号全项目唯一，否则「引用指向另一卷」会被误报成悬空）；② 悬空引用分两类输出（本卷真缺 = MISS / 其它卷有 = 正常）；③ H2 连续性用底簿补齐（分卷后单卷编号必然不连续，原来会报错）；④ 空标题不再把「章下直接进小节」误报。
- 另新增：行尾统计（CRLF / 裸 LF / 裸 CR），原来 docstring 写了「行尾」但没有实现。
- **负向验证**（装置必须能报错）：造的坏样本（表格少一列 / H3 重复编号 / 悬空 §99.7 / mojibake / 空标题）**五项全部报出**。样本：`workspace/_probe_agi/neg-check.md`。
- 三卷实跑：design / experiments / reference 全绿；**待定项统计 99 条 / 17 组**（A3 B7 C4 E5 F6 G4 H7 I6 J3 K6 M8 N7 O6 P3 Q8 R8 S8）——与文档自述完全对上。

**README：** 校验段改正用法（原三行写的参数以前跑不了），补上 `check_docs.py` 与 `diff_volumes.py`。

## 0.3.1 — 2026-10-24

**文档订正（完整通读后的八处）。无新实验。**

- **§11.4 阶段 A 的生长规则删去「闲置衰减」**——两次实测已把它否掉（1:221 / 1:141，§16.6 缺陷 2），实现里也已关闭；规则由四条变三条，演化参数由「强化率 / 衰减率 / 预算 / p_new」改为「强化率 / 迹衰减 / 预算 / p_new」；「共激活强化」的写法改为资格迹（瞬时共激活只覆盖 0.45% 的边，§16.6 缺陷 4）。连带改「与上一版的区别」表、「演化什么」表、「初始结构」段。
- **§11.4.0「已知失败模式」**不再引用已作废的「三条根因推断」（§16.3），改为指向 §16.6 的五个实现缺陷，并加一句「失败时先查实现，不要先解释机制」。
- **§16.6 结论 1 措辞收窄**：0.51 vs 0.10 证明的是「动作进入观测通道」，不是「感知到自己造成的后果」（后者要求能预测自己动作的后果）；补记 frozen 组 rate 最高（2.09）这个未讨论的对照细节。
- **§16.7 第 2 项（功能判据）重写**：新增正向判据（预测误差下降 / 能动性与动作有效性上升），原「同输入不同前史」降为**排除性检验**——它任何带状态的系统都满足，不满足 §13.1 第 9 条准则。`agi.md` 同步。
- **§16.7 第 5 项（结构更新周期）改理由**：原「时间尺度不对齐」推断已被 §16.6 取代，衰减关闭后 `T_S` 只作用于强化与淘汰；优先级下调到功能判据之后。
- **新增 §16.7 第 7 项：搭阶段 A 的桥**（生长规则参数化 + 种群评估循环）——§11.4 与 §16.6 之间原本没有过渡步骤（一个是种群 + 演化，一个是单个体 + 固定参数）。`agi.md` 同步。
- **§10.10 S1 补记**：当前实现已收敛到「一套规则 + 一个预算」（衰减项已删），**但没做对照**，所以「一套够不够」仍未回答。
- **分卷残留两处**：`design.md` §14 的位置说明（原指「在 `experiments.md` §13 之后」）改正；`agi.md` 对 §15.6 的引用补文件名。

**决策标注：** `decisions/agi项目.md` 2026-10-24「阶段 A 的初始结构不进基因」条内，标注「衰减率」这一参数已于同日被下一条撤销。

## 0.3.0 — 2026-10-24

**闭环实验：输出接回世界（`test/grow_world.py`）。**

- 输出 = **回路里的两个普通神经元**（index 500/501），不是外挂读出层；放电率解码成动作，动作推进世界，世界状态回到输入。
- 五组对照（closed / open / randact / noise_in / frozen），5 万步 × 8 种子。
- 结果：动作与观测相关 **0.51（closed） vs 0.10（open）**；rate 1.55±0.44 vs 1.88±0.11。**闭环建成，但没有指标显示「学」发生了。**
- **修正五个实现缺陷**（每个都有数据）：假「闲置衰减」1:221 / 衰减时间尺度错 1:141 / 世界发散 / 强化只覆盖 0.45% 的边 / 抑制边沙溢 73%。
- **连带修正上一版的结论**：`grow_v2` 的 15 版 rate 0.08% 不是「结构不能自生长」，是实现缺陷。同参数修后 rate = 1.55%。

**文档：** `experiments.md` 新增 §16.6（本次全部数据与五缺陷），原「下一步」改为 §16.7 并重排；`agi.md` 状态表更新（两道坎都过 + 新增「闭环」与「功能未测」两行）；`README.md` 状态与运行段同步。

## 0.2.0 — 2026-10-24

**文档形态：草案退役，拆为三卷。**

- `docs/design-memory-learning-2026-10-22.md`（2671 行）→ `docs/design.md` + `docs/experiments.md` + `docs/reference.md`
- 拆分方式：按章逐行切片，不重写；章节编号（§0–§15）保持不变；跨卷引用加文件名前缀（147 处）
- 校验：重建后与原文件逐行比对，全文一致（唯一差异 = 新增的第八条修正记录）
- 原草案移入 `docs/archived/`，不再维护

**补上四处缺口：**

1. `experiments.md` §11.4.0（新增）——稳态的实现与标定。原草案把它当默认成立，实测它是第一道坎
2. `experiments.md` §11.4 阶段 A 重写（第五版）——演化对象从「结构参数」改为「生长规则」；个体生命期内自己加边 / 减边；新增「首要观测：结构有没有收敛到稳定形状」
3. `reference.md` §15.6——「阶段 A 降为复用 ELSM」的判断撤回（结构冻结的那些工作测不到「结构能不能自己形成」）
4. `design.md` §5.4——可塑性比从「整体降比例」改为**区室化**（Cell Reports 2024 + SORN）

**新增：** `experiments.md` §16 实验记录——模拟器成本实测 / 动力学标定 / 结构自生长 15 版的结果与四个机制性发现 / 「这不是 SA」的认识修正。此前这些只存在于 Pando 的 diary。

**修正：** 主文档原来写「核验脚本仍留在 `E:\pando\workspace\_probe_agi\`」——实际早已入库到项目的 `scripts/`，本次改正。

## 0.1.0 — 2026-10-23

- 项目建立（`F:\agi`）
- 设计草案迁入：`docs/design-memory-learning-2026-10-22.md`（自 `E:\pando\workspace\`，2672 行 / 203,592 字节，内容未改）
- 主文档 / README / 本文件建立

**当时状态：** 设计阶段，无代码。唯一第一优先 = 阶段 B；开工前置 = 模拟器成本实测。
