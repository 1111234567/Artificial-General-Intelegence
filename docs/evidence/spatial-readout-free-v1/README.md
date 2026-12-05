# 空间高斯蓝图探索与无读出统一空间组织证据（`spatial-readout-free-v1`）

> 本证据包完整汇总 `2026-12-03` 在 **RTX 4060 Ti（纯 FP32 `allow_tf32=False`、`0` 非有限值、`ZERO_BANNED_HITS`）** 上推进的两个因果递进阶段实测结果：
> - **Part I（[spatial_local_probe_20seed.json](spatial_local_probe_20seed.json)）**：Route-B 2D 圆柱空间坐标 + 高斯核发育蓝图 + 局部竞争疲劳 + **全融合 L2 常驻核（提速 ~6.4×）**；意外通过 `SpatialB_FrozenInternal` 与 `omit_sensory` 揭露出“**独立特权读出层 `W_MI` 充当偷懒拐杖**”及“**`mirror_a/b` 2/4 动作盲排除上限**”两大隐患；
> - **Part II（[readout_free_probe_20seed.json](readout_free_probe_20seed.json)）**：**彻底砍掉 `W_MI` 特权读出层**，构建统一 `N_tot = 60 I + 4 M` 无读出空间组织（`u_rms_pos` 稀疏竞争 + 逐边 RMS 自校准），在修复为严格 4 动作平衡的 **`mirror_s / mirror_s_long / mirror_b4`** 上取得多项核心突破与清晰边界结论。
>
> - **理论公式与架构定位**见 [设计主文档 `docs/design.md`](../../design.md)；**全量缩写/符号/变量字典**见 [graph-parameter-terms.md](../../graph-parameter-terms.md)；
> - **代码模块**：[spatial_local_kernel.py](../../../experiments/genomic_agent/spatial_local_kernel.py)、[spatial_local_probe.py](../../../experiments/genomic_agent/spatial_local_probe.py)、[readout_free_kernel.py](../../../experiments/genomic_agent/readout_free_kernel.py)、[readout_free_probe.py](../../../experiments/genomic_agent/readout_free_probe.py)；进化检查点 `.pt` 留存于 `data/`。

---

## 一、Part I：Route-B 空间高斯场局域探针（保留特权 `W_MI` 版）

### 1.1 协议、Oracle 门禁与全融合 L2 常驻核性能

- **配置**：`worlds = (mirror_s, mirror_a, mirror_b)`、`6` 臂配对、`train_seeds = (0, 1)`、`init_pop = 96`、`evo_gens = 45`、`pop_pairs = 16`（`B = 330`）、`birth_reps = 2`、`eval_reps = 4`、`N = 64`、`k_inner = 2`；端到端全套实测总耗时 `513.11 s`（其中 `mirror_s 126.36 s`）。
- **新增世界 `mirror_s`（`StructuredRevisitWorld`, `P=16, A=4, T=1080`）Oracle 标定**：`world_perm_max_diff = 0.0`，`linear_ridge_ceiling = 0.31`，`frozen_ro64_tanh_ceiling = 0.9995`，`nonlinear_oracle_ceiling = 1.0`。
- **NVRTC 内核与硬件核验（`--verify` PASS）**：`P16_N64_A4` 编译属性为 `num_regs = 96`、`shared_bytes = 3248`、`local_spill_bytes = 176`；`T=1800, k_inner=2, B=330` 全融合单代仅 `0.1828 s/gen`（实跑探针 `0.2121 s/gen` vs 早先分步内核 `1.3657 s/gen` 提速约 **`6.4×`**）；`step_parity <= 3.28e-7`、`rollout_vs_pytorch logits <= 2.24e-8`、`chunk3_vs_chunk1_diff = 0.0`、全模型 `dual_perm = 0.0`。

### 1.2 三世界盲测总表与配对检验（`EVAL n=20`, `2` 种子均值）

| 世界 (`T`, 随机猜线) | 实验臂 (`dim`) | `overall_return` ↑ | `commit_acc` ↑ | `e0` / `e1` | `post` | `rev4` / `rev8` | `act` / `jac` / `th` | `SNR` (`e0`/`e1`) | `N32 -> N128` |
|---|---|---|---|---|---|---|---|---|---|
| **`mirror_s`** (`1080`, `0.25`) | `V2_Full_18` (`18`) | **`+0.0628`** | **`0.5314`** | `0.6176 / 0.6520` | **`0.5526`** | `0.1422 / 0.1938` | `0.999 / 1.000 / 0.000` | `1.71 / 1.83×` | `0.5287 -> 0.5407` |
| | `SpatialB_NoFatigue` (`36`) | `-0.1093` | `0.4453` | `0.4880 / 0.4869` | `0.4444` | `0.1344 / 0.1523` | `0.714 / 0.999 / 0.000` | `1.05 / 1.05×` | `0.4413 -> 0.4494` |
| | `SpatialB_Blueprint_G4` (`41`) | `-0.1127` | `0.4437` | `0.5471 / 0.4838` | `0.4260` | `0.1719 / 0.1727` | `0.560 / 0.994 / 1.067` | `1.03 / 1.03×` | `0.4335 -> 0.4469` |
| | `UniformNoSpace_Local` (`17`) | `-0.1148` | `0.4426` | `0.5334 / 0.4632` | `0.4283` | **`0.2031 / 0.2047`** | `0.542 / 0.990 / 0.680` | `1.06 / 1.05×` | `0.4387 -> 0.4445` |
| | `SpatialB_FrozenInternal` (`36`) | `-0.1193` | `0.4403` | `0.5459 / 0.4839` | `0.4206` | `0.1500 / 0.1883` | `0.551 / 0.998 / 0.543` | `1.00 / 1.00×` | `0.4316 -> 0.4493` |
| | `SpatialA_RandPatch_G6` (`25`) | `-0.1216` | `0.4392` | `0.5096 / 0.4819` | `0.4296` | `0.1750 / 0.1828` | `0.526 / 0.996 / 0.774` | `1.02 / 1.02×` | `0.4285 -> 0.4468` |
| **`mirror_a`** (`2160`, 盲漏洞 `0.45`) | `V2_Full_18` (`18`) | **`+0.0588`** | **`0.6324`** | `0.6914 / 0.8346` | **`0.6752`** | **`0.2328 / 0.3078`** | `0.988 / 1.000 / 0.000` | — | `0.5739 -> 0.6610` |
| | `SpatialB_NoFatigue` (`36`) | `-0.0122` | `0.4725` | `0.5084 / 0.4792` | `0.4703` | `0.1969 / 0.2469` | `0.665 / 0.978 / 0.000` | — | `0.4756 -> 0.4743` |
| | `SpatialB_Blueprint_G4` (`41`) | `-0.0132` | `0.4703` | `0.5042 / 0.5049` | `0.4736` | `0.2062 / 0.2422` | `0.668 / 0.960 / 0.078` | — | `0.4625 -> 0.4682` |
| | `UniformNoSpace_Local` (`17`) | `-0.0144` | `0.4676` | `0.5202 / 0.4887` | `0.4678` | `0.2141 / 0.2641` | `0.789 / 0.986 / 0.044` | — | `0.4707 -> 0.4680` |
| | `SpatialB_FrozenInternal` (`36`) | `-0.0148` | `0.4668` | `0.5143 / 0.5077` | `0.4668` | `0.2219 / 0.2555` | `0.759 / 0.960 / 0.087` | — | `0.4640 -> 0.4698` |
| | `SpatialA_RandPatch_G6` (`25`) | `-0.0179` | `0.4598` | `0.4902 / 0.4981` | `0.4584` | `0.2266 / 0.2758` | `0.855 / 0.963 / 0.035` | — | `0.4638 -> 0.4568` |
| **`mirror_b`** (`1800`, 盲漏洞 `0.49`) | `V2_Full_18` (`18`) | **`+0.5951`** | **`0.7976`** | `0.9848 / 0.9914` | **`0.8077`** | **`0.2750 / 0.3250`** | `0.997 / 1.000 / 0.000` | **`2.26 / 1.82×`** | `0.7801 -> 0.8063` |
| | **`UniformNoSpace_Local`** (`17`) | `+0.0249` | `0.5124` | `0.5383 / 0.5347` | `0.5115` | `0.2453 / 0.2773` | `0.404 / 0.906 / 1.278` | `1.01 / 1.00×` | `0.5041 -> 0.5195` |
| | `SpatialB_FrozenInternal` (`36`) | `+0.0092` | `0.5046` | `0.5244 / 0.5284` | `0.5048` | `0.2266 / 0.2609` | `0.581 / 0.997 / 0.709` | `1.00 / 0.99×` | `0.4979 -> 0.5116` |
| | `SpatialB_Blueprint_G4` (`41`) | `+0.0026` | `0.5013` | `0.5114 / 0.5243` | `0.5014` | `0.2437 / 0.2758` | `0.581 / 0.982 / 1.198` | `1.00 / 1.00×` | `0.4973 -> 0.5034` |
| | `SpatialA_RandPatch_G6` (`25`) | `-0.0109` | `0.4946` | `0.5050 / 0.5089` | `0.4941` | `0.2391 / 0.2672` | `0.825 / 0.989 / 0.426` | `1.00 / 0.99×` | `0.4904 -> 0.4968` |
| | `SpatialB_NoFatigue` (`36`) | `-0.0123` | `0.4938` | `0.4935 / 0.5074` | `0.4953` | `0.2516 / 0.2727` | `0.935 / 0.997 / 0.000` | `0.99 / 0.99×` | `0.4918 -> 0.4909` |

### 1.3 Part I 决定性证伪发现与因果控制

1. **特权读出层 `W_MI` 彻底包办学习、内部塑性形同虚设**：
   - `SpatialB_Blueprint_G4` 与物理冻结全部内部可塑性的 `SpatialB_FrozenInternal` 在三条世界统计全面打平：`mirror_s` (`0.4437 vs 0.4403`, `p_holm = 0.80266`)、`mirror_a` (`0.4703 vs 0.4668`, `p_holm = 0.37823`)、`mirror_b` (`0.5013 vs 0.5046`, `p_holm = 0.07618`)。
   - 同时内部 `SNR ≈ 1.00×`、`era0_era1_active_jaccard = 0.960–0.999`、在 `mirror_b` 上非空间对照 `UniformNoSpace_Local` 反超 `SpatialB`（`+0.0112 acc`, `p_holm = 0.00004`）；虽然 `SpatialB` 击败 `SpatialA_RandPatch_G6`（`mirror_a p_holm=0.02595`, `mirror_b p_holm=0.00177`）及 `NoFatigue`（`mirror_b p_holm=0.00216`），但整体全被 `W_MI` 高增益浅层读出截胡。
2. **揭示“读乱码也过随机线”真相（`omit_sensory` 自检）**：
   - 三世界全部通过 `no_plasticity (0.248–0.250)`、`shuffled_reward (0.239–0.257)`、`tax_neg005`、`lesion_25pct` 与 `dual_perm_trained (0.0)`；
   - 然而在 `omit_sensory`（关闭全部输入信号）下，**`mirror_s` 严守 `0.248–0.249`**，而 `mirror_a` 高达 `0.395–0.453`、`mirror_b` 高达 `0.348–0.490`——证实在旧 `mirror_a/b` 中智能体即便“全盲”也能只靠 `W_MI` 读出动作偏差记住当下时代只激活的 2 个动作来蒙混到 ~50%。

---

## 二、Part II：无读出统一空间组织探针（废除 `W_MI`）

取消特权 `W_MI` 与 `TD(0)` Q-head，将所有神经单元并入统一阵列 $N_{\text{tot}} = 60\text{ (I)} + 4\text{ (M)}$，用 `u_rms_pos` 尺度不变稀疏侧抑制与逐边 `Edge-RMS` 替代 `u_bar` 均值竞争与固定 `c_0`。

### 2.1 协议、`mirror_b4` Oracle 与内核门禁

- **配置**：`worlds = (mirror_s [T=1080], mirror_s_long [T=3600], mirror_b4 [T=3600])`、`6` 臂、`train_seeds = (0, 1)`、`init_pop = 128`、`evo_gens = 75`、`pop_pairs = 16`（`B = 330`）、`birth_reps = 2`、`eval_reps = 4`、`N_tot = 64`、`k_inner = 2`；端到端全套实测总耗时 `1376.39 s`（`mirror_s 217.51 s`, `mirror_s_long 555.88 s`, `mirror_b4 595.17 s`）。
- **全新严苛基准 `mirror_b4`（`RotatingSubspace4ClassWorld`, `3 信号 + 13 噪`, `4` 动作严格平衡）Oracle 天花板**：`world_perm_max_diff = 0.0`、`linear_ridge_ceiling = 0.244`、**`frozen_ro64_tanh_ceiling = 0.3555`**（固定随机特征也无法突破 ~35.6%）、`nonlinear_oracle_ceiling = 1.0`。
- **内核编译与等价检验（`--verify` & `--preflight` PASS）**：
  - 统一核 `readout_free_rollout_fused_kernel` (`P16_N64_A4`)：`num_regs = 85`、`shared_bytes = 1704`、`local_spill_bytes = 128`（相比 `V2` `96 regs / 2748B shmem / 192B spill` 更轻量）；实跑单代耗时 `0.4032–0.4961 s/gen` (`T=3600, k_inner=2`) vs `V2_Full_18 0.7937 s/gen`（`T=1080` 为 `0.1489 s/gen`）；
  - 数值等价：`u_net_diff <= 3.28e-7`、`wd_diff <= 5.48e-5`、`rew_diff = 0.0`、`chunk3_vs_chunk1_diff = 0.0`、`dual_perm = 0.0`、全脑死清零 `0.0`、`tax_err = 7.45e-9`、$\mu$P `u_rms` 比例跨 $N=32/64/128$ 均稳守 `< 1.20`。

### 2.2 三世界盲测总表（`EVAL n=20`, 含严格因果控制与缩放曲线）

| 世界 (`T`) | 实验臂 (`dim`) | `overall_return` ↑ | `commit_acc` ↑ | `e0` / `e1` | `post` | `rev4` / `rev8` | `act` / `jac` / `th` | `SNR` (`e0`/`e1`) | `N32 -> N128` | 分种子 `commit_acc` |
|---|---|---|---|---|---|---|---|---|---|---|
| **`mirror_s`** (`1080`) | **`RF_Blueprint_NoFatigue`** (`36`) | **`+0.3591`** | **`0.6795`** | `0.8743 / 0.8588` | **`0.6448`** | `0.0578 / 0.0719` | `0.136 / 0.729 / 0.000` | `1.02 / 1.02×` | `0.5538 -> 0.7378` | `0.6769, 0.6822` |
| | `RF_Blueprint_NP` (`41`) | `+0.3211` | `0.6605` | `0.8509 / 0.8429` | `0.6301` | `0.0594 / 0.0758` | `0.142 / 0.737 / 0.046` | `1.02 / 1.02×` | `0.5314 -> 0.7218` | `0.6525, 0.6685` |
| | `RF_Uniform_NP` (`16`) | `+0.3148` | `0.6574` | `0.8503 / 0.8327` | `0.6256` | `0.0578 / 0.0820` | `0.117 / 0.676 / 0.005` | `1.03 / 1.04×` | `0.5656 -> 0.7045` | `0.6418, 0.6730` |
| | `RF_MotorOnly` (`41`) | `+0.2857` | `0.6428` | `0.8474 / 0.8101` | `0.6031` | `0.0563 / 0.0805` | `0.167 / 0.868 / 0.038` | `1.01 / 1.01×` | `0.5173 -> 0.7016` | `0.6209, 0.6648` |
| | `V2_Full_18` (`18`) | `+0.1117` | `0.5558` | `0.6429 / 0.6844` | `0.5799` | **`0.1328 / 0.1781`** | `0.998 / 1.000 / 0.000` | **`1.63 / 1.72×`** | `0.5477 -> 0.5656` | `0.4719, 0.6398` |
| | `RF_Blueprint_Hebb` (`44`) | `+0.0313` | `0.5156` | `0.6395 / 0.5989` | `0.4952` | **`0.1328 / 0.1742`** | `0.114 / 0.402 / 0.044` | `1.53 / 1.49×` | `0.4758 -> 0.5252` | `0.5140, 0.5173` |
| **`mirror_s_long`** (`3600`) | **`RF_Blueprint_NP`** (`41`) | **`+0.6860`** | **`0.8430`** | `0.9574 / 0.9621` | `0.8312` | `0.0219 / 0.0281` | `0.156 / 0.756 / 0.056` | `1.04 / 1.06×` | `0.7379 -> 0.8853` | `0.8342, 0.8518` |
| | `V2_Full_18` (`18`) | `+0.6782` | `0.8391` | `0.9663 / 0.9823` | **`0.8686`** | `0.0234 / 0.0664` | `0.999 / 1.000 / 0.000` | **`2.43 / 2.64×`** | `0.8228 -> 0.8480` | `0.8362, 0.8420` |
| | `RF_Blueprint_NoFatigue` (`36`) | `+0.6776` | `0.8388` | `0.9581 / 0.9597` | `0.8236` | `0.0141 / 0.0234` | `0.139 / 0.708 / 0.000` | `1.04 / 1.05×` | `0.7030 -> 0.8861` | `0.8325, 0.8452` |
| | `RF_Uniform_NP` (`16`) | `+0.6641` | `0.8320` | `0.9603 / 0.9543` | `0.8048` | `0.0281 / 0.0266` | `0.077 / 0.641 / 0.004` | `1.04 / 1.04×` | `0.7402 -> 0.8715` | `0.8310, 0.8330` |
| | `RF_MotorOnly` (`41`) | `+0.6552` | `0.8276` | `0.9713 / 0.9726` | `0.7926` | `0.0172 / 0.0234` | `0.181 / 0.892 / 0.031` | `1.01 / 1.01×` | `0.6684 -> 0.8793` | `0.8176, 0.8377` |
| | `RF_Blueprint_Hebb` (`44`) | `+0.4858` | `0.7429` | `0.8229 / 0.8079` | `0.7480` | **`0.0828 / 0.1164`** | `0.157 / 0.714 / 0.033` | `1.67 / 1.68×` | `0.6457 -> 0.7767` | `0.6079`, **`0.8780`** |
| **`mirror_b4`** (`3600`, `13/16` 噪) | **`V2_Full_18`** (`18`, 含回传) | **`-0.0949`** | **`0.4525`** | **`0.4929 / 0.4964`** | **`0.4495`** | `0.2328 / 0.2570` | `0.997 / 1.000 / 0.000` | `2.14 / 2.13×` | `0.4413 -> 0.4555` | `0.4525, 0.4526` |
| | **`RF_Blueprint_Hebb`** (`44`, **纯局域**) | **`-0.2444`** | **`0.3778`** | **`0.4555 / 0.4707`** | **`0.3754`** | `0.2328 / 0.2437` | **`0.088 / 0.411 / 0.047`** | **`2.30 / 2.22×`** | `0.3764 -> 0.3715` | `0.3748, 0.3809` |
| | `RF_MotorOnly` (`41`) | `-0.4211` | `0.2894` | `0.2960 / 0.3036` | `0.2898` | `0.2172 / 0.2227` | `0.174 / 0.854 / 0.122` | `1.00 / 1.01×` | `0.2788 -> 0.2956` | `0.2907, 0.2882` |
| | `RF_Uniform_NP` (`16`) | `-0.4331` | `0.2835` | `0.3127 / 0.2955` | `0.2801` | `0.2313 / 0.2391` | `0.110 / 0.485 / 0.016` | `1.18 / 1.14×` | `0.2818 -> 0.2833` | `0.2862, 0.2807` |
| | `RF_Blueprint_NoFatigue` (`36`) | `-0.4464` | `0.2768` | `0.2921 / 0.2906` | `0.2751` | **`0.2484 / 0.2461`** | `0.219 / 0.722 / 0.000` | `1.05 / 1.05×` | `0.2733 -> 0.2792` | `0.2728, 0.2808` |
| | `RF_Blueprint_NP` (`41`) | `-0.4540` | `0.2730` | `0.2788 / 0.2754` | `0.2724` | `0.2078 / 0.2305` | `0.232 / 0.815 / 0.091` | `1.03 / 1.02×` | `0.2687 -> 0.2738` | `0.2673, 0.2787` |

### 2.3 Part II 统计显著性、因果控制与跨世界迁移

1. **三世界全套阴性对照全面过关（严格归回随机猜测 `0.250`）**：
   - `no_plasticity`：全员三世界 `0.2482–0.2508`；`shuffled_reward`：全员三世界 `0.2457–0.2517`；
   - **`omit_sensory` 彻底封堵**：`mirror_s (0.2477–0.2499)`、`mirror_s_long (0.2496–0.2506)`、`mirror_b4 (0.2493–0.2504)`，零作弊盲差漏洞；
   - `tax_neg005`（全员准确度浮动 `< 0.004`）、`lesion_25pct`（黄金交错布局稳定扛住 25% 细胞敲除）、`dual_perm_trained`（全员严格 **`0.0`**）。
2. **`mirror_s` 与 `mirror_s_long` 核心统计对比**：
   - `mirror_s`：`RF_Blueprint_NP` 显著超越 `V2_Full_18`（`+0.1047 acc / +0.2094 ret, dz=+5.30, p_holm=0.00002`）与冻结内部 `RF_MotorOnly`（`+0.0177 acc, dz=+1.07, p_holm=0.00060`），`RF_Blueprint_NoFatigue` 又进一步略胜 `RF_Blueprint_NP`（`+0.0190 acc, p_holm=0.00002`）；
   - `mirror_s_long`：`RF_Blueprint_NP`（`0.8430`, `N=128` 达 **`0.8853`**）显著击败 `RF_MotorOnly`（`+0.0154 acc, dz=+1.01, p_holm=0.00191`）与 `RF_Uniform_NP`（`+0.0110 acc, dz=+1.37, p_holm=0.00023`），且总准确度追平 `V2_Full_18`（`0.8391`, `p_holm=0.48761`）。此外 **`RF_Blueprint_Hebb seed=1` 拿下全场单种子最高分 `0.8780`**（`overall_return = +0.7559`、`kern_c0 = [0.765, 0.795, 0.191, 0.06]`、`beta_2 = 0.9941`）。
3. **`mirror_b4`（13/16 噪海）核心突破与 `NP` 分水岭**：
   - **`RF_Blueprint_NP` 失利并被 `RF_MotorOnly` 显著反超**：`0.2730 vs 0.2894`（`-0.0164 acc, dz=-3.11, p_holm=0.00002`），证明高噪声比下内部微扰方差被白噪淹没；
   - **纯局域 `RF_Blueprint_Hebb` 突破冻结天花板并实现比对称回传更高的内部去噪比**：`acc = 0.3778`（`e0=0.4555, e1=0.4707`），以 **`+0.0884 acc / +0.1768 ret, dz=+10.69, p_holm=0.00002`** 碾压 `RF_MotorOnly` 亦大幅击败 `RF_Blueprint_NP`（`+0.1048 acc, dz=+12.52, p_holm=0.00002`），激发仅 `act = 8.8%` 的高稀疏动态子群（`jac = 0.411` 实现跨时代亚群重组）、并将 **`SNR` 拉升至 `2.30× / 2.22×`（超越 `V2_Full_18` 的 `2.14× / 2.13×`）**，全过程无任何节点微扰与权重转置回传！
4. **跨世界零微调迁移（`cross_world_transfer`, `seed 1` 代表基线 `commit_acc`）**：
   - `RF_Blueprint_NP`：`s->s 0.6685`、`sl->sl 0.8518`、`b4->sl 0.6532`、`b4->b4 0.2787`；
   - `RF_Blueprint_Hebb`：`s->s 0.5173`、`sl->sl 0.8779`、`b4->sl 0.5621`、`b4->b4 0.3809`（在同质规律长寿命世界 `sl->sl` 表现拔尖，高噪环境练出的慢学率迁回结构世界降幅明显）；
   - `V2_Full_18`：`s->s 0.6398`、`sl->sl 0.8420`、`b4->sl 0.4898`、`b4->b4 0.4526`。

### 2.4 诚实开放科学边界（当前三大未解决问题）

1. **纯局域 `Hebb` 的绝对精度差距与种子方差**：`RF_Blueprint_Hebb` 在 `mirror_b4` 虽然达到高于 `V2` 的内部特征 `SNR (2.30×)`，但终端准确率 `0.3778` 仍低于对称回传 `V2_Full_18` 的 `0.4525`；同时在 `mirror_s_long` 存在极高种子方差（`seed=0: 0.6079` vs `seed=1: 0.8780`）。
2. **`NP` 与 `Hebb` 尚未融合互补**：`NP` 擅长低噪结构边界组合（`mirror_s_long 0.8430`）却死于高维噪海；纯 `Hebb` 能稳剪噪海（`mirror_b4 SNR=2.30×`）却依赖 `seed` 恰当触发非平衡竞争分区（`kern_c0` 分层梯度）。
3. **旧规则瞬间回归保持（`rev4`）全军未解**：即便在 `mirror_s_long (T=3600)` 与 `mirror_b4` 纳入突袭回访，`rev4` 在所有臂上仅停留在 `0.014–0.248`。检查进化收敛参数发现：演化一律把 `lambda_th` 推向高达 `0.068–0.095`（半衰期约 ~12 步）快速清除记忆以方便在新规则快速归零重学，因为回访最前 4 拍仅占单时代 `1200` 拍总奖励的 `0.3%` 左右。

---

## 三、本报告专用缩写、符号与变量速查

> 全仓完整定义请查阅 [graph-parameter-terms.md](../../graph-parameter-terms.md)。

| 缩写 / 符号 / 变量 | 精确定义 |
|---|---|
| `W_MI`, `RF` (`Readout-Free`) | 特权内部到动作独立线性读出阵 / 彻底废除 `W_MI` 并统一纳入 `N_tot = N_int + A` 的无读出架构 |
| `u_bar` / `u_rms_pos` (`u_rms`) | 均值侧抑制场（Part I 正负相消失效）/ 尺度不变正半波均方根稀疏侧抑制场（Part II） |
| `gamma_inh`, `theta_i` (`th`), `lambda_th`, `eta_fat_n` | 侧抑制强度 / 动态神经元疲劳阈值 / 阈值自然衰减率 / 局部疲劳调节强度 |
| `Edge-RMS`, `beta_2`, `V_sq` | 零动量逐边二阶矩自适应步长归一化 / 均方衰退率 / 边局部二阶累积状态 |
| `NP`, `xi_i`, `sigma_xi`, `Hebb`, `c0_n`, `keep_inst` | 节点微扰 / Rademacher 微扰阵 / 微扰振幅 / 赫布共激活基线 / 内星归一化收缩项 |
| `act` (`mean_active_frac`), `jac` (`era0_era1_active_jaccard`) | 时均激活神经元稀疏占比 / Era 0 与 Era 1 活跃神经元集合的交并比 |
| `k_inner`, `kern_z / sigma / w / alpha / lr / eta_fat / c0` | 单拍微步展开数（默认 `2`）/ 2D 圆柱面上第 $k$ 个演化高斯核蓝图的中心、半径、比例及局部特征模板 |
| `mirror_s`, `mirror_s_long`, `mirror_b4` | 严格 4 动作平衡非线性回访世界（`1080` / `3600` 拍）与 `3 信号 + 13 噪` 高噪双异或 4 分类漂移世界 |
| `SpatialB_Blueprint_G4`, `SpatialA_RandPatch_G6`, `SpatialB_FrozenInternal`, `SpatialB_NoFatigue`, `UniformNoSpace_Local` | Part I（含 `W_MI`）的蓝图主臂、随机 6 斑块、冻结内部塑性、无疲劳与均匀无空间对照臂 |
| `RF_Blueprint_NP`, `RF_Blueprint_Hebb`, `RF_MotorOnly`, `RF_Blueprint_NoFatigue`, `RF_Uniform_NP` | Part II（无读出）的蓝图节点微扰、蓝图纯局域赫布、仅运动出口塑性、无疲劳与均匀无空间对照臂 |

---

## 四、完整复现指南与产物校验

1. **Part I：Route-B 空间高斯场局域探针（保留 `W_MI`，`513.11 s`；注意 `spatial_local_probe` 无需传 `--run`，不加 `--preflight` 即执行预检+训练+盲测）**：
   ```powershell
   # 1) NVRTC 全融合核自检
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_kernel --verify --device cuda

   # 2) 仅跑 Oracle 标定、数据流校验与 1 代冒烟预检
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_probe --preflight --device cuda

   # 3) 从零完整复现 Part I（mirror_s / mirror_a / mirror_b 三世界 × 6 臂 × 2 种子）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_probe --device cuda --worlds mirror_s,mirror_a,mirror_b --seeds 0,1 --evo-gens 45 --init-pop 96 --pop-pairs 16 --birth-reps 2 --eval-reps 4 --neurons 64 --no-resume --out data/spatial-local-probe/spatial_local_probe_20seed.json --ckpt data/spatial-local-probe/spatial_local_probe_ckpt.pt
   ```
2. **Part II：无读出统一空间组织探针（彻底废除 `W_MI`，`1376.39 s`；同样无需传 `--run`）**：
   ```powershell
   # 1) readout-free NVRTC 核自检（含 μP 跨体量比值 < 1.20 与双置换 0.0）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_kernel --verify --device cuda

   # 2) 仅跑 mirror_b4 Oracle 门禁、等价校验与吞吐预检
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_probe --preflight --device cuda

   # 3) 从零完整复现 Part II（mirror_s / mirror_s_long / mirror_b4 三世界 × 6 臂 × 2 种子）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_probe --device cuda --worlds mirror_s,mirror_s_long,mirror_b4 --seeds 0 1 --evo-gens 75 --init-pop 128 --pop-pairs 16 --birth-reps 2 --eval-reps 4 --neurons 64 --no-resume --out data/readout-free-probe/readout_free_probe_20seed.json --ckpt data/readout-free-probe/readout_free_probe_ckpt.pt
   ```
3. **正式归档 JSON 与 SHA-256 校验清单（2 份）**：
   - Part I：[spatial_local_probe_20seed.json](spatial_local_probe_20seed.json)（`765,795` 字节，`5c303443cb94da6517511c620f4f0226ecd921e7c6d7582b2acf363f1497f39e`），检查点留存 `data/spatial-local-probe/spatial_local_probe_ckpt.pt`；
   - Part II：[readout_free_probe_20seed.json](readout_free_probe_20seed.json)（`769,684` 字节，`bbfe6128697a3c5f1ae9fc10f42c5adc7eb3b7444dd6eb6afc1a0ad1759ed410`），检查点留存 `data/readout-free-probe/readout_free_probe_ckpt.pt`。

