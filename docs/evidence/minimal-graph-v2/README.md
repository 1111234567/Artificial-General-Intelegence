# 照妖镜基准与 5 步对称回传底盘证据（`minimal-graph-v2`）

> 本证据包归档 `2026-12-03` 在 **RTX 4060 Ti（纯 FP32 `allow_tf32=False`、`0` 非有限值、`0` 旧补丁禁用词命中）** 上完成的 **“照妖镜世界 A/B + 极简 5 步 `Q-TD` 边局域自适应底盘”** 隔离盲测实证，验证 `minimal-graph-v2` 底盘相较无循环下界与仅读出水库的真实能力跨度，并作为后续**彻底废除对称回传与特权读出**研究的前置对照天际线。
>
> - **理论背景与设计架构**见 [核心设计主文档 `docs/design.md`](../../design.md)；
> - **全部缩写、符号与变量完整定义**见 [全仓参数与符号总定义表 `graph-parameter-terms.md`](../../graph-parameter-terms.md)；
> - **实验脚本**：[litmus_worlds.py](../../../experiments/genomic_agent/litmus_worlds.py)、[minimal_v2_kernel.py](../../../experiments/genomic_agent/minimal_v2_kernel.py)、[minimal_v2_benchmark.py](../../../experiments/genomic_agent/minimal_v2_benchmark.py)；
> - **原始冻结汇总存档**：[minimal_v2_benchmark_20seed.json](minimal_v2_benchmark_20seed.json)（SHA-256 校验迁入，`.pt` 进化检查点保留于 `data/minimal-graph-v2/`）。

---

## 1. 实验协议与预检门禁

- **双盲隔离与演化预算**：
  - 演化阶段仅接触隔离开发种子 `DEV_WORLD_SEEDS = (5101..5105)`，使用 `init_pop = 128`、`evo_gens = 60`、`pop_pairs = 16`（并发生命批 `B = 330`）、`birth_reps = 2`、`N = 64`、训练种子 `train_seeds = (0, 1, 2)`（每臂 `3` 次独立随机重新演化）；
  - 成年与测试阶段全程开启 `torch.no_grad()`，在未见留出测试集 `EVAL_WORLD_SEEDS = (5201..5220)`（$n = 20$ 世界 $\times$ `n_eval_reps = 4` 出生 = `80` 条生命轨迹/种子）盲测；配对比较采用 $2^{20}$ 精确配对符号置换检验与 Holm-Bonferroni 多重校正。
- **预检与不变量门禁（全部 `0` 误差通过）**：
  - **环境数据流比特级一致（`stream_parity`）**：在 `mirror_a` 与 `mirror_b` 的 `DEV / EVAL` 及 `+0.00 / -0.05` 代谢税下，`obs_diff = 0.0`、`rew_diff = 0.0`、`commit_mismatches = 0`、`hit_mismatches = 0`。
  - **纯 FP32 双端排列精确等变（`arms_dual_perm`）**：全部 `7` 个实验臂在两套世界中随机打乱感官与动作通道后 `max_diff == 0.0`、`act_mismatches == 0`（训练前预检与训练后模型 `dual_perm_trained` 均严格 `0.0`）。
  - **吞吐基准（`B=330`）**：`mirror_a (T=2160)` `2.0089 s/gen`（单世界全 21 次运行实测耗墙钟 `2217.61 s`）；`mirror_b (T=1800)` `2.0438 s/gen`（耗墙钟 `2383.56 s`）。

---

## 2. Mirror A（`TemporalXORDistractorWorld`，`P=12, A=4, T=2160`）实测结果

在 `CUE1 -> (1..2 拍等幅分心帧) -> CUE2（复用端口 0..1）-> READY` 连续三时代错排流（`era_lengths=(720, 720, 720)`）中，`V2_Full_18` 显著击败无循环下界与仅读出水库对照组，证实图内循环动力学与前向解析迹 `e_ij` 开始产生实质时序作用：

### 2.1 七臂隔离盲测总表（`EVAL n=20`, `3` 种子均值 $\pm$ 跨种子标准差）

| 实验臂 (`dim`) | `overall_return` ↑ | `commit_acc` ↑ | `era0_late_acc` | `era1_late_acc` | `post_switch_acc` | `rev4` | `N32 -> N128` (`commit_acc`) | 分种子 `commit_acc` |
|---|---|---|---|---|---|---|---|---|
| `V2_NoAdapt_16` (`16`) | **`+0.0425`** `±0.0452` | **`0.5957`** `±0.1017` | `0.6500` | `0.7075` | **`0.6293`** | `0.2375` | `0.5495 -> 0.6211` | `0.4788, 0.6435, 0.6647` |
| `V2_Full_18` (`18`) | `+0.0381` `±0.0489` | `0.5858` `±0.1100` | **`0.6593`** | **`0.7201`** | `0.6124` | `0.2344` | `0.5621 -> 0.6058` | `0.6331, 0.4601, 0.6643` |
| `V2_NoTrace_18` (`18`) | `+0.0152` `±0.0492` | `0.5342` `±0.1108` | `0.5919` | `0.6233` | `0.5421` | `0.2271` | `0.5158 -> 0.5520` | `0.4731, 0.4675, 0.6621` |
| `V2_ReadoutOnly_14` (`14`) | `+0.0029` `±0.0141` | `0.5065` `±0.0318` | `0.5690` | `0.5491` | `0.5051` | `0.2552` | `0.4993 -> 0.5163` | `0.5140, 0.5339, 0.4717` |
| `ReadoutOnly_12` (`12`) | `-0.0056` `±0.0062` | `0.4874` `±0.0138` | `0.5762` | `0.5313` | `0.4792` | **`0.2677`** | `0.4783 -> 0.4916` | `0.4867, 0.5017, 0.4740` |
| `NoRec_8_diag` (`8`) | `-0.0107` `±0.0009` | `0.4759` `±0.0021` | `0.5236` | `0.5151` | `0.4708` | `0.2604` | `0.4755 -> 0.4761` | `0.4773, 0.4769, 0.4736` |
| `V2_RMSOnly_17` (`17`) | `-0.0176` `±0.0028` | `0.4604` `±0.0063` | `0.4995` | `0.4953` | `0.4507` | `0.2177` | `0.4572 -> 0.4573` | `0.4639, 0.4642, 0.4531` |

### 2.2 `mirror_a` 关键配对置换统计与因果控制

- **关键配对对比（基于 `overall_return` 行 Holm 校正，另附 `commit_acc` 差值与 $d_z$）**：
  - `V2_Full_18` vs `NoRec_8_diag`：`commit_acc +0.1099`（$d_z=+3.42$），`ret +0.0488`，**`p_holm = 0.00002`**。
  - `V2_Full_18` vs `ReadoutOnly_12`：`commit_acc +0.0984`（$d_z=+4.53$），`ret +0.0437`，**`p_holm = 0.00002`**。
  - `V2_Full_18` vs `V2_ReadoutOnly_14`：`commit_acc +0.0793`（$d_z=+3.37$），`ret +0.0352`，**`p_holm = 0.00002`**。
  - `V2_Full_18` vs `V2_NoTrace_18`：`commit_acc +0.0516`（$d_z=+2.69$），`ret +0.0229`，**`p_holm = 0.00002`**（证明前向解析迹 `e_ij` 显著提升时序信用传递）。
  - `V2_Full_18` vs `V2_NoAdapt_16`：`commit_acc -0.0099`（$d_z=-0.34$），`p_holm = 0.14970`（统计打平；因 `V2_Full_18 seed=1` 陷入 `0.4601`、`V2_NoAdapt_16 seed=0` 停在 `0.4788`）。
  - **诚实失利项**：去除一阶动量的 `V2_RMSOnly_17` 陷入 `0.4604` 停滞，显著劣于 `V2_ReadoutOnly_14`（`p_holm = 0.00015`）与 `NoRec_8_diag`（`p_holm = 0.01529`）。
- **因果控制快照（`commit_acc`）**：
  - `no_plasticity` 全员退化至 `0.2485–0.2495`；`shuffled_reward` 全员退化至 `0.2429–0.2566`；`tax_neg005`（`V2_Full_18 0.5877`）与 `lesion_25pct`（`V2_Full_18 0.5812`）保持稳定；
  - **重大基准自审警告（`omit_sensory` 漏洞）**：闭眼清零输入后 `V2_Full_18 = 0.4344`、`V2_RMSOnly_17 = 0.4569`、`ReadoutOnly_12 = 0.3074`（而 `NoRec_8_diag = 0.2495`）。原因在于 `mirror_a` 每一时代仅实际使用了 4 个动作中的 2 个（导致模型可先排除未激活的两动作而在闭眼下盲猜 `~0.43–0.46`）。该漏洞在后续 `mirror_s` 与 `mirror_b4` 中已被彻底封死到 **`0.2500`**。

---

## 3. Mirror B（`SubspaceDriftWorld`, `P=16, A=4, T=1800, xor2_4act`）实测结果

在 `16` 个等幅输入口中仅 `2` 个未知活跃口携带 `xor` 信号、其余 `14` 个通道填充等幅 `±1` 白噪且跨 `r0 -> r1 -> r0`（每时代 `600` 拍）漂移的世界里，固定特征与无循环靶子全部彻底失效在 `~0.43–0.50`，而允许内部自修改的 `V2` 四组实现全种子跨代跃升与清晰子空间信噪比涌现：

### 3.1 七臂隔离盲测总表（`EVAL n=20`, `3` 种子均值）

| 实验臂 (`dim`) | `overall_return` ↑ | `commit_acc` ↑ | `e0` / `e1` | `post_switch_acc` | `rev4` | `SNR` (`era0` / `era1`) | `wd_is_rms` | `N32 -> N128` (`commit_acc`) | 分种子 `commit_acc` |
|---|---|---|---|---|---|---|---|---|---|
| **`V2_Full_18`** (`18`) | **`+0.6335`** | **`0.8167`** | `0.9884 / 0.9913` | **`0.8276`** | `0.2833` | `2.10× / 1.74×` | `13.115` | `0.8040 -> 0.8242` | `0.8122, 0.8203, 0.8177` |
| `V2_NoTrace_18` (`18`) | `+0.6307` | `0.8154` | `0.9945 / 0.9939` | `0.8250` | `0.2812` | `2.21× / 1.86×` | `12.699` | `0.7985 -> 0.8210` | `0.8161, 0.8082, 0.8218` |
| `V2_RMSOnly_17` (`17`) | `+0.5453` | `0.7727` | `0.9735 / 0.9676` | `0.7815` | **`0.2885`** | `2.26× / 1.84×` | `14.200` | `0.7454 -> 0.7866` | `0.8172, 0.6924, 0.8085` |
| `V2_NoAdapt_16` (`16`) | `+0.5118` | `0.7559` | `0.9062 / 0.9769` | `0.7965` | `0.2854` | **`2.93× / 1.87×`** | `11.106` | `0.7413 -> 0.7631` | `0.7449, 0.7657, 0.7571` |
| `V2_ReadoutOnly_14` (`14`) | `+0.0083` | `0.5041` | `0.5293 / 0.5274` | `0.5028` | `0.2687` | `1.00× / 1.00×` | `0.000` | `0.4949 -> 0.5064` | `0.5048, 0.4918, 0.5159` |
| `ReadoutOnly_12` (`12`) | `-0.0415` | `0.4793` | `0.4925 / 0.4978` | `0.4783` | `0.2365` | `1.00× / 0.99×` | `0.000` | `0.4789 -> 0.4800` | `0.4783, 0.4824, 0.4770` |
| `NoRec_8_diag` (`8`) | `-0.1323` | `0.4338` | `0.4949 / 0.4803` | `0.4311` | `0.2406` | `1.00× / 0.99×` | `0.000` | `0.4146 -> 0.4406` | `0.4335, 0.4365, 0.4314` |

### 3.2 `mirror_b` 关键配对检验、因果控制与诚实局限

- **配对显著性对比**：
  - `V2_Full_18` 全面碾压三大固定内部靶子：`NoRec_8_diag`（`+0.3829 acc / +0.7658 ret, dz=+26.15, p_holm=0.00002`）、`ReadoutOnly_12`（`+0.3375 acc, dz=+21.14, p_holm=0.00002`）、`V2_ReadoutOnly_14`（`+0.3126 acc, dz=+22.52, p_holm=0.00002`）。
  - 自适应二阶矩自校准对噪海筛选高度有效：`V2_Full_18` 显著优于 `V2_NoAdapt_16`（`+0.0608 acc, dz=+3.81, p_holm=0.00002`）与无动量 `V2_RMSOnly_17`（`+0.0441 acc, dz=+7.16, p_holm=0.00002`）；本世界不强依赖 `k`-步时序迹，故 `V2_NoTrace_18` 与 `V2_Full_18` 打平（`p_holm=0.38910`）。
  - **内部边功能证据**：四组可塑组 `wd_is_rms` 飙升至 `11.1–14.2` 且有效子空间 `SNR` 达 `1.74×–2.93×`（所有冻结组严守 `1.00×`）。
- **因果控制（`commit_acc`）**：
  - `no_plasticity` 全员 `0.2496`；`shuffled_reward` `0.2465–0.2559`；`tax_neg005`（`V2_Full_18 0.8150`）与 `lesion_25pct`（`V2_Full_18 0.8091`）稳健；`dual_perm_trained` 全员严格 `0.0`。
  - 同 `mirror_a` 一样，`mirror_b` 存在每时代仅启用 2/4 动作导致的 **`omit_sensory = 0.4755–0.4884`** 漏洞。
- **三大推进动因（引向 `spatial-readout-free-v1`）**：
  1. `V2_Full_18` 依赖 **1 跳对称权重回传 `W_MI^T`**，后续必须检验脱离权重转置传信的真正纯局部规则（`NP` / `Hebb`）与二维空间高斯分布组织；
  2. 必须消除 `mirror_a/b` 的 2/4 动作盲猜捷径（新建 `mirror_s` 与 `mirror_b4`）；
  3. 全部 7 臂的旧规则突袭前 4 拍准确率 `rev4` 仍徘徊在 `0.236–0.289`，跨时代瞬间无遗忘保留尚未被现有均一总收益目标逼出。

---

## 4. 本报告符号与变量速查

> 完整全仓符号字典（含数学公式与取域）请阅 [graph-parameter-terms.md](../../graph-parameter-terms.md)。

| 缩写 / 符号 / 变量 | 精确含义 |
|---|---|
| `overall_return (ret)`, `commit_acc (acc)` | 全周期平均单拍回报 / 提交触发步总准确率 |
| `e0 / e1`, `post_switch_acc`, `rev4` | Era 0/1 后半段稳态准确率 / 首次切换后总准确率 / 回访老规则 `r0` 前 4 回合准确率 |
| `SNR` (`subspace_snr_era0/1`) | 内部 `W_IS` 在因果信号通道与纯白噪通道上的有效权重 RMS 比 |
| `wd_is_rms / wd_sat_frac` | 感官入边动态增量 RMS 幅值 / 触达裁剪上限 `w_cap` 的边槽位比例 |
| `omit_sensory`, `no_plasticity`, `shuffled_reward` | 全零感官闭眼对照 / 冻结可塑性对照 / 跨步打乱奖励对照 |
| `tax_neg005`, `lesion_25pct`, `dual_perm` | `-0.05` 恒定代谢税平移 / 25% 细胞随机损伤 / 纯 FP32 双端排列精确等变差 |
| `V2_Full_18`, `V2_RMSOnly_17`, `V2_NoAdapt_16`, `V2_NoTrace_18` | 5 步 `Q-TD` + 1 跳对称回传 `W_MI^T` 全配臂及其无动量/无自适应/无解析迹消融臂 |
| `NoRec_8_diag`, `ReadoutOnly_12`, `V2_ReadoutOnly_14` | 无循环 8 参靶子 / V1 12 参仅读出靶子 / V2 14 参仅读出靶子 |

---

## 5. 完整复现指南与产物校验

1. **前置 Oracle 标定与 NVRTC 内核自检**：
   ```powershell
   # 1) 验证 mirror_a / mirror_b 置换等变与在线 Ridge Oracle 天花板
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.litmus_worlds --calibrate-oracles

   # 2) NVRTC 内核数值等价、双置换 0.0、代谢税与规模稳健自检
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_kernel --verify --device cuda

   # 3) 仅运行 benchmark 预检门禁（检查 parity、dual_perm 与 B=330 吞吐后直接退出）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_benchmark --verify
   ```
2. **从零完整复现双世界 7 臂 × 3 种子 × 20 盲测基准（RTX 4060 Ti，总计 ~4601 s；注意脚本默认走 CUDA 且直接运行无需传 `--run` / `--device`）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_benchmark --world both --seeds 0,1,2 --gens 60 --init-pop 128 --pop-pairs 16 --birth-reps 2 --eval-reps 4 --neurons 64 --no-resume --out data/minimal-graph-v2/minimal_v2_benchmark_20seed.json --ckpt data/minimal-graph-v2/minimal_v2_benchmark_ckpt.pt
   ```
   > 也可指定 `--world mirror_a` 或 `--world mirror_b` 单跑；去掉 `--no-resume` 可从 `data/minimal-graph-v2/minimal_v2_benchmark_ckpt.pt` 断点续跑。
3. **正式归档 JSON 与 SHA-256 校验**：
   - [minimal_v2_benchmark_20seed.json](minimal_v2_benchmark_20seed.json)（`629,096` 字节，`5aac19a6b1c1c423af02e8db24bcde7977f1f2cac795bb04b7836158b36b6732`）；
   - 本机断点检查点：`data/minimal-graph-v2/minimal_v2_benchmark_ckpt.pt`。

