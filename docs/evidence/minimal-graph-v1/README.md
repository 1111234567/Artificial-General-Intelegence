# 去生物化极简有向图消融与底牌证据（`minimal-graph-v1`）

> 本证据包汇总 `2026-12-03` 在 **RTX 4060 Ti（纯 FP32 `allow_tf32=False`、`0` 非有限值、`0` 旧补丁禁用词命中）** 上完成的三轮严格受控科学研究：**10 臂逐项减法消融（Study 1） -> 6 臂 × 5 种子压缩与仅读出对照（Study 2） -> `NoRec_8_diag` 无循环 8 参底牌对决 + OOD 三联压力测试（Study 3）**。
>
> - **实验协议**：全部演化候选统一只在隔离开发种子 `DEV_WORLD_SEEDS = (5101, 5102, 5103, 5104, 5105)` 上使用相同 CRN `Init256 + 140 代对偶秩效用 Adam-SNES`（`birth_reps=2`）优化；锁定基因后全程关闭梯度（`torch.no_grad()`），在未见留出测试种子 `EVAL_WORLD_SEEDS = (5201..5220)`（`n=20` 世界 × `4` 出生重复 `birth_seed`）上执行盲测，并报告 $2^{20}$ 精确配对置换检验、Holm-Bonferroni / BH-FDR 多重校正与 `n=5` 独立训练种子分布。
> - **理论设计、架构诊断与下一阶段方案**见 [核心设计文档 `docs/design.md`](../../design.md)；实验脚本见 [minimal_cuda_kernel.py](../../../experiments/genomic_agent/minimal_cuda_kernel.py)、[minimal_ablation_study.py](../../../experiments/genomic_agent/minimal_ablation_study.py)、[minimal_compact_study.py](../../../experiments/genomic_agent/minimal_compact_study.py) 与 [minimal_floor_study.py](../../../experiments/genomic_agent/minimal_floor_study.py)。

---

## 1. 预检不变量与公平性核验

三轮研究在开跑训练前均自动通过 `--verify` 全部硬件与代数门禁：
- **CUDA vs PyTorch 逐拍数值等价**：关闭 TF32 下，Study 2 各变体 25 步差异 `<= 3.64e-6`；Study 3 `NoRec_8_diag`（`N ∈ {32, 64, 128}` 含 25% 敲除）前 3 步 `<= 1.19e-7`、25 步 `logits / value <= 2.98e-7`、`W_d <= 4.47e-8`、`action_mismatches = 0`。
- **双端感官+动作排列精确等变**：`sorted_sum` 与归一化 log-softmax 保证全部极简模型及对照臂在同时打乱 12 个感官端口与 5 个动作通道后 `dual_perm_max_diff == 0.0`、`action_mismatches == 0`。
- **严格零泄漏与对照不变量**：
  - `NoRec_8_diag` 结构清零检测：`valid[I<-I / I<-M]`、`W_init[I<-I / I<-M / M<-I]`、`lr_mat[I<-*]` 及 25 步可塑后 `W_d[I<-*]` 全部严格为 `0.0`，而活跃读出边 `max |W_d[M<-I]| = 0.307823`。
  - `ReadoutOnly_12` 内部学习率 `lr_mat[I<-*].abs().max() == 0.0`。
  - 脑死亡对照（`lesion_mask = 0`）全周期 `max |logits| == 0.0`；`-0.05/tick` 恒定代谢税下 `v_0` 精确收敛至 `-0.25`（误差 `1.64e-7`）；25% 随机细胞敲除下幸存突触学习率变化 `0.00%`。
- **Study 2 复现性核验**：Study 3 重载已存档的 Study 2 `Compact_15_fixT` seed 0 跑完整盲测 Exp 1，返回差仅 `4.62e-6`。

---

## 2. Study 1：10 臂逐项减法消融（`minimal_subtraction_study_20seed.json`）

- **原始存档**：[minimal_subtraction_study_20seed.json](minimal_subtraction_study_20seed.json)（`3` 训练种子 × `140` 代 = `27` evolved + `Ctrl_random`，盲测 `n=20 × 4`）。
- **结论摘要**：确立 `5` 根承重墙，并实证“1D `z_i` 双线性异质”与“`O(V^2)` 资格迹 `E`”在极简图上反而显著负向拖累（去除即涨分）。

| 实验臂 (`dim`) | 演化机理配置（相对 `Full_21` 仅删 1 项） | `overall_return` ↑ | `era0_late_acc` | `delay_commit_acc` | `probe_efficiency` ↑ | 相对 `Full_21` (`p_holm`) | 实证定性 |
|---|---|---|---|---|---|---|---|
| `Sub_homo21` (`21`) | 压平 1D `z_i` 细胞异质性 | **`-0.06581`** | `0.4967` | `0.3792` | **`+0.1414`** | `+0.03196` (`1.6e-5`) | **可删**（去除大幅涨分） |
| `Sub_no_elig20` (`20`) | 删资格迹矩阵 `E`，改 1 步因果迹 | **`-0.07684`** | `0.4818` | `0.3581` | **`+0.1242`** | `+0.02094` (`1.6e-5`) | **可删**（更简单、更快且更好） |
| `Sub_v0_only21` (`21`) | 砍掉零参突触自价值 `V_t`，仅留 `v_0` | `-0.09188` | `0.4657` | `0.3416` | **`+0.0415`** | `+0.00590` (`0.0552`) | **承重墙（探针）**：丧失主动探针与自举 |
| `Full_21` (`21`) | 21 参基线（门控 + `E` + `ema` + `T` + `V_t` + `W_eff`） | `-0.09778` | `0.3976` | `0.3246` | `+0.0946` | 基准 | 受 `E` 与 `z_i` 冗余拖慢收敛 |
| `Sub_single_W21` (`21`) | 拆成单一权重 `W`（去掉 `W_init + W_d` 分离） | `-0.10868` | `0.3552` | `0.3031` | `+0.1074` | `-0.01090` (`4.6e-5`) | **承重墙**：防权重漂移塌缩 |
| `Sub_no_gate19` (`19`) | 砍掉感官幅度局部输入门控 `|s_sum_i|` | `-0.13475` | `0.2636` | `0.2497` | `+0.0839` | `-0.03697` (`1.6e-5`) | **核心承重墙**：0/3 停滞 |
| `Sub_no_ema20` (`20`) | 砍掉 `h - h_ema` 慢去直流均值 | `-0.15189` | `0.2428` | `0.2411` | `+0.0322` | `-0.05411` (`1.6e-5`) | **核心承重墙**：0/3 崩盘 |
| `Sub_no_temp20` (`20`) | 固定钝温标 `T = 1.0` | `-0.15295` | `0.2385` | `0.2323` | `+0.0725` | `-0.05517` (`1.6e-5`) | **核心承重墙**：需锐利动作读出尺度 |
| `Bare_16` (`16`) | 同砍门控、`E`、`ema`、`T` | `-0.15262` | `0.2208` | `0.2357` | `+0.0392` | `-0.05485` (`1.6e-5`) | 全裸下界塌缩 |
| `Ctrl_random` (`16`) | 未训练随机中心 + 冻结可塑性 | `-0.17432` | `0.2159` | `0.2081` | `+0.0545` | — | 随机基线 |

---

## 3. Study 2：6 臂 × 5 种子压缩与仅读出对照（`minimal_compact_study_20seed.json`）

- **原始存档**：[minimal_compact_study_20seed.json](minimal_compact_study_20seed.json)（`5` 训练种子 `{0..4}` × `140` 代 = `30` runs，每臂过完整 `9` 项活体控制组）。
- **结论摘要**：将 `z_i` + `E` 删除后直接采用显式 4 区块接口参数化（`I<-S`, `I<-I`, `I<-M`, `M<-I`），`Compact_15_fixT` 与 `Compact_16` 统计全平、`Ultra_9_shared` 因块间尺度两极撕裂 `0/5` 全灭，且**冻结全部内部三块学习率的 `ReadoutOnly_12` 与 15 参全图统计打平**。

| 实验臂 (`dim`) | 收敛种子 | `overall_return` ↑ | `era0_late_acc` | `delay_commit_acc` | `probe_efficiency` ↑ | vs `Compact_16` (`p_holm`) | 关键机制判据 |
|---|---|---|---|---|---|---|---|
| `Combo_homo_noE_20` (`20`) | `5/5` | `-0.07103` | `0.4807` | `0.3688` | `+0.1428` | `-0.01179` (`0.00126`) | 同质双线性残余约束仍劣于显式 4 区块 |
| `Compact_16` (`16`) | `5/5` | `-0.05924` | `0.4809` | `0.3938` | `+0.1659` | 基准 | 可学 `T` 全部贴向 `0.050..0.083` 下界 |
| `Compact_15_fixT` (`15`) | `5/5` | `-0.05962` | `0.5013` | `0.3888` | `+0.1675` | `-0.00037` (`0.8949`) | 固定 `T=0.05` 零损失替代可学 `T`（全图 15 参基线） |
| `Compact_14_noDec` (`14`) | `5/5` | `-0.05715` | `0.4965` | `0.3941` | `+0.1792` | `+0.00209` (`0.7832`) | **短程假省钱**：`T=765` 略高，但在 `T=3,060` 导致 `4/5` 种子触 `3.0` 截断饱和掉分 |
| **`ReadoutOnly_12` (`12`)** | `5/5` | **`-0.05821`** | `0.4759` | `0.3954` | `+0.1668` | `+0.00103` (`0.8949`) | **红旗**：关闭 `I<-S / I<-I / I<-M` 全部可塑性后仍与 15 参全图统计打平 |
| `Ultra_9_shared` (`9`) | **`0/5`** | **`-0.13819`** | `0.2836` | `0.2607` | `+0.0654` | `-0.07895` (`1e-5`) | 强行 4 块共用单组 `(init_std, lr)` 陷入两极撕裂，证明高投射/高学率块分化不可省 |

---

## 4. Study 3：15 参宏观参数 X 光与 `NoRec_8_diag` 底牌战（`minimal_floor_study_20seed.json`）

- **原始存档**：[minimal_floor_study_20seed.json](minimal_floor_study_20seed.json)（`NoRec_8_diag` 5 种子重训 ~21–25s/seed，加载 Study 2 `ReadoutOnly_12` & `Compact_15_fixT` 同场对齐评估）。

### 4.1 `Compact_15_fixT` 5 种子解码参数分布（宏观分档）

| 分档 | 参数 | `Compact_15_fixT` 5 种子收敛区间（及跨组参考） | 实测功能行为 |
|---|---|---|---|
| **第一梯队：核心 6 参**（紧密拧死） | `w_a` | `-5.51 .. -4.64` ($\alpha_0 = 0.0040..0.0096$) | 静默期保留约 `99.2%` 旧状态，充当采样保持锁存器 |
| | `w_c` | `+3.25 .. +4.25` ($\alpha_{|s|=2} = 0.82..0.95$) | 感官强输入到来瞬间开闸覆写并自动多尺度化 |
| | `is_IS` | `2.64 .. 2.75`（上界 `2.80`） | 推入 `tanh` 强非线性区展开刺激×极性特征 |
| | `lr_MI` | `+14.15 .. +16.05`（20 种子全正 `+11.3..+17.3`） | 唯一高强度在线 TD(0) 学习引擎 |
| | `ema` | `0.0625 .. 0.0844`（时间常数 ~12–16 步） | 滑窗高通去直流防饱和 |
| | `gamma` | `0.827 .. 0.941` | 支撑多拍 `PROBE -> ECHO -> COMMIT` 折扣分配 |
| **第二梯队：慢稳态 2 阀** | `v_lr` | `0.045 .. 0.205` | 追踪 `-0.05` 恒定回报基准，不挑精度 |
| | `rho_0` | `0.0003 .. 0.0025`（贴近 `0.25` 量程下端） | `T=3,060` 保持 `Compact_15_fixT` `0/5` 饱和的关键保护阀 |
| **第三梯队：摸鱼 7 参**（乱飘/近零） | `p_conn` | `0.380..0.796`（`RO12` 更横跨 **`0.081..0.591`**） | 8% 与 80% 稀疏度成绩几乎无别 |
| | `is_II` | `0.32..0.52`（`RO12 s=3` 仅 **`0.04`** 拿全场最高 `-0.0545`） | 延迟记忆主要靠单点自保持而非图内循环混合 |
| | `is_IM`, `is_MI` | `is_IM 0.02..0.21`, `is_MI 0.24..0.35`（`RO12 0.03..0.79`） | 动作回馈几乎闲置；出生读出迅速被 `W_d` 覆写 |
| | `lr_IS`, `lr_II`, `lr_IM` | `+0.07..+0.47`, `-0.76..+2.54`, `-0.78..+0.39` | 后两者跨种子正负乱翻，内部边无稳定方向性学习 |

### 4.2 头对头全维度对照（`NoRec_8_diag` vs `ReadoutOnly_12` vs `Compact_15_fixT`）

`NoRec_8_diag` 收敛后 5 种子范围为：`ret = -0.06250..-0.05341`，`w_a = -5.923..-4.941`，`w_c = +3.438..+5.292`，`is_IS = 2.385..2.750`，`lr_MI = +11.823..+16.332`，`gamma = 0.8425..0.9369`，`v_lr = 0.0295..0.1624`，`rho_0 = 0.00022..0.00102`，`ema = 0.04644..0.06677`（`seed 0..4` 全 `5/5` 收敛）。

| 测试场景 | `NoRec_8_diag` (`8p`, 无循环) | `ReadoutOnly_12` (`12p`, 仅读出塑形) | `Compact_15_fixT` (`15p`, 全图循环塑形) | 配对检验（`NoRec_8_diag` vs `Compact_15_fixT`） |
|---|---|---|---|---|
| **Exp 1 主基准 (`N=64`) `overall_return`** ↑ | **`-0.05677`** (`5/5`, 95%CI `[-0.06567,-0.04699]`) | `-0.05817` (`5/5`, CI `[-0.06715,-0.04836]`) | `-0.05963` (`5/5`, CI `[-0.06909,-0.04969]`) | `w_diff=+0.00287` (`[-0.00048,+0.00601]`, `p_holm=0.21390`, `seed5 p=0.06250`) |
| Exp 1 `era0` / `delay` / `long_delay` / `rev4` / `probe` | `0.5016 / 0.3960 / 0.4004 / 0.3206 / +0.1739` | `0.4759 / 0.3955 / 0.3980 / 0.3337 / +0.1668` | `0.5013 / 0.3888 / 0.3915 / 0.3258 / +0.1672` | `delay` `+0.00722` (`p_exact=0.0792`), `rev4` `-0.00521` (`p_exact=0.4813`) |
| **Zero-shot Exp 2 (`MultiScale`, `T=840`)** | **`-0.03786`** (`probe=+0.1994`, `rev4=0.3156`) | `-0.03872` (`probe=+0.1941`, `rev4=0.3228`) | `-0.03793` (`probe=+0.1965`, `rev4=0.3153`) | `w_diff=+0.00007`, `p=0.96739`（完全无差打平） |
| **4× 长寿命 (`T=3,060`) `overall` / `late_half`** | **`+0.02771`** / **`+0.02691`** (`rev4=0.3323`) | `+0.02345` / `+0.02144` (`rev4=0.3267`) | `+0.02376` / `+0.02316` (`rev4=0.3185`) | `w_diff=+0.00395`, `dz=+0.560`, **`p_holm=0.04549`**（vs `RO12`: **`p_holm=0.00204`**） |
| 4× 长寿命 `W_d` 饱和审计 (`sat_seeds`, `mi_rms`, `max_mi`) | **`4/5`** (`mi_rms=0.3413`, `max=3.0000`, `satFrac=1.3e-4`, `int=0`) | `3/5` (`mi_rms=0.3454`, `max=3.0000`, `int=0`) | **`0/5`** (`mi_rms=0.2291`, `max=2.7570`, `int=0.0547`) | **唯一隐患**：`NoRec_8_diag` 低 `rho_0` 与无内部耗散在长程更易摸到 `3.0` 截断上限 |
| **零样本扩容 `N=32 -> 48 -> 64 -> 96 -> 128`** | `-0.06968 -> -0.05949 -> -0.05677 -> -0.04939 -> -0.04986` | `-0.06958 -> -0.06292 -> -0.05817 -> -0.05322 -> -0.05315` | `-0.07045 -> -0.06222 -> -0.05963 -> -0.05603 -> -0.05170` | `N=96` 时领先 `+0.00664` (**`p_holm=0.02412`**)；`N=128` 领先 `+0.00184` (`p_holm=0.6432`) |

### 4.3 `NoRec_8_diag` 9 项活体控制全检（对比完整基准 `-0.05677`）

| 控制组 | `overall_return` | 配对差 (`dz`, `p_exact`) | 关键细分读数 |
|---|---|---|---|
| `zero_plasticity` | `-0.17226` | `+0.11549` (`dz=+5.26`, `p=0.00000`) | `era0=0.2150`, `probe=+0.0548` |
| `shuffle_reward` | `-0.16395` | `+0.10718` (`dz=+3.89`, `p=0.00000`) | `era0=0.2051`, `probe=+0.0659` |
| `zero_sensory` | `-0.17226` | `+0.11549` (`dz=+5.26`, `p=0.00000`) | 与零可塑退化一致 |
| `zero_h_wait` | `-0.14266` | `+0.08589` (`dz=+4.33`, `p=0.00000`) | `era0` 从 `0.5016` 暴跌至 `0.2553` |
| `tax_neg005` (`adj_return`) | `-0.05680`（还原后） | `-0.00003` (`dz=-0.00`, `p=0.98305`) | 恒定 `-0.05` 代谢税严格零失真（`delay=0.3962`） |
| `silent_omission_0` | `+0.09276` | `+0.14953` (`dz=+11.04`, `p=0.00000`) | 无惩罚省略下仍保住延迟准确率 `delay=0.3654`（`probe=+0.1288`） |
| `lesion_25pct` | `-0.06232` | `-0.00555` (`dz=-0.68`, `p=0.00502`) | 25% 损毁下仍稳守 `era0=0.5041`, `delay=0.3845` |
| `zeroshot_scale_N128` | `-0.04986` | `+0.00691` (`dz=+0.58`, `p=0.01495`) | `era0=0.5137`, `probe=+0.1905` |
| `brain_dead_max_abs_logit` | `0.0` | — | 全死神经元严格零动作偏置 |

---

> **实验总结论导向**：以上数据共同确立了 [设计主文档 `docs/design.md`](../../design.md#实现选择仍然开放) 中对“世界太简单 + 现行底盘三处结构硬伤”的诊断依据，并直接作为下一阶段**照妖镜世界 A/B 与无预测拐杖三手术**的硬基准对照标尺。

---

## 5. 完整复现指南与产物校验

1. **离线不变量与 NVRTC 一致性单元测试（5 项）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_minimal_graph.py
   ```
2. **三轮递进实验端到端复现（按 Study 1 -> Study 2 -> Study 3 顺序执行，RTX 4060 Ti 全程纯 FP32）**：
   ```powershell
   # Study 1：10 臂逐项减法消融（3 训练种子 × 140 代）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_ablation_study --verify --run --device cuda --no-resume --out data/genomic-agent-v3/minimal_subtraction_study_20seed.json --ckpt data/genomic-agent-v3/minimal_subtraction_ckpt.pt

   # Study 2：6 臂 × 5 种子压缩与仅读出对照
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_compact_study --verify --run --device cuda --no-resume --out data/genomic-agent-v3/minimal_compact_study_20seed.json --ckpt data/genomic-agent-v3/minimal_compact_ckpt.pt

   # Study 3：NoRec_8_diag 底牌战 + OOD 三联（默认自动读取归档 Study 2 JSON 对齐评估，亦可传 --compact-json 显式指定刚生成的副本）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_floor_study --verify --run --device cuda --no-resume --compact-json docs/evidence/minimal-graph-v1/minimal_compact_study_20seed.json --out data/genomic-agent-v3/minimal_floor_study_20seed.json --ckpt data/genomic-agent-v3/minimal_floor_ckpt.pt
   ```
   > 仅需校验预检门禁时，可去掉 `--run` 仅保留 `--verify --device cuda`。
3. **正式归档 JSON 与 SHA-256 校验清单（3 份）**：
   - [minimal_subtraction_study_20seed.json](minimal_subtraction_study_20seed.json)（`206,747` 字节，`4fabfae4d493cd680368f1aeb07922f7dfbeea3712e000adddbc06712605189a`）
   - [minimal_compact_study_20seed.json](minimal_compact_study_20seed.json)（`428,847` 字节，`10fd1dbf36b37c5d81097a2e2bf027ab409a10019bca57204009729e50ed9ded`）
   - [minimal_floor_study_20seed.json](minimal_floor_study_20seed.json)（`309,456` 字节，`dadd088f301999c9773b1ea75105c51f537b81c6b24eee5326984f77125b5f0f`）

