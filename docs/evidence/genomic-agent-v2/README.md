# 严格同参数量基因发育异构体研究（`genomic-agent-v2`）

> 所有结果均在隔离开发种子 `5101..5105` 上训练后，严格锁定基因并在未见留出种子 `5201..5220`（`n=20`、全程 `torch.no_grad()`、每次出生重抽全新突触、统计引擎 `continual-stats-v1` $2^{20}$ 精确配对置换 + Holm-Bonferroni）上实测得到。7 份正式证据文件共含 `2,420` 次留出运行记录，`0` 非有限值。

<a id="一句话先说人话结论"></a>
## 1. 一句话先说“人话”结论

在 `genomic-agent-v1` 中，异构模型用了 `674` 个基因组参数（`K=6` 矩阵表），同质基线却只有 `69` 个参数（`K=1`），且每个节点内部还暗藏手写 `W_fast + W_slow` 双迹拆解以及带随机扰动的 `W_err @ pred_err` 注入——那场对比本来就不在同一量级，不能用来说明异构好还是同质好。

在 `genomic-agent-v2` 中，**所有对比模型在成年运行期长成一模一样的 `64` 节点稀疏循环神经图 + `6,332` 个新生单迹突触槽位（全员是有向环循环动力学，不是前馈 MLP）**，全部从零突触 delta 出生，并且把可训基因组参数量**精确卡死在完全相同的整数位**（核心基准 **`280 == 280 == 280 == 280`**；三档缩放 **`140 / 280 / 560`**）。把天平彻底端平后，整晚 7 组 `n=20` 实验把**“细胞异构到底什么时候真有用、什么时候没用甚至反而不如同质”**摸得清清楚楚：

1. **同样 `280` 个基因参数，把预算花在“发育不同细胞”，还是花在“给全脑同质循环图配更复杂的非线性局部改写公式（`homo_rich_rule`）”？**  
   注：`homo_rich_rule` 的大脑本身仍然是 `64` 节点循环神经图，并不是前馈网络；它只是把同样 280 个参数里余下的 `213` 维做成微小的局部突触改写公式去调节每条边怎么更新。实测证明，**把参数花在异构发育上几乎全线显著获胜**（仅在极窄小规模 `140p` 缩为边缘优势、在欠收敛 `560p` 双方共同掉分）：
   - 0 延迟 `CompositionalCausalWorld`（`exp1a`）：`morphogen_hetero` 新规则掌握仅 **`29.20 ± 3.92` 步**，显著快于 `homo_rich_rule` 的 `38.23 ± 5.87` 步（`p_holm = 0.007286`, $d_z = +0.81$），旧规则回访前 3 步命中率 `56.67% vs 31.67%`（`p = 0.0337`），主动探查 $F_1$ `0.5690 vs 0.3518`（`p < 1e-5`）。
   - 变长盲窗 `MultiScaleCausalWorld`（`1, 2, 4` 拍遮蔽黑窗，`exp1b / exp2a`）：`morphogen` 延迟提交准确率 `70.85% / 71.33% vs 59.94%`（`p <= 0.00006`），在 `exp2a` 新规则步数 `109.85 vs 131.53`（`p_holm = 0.03698`）。
   - 6 时代连续反复回访（`exp2c`）：`morphogen` 回访准确率达到 **`77.92%`**，把 `homo_rich_rule`（`27.08%`）甩开 **`+50.83` 个百分点**（`p < 1e-5`, $d_z = +1.92$）。
2. **但是，拿掉规则复杂度差异、只关掉“细胞分化”（`collapsed_homo`，同样 `280` 参数，把形态发生素隐向量压成全脑平均值）以后呢？结论拆成非常干净的两半——不报喜不报忧：**
   - **单一短适应或“有显式事后清零门槛的单一延迟黑窗”里，异构没有占到速度便宜，甚至输给全脑统一慢积分**：在 0 延迟 4 段任务 `exp1a` 里，二者掌握速度完全打平（`29.20 vs 29.07` 步，`p = 0.974`）；在 `MultiScaleCausalWorld`（`exp1b / exp2a`）里，因为单细胞自带由外部强奖赏触发的 `outcome_clear_gate` 清零和足够大的写入增益，`collapsed_homo` 直接把全脑 `64` 个细胞全长成统一的慢时间常数 `τ = 0.912`，在盲窗抗噪与达标速度上**反超异构 `morphogen`（`88.75 ± 8.03` vs `114.08 / 109.85` 步，`p_holm = 0.00747 / 0.03034`）**。这是本次对照中必须直接承认的反超发现。
   - **当任务真正要求“快速学会新规则的同时，还要保住前面反复穿插的多个旧规则”（`exp2c`），或要求“基因组不重训直接迁移到更大体量的成年大脑”（`exp3b`）时，细胞分化产生硬优势**：
     - 6 时代连续回访（`exp2c`）：同样 `280` 参数，适应速度打平（`30.12 vs 33.00` 步，`p = 0.324`），但 `morphogen_hetero` 的旧规则回访前 4 步准确率高达 **`77.92%`**，显著高出 `collapsed_homo`（`55.00%`）**`+22.92` 个百分点**（`p_exact = 0.00384`, $d_z = +0.73$）。原因在于 `morphogen_hetero` 真正分化出了连续的突触遗忘谱（`act_decay ∈ [0.7195, 0.9982]`：一部分细胞专门快速重写适配新规则，另一部分细胞负责低遗忘长期保旧），而 `collapsed_homo` 只能全脑卡死在单一 `0.9942` 折中值上。
     - **0 重训直接放大成年脑体量 `N=32 -> 128`（`exp3b`）**：用 `N=64` 练好的同一套 `280` 维基因组直接发育不同尺寸的成年大脑，0 延迟任务下 `morphogen_hetero` 的旧规则回访率随脑规模一路单调爬升：**`35.00% (N=32) → 56.67% (N=48, 64) → 68.33% (N=96) → 76.67% (N=128)`**（在 `N=128` 领先 `collapsed_homo` `+30.00 pp`, `p = 0.0041`）；多尺度黑窗任务下 `morphogen_hetero` 的达标步数也随体量稳步下降，在 **`N=128` 反超 `collapsed_homo`**（`92.58` vs `95.75` 步，提交准确率 `76.68% vs 75.07%`，回访准确率 `43.75% vs 34.38%`）。
3. **额外机制定位结论**：
   - **为什么早期预测器在黑窗中会拖累异构体？** `exp1b` 显示，关掉世界预测的 `morphogen_no_world_pred` 回访率意外高达全场最高（`55.00%` vs `40.62%`, `p = 0.00745`），原因是 `loss_pred` 对未分离的隐状态 `h_new` 反向求导会惩罚在黑窗持续保持信号的细胞。`exp2a` 验证把预测头输入截断梯度（`h_new.detach()`）+ 放平初始 `tau` 坡度后，`morphogen_hetero_clean_pred` 的步数（`114.08 -> 109.85`）、回访前 3 步（`30.00% -> 38.33%`）及对 `homo_rich_rule` 的 Holm 显著性（`p_holm = 0.03698`）全线改善，且依然保留感官预测降误能力（`+0.2931`）；但它仍未追上 `collapsed_homo`（`88.75` 步），说明更根本的问题还是前面提到的单细胞外部清零捷径让全慢策略占据盲窗红利。
   - **亚群因果敲除（`exp2b`）**：在分化出明确长程骨架与快改写分工的 `multiscale__morphogen_no_world_pred` 上，只静默 25% 最慢突触衰减的“稳固骨架”亚群会让回访掉 `13.75 pp`（`55.00% -> 41.25%`, `p = 0.0115`），而只静默 25% 最快可塑性亚群几乎不伤回访（`51.88%`, `p = 0.5606`）、却重创当前新规则习得（`98.60 -> 128.18` 步, `p = 0.0005`），呈现出清晰的双重因果分离。
   - **基因组并非越大越好（`exp3a`）**：同等 `28` 代演化 + 元梯度预算下，基因组参数从 `140 -> 280 -> 560` 时，`280` 维表现最优（`29.20` 步），盲目扩到 `560` 维反而因搜索维数过宽而退化至 `36.67` 步。

---

<a id="如何消除参数不公"></a>
## 2. 四种严格等参数模型是怎么设计的

全部代码见 [iso_genome.py](../../../experiments/genomic_agent/iso_genome.py)、[v2_organism.py](../../../experiments/genomic_agent/v2_organism.py)、[multi_scale_world.py](../../../experiments/genomic_agent/multi_scale_world.py)、[v2_evolve.py](../../../experiments/genomic_agent/v2_evolve.py)、[v2_evaluate.py](../../../experiments/genomic_agent/v2_evaluate.py) 与 [v2_ablate_and_scale.py](../../../experiments/genomic_agent/v2_ablate_and_scale.py)。

| 比较架构 | 基准/缩放参数量 | 新生突触数 | 把有限基因参数花在哪里 | 与 `v1` 相比切除了哪些隐性捷径 |
|---|---|---|---|---|
| `MorphogenHeteroGenome` (`morphogen_hetero`) | `140 / 280 / 560` | `6,332` | 仅在出生时刻（`t=0`）计算一次的 4D 空间坐标解码器 (`51p`) → 隐特征 `z_i ∈ R^{d_z}` + 细胞/边规则解码器 (`198p`) + 接口全局量 (`31p`)；**成年期跑的仍是纯循环图，完全不用该解码器**，且天然不依赖神经元总数 `N` 可直接跨体量发育 | 去掉 `K×K` 表膨胀；单迹局域突触 `W_rec_delta / W_act_delta`（去掉双迹硬拆）；去掉固定随机 `W_err` 直连扰动，改为精度归一化端口等变惊奇标量 |
| `DiscreteLowRankHeteroGenome` (`hetero_lowrank`) | `280` | `6,332` | `K=6` 离散细胞低秩原型因子分解 (`51p`，带分位数直通采样) + 完全同一套 `229p` 共享解码器与全局量 | 用于与连续形态发生素编码对照“离散类 vs 连续发育场” |
| `CollapsedMorphogenHomoGenome` (`collapsed_homo`) | `140 / 280 / 560` | `6,332` | 结构与代码与 `MorphogenHeteroGenome` **逐字完全相同**，仅在解码前一拍强行把所有神经元隐坐标压成均值 `z = z.mean(dim=0, keepdim=True)` | 全 `140 / 280 / 560` 个参数同样有非零梯度，但所有细胞与连接强行 100% 同质，是最干净的“只去分化、不动架构”因果对照 |
| `IsoParamHomoRichRuleGenome` (`homo_rich_rule`) | `140 / 280 / 560` | `6,332` | **同样的全连接可塑循环图骨干** + 全脑同质基础标量 (`67p`) + 把余下 **`213p`（在 base 档）** 编成一套非线性局部突触改写与神经调质公式（`mod` / `rec_rule` / `act_rule`） | 每个参数同样全部收到非零梯度，专门检验“与其分化细胞角色，不如给所有同质节点配更高级的通用局部学习法则” |

---

<a id="七组盲测完整实测结果"></a>
## 3. 七组 `n=20` 严格盲测实测全表

### 3.1 `exp1a`：0 延迟组合因果流（`280` 基因参数，[exp1a_compositional_280p_20seed.json](exp1a_compositional_280p_20seed.json)）

| 实验臂 (`n=20`, `p=280` / 基线 `p=0`) | `novel_steps_to_mastery` ↓ | `post_switch_return` ↑ | `probe_efficiency` ↑ | `old_return_first3_acc` ↑ | `era0_late_acc` ↑ | `pred_mse_drop` ↑ | 相对 `morphogen_hetero` 主检验 `p_holm` / 其他关键差 |
|---|---|---|---|---|---|---|---|
| **`morphogen_hetero`** | `29.20 ± 3.92` | `+0.3623` | `0.5690` | **`0.5667`** | **`0.9663`** | `+0.4762` | 主比较基准（`dual_perm_max_diff = 0.0`） |
| `hetero_lowrank` | `29.30 ± 4.11` | **`+0.3771`** | `0.5481` | `0.4000` | `0.9207` | **`+0.5554`** | 步数打平（`p_exact = 0.969`）；回访名义低 `16.67 pp` |
| `collapsed_homo` | `29.07 ± 5.38` | `+0.3643` | `0.5727` | `0.4167` | `0.9163` | `+0.5517` | 步数打平（`p_exact = 0.974`）；`old3` 略弱（`-15.00 pp`, `p = 0.072`） |
| `homo_rich_rule` | `38.23 ± 5.87` | `+0.2393` | `0.3518` | `0.3167` | `0.8083` | `+0.4147` | **显著慢于异构**（`+9.03` 步, `p_exact = 0.00182`, **`p_holm = 0.00729`**, $d_z = +0.81$；`old3 -25.00 pp`, `p = 0.0337`） |
| `morphogen_no_world_pred` | `32.90 ± 4.54` | `+0.3385` | `0.5509` | `0.5167` | `0.9428` | `0.0000` | 略慢 `+3.70` 步不显著（`p = 0.149`），不像 `v1` 那样删预测反而变强 |
| `handcrafted_baseline` (`0p`) | `43.45 ± 6.70` | `+0.1664` | `0.1427` | `0.2333` | `0.7605` | `+0.3143` | 显著落后（`p_holm = 0.00056`） |
| `morphogen_frozen_plasticity` | `100.00 ± 0.00` | `-0.3788` | `0.0534` | `0.2000` | `0.2610` | `-0.0090` | 完全失败（`p_holm = 1e-5`） |
| `shuffled_feedback` | `95.12 ± 5.68` | `-0.3287` | `0.0514` | `0.1833` | `0.1595` | `-0.7775` | 置乱阴性对照显著崩盘（`p_exact < 1e-5`） |

### 3.2 `exp1b` 与 `exp2a`：变长盲窗延时世界及预测梯度分离（`280` 基因参数，[exp1b_multiscale_280p_20seed.json](exp1b_multiscale_280p_20seed.json) · [exp2a_multiscale_pred_detach_20seed.json](exp2a_multiscale_pred_detach_20seed.json)）

在 `MultiScaleCausalWorld`（5 时代共 `840` 拍，每次刺激或试探后插入随机 `1 / 2 / 4` 拍带干扰噪声的全黑等待窗，在无外部提示的 `READY` 时刻才准作答）：

| 实验臂（均源于 `n=20` 统一盲测，括号为演变后 $\tau$ 分布） | `novel_steps_to_mastery` ↓ | `delay_commit_acc` ↑ | `revisit_first4_acc` ↑ | `old_return_first3_acc` ↑ | `probe_efficiency` ↑ | `pred_mse_drop` ↑ | 说明 |
|---|---|---|---|---|---|---|---|
| **`collapsed_homo`** (`τ=0.912`) | **`88.75 ± 8.03`** | **`0.7582`** | `0.4188` | `0.4167` | **`0.5053`** | `+0.3031` | 受益于外部 `outcome_clear_gate`，全脑慢整合在单向盲窗速度**显著胜出**（相对 `clean_pred` `p_holm = 0.03034`） |
| `morphogen_no_world_pred_orig` (`τ=0.875..0.918`) | `98.60 ± 13.48` | `0.7281` | **`0.5500`** | **`0.5000`** | `0.4908` | `0.0000` | 全场**多时代回访最高**（相对原全配 `+14.37 pp`, `p = 0.00745`；相对 `clean_pred` `p = 0.0111`） |
| **`morphogen_hetero_clean_pred`** (`exp2a`, `τ=0.846..0.911`) | `109.85 ± 15.07` | `0.7133` | `0.4000` | `0.3833` | `0.4782` | `+0.2931` | 截断 `loss_pred` 向 `h_new` 求导后，相比原耦合版更快、更准且显著击败 `homo_rich_rule`（`p_holm = 0.03698`） |
| `morphogen_hetero` (原耦合版 `exp1b`, `τ=0.319..0.922`) | `114.08 ± 15.16` | `0.7085` | `0.4062` | `0.3000` | `0.4744` | `+0.2840` | 未截断预测梯度把部分单元压成漏电快细胞，导致延迟表现与回访双受损 |
| `hetero_lowrank` (`exp1b`, `τ=0.145..0.912`) | `110.58 ± 12.01` | `0.6869` | `0.4313` | `0.4833` | `0.4699` | `+0.1493` | 在 `exp1b` 优于原全配的 `old3`（`+18.33 pp`, `p = 0.0293`） |
| `homo_rich_rule` (`exp1b / exp2a`, `τ=0.672`) | `131.53 ± 16.11` | `0.5994` | `0.3125` | `0.2667` | `0.3804` | **`+0.3113`** | 同参数局部改写公式对照在高延迟下明显掉队（延迟准确率比 `clean_pred` 低 `-11.39 pp`, `p = 0.00006`） |
| `morphogen_zero_h_delay` (`READY` 前强行清 `h`) | `190.00 ± 0.00` | `0.2693 / 0.2628` | `0.2562 / 0.2437` | `0.1833 / 0.2167` | `0.1737 / 0.1560` | — | **因果工作记忆铁证**：清空延迟期间胞体活动即跌回纯猜测（`p < 1e-6`） |
| `handcrafted_baseline` (`0p`) | `189.10 ± 1.88` | `0.2664` | `0.2875` | `0.2833` | `0.0765` | `+0.1664` | 手工固定参数三因子完全无法维持黑窗决策 |

### 3.3 `exp2c`：6 时代连续反复回访因果流（`280 == 280 == 280`，[exp2c_continual_revisit_6era_20seed.json](exp2c_continual_revisit_6era_20seed.json)）

按 `r0 -> 未见r1 -> 突袭回访r0 -> 未见反转r2 -> 回访r1 -> 再回访r0` 连续不间断运行 `555` 拍：

| 实验臂 | 演化后遗忘/时间尺度谱 (`act_decay` / `τ`) | `novel_steps_to_mastery` ↓ | **`revisit_first4_acc`** ↑ (核心保旧) | `old_return_first3_acc` ↑ | `delay_commit_acc` (全后期总准) ↑ | `probe_efficiency` ↑ | 相对 `morphogen_hetero` 统计检验 |
|---|---|---|---|---|---|---|---|
| **`morphogen_hetero`** (`280p`) | `act_decay ∈ [0.7195, 0.9982]`<br>`τ ∈ [0.086, 0.660]` | **`30.12 ± 4.55`** | **`0.7792`** | **`0.7583`** | **`0.9059`** | **`0.5822`** | `dual_perm_max_diff = 0.0`；全场唯一同时保住 78% 三次反复回访与 91% 后期准确率 |
| `collapsed_homo` (`280p`) | 全脑锁定 `act_decay = 0.9942`, `τ = 0.192` | `33.00 ± 5.60` | `0.5500` | `0.5667` | `0.8584` | `0.5539` | 学新不慢（`p = 0.324`），但 **`revisit_first4_acc` 暴跌 `-22.92 pp`（`p_exact = 0.00384`, $d_z = -0.73$）**，`old3` 跌 `-19.17 pp`（`p = 0.0489`），总准确率跌 `-4.76 pp`（`p = 0.00321`） |
| `homo_rich_rule` (`280p`) | 全脑锁定 `act_decay = 0.9633`, `τ = 0.356` | `31.77 ± 4.79` | `0.2708` | `0.2500` | `0.7084` | `0.3156` | 几乎全部遗忘旧规则：**`-50.83 pp`（`p_exact < 1e-5`, $d_z = -1.92$）** |
| `handcrafted_baseline` (`0p`) | 固定标量 | `42.12 ± 6.68` | `0.2708` | `0.2750` | `0.6137` | `0.1839` | 全面显著落后（`p <= 0.0015`） |
| `shuffled_feedback` | — | `91.38 ± 8.25` | `0.2458` | `0.2667` | `0.2795` | `0.0871` | 因果反馈置乱完全崩盘 |

### 3.4 `exp2b`：发育后 25% 细胞亚群定向因果静默（[exp2b_cell_lesions_20seed.json](exp2b_cell_lesions_20seed.json)）

按每个发育后模型的实际 `τ` 与有效改写速度 `plastic_speed = act_lr * (1 - act_decay)` 切出最极端 25%（`16/64`）神经元在成年期清零 `h`，并与同尺寸 `4` 组随机静默 25% 均值的 `drop_random_25pct` 做配对对比：

- **`multiscale__morphogen_no_world_pred`（清晰双重因果分离）**：
  - 完整模型：`steps = 98.60`，`delay_commit_acc = 0.7281`，`revisit_first4_acc = 0.5500`（`old3 = 0.5000`）。
  - **敲除“慢遗忘骨架”四分位 (`drop_scaffold_25pct`, `act_decay=0.9966, ps=0.0014`)**：**回访暴跌 `-13.75 pp` 至 `0.4125`（`p_exact = 0.0115`），`old3` 跌 `-11.67 pp` 至 `0.3833`**（显著重于敲除快可塑性群与随机 25% 敲除 `-6.25 pp`），而当前习得只退化到 `115.08` 步（与随机 25% `116.56` 步持平）。
  - **敲除“快重写塑料”四分位 (`drop_fast_plast_25pct`, `act_decay=0.9591, ps=0.0376`)**：**回访基本不受伤（`0.5188`, `p = 0.5606`；`old3 = 0.5500` 甚至未掉）**，但**当前新规则掌握步数严重恶化至 `128.18` 步（`+29.57` 步, `p_exact = 0.0005`）、`delay_commit_acc` 骤降 `-8.78 pp`（`p = 0.0001`）**。
- **`multiscale__morphogen_hetero_coupled_orig` vs `clean_pred`**：原耦合版静默 `25%` 最快漏电 `τ` 单元甚至**名义改善步数（`114.08 -> 108.33`）与回访（`0.4062 -> 0.4375`）**，印证此前漏电快细胞反成了黑窗干扰源；而在 `clean_pred` 分离版中，敲除任意子群都会退化，且同样可见 `drop_scaffold_25pct` 最低拉低 `old3`（`0.3833 -> 0.2833`）和 `rev4`（`0.4000 -> 0.3438`）。
- **`v1_compositional__morphogen_hetero`**：4 段短程任务中只有敲除最快 `25%` 感官-响应细胞 `drop_fast_tau_25pct` 引起轻度退化（`29.20 -> 33.83` 步，`delay_acc -1.90 pp`, `p = 0.0467`），说明单程速学主要依赖前段快响应细胞群，长程骨干的必要性只在长时多回访流中显形。

### 3.5 `exp3a`：跨 4 倍基因组参数规模的严格等参数曲线（`140 / 280 / 560`，[exp3a_isoparam_scaling_20seed.json](exp3a_isoparam_scaling_20seed.json)）

全部三档均通过严格整数参数一致断言与 `dual_perm_max_diff = 0.0`：

| 参数量档位 | `morphogen_hetero` 步数 / `old3` | `collapsed_homo` 步数 / `old3` | `homo_rich_rule` 步数 / `old3` | 该参数尺度下的真实结论 |
|---|---|---|---|---|
| **`small` (`140p`)** | `30.20 ± 3.95` / `0.3833` | `29.90 ± 4.92` / `0.3667` | `34.85 ± 4.27` / `0.2500` | `140` 维下 `morphogen_hetero` 与 `collapsed` 速学打平，仍比 `homo_rich_rule` 快 `4.65` 步（`p_exact = 0.0367`, `p_holm = 0.0734`） |
| **`base` (`280p`)** | **`29.20 ± 3.92`** / **`0.5667`** | `29.07 ± 5.38` / `0.4167` | `38.23 ± 5.87` / `0.3167` | **最佳平衡点**：速学显著击败 `homo_rich_rule`（`p_holm = 0.00364`, $d_z = +0.81$），旧规则保留名义领先两组对照 `15–25 pp` |
| **`large` (`560p`)** | `36.67 ± 4.51` / `0.3500` | **`29.05 ± 4.93`** / `0.3500` | `35.40 ± 5.32` / `0.2500` | **演化优化容量天花板**：固定 `28` 代进化预算下把潜空间从 `d_z=3` 盲目扩到 `7`（`560p`）反而难收敛，被塌缩均值后的 `collapsed_homo` 名义反超（`p_exact = 0.0483`, `p_holm = 0.1449`） |

### 3.6 `exp3b`：发育基因组“0 重训”跨脑体量零样本迁移（`N_train=64 -> N_eval=32..128`，[exp3b_zeroshot_body_scale_20seed.json](exp3b_zeroshot_body_scale_20seed.json)）

直接取出 `N=64` 学成的 `280` 维基因组，在不做任何梯度或演化微调（`torch.no_grad()`）的条件下发育出 **`32`（`2,172` 突触）到 `128`（`20,796` 突触）神经元** 的成年个体：

- **`CompositionalCausalWorld`（0 延迟）**：
  - `morphogen_hetero` 的旧规则保持 `old_return_first3_acc` 随神经元数量增加稳定单调飙升：**`35.00% (N=32) → 56.67% (N=48) → 56.67% (N=64) → 68.33% (N=96) → 76.67% (N=128)`**；在 `N=128` 上显著领先 `collapsed_homo`（`46.67%`, `+30.00 pp`, `p = 0.0041`）与 `homo_rich_rule`（`28.33%`, `+48.33 pp`, `p = 0.0001`）。
  - 等参数普遍规则网 `homo_rich_rule` 在 `N=128` 显著泛化崩塌（步数从 `38.23` 恶化到 **`48.83`**, `p = 0.0009` vs `morphogen`），证实按 `phi(s_i)` 解码连续形态发生素场的体量可迁性。
  - 等变精度注记：`N=48, 64, 96` 与 `multiscale` 全尺寸（`N=32..128`）上 `dual_perm_max_diff` 均为 `0.0`；`v1_compositional` 在 `N=32` 为 `0.0001`，在最大体量 `N=128` 因单精度浮点张量内积重排后有 3 个种子（`5202/5208/5216`）在贴近均分的 `argmax` 动作处发生离散跳转，出现轨迹级 `0.402–1.289` 漂移（其余 17 个种子 $< 0.049$，多在 `1e-4..1e-2` 量级）。
- **`MultiScaleCausalWorld`（变长黑窗）**：
  - `morphogen_hetero_clean_pred` 随脑体积增大一路加速：**`131.93 (N=32) → 110.20 (N=48) → 109.85 (N=64) → 97.97 (N=96) → 92.58 (N=128)` 步**；
  - 从训练尺寸 `N=64` 上落后 `collapsed_homo`（`109.85 vs 88.75`），到更大神经池 **`N=128` 时反超 `collapsed_homo`**（`92.58` vs `95.75` 步，提交准确率 `76.68% vs 75.07%`，回访准确率 `43.75% vs 34.38%`, `p = 0.0761`），同时以 `42.00` 步绝对优势大胜 `homo_rich_rule`（`134.57` 步, `p = 0.0002`）。

---

## 4. 下一步真正卡住瓶颈的地方在哪里

`genomic-agent-v2` 已经用严格同参数对照洗掉了 `v1` 的规模混淆，也精确画出了异构发育的有效边界与失效区间。接下来最值得推进的三件事：
1. **把出生坐标线性解码器换成真正的“局部基因调控网络 + 邻居扩散自组织”**：彻底连“出生发育解码”本身的两层矩阵投影也拿掉，让神经元通过少量共享基因互相激活/抑制和邻居扩散自己分化成形。
2. **拿掉 `outcome_clear_gate` 这条由外部显著奖赏驱动的“全脑同步清零”拐杖**：看异构网络在多尺度交错时间窗中，能不能单纯依靠自身快抑制神经元与循环动力学的自然竞争完成试用间清零（预期届时 `collapsed_homo` 将无法再用全脑 `τ=0.912` 一招通吃）。
3. **提升高维发育编码（`≥ 560p`）的演化搜索效率**：解决 `exp3a` 暴露的“基因组参数翻倍到 560 后在同代演化预算下反而不如 280”的优化瓶颈。

---

## 5. 完整复现指南与产物校验

1. **环境与隔离条件**：Windows PowerShell 5.1，根目录 `f:\agi` 激活 `.venv`（支持 `--device cuda` 或 `--device auto`）；全部实验演化仅接触 `DEV_WORLD_SEEDS = (5101..5105)`，成年期锁定在 `EVAL_WORLD_SEEDS = (5201..5220)`（全 `torch.no_grad()`）。
2. **运行离线 CPU 回归单测（`7` 项，涵盖 `140/280/560` 参数一致性、双端等变与黑窗隔离）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_genomic_agent_v2.py
   ```
3. **复现第一阶段主线基准 `exp1a` 与 `exp1b`（各导出至 `data/genomic-agent-v2/`）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind v1_compositional --tier base --device cuda --output data/genomic-agent-v2/exp1a_compositional_280p_20seed.json
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind multiscale --tier base --device cuda --output data/genomic-agent-v2/exp1b_multiscale_280p_20seed.json
   ```
4. **一键复现第二+三阶段完整消融、敲除、6 时代回访、参数缩放与跨体量缩放（`exp2a ~ exp3b`）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_ablate_and_scale --exp all --device cuda --data-dir data/genomic-agent-v2 --ckpt-dir data/genomic-agent-v2/checkpoints
   ```
   > 若只想单跑某一子集，可将 `--exp all` 替换为 `2a`、`2b`、`2c`、`3a` 或 `3b`；已有的 `21` 个检查点保存在本机 `data/genomic-agent-v2/checkpoints/`。
5. **正式归档 JSON 与 SHA-256 校验清单（7 份，共 `2,420` 次留出运行）**：
   - [exp1a_compositional_280p_20seed.json](exp1a_compositional_280p_20seed.json)（`160,732` 字节，`65e4a18b37bb4061d11d5ec1b32fc382458f40424ecb7d82c2b7119a9256dc50`）
   - [exp1b_multiscale_280p_20seed.json](exp1b_multiscale_280p_20seed.json)（`195,041` 字节，`d12cb7c92639beaddfe6ff6ac3fe5af32df408f6d803b7fe49155b7f28df2dee`）
   - [exp2a_multiscale_pred_detach_20seed.json](exp2a_multiscale_pred_detach_20seed.json)（`194,236` 字节，`e173525a66c45e65f6dcd3f1618f4d378babcef669bbcf2b4777cb7147d99f4f`）
   - [exp2b_cell_lesions_20seed.json](exp2b_cell_lesions_20seed.json)（`461,276` 字节，`9945f7c1dd91e5283aabcc00b9f60a32f80ff8597ae639ed20c2bd7f17bb3eb9`）
   - [exp2c_continual_revisit_6era_20seed.json](exp2c_continual_revisit_6era_20seed.json)（`121,914` 字节，`127fd2c1b3ba4af94aeb26fb2d0112055a64b988f246a70d5b639a620747b3c0`）
   - [exp3a_isoparam_scaling_20seed.json](exp3a_isoparam_scaling_20seed.json)（`296,733` 字节，`c2a7250ed33cc97f753589a69d7844e0408146911c3f731190f5afd04b9801b0`）
   - [exp3b_zeroshot_body_scale_20seed.json](exp3b_zeroshot_body_scale_20seed.json)（`881,356` 字节，`df88ee3bf2c3da147f1a4ec20f9de5ef1faf2ae92de3ca540448d4b0ae5fb0cd`）

