# 项目核心主文档：架构、死规矩、拐杖台账与演进路线

> **本页是项目的唯一现行核心文档**（更新于 2026-12-01）。打开这一页就能看清：**我们在造什么、有哪些红线不能碰、当前主线模型每一步到底怎么算、代码里还留着哪几根“人工拐杖”、接下来一步步怎么往真自组织推进，以及整个精简后仓库每个目录的现行分工。**
>
> - 全局研究结论与证据总表见 [agi.md](../agi.md) · 历轮实验数字索引见 [experiments.md](experiments.md) · 参考文献核验见 [reference.md](reference.md) · 盲测数据见 [v3 阶段 1.5 报告](evidence/genomic-agent-v3/README.md) · [v2 证据报告](evidence/genomic-agent-v2/README.md)。
> - 2026-12-01 之前的十月–十一月历史机制复核表、早期草稿、单轮旧报告、`src/test` 旧脉冲框架与旧实验包已完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`（需要核对时执行 `git checkout archive/pre-v3-2026-12-01` 即可完整检出）。

---

<a id="研究目标"></a>
<a id="愿景建议与证据的层次"></a>

## 一、核心目标与六条死规矩

我们最终要验证的问题只有一句大白话：**一个出生时没有任何任务记忆的稀疏循环神经图，能不能只靠随身带的一小段压缩基因组发育出不同角色的神经元，然后在断掉反向传播的连续生活流里，自己边试探、边预测、边改写突触——实现旧规则保得住、新处境越学越快、体量放大还能直接迁移？**

为了防止跑着跑着为了刷分走偏（或者用外部提示/大网络充数），以下**六条死规矩**适用于现行及后续所有主线模型，任何实验只要违反任意一条，哪怕测试分数再高也不算数：

1. **脑主体必须是带状态的有向稀疏循环神经图，不许退回前馈 MLP 充数**  
   神经元按稀疏有向环连在一起、状态 `h` 跨拍连续演化。前馈网络只允许偶尔用来对比基线，绝不能取代循环图主体；如果用固定参数的对照模型配平总参数量，只能调小规模同构规则函数，且必须在文档里直接标明“只是同参数对比靶子”。
2. **基因组只编码“发育与改写规律”，绝不存储任何任务权重**  
   基因组参数量必须远小于脑体连接数（如 `280` 基因参数发育 `6,332` 条突触，或零样本放大到 `20,796` 条突触）。每次出生必须用全新 `birth_seed` 从零随机重抽连接拓扑与初始权重，严禁跨生命继承任务权重背题。
3. **成年期彻底断奶，100% 关闭反向传播**  
   演化搜索与截断元梯度（Meta-TBPTT）只准发生在开发种子上的胚胎/基因阶段；一旦进入成年生命与留出测试集（`5201..5220`），全程锁定在 `torch.no_grad()` 内逐拍演化，严禁调用任何梯度反向传播、离线回放队列或外层演化微调。
4. **严禁时代/任务边界提示，必须通过感官+动作双端精确等变**  
   环境流不断电、不重置状态、不给 `era_id`；每次运行独立随机打乱感官端口与动作通道排列，必须通过同时打乱两边端口的 `dual_perm` 检验，以及真实反馈置乱退化为随机水平的 `shuffled_feedback` 阴性对照。
5. **异构与同质对比必须“严卡等参数、等突触、等训练预算”**  
   像 `v1` 中“674 维打 69 维、同质节点却暗带快慢双迹”那种不对等比较一律作废。异构与同质对照必须在基因参数总数、成年突触槽位数和开发评估次数上精确对齐；打平或被反超的实验必须照实写进报告，绝不挑有利环境藏拙。
6. **必须把“当前状态 `h` 在记忆”、“长期突触 `W_delta` 在巩固”和“跨环境迁移”拆开做因果检验**  
   能靠隐藏状态 `h` 撑过短黑窗（用延迟前清零 `h` 的 `zero_h_on_delay` 检验）不等于学会长期保留；长期保留（突袭回访首 3–4 步命中率）必须结合亚群定向敲除或无重训跨体量迁移验证。

---

<a id="路线演进与放弃手工补丁的原因"></a>

## 二、为什么淘汰手工补丁、转向基因发育异构图

在 11 月下旬的 `self-evolving-v1 ~ v6` 与 `continual-standard-v1` 中，我们依次试过特征值封顶的正交子空间投影、人工快慢权重双分、学习进度好奇心、双隔室顶树突、互补 PoU 解锁与无回放睡眠等一连串**手工设计的局部规则**（详见 [v6 证据报告](evidence/self-evolving-v6/README.md) 与 [外标基线报告](evidence/continual-standard-v1/README.md)）。这些补丁在各自针对的问题上拿到过实打实的提升（例如 PoU 清除了 `A=8` 掌握期负迁移、并在高干扰 `seq_pmnist_delay` 跑赢同骨架 BPTT），但也清晰碰到了手工规则的上限：

- 每堵一个洞都要再叠一层人工阈值与特设系数；在一个任务上拉松正则换取流形可塑性，在另一个任务上就变成遗忘代价（例如无回放睡眠冲刷早先记忆，反而让总体保持低于关掉睡眠）。
- 全脑神经元共享同一套人工规则与时间常数，没法按环境需要自发分成“管瞬时反应、管黑窗保持、管快速改写、管稳固不遗忘”的不同细胞群落。

所以项目转向**基因发育异构体**：第一代 [genomic-agent-v1](evidence/genomic-agent-v1/README.md) 跑通了“短基因 + 成年无反传自修改”，但留有 `674` vs `69` 参数不等、双迹硬拆和误差直连污染；第二代 [genomic-agent-v2](evidence/genomic-agent-v2/README.md) 把所有对照严丝合缝卡进同一参数量与单迹动力学，正式画出当前系统的能力边界与待拆除拐杖；第三代 [genomic-agent-v3（阶段 1 & 1.5）](evidence/genomic-agent-v3/README.md) 已拆净 `C1 + C2 + C3` 并全面通过严格同参无拐杖硬验收，正准备推进阶段 2–3（拆 `C4`）。

---

## 三、当前主线模型（`genomic-agent-v2`）真实工作图景

下面直接对照源码 [iso_genome.py](../experiments/genomic_agent/iso_genome.py) 与 [v2_organism.py](../experiments/genomic_agent/v2_organism.py)，把当前主线模型怎么出生、每拍怎么算，一五一十写清，不需要再去翻上千行代码：

### 3.1 从基因到成年大脑（`t = 0` 出生发育，之后基因冻结）

以基准档 `280` 基因参数为例（缩放档位分别为 `"small"=140`, `"base"=280`, `"large"=560`）：

| 部件 | 参数量 (`base`) | 在模型里到底算什么 | 关键代码位置 |
|---|---|---|---|
| **发育坐标编码器** (`morph_w1/b1/w2/b2`) | `51` | 目前按固定的 4D 空间坐标 $\phi(s_i)$ 做两层 `tanh` 映射得到每个神经元特征 $z_i \in \mathbb{R}^{3}$（`collapsed_homo` 仅在此步把 $z_i$ 取全脑均值变成全同质；`hetero_lowrank` 用 $K=6$ 低秩原型替代） | [iso_genome.py](../experiments/genomic_agent/iso_genome.py#L273-L326) |
| **细胞规则解码器** (`cell_w/b`) | `108` | 把 $z_i$ 解码为每个细胞的 `27` 项物理与可塑性通道：时间常数 `tau` ∈ `(0.03, 0.94)`、E/I 极性 `ei_sign`、稳态目标/速率、感官/惊奇/预测/动作/传出/清零门控、各类学习率与遗忘率 `act_decay` ∈ `(0.55, 0.999)`、3D 调质发射/读取投影 | [iso_genome.py](../experiments/genomic_agent/iso_genome.py#L186-L210) |
| **边规则解码器** (`edge_post/pre/bilin/b`) | `90` | 按 $(z_i, z_j, z_i \odot z_j)$ 双线性解码每对连线的 `9` 项规律：连边概率 `conn_prob`、初值方差 `init_std`、资格迹衰减 `elig_lambda`、循环突触遗忘 `rec_decay`、学率 `rec_lr`、Oja 衰变及 3D 调质灵敏度 | [iso_genome.py](../experiments/genomic_agent/iso_genome.py#L213-L263) |
| **对称全局与调质参数** (`_GlobalInterfaceParams`) | `31` | 控制 3 维全局调质的来源权重（奖励、TD RPE、预测惊奇）、温度、动作值阻尼 `act_val_damp`、侧向抑制系数 `lat_inh_gain / lat_std_gain` 及界面初始化尺度 | [iso_genome.py](../experiments/genomic_agent/iso_genome.py#L137-L183) |
| **同质局部公式对比对照** (`homo_rich_rule`) | 同样 `280` | 一样长出 `64` 节点循环图，细胞/边标量全脑完全相同（`67` 维），余下 `213` 维用于全局统一非线性突触改写与调质公式，仅作等参数对照组 | [iso_genome.py](../experiments/genomic_agent/iso_genome.py#L399-L478) |

出生时按全新 `birth_seed` 对着这些概率和方差采样生成 **`6,332` 个新生突触槽位**（在 `N=64, P=12, A=5` 下：`W_rec_init` 4096 + `W_in_init` 768 + `W_pred_init` 768 + `W_act_init` 320 + `W_eff_init` 320 + `W_pred_act_init` 60），全部在线可塑差值 `W_*_delta` 从全零起跑。

### 3.2 成年每拍生命周期的四步递推（全在 `torch.no_grad()` 内）

1. **算感官预测误差与端口等变惊奇标量**（[v2_organism.py](../experiments/genomic_agent/v2_organism.py#L217-L234)）：  
   计算下一拍实际输入与上一拍内部预测的差值 `pred_err = x_t - prev_x_pred`，用逐端口滑动方差 `err_var_ema` 做精度归一化后聚合成标量惊奇 `surprise_signal`（取代 `v1` 会扰乱胞体驱动的 `W_err @ pred_err`）。
2. **漏积分循环体细胞更新 + 侧向竞争**（[v2_organism.py](../experiments/genomic_agent/v2_organism.py#L236-L261)）：  
   汇入上拍残留隐态 `h_carried`、循环电流 `W_rec_eff @ h_carried`、感官电流、惊奇驱动、上拍动作传出副本 `W_eff @ prev_a`、3D 调质及慢稳态偏置 `b_homeo`；扣减全脑均值与标准差竞争（`lat_inh_gain`, `lat_std_gain`）后通过 `tanh(relu(z_thr))` 与细胞自身 `tau` 更新 `h_new`（其中 `h_carried` 目前挂有一根受大额奖赏触发的 `outcome_clear_gate`，见下节拐杖台账 `C2`）。
3. **广播三维全局神经调质 $m_t$**（[v2_organism.py](../experiments/genomic_agent/v2_organism.py#L263-L292)）：  
   按群体神经元投影发射 `m_pop`、当前奖励 + TD 下一状态估计 `td_gamma * V_next`、以及奖赏预测误差 `rpe` 和 `surprise_signal` 共同驱动 `m_new`。
4. **单迹局部突触就地改写与下一拍预测/动作采样**（[v2_organism.py](../experiments/genomic_agent/v2_organism.py#L294-L433)）：  
   - 循环边 `W_rec_delta`：受 3D 调质门控的三因子资格迹 + 逐边遗忘率 `rec_decay` + Oja 稳态收缩；
   - 动作读出边 `W_act_delta`：在奖赏事件帧更新，结合事件均值方差标准化后的 `read_feat`、逐细胞遗忘谱 `act_decay` 与资格迹 `E_act`（异构模型正是在这一步自发分化出低遗忘保旧骨架与高更新适应群）；
   - 输入边 `W_in_delta`（Oja）与预测边 `W_pred_delta / W_pred_act`（归一化 Delta 规则；在 `detach_pred_from_h=True` 时切断训练期预测误差向 `h_new` 求导以保护黑窗保持）。

### 3.3 `genomic-agent-v2` 已经查明的真实边界（7 组 `n=20` 共 `2,420` 次留出运行）

| 实验场景 | 异构 (`morphogen_hetero`) 到底表现如何 | 真实结论与机制含义 |
|---|---|---|
| 0 延迟 4 段组合流（`exp1a`, `280p`） | 掌握 `29.20` 步，显著赢过 `homo_rich_rule`（`38.23`, `p_holm=0.0073`）；与去分化 `collapsed_homo` 速度打平（`29.07`, `p=0.974`），回访名义占优（`56.67% vs 41.67%`） | 等参数下异构明显强于同质复杂局部公式；但单期短速学本身不逼出分化优势 |
| 变长 `(1,2,4)` 盲窗（`exp1b / exp2a`, `280p`） | 显著击败 `homo_rich_rule`（延迟准 `71.33% vs 59.94%`, `p=0.00006`），清零延迟 `h` 直接跌回 `26.28%`；但**显著输给全脑慢细胞 `collapsed_homo`（`88.75 vs 109.85`, `p_holm=0.0303`）** | **暴露拐杖 `C2` 后果**：因为外部 `outcome_clear_gate` 替每个细胞在试用末自动清零，`collapsed_homo` 直接全员拉成 `τ=0.912` 占尽单一盲窗便宜 |
| 6 时代连续反复回访（`exp2c`, `280p`） | 学新速度与 `collapsed_homo` 打平（`30.12 vs 33.00`, `p=0.324`），**旧规则反复回访 `77.92%` 大胜 `collapsed_homo`（`55.00%`, `p=0.00384`）与 `homo_rich_rule`（`27.08%`, `p<1e-5`）** | 证实**“既要学新快、又要多轮回访保旧”时，细胞遗忘谱分化（`act_decay ∈ [0.7195, 0.9982]`）是硬优势** |
| 25% 亚群因果静默（`exp2b`） | 在高保留分化体 `no_world_pred` 上：静默慢骨架伤回访 `-13.75 pp`（`p=0.0115`），静默快塑群保住回访（`51.88%`）却重创学新（`+29.57` 步, `p=0.0005`） | 直接从因果干预层面证明了慢保持亚群与快重写亚群的功能双重分离 |
| 等参规模曲线（`exp3a`, `140/280/560p`）与 0 重训扩脑（`exp3b`, `N=32..128`） | `280p` 表现最优（`560p` 在同代演化预算下退化到 `36.67` 步）；`N=64` 基因组零重训扩到 `N=128` 时旧规则保持涨到 `76.67%` 并在盲窗反超 `collapsed_homo`（`92.58 vs 95.75`） | 证明连续发育编码支持零样本跨体量扩展，同时暴露高维基因组（`>=560p`）演化效率瓶颈 |

### 3.4 `genomic-agent-v3`（阶段 1 & 1.5）拆拐杖改造与真实实测（3 组 `n=20` 盲测）

源码实现见 [v3_genome.py](../experiments/genomic_agent/v3_genome.py)、[v3_organism.py](../experiments/genomic_agent/v3_organism.py) 与 [v3_run_experiments.py](../experiments/genomic_agent/v3_run_experiments.py)，全细节数据见 [v3 证据报告](evidence/genomic-agent-v3/README.md)。核心机制把 `C1 + C2 + C3` 一次拆净，同时把全部对比模型卡进精确 **`280 == 280 == 280`** 基因参数与 **`81` 节点（`P=12, N=64, A=5`）统一有向图 `6,332` 突触槽位**：

1. **无坐标 GRN 自组织与成年结构更新（拆 `C1`）**：取消 `soma_pos`，每个内部细胞仅靠 `12` 步局部反应-扩散网（Turing / Notch-Delta 环）从独立高斯微扰自主分化；`S/M` 接口采用固定正交隐向量，节点解码增广 1 维边界标识 `b_feat`，边解码采用 `H_e=6` 非线性 MLP（`tanh(W_post z_post + W_pre z_pre + b)`，沿 `h4` 解耦反相关快慢读写谱、沿 `h5` 增强兴奋性 `E->M` 投影）；成年期每 `40` 拍在 `torch.no_grad()` 下按 `U_struct` 共激活潜能与 `struct_turnover_logit` 完成恒边数 `topk` 剪除与完整 Dale 量级萌发（`exp1` `19` 次、`exp2` `20` 次）。
2. **单胞体三相皮层 $\gamma$ 分流周期（拆 `C2`）**：拔掉外部 `outcome_clear_gate`，采用单胞体快时间常数门槛 `fast_rc = (1 - tau_i)^2`、严格 `I->I` Dale 极性、纯 GABA 能分流电导 `g_gaba = relu(-w_rec_ii) @ h_phasic`（温和不应期 `0.04 * h_phasic`）与奖惩幅度耦合的觉醒度 `rpe_sal = |rew| * |rpe_in|`，彻底杜绝无奖惩帧误清工作记忆及慢速全抑 `0E/64I` 作弊，同时保持 `279` 项全非零可微梯度。
3. **单图统一可塑性与稳健读写（拆 `C3`）**：感官 `S`、内部 `I`、动作 `M` 同居一张 `(81, 81)` 有向图，`const_teach_gain` 严格限制在 `post == S`（两侧公平对齐），预测误差由 `I -> S` 回投给出；读出归一化融合群体平滑方差 `0.25 * h_rew_var + 0.75 * var_pop`，并在 `p=12 / a=5` 接口端口点积采用 FP64 累加消除端口顺序引起的舍入放大。

**阶段 1.5 三组 `n=20`（`5201..5220`，全程 `torch.no_grad()`）盲测通过硬验收**：
- **混合流 `exp1` 与纯黑窗 `exp2` 双线正面碾压**：全员保持 **`dual_perm_max_diff = 0.0`**、全部阴性对照按 $p_{\text{holm}}=1.3\times 10^{-5}$ 崩盘、且三组 `audit_flags` 中竞品胜过或打平项全为 `[]`。在 `exp1` 上，`v3_grn_hetero`（`35E / 29I`, `τ ∈ [0.0780, 0.9109]`）取得 **`post_switch_return = +0.1407 ± 0.0106`**、`novel_steps = 72.08`、`revisit_first4_acc = 0.6479`、`zero_delay = 0.8284`、`long_delay = 0.8101`，显著击败 **`v3_collapsed_homo`**（`-0.0185`, 差 `+0.1592`, **`p_holm = 1.3e-5`**）与 **`v3_homo_rich_rule`**（`-0.0489`, 差 `+0.1896`, **`p_holm = 1.3e-5`**）；在纯黑窗 `exp2` 上，`v3_grn_hetero`（`36E / 28I`, `im_decay_span = 0.1578`）以 **`+0.0769` / 盲窗准率 `0.7098`** 同时显著击败 **`v3_collapsed_homo`**（`+0.0272`, **`p_holm = 1.3e-5`**）和 **`v3_homo_rich_rule`**（`+0.0043`, **`p_holm = 1.3e-5`**）。
- **因果分工与零样本扩缩，及如实保留的边界**：`exp3` 中 25% 敲除验证了 **`drop_fast_plast`**（`-0.1140`, `p_holm = 8e-6`）与 **`drop_scaffold`**（`-0.0587`, `p_holm = 8e-6`）的关键作用，`N=32 -> 128`（`2,172 -> 20,796` 突触）全部 5 个体量尺度异构体均排名第一（`p_holm = 4e-6`，`+0.0882 -> +0.1614`、`revisit_first4` 升至 `0.7271`）。同时如实记录：`no_turnover` 在 `N=64` 仍与完整开启周转统计打平（`p_holm = 0.837 / 0.293`），`drop_inhibitory` 因余下 `13` 颗快抑细胞分布式冗余主回报未显著掉落（`p_holm = 0.398`），`exp1` 中 `pred_mse_drop`（`+0.0481`）低于两条同质臂。

---

<a id="实现选择仍然开放"></a>

## 四、“人工拐杖”与技术债演化台账（`C1–C4`）

| 编号 | 状态 | 代码现状与演化记录 | 留下的核心问题 / 后续要求 |
|---|---|---|---|
| ~~**`C1`**~~ | **阶段 1/1.5 已拆** | `v3_genome.py / v3_organism.py` 已全面移除 4D `soma_pos` 查表与出生静态拓扑，替换为 **12 步无坐标 GRN 自组织分化 + `H_e=6` 非线性边解码 + 恒边数共激活引导成年结构周转**（[v3_genome.py](../experiments/genomic_agent/v3_genome.py)） | 已在 `exp2` 恢复 `im_decay_span = 0.1578` 并消除剪枝损伤；但在当前 `N=64` 简单世界密度下，`no_turnover` 尚未显著拉开差距（`p_holm = 0.837 / 0.293`），待进 `C4` 高容量任务检验 |
| ~~**`C2`**~~ | **阶段 1/1.5 已拆** | 已彻底拔除外部 `outcome_clear_gate`，实装 **单胞体 `fast_rc` + 严格 Dale 纯 GABA 分流 + `rpe_sal` 奖惩耦合觉醒度**（[v3_organism.py](../experiments/genomic_agent/v3_organism.py)），负/正奖赏干净清扫旧试次而无延迟误触发 | 当前 `N=64` 共有 `28–29` 颗抑细胞，静默 `16` 颗后余下 `13` 颗仍维持分布式冗余（`p_holm = 0.398`），待更高难度多任务压榨抑群容量 |
| ~~**`C3`**~~ | **阶段 1/1.5 已拆** | 感官/内部/动作合入 **单一 `(81, 81)` 稀疏有向图（`6,332` 槽位）** 与 **单套通用局部可塑性公式 + 感官回投预测误差**，`const_teach_gain` 公平限缩至 `post == S` 且全员严格 `280` 基因参数对齐 | 在统一图内异构体全线碾压 `v3_homo_rich_rule`（`+0.1896`, `p_holm=1.3e-5`）与去分化对照；高吞吐长生命流下感官预测与动作协同仍有深化空间 |
| **`C4`** | **未拆（当前推进目标）** | **每拍强迫外部出手 + 12 维玩具开关盒**：每拍仍必须执行 1 次外部动作，世界仍是 `2×2` 符号配 `4` 按钮 | 阶段 1.5 已达标放行，下一步推进 **阶段 2（自主计时内部推演）** 与 **阶段 3（局部视野二维物理因果微世界）** |

---

## 五、下一步演进路线与硬验收判据（`genomic-agent-v3` 推进记录）

严格按“一次只改清楚一件事、不赢过等参数基线绝不硬往下走”推进：

1. **阶段 1（`C1 + C2 + C3` 底座拆解 — 已完成，暴露 3 项瓶颈）**：落地无坐标 GRN、三相 $\gamma$ 重置与 `(81, 81)` 统一有向图；因 `im_decay_span` 缩窄与无奖惩误清，主回报曾负于 `v3_homo_rich_rule`（`p_holm=6.3e-5 / 1.3e-5`），触发停步排查。
2. **阶段 1.5（机制修复与公平再战 — ✅ 已通过硬验收）**：
   - 修复单胞体 `fast_rc` Dale 分流、`rpe_sal` 觉醒、`var_pop` 读出平滑、`H_e=6` 非线性边 MLP 与 `post==S` 公平教学限制后，保持 **`280 == 280 == 280`** 参数与 **`0` 拐杖**：
   - **硬验收结果**：在混合流 `exp1`（`+0.1407 vs -0.0185 / -0.0489`, `p_holm=1.3e-5`）、纯黑窗 `exp2`（`+0.0769 vs +0.0272 / +0.0043`, `p_holm=1.3e-5`）及 `N=32..128` 零样本跨体量扩展上**全面、高置信度同时击败** `v3_collapsed_homo` 与等参数 `v3_homo_rich_rule`，全部三组 `audit_flags` 竞品领先项与因果控制失败项均为 `[]`，`dual_perm_max_diff = 0.0`。
3. **阶段 2 & 3（下一步：自主计时内部推演 + 局部视野二维物理因果微世界，拆 `C4`）**：
   - **阶段 2**：引入高惊奇下的内部空转推演阈值，检验突发切换期相比强制每拍盲猜显著降低高代价失误率、规则熟练后自主收敛回少步直答。
   - **阶段 3**：在保持高 GPU 吞吐下切入局部视野二维物理觅食/机关微世界，检验系统是否分化出空间稳定导航环路与快适应奖惩环路，并正面对结构周转与抑群提出强容量刚需。

---

## 六、仓库精简结构与活文档实时同步规矩

2026-12-01 全仓深度精简后封存历史包于 `archive/pre-v3-2026-12-01`，`main` 分支现行活跃工作区分工如下：

| 顶层目录 | 现行职责与保留内容 | 进入入口 |
|---|---|---|
| `experiments/` | **唯二现行实验包**：主线基因发育异构体 `genomic_agent/`（含已通过阶段 1.5 硬验收的 **`v3` 无拐杖主线**、`v2` 等参数冻结基准与 `v1` 原型）与跨版本外部公开持续学习基准 `continual_benchmark/`（共 `32` 项活跃单测全线下/无网通过） | [实验包总览](../experiments/README.md) · [genomic_agent](../experiments/genomic_agent/README.md) · [continual_benchmark](../experiments/continual_benchmark/README.md) |
| `scripts/` | **唯二基础设施**：全仓 Markdown 编码/全链接门禁 `check_docs.py`（自动遍历全仓 `.md`），以及本机/双机 LPT 动态工作窃取调度器 `dual_gpu.py` + `scheduler/` + 调度器单测 `tests/` | [工具说明](../scripts/README.md) |
| `docs/` | **精简核心文档 + 五套有效正式证据**：6 篇核心文档（`design.md`, `experiments.md`, `benchmark-standard-v1.md`, `graph-parameter-terms.md`, `reference.md`, `README.md`）与 `evidence/` 下的 **`genomic-agent-v3`**、`genomic-agent-v2`、`genomic-agent-v1`、`continual-standard-v1`、`self-evolving-v6` | [文档目录](README.md) · [证据地图](evidence/README.md) |
| `data/` | **精简运行数据缓存**：`genomic-agent-v3/checkpoints/`（6 个阶段 1.5 `.pt`）、`genomic-agent-v2/checkpoints/`（21 个 `.pt`）、`standard-cl/`（11 个公开数据缓存）、`ssh/desk-t3c3gmf-known-hosts` 与本说明索引 | [本机数据索引](../data/README.md) |

> [!IMPORTANT]
> **活文档同步硬规矩（防再次写散）**：今后只要改动主线模型的神经元/突触更新方程、发育基因组编码、拆除或新增 `C1–C4` 中的任一根拐杖、或新增/重构 `experiments/` 与 `scripts/` 模块，**必须在同一笔提交内同步更新本页 `docs/design.md`**（以及对应模块说明和 `CHANGELOG.md`），绝不允许再把核心设计散落在单次脚本或临时报告里。
