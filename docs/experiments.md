<a id="agi--实验结果与适用边界"></a>

# agi — 实验总索引与证据地图

研究记录更新至 2026-12-01。核心架构与演进路线见[**核心设计主文档**](design.md)，全局结论与开放问题见 [研究目标与当前判断](../agi.md)，正式实测 JSON 与各期报告从 [证据目录](evidence/README.md) 进入。

> 2026-12-01 对仓库六大目录执行深度精简后，10 月–11 月的历史旧代码（`src/`、`test/`、`pulse_game` 等）与旧单轮报告已全部封存在远端 Git Tag `archive/pre-v3-2026-12-01`；当前 `main` 分支保留现行主线与活跃外标对照。

<a id="研究脉络"></a>

## 研究脉络

| 时段 | 当时追问的问题与代表性落点 | 现行状态 / 入口 |
|---|---|---|
| **10 月 22–27 日** | 从 LIF 稳态与局部活动迹起步，陆续排查跨等待隐状态保留、事实读写、旧规则保持与消耗式规划 | 已封存（Tag `archive/pre-v3-2026-12-01`） |
| **10 月 28 日 – 11 月 18 日** | 环路结构、连接生退、无向图 RTRL、等待时机监督、关联适配状态与 `12,096` 候选出生初始化搜索 | 已封存（Tag `archive/pre-v3-2026-12-01`） |
| **11 月 19–20 日** | 两地点闭环任务（`two-site-v1`）下拆解单次写入落点、内部推演、延迟回执与行动归因 | 已封存（Tag `archive/pre-v3-2026-12-01`） |
| **11 月 21–30 日** | 拆掉外挂 GRU 后转向无辅助损失自主演化 `self-evolving-v1 ~ v6`（双端等变、学习进度好奇心、顶树突隔室、权重镜像与 PoU 解锁），并冻结外部三轨公共基准 `continual-standard-v1` | `v6` 与 `continual-standard-v1` 在线保留；`v1–v5` 与同质图旧代码封存于 Tag `archive/pre-v3-2026-12-01` |
| **11 月 30 日 – 12 月 1 日** | 转向**基因发育异构体**：`v1`（发现 `674` vs `69` 不等参）-> **`v2`（严格同参数 `140 / 280 / 560`、统一 `64` 节点图 / `6,332` 单迹突触）** 完成 7 组 `n=20`（`2,420` 次）盲测 -> **`v3` 阶段 1 & 1.5（拆 `C1+C2+C3`：`L=12` 无坐标 GRN、单胞体 Dale 三相 $\gamma$ 分流、`H_e=6` 边解码、`(81,81)` 单图、`280p`）** 完成 3 组 `n=20` 盲测并通过硬验收 | **当前活跃主线**：[design.md](design.md) · [v3 阶段 1.5 报告](evidence/genomic-agent-v3/README.md) · [v2 证据报告](evidence/genomic-agent-v2/README.md) · [v1 原型报告](evidence/genomic-agent-v1/README.md) |

---

## 现行主线与保留基准实测结论

| 研究阶段 | 代码包 | 实测结论与真实边界（详细逐种子数值见证据页） | 证据入口 |
|---|---|---|---|
| **主线推进：`genomic-agent-v3`（阶段 1.5：`C1+C2+C3` 已拆且通过硬验收）** | [genomic_agent](../experiments/genomic_agent/README.md) | `3` 组 `n=20`（`5201..5220`，全程 `torch.no_grad()`，严格 `280 == 280 == 280` 基因参数 + `81` 节点单图 `6,332` 突触槽，0 非有限值，`dual_perm_max_diff = 0.0`）：1）**全面击败双同参同质对照**：`exp1` 混合流拿下 `+0.1407 ± 0.0106`、掌握 `72.08` 步、回访 `64.79%`，大幅胜过 `v3_collapsed_homo`（`-0.0185`, **`p_holm=1.3e-5`**, $d_z=+6.50$）与 `v3_homo_rich_rule`（`-0.0489`, **`p_holm=1.3e-5`**, $d_z=+6.88$）；`exp2` 纯黑窗（`im_decay_span=0.1578`）以 `+0.0769` / 盲窗 `70.98%` 同时击败 `v3_collapsed_homo`（`+0.0272`, **`p_holm=1.3e-5`**）与 `v3_homo_rich_rule`（`+0.0043`, **`p_holm=1.3e-5`**）；`N=32..128` 零重训全五尺度稳居第一（`p_holm=4e-6`, `N=128` 回访升至 `72.71%`）；`drop_fast_plast`（`-0.1140`）与 `drop_scaffold`（`-0.0587`）按 `p_holm=8e-6` 证实因果分离；2）**如实记录的机制边界**：`no_turnover` 在 `N=64` 上统计打平（`p_holm=0.837 / 0.293`），`drop_inhibitory`（`13` 颗残余抑细胞冗余）主回报未现显著伤（`p_holm=0.398`），`exp1` `pred_mse_drop`（`+0.0481`）低于同质臂 | [genomic-agent-v3 证据报告](evidence/genomic-agent-v3/README.md) |
| **冻结主线参考：`genomic-agent-v2`（严格同参数基因发育异构体）** | [genomic_agent](../experiments/genomic_agent/README.md) | `7` 组 `n=20` 共 `2,420` 次留出盲测（`5201..5220`，全程 `torch.no_grad()`，0 非有限值）：1）**全面击败等参数同质复杂局部规则 `homo_rich_rule`**（`exp1a` `29.20 vs 38.23` 步，`p_holm=0.00729`；`exp2a` 延迟提交 `71.33% vs 59.94%`，`p=0.00006`；`exp2c` `77.92% vs 27.08%`，`p<1e-5`）；2）**6 时代连续回访显著胜过只去分化 `collapsed_homo`**（回访 `77.92% vs 55.00%`, `p_exact=0.00384`, $d_z=+0.73$），25% 亚群敲除证实慢骨架与快塑料双重因果分离，且 `N=64` 基因组 0 重训扩到 `N=128` 旧规则保持升至 `76.67%` 并于黑窗反超 `collapsed_homo`；3）**明确边界**：0 延迟速学与 `collapsed_homo` 打平；带外部 `outcome_clear_gate` 的单一黑窗里 `collapsed_homo` 全脑慢积分（`τ=0.912`）显著更快（`88.75 vs 109.85` 步，`p_holm=0.0303`）；扩至 `560` 参数同代预算反退化至 `36.67` 步 | [genomic-agent-v2 证据报告](evidence/genomic-agent-v2/README.md) |
| **原型存档：`genomic-agent-v1`** | [genomic_agent](../experiments/genomic_agent/README.md) | 首轮原型（`140` 次运行）：证实仅靠短基因发育即可在不断电因果流中碾压冻结可塑性（`57.25 vs 100.0`）与手工三因子（`96.925`）并保持 `0.0` 双端等变；同时如实记录了 `674p K=6` 在同等开发预算下被 `69p K=1` 反超（`44.8` 步）的问题（已在 `v2` 中彻底消除参数不对等） | [genomic-agent-v1 证据报告](evidence/genomic-agent-v1/README.md) |
| **活跃外标 9 臂：`self-evolving-v6`** | [continual_benchmark](../experiments/continual_benchmark/README.md) | `continual-standard-v1` 三条外部公开序列 `n=20` 9 臂合并汇总（`540` 次运行）及 `A=8` 试验（`320` 次）：无反传 `local_pou_dendrite` 全部超越 `local_wm_dendrite`（`0.8942 / 0.4510 / 0.5774` vs `0.8607 / 0.4266 / 0.5552`）且三轨消融无反超，在 `seq_pmnist_delay` 居全场第一；但零延迟 `seq_rotmnist` 仍显著落后于全反传天际线 `bptt_agi_orth`（`-2.15 pp`） | [v6 证据报告](evidence/self-evolving-v6/README.md) |
| **活跃外标 8 臂基线：`continual-standard-v1`** | [continual_benchmark](../experiments/continual_benchmark/README.md) | 依据 [评测标准 v1](benchmark-standard-v1.md) 在 `m=5` 开发标定 + `n=20` 留出测试完成 `480` 次正式评估（0 非有限值），确认顶树突与正交保护在 `seq_pmnist_delay` 是必需因果机制，并记录 `seq_fashion_delay` 上的 `ablation_beats_primary` 与局部对角迹局限 | [外标 8 臂基线报告](evidence/continual-standard-v1/README.md) |

<a id="当前能说到哪一步"></a>

## 读表口径与统一标准

所有活跃报告均严格执行 [continual-benchmark / continual-stats-v1](benchmark-standard-v1.md) 与 [设计文档六条死规矩](design.md#研究目标)：
1. **严格隔离种子**：开发调参与进化仅使用指定开发种子（`1901..1905` 或 `5101..5105`），留出测试集（`2001..2020` 或 `5201..5220`）严禁回流调参，成年期全程处于 `torch.no_grad()`。
2. **双置换等变与阴性对照**：每次随机独立洗牌感官与动作端口，报告 `dual_perm` 偏差与因果反馈置乱 `shuffled_feedback` 退化检查。
3. **如实披露反超项**：只要简化消融、去分化同质对照或全反传参考跑赢主模型，一律在报告摘要及 `audit_flags` 显著位置正面写出，不藏拙不剪裁有利区间。
