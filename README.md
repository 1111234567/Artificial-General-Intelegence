<a id="agi"></a>

# agi · 持续学习研究

我们想知道，一个智能体能否在时间中持续运行，让自己的行动、反馈和过去的经历改变以后的能力。远期目标是 AGI，眼前的问题是经验如何积累，以及学新事物时怎样保住旧能力。[研究目标与当前判断](agi.md)

<a id="目前测到了什么"></a>

## 研究进展

- **PoU 顶树突选择性解锁与外部三轨 9 臂扩展（`self-evolving-v6`）**：在 `TransferA8World`（`n=20`, `320` 次）上，`pou_related` 消除 V5 掌握期负迁移死锁（`ep_to_70` `978.0 / 1173.0 → 397.0 / 399.0`, `p_holm=4.6e-5 / 1.3e-5`；旧独有保持 `56.43% / 62.29% → 93.20% / 94.36%`；纯慢 `zF_u 83.81% / 85.21%`），去惊奇与去正交消融均劣化；但相对冷启动 `pou_cold`（`399.0 / 466.0`, `p_holm=1.0 / 0.3408`）与无关前史（`374.0 / 391.0`）恢复速度持平，优势体现在早期热启动（`47.77% / 45.85%` vs `31.08% / 29.58%`）与高保持并存。在 `continual-standard-v1` 9 臂同台（`n=20`, `540` 次）上，同参数无反传 `local_pou_dendrite` 全 3 轨显著优于 `local_wm_dendrite`（`0.8942 / 0.4510 / 0.5774` vs `0.8607 / 0.4266 / 0.5552`）并清除 `ablation_beats_primary=[]`：`seq_pmnist_delay` 领跑全场（胜 `bptt_agi_orth 0.4095`）、`seq_fashion_delay` 与 `soma_only / dfa` 持平、`seq_rotmnist` 差距收窄至 `-2.15 pp` 仍落后于 `bptt_agi_orth`（`0.5989`）。[v6 证据报告](docs/evidence/self-evolving-v6/README.md)
- **跨版本外部持续学习基准与统计标准（`continual-standard-v1`）**：在三条单共享头、零回放外部公开序列轨道（`seq_fashion_delay` / `seq_pmnist_delay` / `seq_rotmnist`）上，先在 `m=5` 开发种子（`1901..1905`）等网格标定超参，再于 `n=20` 留出种子（`2001..2020`）完成 **`480` 次正式运行（另含 `300` 次标定）** 并应用 $2^{20}$ 精确配对置换 + Holm-Bonferroni + BH-FDR：1）`seq_pmnist_delay`（含 6 拍噪声延迟）上顶树突与正交保护均为必需因果机制（`local_wm_dendrite` `0.4266`, `OOD_D12 0.2978` vs `soma_only 0.2602` / `no_orth 0.3484`, `p_holm=1.3e-5`），且无反传局部规则追平同架构 `bptt_owm 0.4189` 与 `bptt_agi_orth 0.4095`（并显著改善后向迁移 `BWT -0.0409` vs `-0.1193`）；2）二分类 `seq_fashion_delay` 自动触发 `ablation_beats_primary`——去树突 `soma_only 0.8958`（`p_holm=0.0047`）与固定随机反馈 `local_dfa_dendrite 0.8981`（`p_holm=0.00026`）均**显著跑赢** `local_wm_dendrite 0.8607`；3）零延迟几何旋转 `seq_rotmnist` 上全反传天际线显著领先全部局部组（`bptt_agi_orth 0.5989` / `bptt_owm 0.5909` vs `0.5552`, `p_holm=1.3e-5`）且触发 `plasticity_stability_tradeoff=True`（单任务 `DIAG_ACC 0.5319` vs `no_orth 0.6299` / `Adam 0.8165`）；全部 3 轨上 Akrout 权重镜像均未超过固定 DFA（0 胜 1 负 2 平）。[基准标准 v1](docs/benchmark-standard-v1.md) · [n=20 证据报告](docs/evidence/continual-standard-v1/README.md)
- **双隔室树突、Akrout 权重镜像与外标 CL（`self-evolving-v5`）**：跨 `650` 次 `n=10` 正式运行发现：顶树突隔室有效驱动长延时保持（仅树突不睡眠 `no_sleep` 6 时代均分 **`58.32% / 53.69%`**、Delay A `69.02% / 58.54%`，vs `no_dendrite 38.60% / 35.91%`, `p_holm=0.0137`），而无回放自发睡眠因冲刷早先慢权重使净效应为负（`49.54% / 46.71%`）；`A=8` 共享流形产生早期热启动，但正交锁定造成掌握期负迁移（`ep_to_70`: `888` vs 冷启动 `434`, `p=0.00195`）；全 7 方法同口径 `--dev-tune` 重测下，无反传 `agi_orth_local_wm` 在 `Permuted-MNIST` 达 **`95.66%`**（带反传正交 `96.00%–96.12%` > 镜像 `95.66%` > DFA `93.84%`），在单头 `Split-Fashion Domain-IL` 达 **`95.54%`**。[v5 盲测证据报告](docs/evidence/self-evolving-v5/README.md)
- **统一局部自演化有机体盲测（`self-evolving-v4`）**：`3,204` 参数单有机体在 B1–B4 共 `640` 次运行（`n=10` 标准与参数外推盲测）中通过双置换与因果消融，B4 盲测 6 时代总分 `68.36% ± 4.79%`（主动探针 `79.79%`），同时盲测也证伪了硬截断谱压缩不如平滑全局衰减（B2 盲测 `67.58%` vs `75.85%`, `p=0.02539`）并暴露出 `cov_h` 有限容量竞争。[v4 盲测证据报告](docs/evidence/self-evolving-v4/README.md)
- **外部标准持续学习基准横向对比**：统一 `784→256→256` 骨干与零回放同台 `--dev-tune` 对比下，`agi_orth_subspace` 在 `Permuted-MNIST` 达 `96.00%`、`Split-Fashion Domain-IL` 达 `95.41%`、多头 `Task-IL` 达 `98.98%`，与 `OWM`（`96.12% / 95.52% / 99.03%`）属同一梯队并将 10 任务最差历史保持升至 `95.04%`（[v5 全 7 法扩展](docs/evidence/self-evolving-v5/README.md#支柱-v5-3外部标准-cl-无反传前向镜像-agi_orth_local_wm) · [v4 审计基线](docs/evidence/standard-cl-audit/README.md)）。
- **模块化扩容、抗“噪声电视”与多步序列跟踪（`self-evolving-v3`）**：`B=8` 分块正交将 10 时代最差历史保持从 `49.93%` 升至 `71.05%`，外层 ES 适应度预测方差增益达相反门 `93.79%`，矩阵资格迹 `(E, C_k)` 在 $H=3$ 序列获 `73.07%`（`+45.39 pp`）。[v3 证据与复核报告](docs/evidence/self-evolving-v3/README.md)
- **单生命在线演进与公平多克隆对照（`v3_online`）**：单个 `K=1` 不断裂生命在 5 冲突/延迟 XOR 时代纯慢保持 `zF_sem3 = 95.09% ± 1.90%`（`n=10`），较等访同配局部规则 `Baldwinian K=8`（`82.73% ± 2.24%`）高 `+12.36 pp`（`p = 0.00195`）。[n=10 公平克隆对照](docs/evidence/self-evolving-v3/README.md#42-n10-公平多克隆对照与统计检验95-ci--精确符号置换-p-值)
- **前期基线与高速融合核**：寄存器常驻 NVRTC 内核（`local_spill=0`）达 `6.24M lives/s`、`A=4/8` 与 `2D` 双洗牌全等变以及 `536` 参数无辅损冷启动。[v2 证据](docs/evidence/self-evolving-v2/README.md) · [v1 基线](docs/evidence/self-evolving-v1/README.md) · [同质可塑图 v3](docs/evidence/unified-plastic-v3/README.md)

| 想看什么 | 从这里进入 |
|---|---|
| 看最新 `v6` 选择性解锁、外标 `continual-standard-v1`、`v5` 盲测与外标 CL 主线 | [自主演化 self-evolving-v6](docs/evidence/self-evolving-v6/README.md) · [跨版本评测标准 v1](docs/benchmark-standard-v1.md) · [n=20 三轨基准报告](docs/evidence/continual-standard-v1/README.md) · [continual_benchmark 代码](experiments/continual_benchmark/README.md) · [v5](docs/evidence/self-evolving-v5/README.md) · [v4](docs/evidence/self-evolving-v4/README.md) · [外部标准 CL 横向对比](docs/evidence/standard-cl-audit/README.md) · [v3](docs/evidence/self-evolving-v3/README.md) · [同质可塑图 v3](docs/evidence/unified-plastic-v3/README.md) · [单机/双卡调度器](scripts/dual_gpu.py) |
| 用统一的两地点任务训练、选模型并测试长程冲突 | [数据集 v1 与接入示例](docs/two-site-v1.md) · [下载完整数据包](docs/evidence/two-site-v1/two-site-v1.zip) |
| 实验走过哪些方向，哪些结论值得保留 | [研究脉络](docs/experiments.md#研究脉络) · [当前证据](agi.md#当前证据) |
| 如何核对最近结果，下载哪些原始数据 | [11 月 20 日复算包](docs/evidence/reproduce-2026-11-20.md) · [证据索引](docs/evidence/README.md) |
| 运行模型或沿用已有实现 | [连续游戏代码](experiments/pulse_game/INDEX.md) · [神经元模块](src/neurons/README.md) |

<details>
<summary>11 月 19–20 日期间的其它主要实验</summary>

11 月 20 日的双复查实验中，两份生命只有第一次看到的出口不同，正确门恰好相反。第二次复查后，较早出口仍能从完整状态读出，互换生内快权重与待写增量也会改变实际选择。额外教终点身份让预测更准，却没有提高两次首次选门都正确的概率。[双复查](docs/double-visit-2026-11-20.md) · [单次改道](docs/reroute-2026-11-20.md) · [内部试探](docs/fork-lesson-2026-11-20.md)

11 月 20 日的两项研究检查了同一生命里多段经验如何互相影响。20 节点的可塑图学会依据实际反馈选择写入时机；当两个对象的奖惩刚变得冲突时，写对一个仍会损害另一个。给网络四个选路系数后，仅凭亲自走过的路线也能学会在长局优先复习未知对象。[主动复习、反馈与写入](docs/active-review-2026-11-20.md) · [连续生命中的多对象记忆](docs/interleaved-learning-2026-11-20.md)

局部可塑图在一生中自行选择、接收反馈并修改已用通路。只用实际终局资源启蒙后，面对陌生气味，一次反馈、等待四拍的留出正确率为 98.61%；关闭生内写入后为 50.11%。[局部迹与反馈实验](docs/local-trace-feedback-2026-11-19.md) · [上一轮对反馈含义的检验](docs/revisit-choice-feedback-2026-11-19.md)

自改写样本试验把同一个体的连续经历延长到 512 道新题，并在相同训练预算下比较独立历史和梯度时间范围。[结果、完整写入权限与梯度审计](docs/self-edit-dose-2026-11-19.md) · [项目参数术语](docs/graph-parameter-terms.md)

自改写实验先用梯度教图通过一次接触写入偏好，再停止外部优化，观察它怎样修改普通边、偏置和产生写入命令的连接。[启蒙、写入器移植和结构读回](docs/self-writing-bootstrap-2026-11-19.md)

16 节点无端图从零个二阶系数开始，仅凭自己的接触回执选择哪些入边活动应当组合。一生中平均只安装约 40 项，仍学会了需要成分组合才能判断的食物偏好。[稀疏生长、功能定位与换规律测试](docs/sparse-native-learning-2026-11-19.md) · [此前的无端图学习与经验移植](docs/end-free-learning-2026-11-19.md)

自由拓扑试验放开了逐节点度数，并比较了先形成多个环、再用跨环边连接的出生结构。训练期和生命内的连接增退分别测量。[接线、实际成绩和结构变化](docs/free-graph-2026-11-19.md)

同一天的后续研究把自环、有向单环、无端点多环放到相同参数和训练预算下，逐项检查三张真值表。另一项实验让个体根据实际接触决定要借用多少旧经验。[共享旧经验和闭合拓扑的结果](docs/feedback-and-closed-topologies-2026-11-19.md)

11 月 19 日的后续试验中，相关经历使个体在陌生规律上的早期学习增益多出 **8.52 个百分点**。独立的顺序辨别复测中，64 对新网络在相同训练预算下，有向环和自环的长间隔正确率分别为 **90.15% 和 69.76%**。[结果、机制对照与适用范围](docs/learning-transfer-2026-11-19.md)

11 月 19 日，12 个独立出生的网络在 B 连续学 48 对冲突样本后回访 A。使用分布式地址时，首次正确率为 27.3%，用当前情境的局部地址写入时为 90.3%。另一项同预算拓扑对照中，独立训练的感觉单元也能达到有向循环图的水平。[晨间报告](docs/pulse-game-morning-2026-11-19.md) · [结果图](data/pulse-game/morning-20261119/learning-results.png) · [实验对照与证据](docs/pulse-game-evidence-2026-11-19.md)

</details>

<a id="文档与目录"></a>

## 从哪里读起

| 想做什么 | 入口 |
|---|---|
| 追溯最初的想法和后来的修订 | [10 月 22 日草案](docs/archived/design-memory-learning-2026-10-22.md) · [设计复核](docs/review-2026-10-26.md) · [现行设计](docs/design.md) |
| 按问题或日期查历轮实验 | [文档目录](docs/README.md) · [分主题报告](docs/reports/README.md) · [实验总索引](docs/experiments.md) · [证据目录](docs/evidence/README.md) · [变更记录](CHANGELOG.md) |
| 给新任务选神经元、沿用旧训练和加速方式 | [按神经元类型导入，含 LIF 和序列训练示例](src/neurons/README.md) |
| 找训练、评估、复现代码 | [游戏实验脚本](experiments/pulse_game/INDEX.md) · [全部实验代码](experiments/README.md) |
| 找结果、检查点或可分发的包 | [本机数据目录](data/README.md) · [CPU 运行包](data/pulse-game/morning-20261119/continuous-learning-cpu.zip) · [运行包用法](data/pulse-game/morning-20261119/README.md) |
| 查看早期共享 LIF 框架和维护命令 | [共享框架](src/README.md) · [维护工具](scripts/README.md) |

<a id="最少命令"></a>

## 本机查看

在仓库根目录运行以下命令，分别检查文档链接、列出共享框架配置和查看冻结游戏个体的运行参数。

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py
.\.venv\Scripts\python.exe -B scripts/run.py list
.\.venv\Scripts\python.exe -B -m experiments.pulse_game.lifelong_agent --help
```
