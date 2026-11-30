# 研究证据与本机数据索引

本页给出代码、协议、逐种子指标和原始存档的位置。研究结论见[实验总览](../experiments.md)，逐轮报告见[分主题索引](../reports/README.md)，恢复与发布包见[本机数据索引](../../data/README.md)。各轮报告注明预试验、机械检查、阶段读数和正式结果各自适用的范围。

## 阅读结果与取得完整材料

[严格同参数基因发育异构体 genomic-agent-v2](genomic-agent-v2/README.md)把 `v1` 的 `674` vs `69` 量级差异拉平到**严格整数相同基因参数量（`140 / 280 / 560`，全员长成相同 `64` 节点循环神经图 / `6,332` 新生单迹突触）**、移除手写双迹与随机残差扰动，并在隔离留出种子 `5201..5220` 完成 7 组 `n=20` 盲测（合计 **`2,420` 次运行、`0` 非有限值**）：把预算用于异构细胞发育显著全面优于同质循环图+复杂局部改写公式对照 `homo_rich_rule`；在仅测单期盲窗且保留外部清零门控时，同质塌缩基线 `collapsed_homo` 凭借全脑慢细胞 `τ=0.912` 反超（`88.75` vs `114.08 / 109.85` 步，`p_holm <= 0.0303`）；而在需要同时兼顾速学与多次突发回访的 6 时代连续流 `exp2c` 上，`morphogen_hetero` 以 `77.92%` 回访准确率显著击败 `collapsed_homo`（`55.00%`, `p_exact = 0.00384`）与 `homo_rich_rule`（`27.08%`, `p_exact < 1e-5`），亚群敲除与 `N=32..128` 零样本迁移进一步验证了“快重写 + 慢骨架”的因果分工，完整汇总见 [exp1a](genomic-agent-v2/exp1a_compositional_280p_20seed.json) · [exp1b](genomic-agent-v2/exp1b_multiscale_280p_20seed.json) · [exp2a](genomic-agent-v2/exp2a_multiscale_pred_detach_20seed.json) · [exp2b](genomic-agent-v2/exp2b_cell_lesions_20seed.json) · [exp2c](genomic-agent-v2/exp2c_continual_revisit_6era_20seed.json) · [exp3a](genomic-agent-v2/exp3a_isoparam_scaling_20seed.json) · [exp3b](genomic-agent-v2/exp3b_zeroshot_body_scale_20seed.json)。

[基因发育异构体原型 genomic-agent-v1](genomic-agent-v1/README.md)（首轮原型归档）在 `CompositionalCausalWorld` `n=20` 留出种子（`5201..5220`，全程 `torch.no_grad()`，每次出生重抽 `7100` 突触，共 `140` 次正式运行、`0` 非有限值）上完成五臂及对称/阴性对照评测：`genomic_hetero_full`（`K=6`、`674` 基因参数，`57.25 ± 7.9368` 步）显著优于冻结可塑性（`100.0` 步、`p_holm_primary=1.5e-05`）与手工三因子基线（`96.925` 步），并分化出全 `6` 类细胞（`tau_span_active=0.7374`）且精确通过双置换等变（`0.0`）；但受参数量不对等与未分离误差注入影响，同预算下被 `69` 维同质 `K=1` 显著反超（`44.8` 步，`p_holm_primary=0.008404`）。

[自主演化 self-evolving-v6](self-evolving-v6/README.md)在 `n=20` 严格隔离留出种子下完成两项机制验证（共 `860` 次正式运行，0 非有限值）：1）`TransferA8World` 8 臂选择性分支解锁（`320` 次，`pou_related` 将 `era1_ep_to_70` 由 V5 `978.0 / 1173.0` 降至 `397.0 / 399.0`、旧独有保持升至 `93.20% / 94.36%`，相对冷启动 `pou_cold` 恢复速度持平且保留热启动与保持并存），完整数据见 [a8_selective_unlock_20seed.json](self-evolving-v6/a8_selective_unlock_20seed.json)；2）`continual-standard-v1` 外部三轨 9 臂同台扩展（`540` 次，`local_pou_dendrite` 全 3 轨超越 `local_wm_dendrite` 且消除 `ablation_beats_primary`，`seq_pmnist_delay` 居全场第一，但 `seq_rotmnist` 仍落后 `bptt_agi_orth -2.15 pp`），完整数据见 [continual_standard_v1_9arms_20seed.json](self-evolving-v6/continual_standard_v1_9arms_20seed.json)。

[跨版本持续学习基准 continual-standard-v1](continual-standard-v1/README.md)依据 [统计与基准标准 v1](../benchmark-standard-v1.md)（`m=5` 开发集 `1901..1905` 同网格校准 + `n=20` 严格隔离留出种子 `2001..2020`，`2^20` 精确配对置换 + Holm-Bonferroni + BH-FDR）完成三条外部公开 Domain-IL 序列轨道（`seq_fashion_delay`, `seq_pmnist_delay`, `seq_rotmnist`）× `8` 臂共 `480` 次正式运行（另含 `300` 次开发标定，0 非有限值），完整逐种子与统计摘要存档于 [continual_standard_v1_20seed.json](continual-standard-v1/continual_standard_v1_20seed.json)。

[自主演化 self-evolving-v5](self-evolving-v5/README.md)汇总了顶树突隔室、无回放睡眠消融、`A=8` / `2D` Akrout 局部权重镜像与全 7 方法同口径 `--dev-tune` 外部 CL 重测共 `650` 次 `n=10` 运行（均附 `p_holm_vs_arms` 校正，0 非有限值），收录 7 份精选汇总：[P1 双隔室+睡眠标准](self-evolving-v5/p1_standard_10seed.json)、[P1 盲测](self-evolving-v5/p1_holdout_10seed.json)、[P2 A=8 迁移标准](self-evolving-v5/p2_a8_standard_10seed.json)、[P2 A=8 盲测](self-evolving-v5/p2_a8_holdout_10seed.json)、[P2 2D 控制标准](self-evolving-v5/p2_2d_standard_10seed.json)、[P2 2D 控制盲测](self-evolving-v5/p2_2d_holdout_10seed.json) 与 [外部标准 CL v5（含单头 Domain-IL）](self-evolving-v5/standard_cl_v5_10seed.json)。

[自主演化 self-evolving-v4](self-evolving-v4/README.md)在超参先期冻结、未见 `holdout` 单次盲测与全零溢出 NVRTC 内核下完成 `3,204` 参数统一有机体 B1–B4（各 `n=10` 种子 × `8` 对照臂，合计 `640` 次运行 `0` 非有限值）的端到端消融，收录 8 份精选汇总：[B1 标准](self-evolving-v4/b1_standard_10seed.json)、[B1 盲测](self-evolving-v4/b1_holdout_10seed.json)、[B2 标准](self-evolving-v4/b2_standard_10seed.json)、[B2 盲测](self-evolving-v4/b2_holdout_10seed.json)、[B3 标准](self-evolving-v4/b3_standard_10seed.json)、[B3 盲测](self-evolving-v4/b3_holdout_10seed.json)、[B4 标准](self-evolving-v4/b4_standard_10seed.json) 与 [B4 盲测](self-evolving-v4/b4_holdout_10seed.json)。

[外部标准持续学习基准横向对比](standard-cl-audit/README.md)在 `Permuted-MNIST`（10 任务）与多头 `Split-FashionMNIST`（5 任务 Task-IL）上同 MLP 骨干（零回放、`dev` 调优冻结、`n=5` 种子 `101–105`）对比 `adam_naive`、`ewc`、`owm`、`gpm`、`agi_orth_subspace` 与无反传 `agi_orth_local_dfa`，完整逐种子数据与配对检验见 [standard_cl_suite.json](standard-cl-audit/standard_cl_suite.json)（含 Akrout 权重镜像 `agi_orth_local_wm` 与单头 `Split-Fashion Domain-IL` 的 `n=10` 全 7 法扩展见 [v5 支柱 V5-3](self-evolving-v5/README.md#支柱-v5-3外部标准-cl-无反传前向镜像-agi_orth_local_wm)）。

[自主演化 self-evolving-v3](self-evolving-v3/README.md)在零外依、零任务 ID 与双 GPU 动态工作窃取协同下完成了 V2 四大瓶颈的受控验证与 `n=10` 公平克隆复核，收录 `5` 份精选汇总：[块模块化 10 时代保持](self-evolving-v3/modular_10era_suite.json)、[抗“噪声电视”可预测方差增益](self-evolving-v3/noisy_tv_suite.json)、[多步延迟序列有界矩阵资格迹](self-evolving-v3/sequence_3step_suite.json)、[K=1 单生命周期在线演进](self-evolving-v3/online_single_life_suite.json) 与 [n=10 公平多克隆对照与配对检验](self-evolving-v3/fair_cloning_10seed.json)。

[自主演化 self-evolving-v2](self-evolving-v2/README.md)在零外依、零辅助损失与零离线回放条件下完成了 `4 → 2 → 1B → 3` 四阶段演进，收录 8 份精选正式汇总：[两地点传出模式对比](self-evolving-v2/two_site_efference_compare.json)、[A=4 与 A=8 离散延迟反转](self-evolving-v2/discrete_a4_a8.json)、[连续 2D S^1 角度反转](self-evolving-v2/continuous_reversal.json)、[阶段 1B 6 组正交子空间巩固对比](self-evolving-v2/stage1b_consolidation_suite.json)、[orth_subspace 10 种子合并统计](self-evolving-v2/stage1b_orth_10seed.json)、[two-site-v1 物种分化 10/10 全收敛](self-evolving-v2/two_site_speciated.json)、[主动探究 delayed_xor](self-evolving-v2/inquiry_delayed_xor.json) 与 [主动探究 context_reversal](self-evolving-v2/inquiry_context_reversal.json)。

[去形式化自主演化 self-evolving-v1](self-evolving-v1/README.md)收录端口盲三因子运动传出可塑图的[两地点纯奖励受控汇总](self-evolving-v1/two_site_reward_only.json)（14 组冷启动与端口洗牌对照）以及[连续 4 时代演化流汇总](self-evolving-v1/multi_era_self_evolution.json)（5 种子 × 7 对照组 + Era 3b 洗牌）。

[同质可塑图 v3](unified-plastic-v3/README.md)收录 14/14 零塌缩收敛的[逐运行汇总](unified-plastic-v3/summary.json)与异构调度记录；中间版扫描与 83.4× `CUDAGraph` 实测见[v2 速度基准与中间扫描](unified-plastic-v2/README.md)（[速度基准](unified-plastic-v2/speed-benchmark.json) · [v2 汇总](unified-plastic-v2/summary.json)）；首轮去外挂 GRU 从零训练见[同质可塑图 v1](unified-plastic-v1/README.md)（[v1 汇总](unified-plastic-v1/summary.json)）。

[两地点数据集 v1](two-site-v1/README.md)列出正式分区、独立审计和冻结控制器的参考成绩。[首轮全量续训](two-site-training-v1/README.md)比较同一批生命上学新门、保旧门和长等待后的实际选门。

[732 的两地点训练顺序](two-site-order-v1/README.md)对照同一组训练批次的原序和重排，并测量回执后清除可写系数的行为变化。

[权重与 Adam 历史的交换](two-site-adam-v1/README.md)在相同的后续训练批次上，比较第 192 步的网络参数、梯度一阶矩和二阶矩对两地记忆的影响。

[二阶矩在训练窗口内外的作用](two-site-v-window-v1/README.md)在训练第 208 步、以及能力已经出现的第 384 步切换更新尺度，分别观察能力怎样形成与保持。

[改门后立刻回访另一地](two-site-return-v1/README.md)在相同行动预算下改变训练经历，比较多个出生能否学会并保持两地规则。

[两次实际走门的联合收益](two-site-pair-credit-v1/README.md)固定原访问经历与预算，比较逐次计分、延后相加和两次都对才给正收益。

[失败已确定后的动作归因](two-site-settled-v1/README.md)保留原联合收益，只修正第一次已错、第二次尚未走完时的训练优势，比较再次实走与新旧两地独立问答。

[逐次实收与双对奖励](two-site-bonus-v1/README.md)保留单次纠错信号，比较额外线性奖励和两地都对奖励，并在相同生命上强制一次旧地失误测补救。

[第一笔新回执写进与覆盖诊断](two-site-write-v1/README.md)在 852 个相反门状态上通过味觉两拍停写、空白对照与读方向投影，拆解原序、双对奖励与立即回访三条路径的新旧地点干扰。

[732 的训练分岔](learning-fork-20261121/README.md)收录轨迹复现、训练经历的反事实互换与新后续验证。

[跨地点写入](cross-write-20261121/README.md)给出逐拍归因、同体停写、单地改门、有效读方向和同状态分问的训练对照。

[终点与收益分离](receipt-order-20261121/README.md)保存等预算续训、相反视觉线索、同一状态的收益与显示四格干预和未练过的事件先后。

[延迟回执](delayed-binding-20261121/README.md)保留随机延迟的训练与实走、单体地点解码、每拍写入与训练期指导的对照。

[地点与动作的绑定](motor-binding-20261121/README.md)收录反转访问顺序、只训原生运动入边、真实收益驱动的动作端读写及局部改门。

[运行中学习](running-start-20261121/README.md)包括等预算等待位置训练、空转写入干预、两地点的真实回执与归因教学，以及冻结后的记忆和行动。

[等待课程](wait-curriculum-20261120/README.md)比较多时长与近固定时长训练后的首次选门、跨时间解码，以及将等待移到不同位置的影响。

[按需读取](demand-recall-20261120/README.md)检查本生快权读电流对真实选门的影响，以及查询方向、旧事实是否仍适用和等待时长。

[11 月 20 日复算包目录](reproduce-2026-11-20.md)列出八份研究包、需要先取得的检查点和解压方法。按实验之间的关系找报告，可从[实验总索引](../experiments.md#研究脉络)进入。

[双复查与第一笔旧事实](double-visit-20261120/README.md)保存完整旧图留出、真实行动账本、冻结解码和跨历史状态互换。

[房内改道的首次真实行动](reroute-20261120/README.md)保留初始地图隔离、30 个训练终点、分层行动、真实路线核验和换房干预。

[整体指挥副区预测](fork-lesson-20261120/README.md)覆盖延迟选门、主区学会发送与采用、未执行的内部试探，以及只传侧别的替代对照。

[单图内生计算](native-rehearsal-20261120/README.md)覆盖连续双区、零输入静默窗、运行时试算本体权重、旧线索针对性和动作后果验证。

[写入地址的因果诊断](edge-site-20261120/README.md)与[一次试写、两次重演](draft-rehearsal-20261120/README.md)分别给出落点干预和单草稿的冻结行动。

[主动复习与信息购买](active-review-20261120/README.md)保存单路线实际回报账本、期限提示换义、付费核验和写入门对照。

[跨对象连续学习](../interleaved-learning-2026-11-20.md)提供最早对象的回访曲线、在相同内部状态同时回答多个对象的行为，以及独立出生复测和新对象迁移试验。

[局部迹与反馈实验](../local-trace-feedback-2026-11-19.md)提供终局资源训练、同预算旧图、等时分叉、数值写入落点干预及分量消融。

[一次反馈、编辑选择与标记含义](../revisit-choice-feedback-2026-11-19.md)检验模型是否能从一生中的资源变化重新解释标记，并比较实际自编辑与外部即时梯度的方向。

[自编辑回执与后果归因](../edit-receipt-learning-2026-11-19.md)比较自身感觉、正确配对和打乱后果在四个训练时点的表现，并通过实际动作和写入端移植检验旧任务保持。

[相关经历与脉冲顺序试验](../learning-transfer-2026-11-19.md)提供两套证据。第一套包含[新旧规律的逐世界曲线与快矩阵回滚](learning-transfer-2026-11-19/relation.md)，第二套包含[首轮和独立复测的冻结拓扑、逐请求计分与检查点](learning-transfer-2026-11-19/order.md)。
[接触证据门控与旧规律信任](adaptive-trust-2026-11-19/README.md)与[闭合循环的四种状态拓扑](ring-logic-2026-11-19/README.md)分别提供[旧经验共享与闭合拓扑](../feedback-and-closed-topologies-2026-11-19.md)两套试验的预登记、留出曲线与逐真值格证据。
本页另附 11 月 3 日四项研究的[逐种子计数摘录](selected-counts-2026-11-03.json)。它覆盖自主轨迹复拟合的长任务、提示后第一步的状态读出、等待期监督的长测试后缀，以及同世界移入训练状态的干预。每组都保存原文件相对路径、SHA256、所取行及原字段名。在这里可以分开核对成功数与成熟请求数、空闲误动作与实际空闲机会、探针答对数与测试行数。复算长测试总请求时，还要加上[首个测试窗口](wait-content-2026-11-03/free-behavior.json)。这份摘录用于读数，恢复训练另需本机检查点和完整协议。

先读研究报告的指标定义和限制，再看对应的 JSON/CSV、图和协议。汇总中的文件路径与 SHA 可以追溯来源，但不包含来源文件本身；检查点、逐 tick 轨迹、优化器、世界和 RNG 状态通常仍在本机 `data/`。后续研究依赖完整前序存档，单独复制一张图或一份汇总不能恢复训练，也不能完成全部独立审计。

本机运行默认将数组、日志和恢复文件写入 `data/`。项目另行版本化了部分索引、冻结个体、终代留出和 CPU 分发材料，大型归档使用 Git LFS。本机已分别于 `2026-11-28`（释放约 `666 GB`）及 `2026-11-30`（清理已归档至 `docs/evidence/` 的 `continual-standard-v1`、`dual-gpu-bench`、`self-evolving-v2 ~ v6` 共 `18` 个未跟踪中间目录 `74` 个文件，释放 `5.34 MB`）完成冗余瘦身，本目录 `docs/evidence/` 正式汇总 JSON/CSV、图表及受 Git 追踪的 `data/` 分发包、两地点基准 `v1`、`data/unified-plastic-v1/`、`data/standard-cl/`（原始 IDX 缓存）均完整保留。查历史报告先看它列出的保管位置；查 11 月 20 日的正式原件，可直接按[复算包目录](reproduce-2026-11-20.md)选包，并用包内清单逐件核对。[忽略规则](../../.gitignore) · [LFS 与原始字节规则](../../.gitattributes)

## 研究线、数据根与可携带材料

所有 `data/...` 路径均相对仓库根目录，受上述忽略规则影响。表中 JSON/CSV/图只是已保存的证据入口，不承诺每个目录都含完整检查点或完整审计链。

| 研究线与报告 | 代码说明 | 本机原始数据根 | 本目录下的证据入口与范围 |
|---|---|---|---|
| [持续记忆与循环训练](../persistent-experiment-2026-10-26.md) | [persistent](../../experiments/persistent/README.md) | `data/persistent/` | [目录](persistent-2026-10-26/)；[results.json](persistent-2026-10-26/results.json)、[表格](persistent-2026-10-26/tables.md) 与图，含检查点指纹；完整模型/开发日志在本机 |
| [持续输入与结构变化](../streaming-experiment-2026-10-26.md) | [streaming](../../experiments/streaming/README.md) | `data/streaming/` | [目录](streaming-2026-10-26/)；[流结果](streaming-2026-10-26/stream-results.json)、[结构结果](streaming-2026-10-26/structure-results.json)、预算和来源核验及图 |
| [交错经历与巩固](../reports/memory/consolidation-experiment-2026-10-26.md) | [consolidation](../../experiments/consolidation/README.md) | `data/consolidation/` | [目录](consolidation-2026-10-26/)；[summary.json](consolidation-2026-10-26/summary.json)、[表格](consolidation-2026-10-26/tables.md) 与图；每次运行的完整状态在本机 |
| [消耗式规划](../planning-experiment-2026-10-26.md) | [planning](../../experiments/planning/README.md) | `data/planning/` | [目录](planning-2026-10-26/)；[协议](planning-2026-10-26/main-study-v1.json)、[summary.json](planning-2026-10-26/summary.json)、生成器/预测核验、压缩测试题与预测计划及图 |
| [持续动力学与计时](../dynamics-experiment-2026-10-26.md) | [dynamics](../../experiments/dynamics/README.md) | `data/dynamics/` | [目录](dynamics-2026-10-26/)；[正式协议](dynamics-2026-10-26/main-study-v2.json)、[summary.json](dynamics-2026-10-26/summary.json)、单列的 pilots 与图 |
| [完整状态连续运行](../continuity-experiment-2026-10-27.md) | [continuity](../../experiments/continuity/README.md) | `data/continuity/` | [目录](continuity-2026-10-27/)；[协议](continuity-2026-10-27/main-study-v1.json)、[汇总及逐种子 CSV](continuity-2026-10-27/aggregate/)、执行/分叉/恢复核验 |
| [旧经历与时间信用整合](../integration-experiment-2026-10-27.md) | [integration](../../experiments/integration/README.md) | `data/integration/` | [详细证据索引](integration-2026-10-27/README.md) 区分正式汇总、执行、预实验和事后端点观察；完整训练存档不在该目录 |
| [独立读出与前向时间信用](../credit-experiment-2026-10-27.md) | [credit](../../experiments/credit/README.md) | `data/credit/` | [目录](credit-2026-10-27/)；[主/复访汇总](credit-2026-10-27/aggregate/)、[紧凑读出证据](credit-2026-10-27/probe-aggregate-v1/overview.md)、协议/修订/完成清单及图；全量读出汇总仍在本机 |
| [既有回路与非线性扩展](../loops-experiment-2026-10-28.md) | [loops](../../experiments/loops/README.md) | `data/loops/` | [目录](loops-2026-10-28/)；[既有回路审计](loops-2026-10-28/audit-aggregate-v1/report.md)、[扩展汇总](loops-2026-10-28/extension-aggregate-v1/report.json)、协议/完成清单及图 |
| [渐退与再生长](../rewiring-experiment-2026-10-28.md) | [rewiring](../../experiments/rewiring/README.md) | `data/rewiring/` | [目录](rewiring-2026-10-28/)；[报告及 CSV](rewiring-2026-10-28/aggregate-v1/)、协议/执行修订/完成清单及图 |
| [结构因素与空闲惩罚](../factors-experiment-2026-10-29.md) | [factors](../../experiments/factors/README.md) | `data/factors/` | [目录](factors-2026-10-29/)；[报告及 CSV](factors-2026-10-29/aggregate-v1/)、协议/完成清单及图；逐请求分母、年龄和历史暴露分列 |
| [随机出生与持续课程](../lifelong-experiment-2026-10-29.md) | [lifelong](../../experiments/lifelong/README.md) | `data/lifelong/` | [目录](lifelong-2026-10-29/)；[报告及 CSV](lifelong-2026-10-29/aggregate-v1/)、主协议、补充覆盖协议、完成清单及图 |
| [原生习得与功能性组织](../organization-experiment-2026-10-30.md) | [organization](../../experiments/organization/README.md) | `data/organization/` | [目录](organization-2026-10-30/)；[主研究](organization-2026-10-30/aggregate-v1/)、[习得对照](organization-2026-10-30/acquisition-aggregate-v1/)、各自协议、完成清单及图；运行笔记和机械试验单列 |
| [共享无向图](../undirected-results-2026-10-30.md) | [undirected](../../experiments/undirected/README.md) | `data/undirected/` | [目录](undirected-2026-10-30/) 保留协议、命令、[运行记录](undirected-2026-10-30/run-status.md)、中期结果/图及独立核验记录；完整最终报告、分析和完成清单在本机 `data/undirected/`，中期文件不替代最终结果 |
| [启动经历与功能性删边](../reports/structure/coverage-exit-experiment-2026-11-02.md) | [coverage_exit](../../experiments/coverage_exit/README.md) | 正式 `data/coverage-exit/`；机械检查另在 `data/coverage_exit/` | [目录](coverage-exit-2026-11-02/) 有执行成本[输入](coverage-exit-2026-11-02/execution-inputs.json)、图及 [RTRL 后端复测材料](coverage-exit-2026-11-02/fast-rtrl/README.md)；行为协议、训练/删边结果和完整恢复材料主要仍在本机 |
| [自主行动与旧任务返回](../reports/actions/action-return-experiment-2026-11-03.md) | [action_return](../../experiments/action_return/README.md) | `data/action-return/` | [目录](action-return-2026-11-03/) 当前保存 [配对复拟合图](action-return-2026-11-03/paired-refit.png)；协议、逐种子计数、审计和撤出/删边结果仍在本机 |
| [内容与计时](../reports/actions/content-timing-experiment-2026-11-03.md) | [content_timing](../../experiments/content_timing/README.md) | `data/content-timing/` | [目录](content-timing-2026-11-03/) 当前保存 [绘图数值](content-timing-2026-11-03/figure-values.json) 和图；完整自然轨迹、配对分叉、读出与迁移核验仍在本机 |
| [等待中学习内容](../reports/actions/wait-content-experiment-2026-11-03.md) | [wait_content](../../experiments/wait_content/README.md) | `data/wait-content/` | [目录](wait-content-2026-11-03/) 当前保存 [独立重建的行为数值](wait-content-2026-11-03/free-behavior.json) 和图；完整训练、长任务追踪与审计仍在本机 |
| [实际习得与旧规则保持](../reports/memory/learn-remember-experiment-2026-11-03.md) | [learn_remember](../../experiments/learn_remember/README.md) | `data/learn-remember/` | [目录](learn-remember-2026-11-03/) 当前保存 [种子级汇总与来源 SHA](learn-remember-2026-11-03/results.json) 和图；训练、复习、自主评估、记忆/部署/状态移植和独立审计仍在本机 |
| [旧经历迁移与状态持续](../reports/memory/experience-transfer-experiment-2026-11-03.md) | [experience_transfer](../../experiments/experience_transfer/README.md) | `data/experience-transfer/` | [迁移、保持与来源 SHA](experience-transfer-2026-11-03/paired-curves.json) · [状态配对分子与分母](experience-transfer-2026-11-03/state-release.json) · [图表目录](experience-transfer-2026-11-03/) |
| [等预算旧经验复习选择](../reports/memory/review-selection-experiment-2026-11-03.md) | [review_selection](../../experiments/review_selection/README.md) | `data/review-selection/` | [逐种子学习曲线、切换计数及来源 SHA](review-selection-2026-11-03/counts-and-curves.json) · [三种复习方式的自由行为图](review-selection-2026-11-03/review-selection.png) |
| [等待监督的位置](../reports/actions/wait-position-experiment-2026-11-03.md) | [wait_position](../../experiments/wait_position/README.md) | `data/wait-position/` | [逐种子时机错误、切换对和来源校验值](wait-position-2026-11-03/counts.json) · [行为对比图](wait-position-2026-11-03/wait-position.png) |
| [结束正例的位置](../finish-position-experiment-2026-11-03.md) | [finish_position](../../experiments/finish_position/README.md) | `data/finish-position/` | [分母、时机错误、学习速度与来源校验值](finish-position-2026-11-03/counts.json) · [自由行为对照](finish-position-2026-11-03/finish-position.png) |
| [相邻时间边界与内容读出](../reports/actions/timing-boundary-experiment-2026-11-04.md) | [timing_boundary](../../experiments/timing_boundary/README.md) | `data/timing-boundary/` | [逐种子读出、真实行为、分母与来源校验值](timing-boundary-2026-11-04/results.json) · [冻结状态诊断图](timing-boundary-2026-11-04/timing-boundary.png) |
| [时机与内容分别学习](../reports/actions/action-split-experiment-2026-11-05.md) | [action_split](../../experiments/action_split/README.md) | `data/action-split/` | [原配方数值](action-split-2026-11-05/results.json) · [新请求归一化补测](action-split-2026-11-05/balanced-results.json) · [主图](action-split-2026-11-05/action-split.png) · [补测图](action-split-2026-11-05/balanced-action-split.png) |
| [保留原策略后预测时间](../remaining-time-experiment-2026-11-06.md) | [remaining_time](../../experiments/remaining_time/README.md) | `data/remaining-time/` | [逐种子行为、时间误差与来源校验值](remaining-time-2026-11-06/results.json) · [共同历史和自主行为图](remaining-time-2026-11-06/remaining-time.png) |
| [实际教师结束时机](../teacher-timing-experiment-2026-11-06.md) | [teacher_timing](../../experiments/teacher_timing/README.md) | `data/teacher-timing/` | [逐种子行为、配对变化、标签覆盖与来源](teacher-timing-2026-11-06/results.json) · [自主完成与时机错误图](teacher-timing-2026-11-06/teacher-timing.png) |
| [连续状态下覆盖与保持](../coverage-retention-experiment-2026-11-07.md) | [coverage_retention](../../experiments/coverage_retention/README.md) | `data/coverage-retention/` | [新世界/原世界计数、训练暴露、答案签名与来源](coverage-retention-2026-11-07/results.json) · [时长与规则保持图](coverage-retention-2026-11-07/coverage-retention.png) |
| [配对旧经验复习与后缀保持](../reports/memory/episodic-review-experiment-2026-11-07.md) | [episodic_review](../../experiments/episodic_review/README.md) | `data/episodic-review/` | [两个阶段的逐种子行为、错误签名、预算与来源](episodic-review-2026-11-07/results.json) · [复习及停止后的保持图](episodic-review-2026-11-07/episodic-review.png) |

关联状态的新一轮：[研究报告](../associative-state-experiment-2026-11-07.md) · [代码](../../experiments/associative_state/README.md) · [第一版逐种子指标](associative-state-2026-11-07/results.json) · [独立审计](associative-state-2026-11-07/audit.json) · [共享地址版指标](associative-state-2026-11-07/shared-v2/results.json) · [共享版审计](associative-state-2026-11-07/shared-v2/audit.json)。本机原始工件在 `data/associative-state/`，两版协议与结果分别保留。

学习绑定的后续：[研究报告](../reports/memory/learned-binding-experiment-2026-11-07.md) · [代码](../../experiments/learned_binding/README.md) · [第一版全部行为与训练来源](learned-binding-2026-11-07/results.json) · [动作/奖励/优化器审计](learned-binding-2026-11-07/audit.json) · [动作损失诊断](learned-binding-2026-11-07/action-loss.json) · [绑定信息只读诊断](learned-binding-2026-11-07/binding-probe.json)。完整原始记录在 `data/learned-binding/`。

11/10固定encoder的追加：[报告](../reports/memory/frozen-trace-experiment-2026-11-10.md) · [全部结果](frozen-trace-2026-11-10/results.json) · [审计](frozen-trace-2026-11-10/audit.json)。手写控制复用，不重复计算实验数量；该追加没有使内容翻译摆脱近随机水平。

`coverage_exit` 是代码目录名；`coverage-exit` 是正式数据/证据路径名。两个本机数据目录均实际存在且用途不同，不能统一改名或合并。同样，`action_return`、`content_timing`、`wait_content`、`learn_remember` 的代码名使用下划线，其数据与证据路径使用连字符。

## 初始化、局部可塑性与连续游戏

| 研究线 | 证据入口 |
|---|---|
| 11-11 FP32 初始化搜索 | [正式结果和适用边界](seed-evolution-2026-11-11-large/report.md) · [逐条件结果](seed-evolution-2026-11-11-large/results.json) · [本机全量审计](../../data/seed-evolution/2026-11-11-large-v1/audit.json) · [搜索协议与恢复](../reports/initialization/seed-evolution-experiment-2026-11-11.md) |
| 11-15 BF16 扩展 | 11-16 暂停，已记录 17,224／23,424 个候选。[进度](../../data/seed-evolution/2026-11-15-scale-bf16-v1/progress.json) · [暂停记录](../../data/seed-evolution/2026-11-15-scale-bf16-v1/pause-20261116.json) |
| 11-19 有向图局部可塑性 | [终代与回执分叉](../local-rule-experiment-2026-11-19.md) · [终代配对结果](../../data/undirected/2026-11-19-local-rule-v1/final_comparison.json) · [执行提速及生产回放](local-rule-2026-11-19/fast-training.md) · [精度核验](local-rule-2026-11-19/fast_local_precision_probe.md) |
| 11-19 脉冲游戏与迁移 | [逐研究问题的证据](../pulse-game-evidence-2026-11-19.md) · [跨游戏边界](../pulse-game-transfer-boundaries-2026-11-19.md) · [发布包与本机冻结数据](../../data/pulse-game/README.md) |

## 共享框架与历史材料

[共享 LIF 框架](../../src/README.md) 通过 [scripts/run.py](../../scripts/README.md) 把运行结果追加到本机 `data/results.jsonl`，文件任务写 `data/env/`。这些历史框架记录不属于上表某条独立研究的正式结果，配置指纹也不含种子、episode 预算或代码版本等全部条件。

[旧实现](../../experiments/legacy/README.md)、[原型](../../experiments/prototypes/README.md)、[局部诊断](../../experiments/diagnostics/README.md)、[基线](../../experiments/baselines/README.md) 与 [退役实现](../../experiments/retired/README.md) 的用途和兼容问题分别说明；旧版本材料见 [历史三卷索引](../archived/README.md)。`docs/evidence/` 中保存的分析脚本、源码快照、性能探针和中期说明用于保留当时过程，不能作为批量执行入口。

## 整理、验证与复现

只核对本页的链接和 UTF-8 编码，不读取检查点、不运行训练：

```powershell
python scripts/check_docs.py docs/evidence/README.md
```

完整复现从各线 README 和冻结协议开始。先确认所需原始存档、来源 SHA、源码快照及执行环境齐全，再在新工作副本和输出位置运行；包含绝对路径的协议不能仅改文字后视作原实验。旧协议、图和汇总保留其版本边界。很多报告、审计和绘图模块会向默认位置写产物，查资料时直接读取既有文件；本索引的维护不要求重跑这些模块。
