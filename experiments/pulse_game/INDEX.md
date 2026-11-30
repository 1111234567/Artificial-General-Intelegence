# Pulse game 代码导航

[两地点数据集 v1](../../docs/two-site-v1.md)提供[数据构建与批读取](two_site_data.py)、[交互环境](two_site_env.py)、[现有控制器的训练和冻结评估](two_site_benchmark.py)及[只依赖 NumPy 的示例](two_site_example.py)。

[发布版复现命令](README.md) · [研究证据](../../docs/pulse-game-evidence-2026-11-19.md) · [报告与汇总脚本](reporting/README.md) · [回归测试](tests/README.md)

> [!NOTE]
> **架构重构与历史保留边界**：1）原先 `9,932` 行单体模块 [self_evolving_cuda.py](self_evolving_cuda.py) 与约 `6.4k` 行 V4/V5 CUDA 运行器模块（[self_evolving_v4_cuda.py](self_evolving_v4_cuda.py)、[self_evolving_v4_compress_cuda.py](self_evolving_v4_compress_cuda.py)、[self_evolving_v4_seq_cuda.py](self_evolving_v4_seq_cuda.py)、[self_evolving_v4_unified_cuda.py](self_evolving_v4_unified_cuda.py)、[self_evolving_v5_cuda.py](self_evolving_v5_cuda.py)）已全部收敛为兼容重导出门面（分别 `< 60` 行与 `29` 行），底层运行时与共享 NVRTC 核运行器统一归入 [cuda_kernels/nvrtc_runtime.py](cuda_kernels/nvrtc_runtime.py)、[cuda_kernels/v4_runners.py](cuda_kernels/v4_runners.py)、[cuda_kernels/v5_runners.py](cuda_kernels/v5_runners.py) 等模块化子包，全部 NVRTC 核源码字符串与重构前保持 100% SHA-256 字节一致；2）跨版本外部公开数据集评测标准与统计体系独立位于 [experiments/continual_benchmark/](../continual_benchmark/README.md)（见 [benchmark-standard-v1.md](../../docs/benchmark-standard-v1.md)）；3）本目录下历史单轮脚本涉及 `307` 处 `docs/**/*.json` 证据引用以及 `.gitattributes` / `release-verification.json` 哈希锁定基线，因此原地冻结保留，不再擅自删改路径。

## 11 月 27–30 日：同质可塑图与自主演化

| 任务 | 代码 |
|---|---|
| `self-evolving-v6` PoU 顶树突门控 + 外奖赏负惊奇隔离招募（`TransferA8World` `n=20` 消除 V5 掌握期负迁移死锁；外部三轨 `local_pou_dendrite` 联结扩展见 [continual_benchmark](../continual_benchmark/README.md)） | [V6 选择性解锁脚本](self_evolving_v6_selective_unlock.py)、[V6 单元测试](tests/test_self_evolving_v6_selective_unlock.py)、[v6 证据报告](../../docs/evidence/self-evolving-v6/README.md) |
| `self-evolving-v5` 双隔室+自发睡眠去噪（P1）、`A=8` Akrout 局部权重镜像与连续 `2D` `O(2)` 等变控制（P2）及零泄漏 Blind 评测 | [P1 双隔室+睡眠脚本](self_evolving_v5_sleep_dendrite.py)、[P1 CUDA 核](self_evolving_v5_cuda.py)、[P2 `A=8` 与 `2D` 脚本](self_evolving_v5_transfer_scale.py)、[V5 单元测试](tests/README.md)、[v5 盲测证据报告](../../docs/evidence/self-evolving-v5/README.md) |
| `self-evolving-v4` 统一局部自演化有机体 B1–B4（`4×16` 模块化、真误差下降探索、20 时代正交压缩对比、跨步 OOD 序列与 6 时代统一体）与零溢出 NVRTC 核 | [v4 共享模块核心](v4_core.py)、[B1 连续探索](self_evolving_v4_continuous.py)、[B1 CUDA 核](self_evolving_v4_cuda.py)、[B2 20 时代压缩](self_evolving_v4_compress.py)、[B2 CUDA 核](self_evolving_v4_compress_cuda.py)、[B3 多步序列 OOD](self_evolving_v4_seq.py)、[B3 CUDA 核](self_evolving_v4_seq_cuda.py)、[B4 6 时代统一体](self_evolving_v4_unified.py)、[B4 CUDA 核](self_evolving_v4_unified_cuda.py)、[23 项单元测试](tests/README.md)、[v4 盲测证据报告](../../docs/evidence/self-evolving-v4/README.md) |
| 外部标准持续学习基准对比（`Permuted-MNIST 10T`、`Split-Fashion Domain-IL` 与 `Task-IL`，含 `Adam / EWC / OWM / GPM / agi_orth_subspace / DFA / Akrout WM`） | [外部标准基准脚本](standard_cl_benchmark.py)、[离线单元测试](tests/test_standard_cl_benchmark.py)、[v5 外标扩展证据](../../docs/evidence/self-evolving-v5/README.md)、[v4 横向对比证据](../../docs/evidence/standard-cl-audit/README.md) |
| `self-evolving-v3` 四大支柱（块模块化 10 时代扩容、防“噪声电视”可预测方差增益、多步序列有界矩阵资格迹、`K=1` 单生命周期巩固及 `n=10` 公平克隆复核）及双 GPU LPT 协同 | [模块化 10 时代扩容](self_evolving_modular.py)、[外部预测增益防电视](self_evolving_curiosity.py)、[多步序列矩阵资格迹](self_evolving_sequence.py)、[单生命巩固与公平多克隆对照](self_evolving_online.py)、[NVRTC 零溢出内核](self_evolving_cuda.py)、[双 GPU 动态调度器](../../scripts/dual_gpu.py)、[双端单元测试](tests/README.md)、[v3 证据与口径说明](../../docs/evidence/self-evolving-v3/README.md) |
| `self-evolving-v2` 峰值算力 NVRTC 内核、通用离散 `A` / 连续 `2D` 动作传出、无回放仿射正交巩固与物种分化 / 感官好奇心主动探究 | [主演化与 orth_subspace 巩固](self_evolving_graph.py)、[NVRTC 寄存器常驻内核](self_evolving_cuda.py)、[通用动作与连续控制](self_evolving_multi_action.py)、[阶段 1B 巩固套件](self_evolving_consolidation.py)、[物种分化与主动探究](self_evolving_inquiry.py)、[共 70 项自主演化测试](tests/README.md)、[v2 证据说明](../../docs/evidence/self-evolving-v2/README.md) |
| 去形式化端口盲三因子演化、两地点纯奖励冷启动与连续 4 时代自主生长基线 | [模型、ES 与多时代演化](self_evolving_graph.py)、[20 项主干单元测试](tests/test_self_evolving_graph.py)、[v1 证据说明](../../docs/evidence/self-evolving-v1/README.md) |
| 消除外挂 GRU 的同质三因子 Delta 可塑图、WY 三角/CUDAGraph 加速与 GPU+CPU 异构扫描 | [同质图与训练评估](unified_plastic_graph.py)、[异构扫描调度](unified_plastic_sweep.py)、[12 项单元测试](tests/test_unified_plastic_graph.py)、[v1](../../docs/evidence/unified-plastic-v1/README.md) · [v2](../../docs/evidence/unified-plastic-v2/README.md) · [v3](../../docs/evidence/unified-plastic-v3/README.md) |

## 11 月 20–21 日的训练和复算

| 任务 | 代码 |
|---|---|
| 同一困难个体的训练为什么分岔，互换经历能否改变结果 | [旧轨迹重放](learning_fork_path.py)、[整段交换](learning_fork_swap.py)、[新前史与新后续](learning_fork_future.py)、[单批互换](learning_fork_single.py)、[报告](../../docs/learning-fork-2026-11-26.md) |
| 定位哪次写入伤到旧地，验证两地能否共同习得 | [逐拍贡献](cross_write_ticks.py)、[冻结停写](cross_write_cut.py)、[规则翻转](cross_write_reversal.py)、[同状态分问训练](cross_write_practice.py)、[报告](../../docs/cross-write-2026-11-21.md) |
| 分开感觉与收益的发生时刻和符号，再看回访 | [物理世界](receipt_order_world.py)、[五组续训](receipt_order_fit.py)、[一次回执的四格分叉](receipt_order_fork.py)、[单一先后训练](receipt_order_direction.py)、[报告](../../docs/receipt-order-2026-11-21.md) |
| 回执时间不固定时自主保留地址、选时写入 | [原生训练](delayed_binding_native.py)、[原生和已学接口的行为](delayed_binding_eval.py)、[神经状态探针](delayed_binding_probe.py)、[每拍运行的控制器](delayed_binding_stream.py)、[控制器闭环评估](delayed_binding_stream_eval.py)、[报告](../../docs/delayed-binding-2026-11-21.md) |
| 原生动作连接能否学会按地点选门，何种读写支持切回旧地 | [原生运动入边](motor_binding_native.py)、[感觉口动作读写](motor_binding_port.py)、[本体活动寻址](motor_binding_activity.py)、[报告](../../docs/motor-binding-2026-11-21.md) |
| 等待和一个完整任务之后再学，回访 A、B 两地点 | [等待位置训练](running_start_fit.py)、[接续任务](running_start_eval.py)、[空转干预](running_start_idle.py)、[两地点游戏](running_start_sites.py)、[实收训练](running_start_sites_fit.py)、[回执归因教学](running_start_credit.py)、[结果](../../docs/running-start-2026-11-21.md) |
| 等待时长与位置改变后，首笔记忆如何影响真实选门 | [等预算续训](wait_curriculum_fit.py)、[行为检验](wait_curriculum_eval.py)、[快权解码](wait_curriculum_memory.py)、[时间互换](wait_curriculum_transfer.py)、[观察前的状态互换](wait_curriculum_warm_start.py)、[报告](../../docs/wait-curriculum-2026-11-21.md) |
| 训练查房地址，核验当前问题和早先事实的作用 | [模型](demand_recall_model.py)、[训练](demand_recall_fit.py)、[行为检验](demand_recall_eval.py)、[查询与矩阵互换](demand_recall_cross.py)、[报告](../../docs/demand-recall-2026-11-20.md) |
| 双复查时核对较早事实、原生试探与实际动作 | [世界](double_visit_world.py)、[训练](double_visit_fit.py)、[直接询房定位](double_visit_localize.py)、[阶段报告](../../docs/double-visit-2026-11-20.md) |
| 部署改道任务，复算旧图留出与副区中间房移植 | [世界](reroute_world.py)、[训练](reroute_fit.py)、[首次行动](reroute_eval.py)、[冻结旧图留出](reroute_novel.py)、[房间干预](reroute_midpoint.py)、[报告](../../docs/reroute-2026-11-20.md) |
| 让主区利用克隆预测并行动 | [双门环境](fork_lesson_world.py)、[整体具身训练](fork_lesson_fit.py)、[冻结留出](fork_lesson_eval.py)、[内试探](fork_lesson_whatif.py)、[阶段报告](../../docs/fork-lesson-2026-11-20.md) |
| 比较一次试写的外置重演与整图内在计算 | [回执和草稿](draft_rehearse.py)、[完整循环图](native_rehearsal_graph.py)、[独立行为检验](native_rehearsal_eval.py)、[跨进程部署核验](native_rehearsal_stream.py)、[阶段结果](../../docs/native-rehearsal-2026-11-20.md) |
| 复算边地址选择、实际单路训练与旧回执回放 | [小组诊断](edge_site_diagnostic.py)、[共享选边训练](edge_site_train_fit.py)、[独立留出](edge_site_eval.py)、[配平 B 的回放复验](edge_site_replay_check.py)、[结果](../../docs/edge-site-2026-11-20.md) |
| 复算期限提示、实际单路线、反馈冲突和写入 | [单路训练](noon_horizon_online.py)、[路径账本核验](noon_horizon_online_audit.py)、[回执核验](noon_agreement_eval.py)、[写入或跳过的真实后续](noon_commit_eval.py)、[研究报告](../../docs/active-review-2026-11-20.md) |
| 定位交错学习的实验代码和各轮数据 | 下方的[跨对象学习入口](#按研究问题找代码)与[按研究挑选审计包](../../docs/evidence/reproduce-2026-11-20.md) |

## 公用入口

| 任务 | 代码 |
|---|---|
| 运行冻结控制器，保存或恢复同一生命的状态 | [lifelong_agent.py](lifelong_agent.py)、[live_continuity.py](live_continuity.py)、[lifetime_retention_fork.py](lifetime_retention_fork.py) |
| 复算旧符号控制器封存结果 | [legacy_grounded_release.py](legacy_grounded_release.py) |
| 生成 CPU 包，校验新进程续跑与晨间发布证据 | [export_reference.py](export_reference.py)、[portable_reboot.py](portable_reboot.py)、[morning_release_check.py](morning_release_check.py) |
| 查主图与个体行为轨迹的生成过程 | [morning_digest.py](morning_digest.py)、[morning_figure.py](morning_figure.py)、[morning_trace.py](morning_trace.py)、[morning_lifetime_review.py](morning_lifetime_review.py) |
| 查批量物理实现与吞吐对照 | [unified_physical.py](unified_physical.py)、[unified_gpu.cu](unified_gpu.cu)、[physical_counts.py](physical_counts.py)、[physical_throughput_bench.py](physical_throughput_bench.py) |

## 按研究问题找代码

跨对象学习从[冻结容量回放](interleave_capacity.py)、[真实回访目标对照](interleave_revisit_train.py)、[混合生命训练](interleave_train.py)与[全新对象第一次行动](interleave_induction.py)进入。各对照与使用口径见[研究记录](../../docs/interleaved-learning-2026-11-20.md)。

| 跨对象学习的复现入口 | 实现和已有证据 |
|---|---|
| 看一张具体图怎样吃、写入和行动 | [固定个体回放](interleave_triangle_example.py) · [两个真实世界实例](../../docs/evidence/interleaved-learning-2026-11-20/triangle-lived-example-64000.md) |
| 比较训练经历怎样改变学习能力 | [不同气味几何的同预算训练](interleave_geometry_curriculum.py) · [两种技能的训练顺序](interleave_cross_skill.py) · [一生七次接触和两次实际行动](interleave_one_life.py) |
| 复算同一个状态能答对几件事 | [普通世界与几何泛化](interleave_geometry_eval.py) · [六项记忆分叉](interleave_cross_skill_eval.py) · [连续双答与独立留出](interleave_one_life_eval.py) |
| 定位已有权重写入、低精度摘要与慢速巩固 | [同一存档的写入分量](interleave_triangle_components.py) · [习得稳定力度](interleave_adaptive_reference.py) · [慢副本的低精度实测](../../docs/evidence/interleaved-learning-2026-11-20/dynamic-quantized-reference.md) |
| 对冻结图加速和核对源码 | [逐味觉展开八种赋值](interleave_triangle_prefix.py) · [配对测速和位级验证](../../docs/evidence/interleaved-learning-2026-11-20/triangle-prefix-bench.md) · [研究证据索引](../../docs/evidence/interleaved-learning-2026-11-20/README.md) |

局部可塑图从实际终局收益学习。[训练](local_trace_train.py) · [冻结评估](local_trace_eval.py) · [等时读出](local_trace_timing.py) · [物理分量消融](local_trace_components.py)

| 研究问题 | 环境或机制 | 实验与测量 |
|---|---|---|
| 多经历能否积累更好的写入方法 | [全参数写入](self_param_writer.py) · [连续活动](self_dose_continuous.py) | [连续生命](self_dose_life.py) · [启蒙样本与时间](self_dose_boot.py) · [梯度精确枚举](self_dose_expected_credit.py) |
| 图能否在启蒙后生成对自身边、偏置与写入端的修改 | [原生写入和读回](self_write_core.py) · [梯度启蒙](self_write_core_bootstrap.py) | [长生命](self_write_core_lifetime.py) · [写入器移植](self_write_transfer.py) · [信息选择](self_write_inquiry.py) · [局部自我探测](self_write_view_probe.py) |
| 无端图能否在生命中形成少量有用的入边交互 | [稀疏系数与候选采样](sparse_pairs_model.py) · [多次回执印证](sparse_alt_model.py) | [出生起训练](sparse_pairs_study.py) · [切换化学关系](sparse_pair_switch.py) · [成熟功能定位](sparse_location_roles.py) |
| 一张内部没有端点的图能否从反馈学习新规律 | [统一感觉动作图](unified_live_graph.py) · [连续图和快速回执学习器](open_life_model.py) | [改变偏好方向并移植突触图](open_graph_orthogonal.py) · [同一气味对在两条生命里有相反答案](open_graph_remap.py) |
| 出生图能否自由分配入边、出边，或先在多个环内独立循环 | [自由强连通图](free_graph_model.py) · [分环和随机跨环边](module_graphs.py) | [自由图对照](free_graph_study.py) · [分环对照](module_graph_study.py) · [集中输出干预](free_hub_audit.py) |
| 模型能否依据实际行动结果修改接线 | [训练期选择增退边](plastic_topology_modules.py) · [生内接线变化](live_module_edits.py) | [稳定与反转世界的同出生对照](live_module_edits_study.py) |
| 生长、调权和退出能否在同一生命中协作 | [所有活跃参数的回执更新](joint_live_model.py) · [从零决定新边的位置与首个权重](coupled_birth.py) | [联合模型选参和确认](joint_live_integrated.py) · [新生边的数值干预](live_edge_probe.py) |
| 能否按近期证据决定旧经验的共享强度 | [共享系数](trust_gate.py) · [真实回执重放](trust_replay.py) | [训练和留出](trust_study.py) · [连续改变旧经历的相似程度](transfer_overlap.py) |
| 自环、单环、多环分别如何处理顺序和对称规则 | [图结构和训练](ring_logic_model.py) · [20 项输入表](ring_logic_world.py) | [等预算对照](ring_logic_study.py) · [固定端口的表达能力](ring_witness.py) |
| 相关经历能否加快陌生关系的生内学习 | [配对世界](relation_world.py) · [快矩阵学习器](relation_learner.py) | [训练与封存](relation_study.py) · [逐世界分析](relation_analysis.py) |
| 需要辨认脉冲顺序时，有向环能带来什么 | [顺序游戏](order_world.py) · [两种拓扑](order_model.py) | [原试验](order_study.py) · [独立复测](order_replication.py) · [动作重放核验](order_verify.py) |
| 脉冲如何改变运动并产生实际接触 | [world.py](world.py)、[mixture_world.py](mixture_world.py)、[mixture_flash.py](mixture_flash.py) | [paired_choice.py](paired_choice.py)、[mixture_benchmark.py](mixture_benchmark.py) |
| 固定网络能否在不同任务里保留能力 | [motor_lif.py](motor_lif.py)、[spike_policy.py](spike_policy.py)、[attractor_motif.py](attractor_motif.py) | [transfer.py](transfer.py)、[confirm_spiking.py](confirm_spiking.py)、[attractor_motif_find.py](attractor_motif_find.py) |
| 旧控制器如何接入真实回执和新动作 | [legacy_bridge.py](legacy_bridge.py)、[legacy_grounded.py](legacy_grounded.py) | [legacy_bridge_fork.py](legacy_bridge_fork.py)、[legacy_grounded_outcomes.py](legacy_grounded_outcomes.py)、[legacy_grounded_graph_control.py](legacy_grounded_graph_control.py) |
| 隐藏规律翻转后，状态如何更新和返回 | [unified_world.py](unified_world.py)、[longrun_world.py](longrun_world.py)、[habitat_deploy.py](habitat_deploy.py) | [independent_births.py](independent_births.py)、[longrun_study.py](longrun_study.py)、[repeated_game_switch.py](repeated_game_switch.py) |
| 局部地址如何分开、复用和保护经历 | [adaptive_local.py](adaptive_local.py)、[context_local.py](context_local.py)、[context_local_active.py](context_local_active.py) | [adaptive_local_audit.py](adaptive_local_audit.py)、[context_local_run.py](context_local_run.py)、[old_context_fork.py](old_context_fork.py) |
| 探查的时机和代价如何改变真实收益 | [active_symmetry_world.py](active_symmetry_world.py)、[active_symmetry_agent.py](active_symmetry_agent.py) | [active_symmetry_train.py](active_symmetry_train.py)、[active_symmetry_final.py](active_symmetry_final.py) |
| 无标签感觉、场所与接触历史如何影响行为 | [ring_world.py](ring_world.py)、[ring_alt_chemical.py](ring_alt_chemical.py)、[ring_alt_habitats.py](ring_alt_habitats.py) | [ring_alt_chemical_run.py](ring_alt_chemical_run.py)、[ring_alt_chemical_shift.py](ring_alt_chemical_shift.py)、[ring_alt_matched.py](ring_alt_matched.py) |
| 对称变换与脉冲巩固是否保留可迁移结构 | [symmetry_spike.py](symmetry_spike.py)、[spike_consolidate.py](spike_consolidate.py) | [symmetry_spike_matrix.py](symmetry_spike_matrix.py)、[spike_consolidate_run.py](spike_consolidate_run.py) |
| 实际回执延迟时，写入如何找到正确事件 | [credit_wait.py](credit_wait.py)、[delayed_receipts.py](delayed_receipts.py) | [credit_wait_study.py](credit_wait_study.py)、[delayed_receipt_study.py](delayed_receipt_study.py)、[receipt_fork.py](receipt_fork.py) |
| 经历能否跨对象复用，以及何时需要复习 | [object_world.py](object_world.py)、[content_routing.py](content_routing.py)、[recall_world.py](recall_world.py) | [object_transfer_study.py](object_transfer_study.py)、[replay_study.py](replay_study.py)、[recurring_fork.py](recurring_fork.py) |
| 主动行动后的感觉与价值如何训练 | [scout_world.py](scout_world.py)、[scout_neural.py](scout_neural.py)、[meta_scout_model.py](meta_scout_model.py) | [scout_neural_train.py](scout_neural_train.py)、[scout_neural_reward.py](scout_neural_reward.py)、[meta_scout_train.py](meta_scout_train.py) |
| 两步路径上如何绑定转移与终点价值 | [twostep_world.py](twostep_world.py)、[twostep_latent.py](twostep_latent.py)、[twostep_rewire.py](twostep_rewire.py) | [twostep_reward.py](twostep_reward.py)、[twostep_rewire_matched.py](twostep_rewire_matched.py) |
| 背景与食物共用感觉端口时，怎样认出旧背景 | [untyped_senses.py](untyped_senses.py)、[untyped_revisit.py](untyped_revisit.py) | [混合感觉口实验](untyped_revisit_study.py) · [角色识别与回访结果](../../data/pulse-game/research-2026-11-19/untyped_revisit/report.md) |

按 [研究证据索引](../../docs/pulse-game-evidence-2026-11-19.md) 查各路线的协议、样本与结果。发布资料中列出的源码和测试路径可用于对应的封存复现。
