# 研究证据与正式存档索引

本页只索引现行 `main` 工作区内正式保留的八套隔离盲测证据报告及原始汇总 JSON（与专注理论公式的 [核心设计文档](../design.md) 严格分离，全部缩写/符号/变量定义见 [图模型术语表](../graph-parameter-terms.md)）；实验总览见 [实验总索引](../experiments.md)，本机运行时缓存见 [数据目录](../../data/README.md)。

> `2026-12-01` 全仓深度精简已将早期（10 月 22 日 – 11 月 30 日）的 ~68 个旧阶段证据目录、旧单轮报告及旧打包数据包（合计约 `3.09 GB`）完整封存至远端 Git Tag `archive/pre-v3-2026-12-01`，需要核验旧期数据时执行 `git checkout archive/pre-v3-2026-12-01` 即可检出。

## 现行保留的正式证据清单

| 证据目录 | 涵盖内容与规模 | 正式报告与原始汇总 JSON |
|---|---|---|
| **现行前沿：`spatial-readout-free-v1/`（`2026-12-03` 空间蓝图与无读出统一组织）** | 纯 FP32（`dual_perm_max_diff = 0.0`、零溢出全融合 NVRTC 核、`EVAL 5201..5220 × 4`）：Part I（Route-B `6` 臂 × `mirror_s / mirror_a / mirror_b`，揭露 `W_MI` 偷懒拐杖与 `2/4` 动作漏洞）；Part II（彻底废除 `W_MI` 的 `N_tot = 60 I + 4 M` 统一组织、`6` 臂 × `mirror_s / mirror_s_long / mirror_b4`，`NP` 结构强攻与纯局域 `Hebb` `mirror_b4 SNR=2.30×` 内部去噪） | [**spatial-readout-free-v1 证据报告**](spatial-readout-free-v1/README.md) · [Part I (`spatial_local`)](spatial-readout-free-v1/spatial_local_probe_20seed.json) · [Part II (`readout_free`)](spatial-readout-free-v1/readout_free_probe_20seed.json) |
| **照妖镜基线：`minimal-graph-v2/`（`2026-12-03` A/B 世界与 1 跳对称 `Q-TD`）** | `DEV 5101..5105` -> 盲测 `EVAL 5201..5220 × 4`（`3` 种子、`7` 臂在 `mirror_a` 与 `mirror_b` 同台对比、`NoRec_8_diag` / `ReadoutOnly_12` 差距检验、`N=32..128` 缩放及 `W_MI^T` 对称回传参照天际线） | [minimal-graph-v2 证据报告](minimal-graph-v2/README.md) · [minimal_v2_benchmark_20seed.json](minimal-graph-v2/minimal_v2_benchmark_20seed.json) |
| **减法底盘：`minimal-graph-v1/`（`2026-12-03` 去生物化减法与底牌）** | 纯 FP32（`allow_tf32=False`、`dual_perm_max_diff = 0.0`、`DEV 5101..5105` -> 盲测 `EVAL 5201..5220 × 4`）三轮受控实验完整数值：Study 1（10 臂逐项减法 `27+1` 跑分）、Study 2（6 臂 × 5 种子压缩与水库对照）、Study 3（`NoRec_8_diag` vs `ReadoutOnly_12` vs `Compact_15_fixT` 全套 Exp 1 / 9 控制组 / Exp 2 零样本 / 4× 长寿命饱和分析 / `N=32..128` 扩容曲线） | [minimal-graph-v1 证据报告](minimal-graph-v1/README.md) · [Study 1](minimal-graph-v1/minimal_subtraction_study_20seed.json) · [Study 2](minimal-graph-v1/minimal_compact_study_20seed.json) · [Study 3](minimal-graph-v1/minimal_floor_study_20seed.json) |
| **历史归档（已标作废）：`genomic-agent-v3/`（早期阶段 1.5）** | 早期拆除 `C1 + C2 + C3` 后的 `280p` 生物拟真 GRN + Dale 版本在留出种子 `5201..5220` 跑完的 `exp1 / exp2 / exp3` 历史快照（`2026-12-02` 审计暴露 8 项隐性拐杖后已标作废，仅保留历史对照；[现行极简设计见 `design.md`](../design.md)） | [v3 阶段 1.5 历史归档](genomic-agent-v3/README.md) · [exp1](genomic-agent-v3/exp1_mixed_revisit_280p_20seed.json) · [exp2](genomic-agent-v3/exp2_multiscale_no_crutch_280p_20seed.json) · [exp3](genomic-agent-v3/exp3_lesion_and_zeroshot_scale_20seed.json) |
| **冻结基准：`genomic-agent-v2/`** | 严格整数同参数量基因发育异构体（`140 / 280 / 560`，统一 `64` 节点稀疏循环图 / `6,332` 单迹突触），在隔离留出种子 `5201..5220` 完成 `7` 组 `n=20` 盲测（共 `2,420` 次运行、`0` 非有限值），涵盖 0 延迟组合流、变长黑窗、预测梯度分离、25% 亚群因果静默、6 时代反复回访与 `N=32..128` 零样本跨脑迁移 | [总报告](genomic-agent-v2/README.md) · [exp1a](genomic-agent-v2/exp1a_compositional_280p_20seed.json) · [exp1b](genomic-agent-v2/exp1b_multiscale_280p_20seed.json) · [exp2a](genomic-agent-v2/exp2a_multiscale_pred_detach_20seed.json) · [exp2b](genomic-agent-v2/exp2b_cell_lesions_20seed.json) · [exp2c](genomic-agent-v2/exp2c_continual_revisit_6era_20seed.json) · [exp3a](genomic-agent-v2/exp3a_isoparam_scaling_20seed.json) · [exp3b](genomic-agent-v2/exp3b_zeroshot_body_scale_20seed.json) |
| **原型存档：`genomic-agent-v1/`** | 首轮非等参基因发育原型（`K=6` `674p` vs `K=1` `69p`），`CompositionalCausalWorld` `n=20` 留出种子 `140` 次运行（记录双端精确等变 `0.0` 与 `K=1` 反超原因） | [v1 报告](genomic-agent-v1/README.md) · [genomic_agent_v1_20seed.json](genomic-agent-v1/genomic_agent_v1_20seed.json) |
| **外标基线：`continual-standard-v1/`** | 依据 [评测标准 v1](../benchmark-standard-v1.md) 在 `seq_fashion_delay / seq_pmnist_delay / seq_rotmnist` 完成 `m=5` 开发标定 + `n=20`（`2001..2020`）8 臂 `480` 次正式运行（$2^{20}$ 精确配对置换 + Holm + BH-FDR） | [外标 8 臂报告](continual-standard-v1/README.md) · [continual_standard_v1_20seed.json](continual-standard-v1/continual_standard_v1_20seed.json) |
| **外标 9 臂：`self-evolving-v6/`** | `TransferA8World` 选择性解锁 `320` 次评测与 `continual-standard-v1` 第 9 臂 `local_pou_dendrite` 合并 `540` 次同台汇总（支撑 `experiments/continual_benchmark` 最新外标榜单） | [v6 报告](self-evolving-v6/README.md) · [a8_selective_unlock_20seed.json](self-evolving-v6/a8_selective_unlock_20seed.json) · [continual_standard_v1_9arms_20seed.json](self-evolving-v6/continual_standard_v1_9arms_20seed.json) |

## 存储约定

- 本目录只保存各期冻结汇总 JSON 与可读分析报告（受 `.gitattributes` 原始字节保护，不混入原始运行日志）。
- 运行时产生的 `.pt` 发育基因检查点、MNIST/Fashion-MNIST IDX 缓存与断点续跑临时产物统一存放在 [data/](../../data/README.md)。
