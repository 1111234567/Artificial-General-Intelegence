# Pulse game 回归测试

在仓库根目录运行整个游戏的测试，包含发布资料引用的顶层测试与本目录里的回归测试。

```powershell
.\.venv\Scripts\python.exe -m pytest -q experiments/pulse_game
```

| 范围 | 测试 |
|---|---|
| `self-evolving-v6` PoU 顶树突选择性解锁、`24` 端口 + `8` 动作双置换等变（`< 1e-5`）、不透明 Akrout 权重镜像零反传对齐、`dev/eval` 隔离统计及低秩协方差数值稳定性（5 项） | [test_self_evolving_v6_selective_unlock.py](test_self_evolving_v6_selective_unlock.py)（5 项） |
| `self-evolving-v5` 双隔室+自发睡眠去噪、`A=8` 局部反馈镜像与连续 `2D` `O(2)` 等变及零泄漏检验（12 项） | [test_self_evolving_v5_sleep_dendrite.py](test_self_evolving_v5_sleep_dendrite.py)（6 项）、[test_self_evolving_v5_transfer_scale.py](test_self_evolving_v5_transfer_scale.py)（6 项） |
| `self-evolving-v4` B1–B4 连续探索、20 时代正交压缩、多步 OOD 序列与 6 时代统一有机体及零溢出 NVRTC/PyTorch 等价（23 项） | [test_self_evolving_v4_continuous.py](test_self_evolving_v4_continuous.py)（5 项）、[test_self_evolving_v4_compress.py](test_self_evolving_v4_compress.py)（6 项）、[test_self_evolving_v4_seq.py](test_self_evolving_v4_seq.py)（6 项）、[test_self_evolving_v4_unified.py](test_self_evolving_v4_unified.py)（6 项） |
| 外部标准持续学习基准离线校验（不依赖网络，验证 OWM / GPM / `agi_orth` / 无反传 `agi_orth_local_wm` 与单头 Domain-IL / Holm-Bonferroni 统计） | [test_standard_cl_benchmark.py](test_standard_cl_benchmark.py)（5 项） |
| `self-evolving-v3` 模块化扩容、可预测方差增益好奇心、多步序列有界矩阵资格迹、`K=1` 在线巩固与公平多克隆 / 配对 CI 检验 | [test_self_evolving_modular.py](test_self_evolving_modular.py)（5 项）、[test_self_evolving_curiosity.py](test_self_evolving_curiosity.py)（5 项）、[test_self_evolving_sequence.py](test_self_evolving_sequence.py)（5 项）、[test_self_evolving_online.py](test_self_evolving_online.py)（7 项） |
| 去形式化自主演化、端口盲等变、正交子空间巩固与 NVRTC 融合内核 | [test_self_evolving_graph.py](test_self_evolving_graph.py)（20 项）、[test_self_evolving_consolidation.py](test_self_evolving_consolidation.py)（4 项） |
| 通用离散 `A` 动作、连续 `2D` 传出、物种分化与 `ActiveInquiryWorld` 好奇心探究 | [test_self_evolving_multi_action.py](test_self_evolving_multi_action.py)（5 项）、[test_self_evolving_inquiry.py](test_self_evolving_inquiry.py)（4 项） |
| 双 GPU 动态工作窃取调度与 NVRTC CUBIN 磁盘缓存 | [test_dual_gpu_scheduler.py](test_dual_gpu_scheduler.py)（5 项） |
| 同质三因子 Delta 可塑图、WY 三角求解与 CUDAGraph 等价 | [test_unified_plastic_graph.py](test_unified_plastic_graph.py)（12 项） |
| 生内快照、冷启动对照、延迟回执与在线读写 | [test_portable_continuation.py](test_portable_continuation.py)、[test_online_learning_paths.py](test_online_learning_paths.py) |
| 环形环境、实际接触与感觉训练目标 | [test_ring_world.py](test_ring_world.py)、[test_ring_metric.py](test_ring_metric.py)、[ring_alt_test.py](ring_alt_test.py) |
| 受体生长、跨场所经历与连续状态 | [ring_alt_chemical_test.py](ring_alt_chemical_test.py)、[ring_alt_habitats_test.py](ring_alt_habitats_test.py) |
| 对称探查、旋转对照与脉冲巩固 | [active_symmetry_test.py](active_symmetry_test.py)、[symmetry_spike_test.py](symmetry_spike_test.py)、[test_spike_policy.py](test_spike_policy.py)、[spike_consolidate_test.py](spike_consolidate_test.py) |
| 吸引子编码与因果前窗 | [attractor_motif_test.py](attractor_motif_test.py) |
