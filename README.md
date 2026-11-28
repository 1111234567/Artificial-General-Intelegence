<a id="agi"></a>

# agi · 持续学习研究

我们想知道，一个智能体能否在时间中持续运行，让自己的行动、反馈和过去的经历改变以后的能力。远期目标是 AGI，眼前的问题是经验如何积累，以及学新事物时怎样保住旧能力。[研究目标与当前判断](agi.md)

<a id="目前测到了什么"></a>

## 研究进展

最新两轮围绕“消除外挂拼接结构、得到真正自主进化的全同质模型”推进：11 月 27 日的同质可塑图系列取消了 40 节点冻结身体与外挂 8 单元 GRU 的拆分，经分块 WY 三角求解、`CUDAGraph` 加速（`B=256` 提速 **83.4×**）与对数壁垒正交对比后，`v3` 在两地点验证相反门双对达成 **14 / 14 零塌缩（99.49%–99.50%）**。11 月 28 日的 `self-evolving-v1` 进一步彻底去形式化，去掉全部 5 项端口/事件人工辅助损失、GRU 外壳与 BPTT 梯度，仅靠全局标量 `±1` 多巴胺延迟门控与运动传出三因子资格迹，用 **536 参数**冷启动即在两地点演化出 **96.87%–99.06%** 验证双对（4/5 常规、2/5 全端口洗牌）；在连续 4 时代无中断演化流中 **5 / 5** 种子跨过新线索、双语境翻转与全 10 端口洗牌（Era 3 仅 **15.4 代**达 78%，提速 **3.17×**，Era 3b 洗牌达 **85.77%**）。11 月 29 日的 `self-evolving-v2` 进一步完成 `4 → 2 → 1B → 3` 四阶段演进：零外依 NVRTC 寄存器常驻 CUDA 内核（`local_spill=0`）将 `two-site W=16` 单代 `fused_nes_step` 在 RTX 5070 Ti 降至 **`1.266 ms`**（较 eager **`1009.1×`** / 较 CUDAGraph **`37.7×`**）、在 RTX 4060 Ti `L=128` 达 **`6.24M lives/s`**（占 FP32 SGEMM 峰值 **`31.6%`**），并把 5 种子 × 7 组 `run-multi-era` 压缩至 **`45.73 s`**（**`25.6×`**）；通用 `simplex_centered` / `2D continuous_executed` 运动传出通过感觉+动作双洗牌全等变验证，在 `two-site` 达 **99.77%**、`A=4` 达 **99.72% / 99.66%**、`A=8` 双洗牌 **3/3** 达 **60.77%**、连续 `2D` 反转达 **+0.8922 / +0.8943**；无回放、任务盲、端口全等变的仿射全周期正交子空间巩固 `orth_subspace` 将 10 种子末期 `Era 4` 零样本旧时代保持由 `60.62% / 60.08%` 跃升至 **`83.24% / 78.17%`**（`opp=76.48%`）；`4` 岛物种分化等预算纯奖励演化实现 `two-site-v1` **`10/10`**（`94.98% / 95.42%`）全收敛，端口不变感官方差好奇心驱动统一 `A=3` 多步探究任务在 `context_reversal` 达到 **`86.92%`（相反门 `89.26%–90.04%`，探查率 `93.46%–94.56%`）**。[自主演化 v2](docs/evidence/self-evolving-v2/README.md) · [自主演化 v1](docs/evidence/self-evolving-v1/README.md) · [同质可塑图 v3](docs/evidence/unified-plastic-v3/README.md) · [同质图基线 v1](docs/evidence/unified-plastic-v1/README.md)

| 想看什么 | 从这里进入 |
|---|---|
| 看最新的自主演化 v2 与同质可塑图主线 | [自主演化 self-evolving-v2](docs/evidence/self-evolving-v2/README.md) · [v1 基线](docs/evidence/self-evolving-v1/README.md) · [同质可塑图 v3](docs/evidence/unified-plastic-v3/README.md) · [自主演化代码](experiments/pulse_game/self_evolving_graph.py) · [NVRTC 融合内核](experiments/pulse_game/self_evolving_cuda.py) |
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
