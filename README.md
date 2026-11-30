<a id="agi"></a>

# agi · 持续学习研究

我们想搞清楚一个核心问题：**一个从简单结构出发的智能体，能不能在连续时间里不断电活着，边行动边猜下一步会发生什么，靠自己长出的神经分工记住老本事、同时越学越快？** [研究目标与路线演进](agi.md)

<a id="目前测到了什么"></a>

## 我们在追什么，现在走到哪一步

早期我们往模型里加过各种人工补丁（正交投影防覆盖、硬编码惊奇度开关、无回放睡眠等）。这些规则在受控微世界和部分序列基准里能管用一阵，但越写越繁琐，也没真正打通零延迟视觉流形的跨时间归因与稳定加速。现在的活跃主线正在转向**“严格同参数基因发育异构体”（`genomic-agent-v2`）**：用完全一致的小规模基因组参数（`140 / 280 / 560` 维，统一长成 `6,332` 新生单迹突触）对比“发育出不同细胞分工”与“把全部基因参数配成统一非线性局部规则 / 关掉细胞分化”，成年独活后**彻底关闭反向传播**，全凭感官预测落差与奖赏调质自己改写连接。

| 阶段与定位 | 我们试了什么 | 目前真实的边界与天花板 | 详情入口 |
|---|---|---|---|
| **当前主线**：严格同参数基因发育（`genomic-agent-v2`） | 拉平参数量（`280 == 280 == 280`；缩放 `140 / 280 / 560`）、移除隐藏快慢双迹，在 0 延迟、变长黑窗、6 时代反复回访与跨脑体量（`N=32..128`）做 `7` 组 `n=20` 盲测（`2,420` 次） | **哪里真赢**：`280` 参数下异构发育全线胜过等参数通用规则 MLP `homo_rich_rule`（`29.20 vs 38.23` 步，`p_holm=0.0073`；6 时代回访 `77.92% vs 27.08%`）；6 时代反复回访以 `77.92% vs 55.00%` 显著击败去分化对照 `collapsed_homo`（`p=0.00384`），`N=64` 基因组 0 重训放大到 `N=128` 旧规则保持飙到 `76.67%` 并于黑窗反超 `collapsed_homo`；敲除慢骨架 vs 快塑亚群呈清晰双重分离。<br>**哪里没赢**：0 延迟 4 段速学与 `collapsed_homo` 打平；单期黑窗且带外部清零门控时 `collapsed_homo` 靠全脑慢细胞（`τ=0.912`）反超（`88.75 vs 109.85` 步，`p_holm=0.030`）；扩到 `560` 参数同代预算下反因搜索过宽退化至 `36.67` 步 | [genomic-agent-v2 报告](docs/evidence/genomic-agent-v2/README.md) · [genomic-agent-v1 归档](docs/evidence/genomic-agent-v1/README.md) · [设计演进](docs/design.md) |
| **当前基准**：跨版本外标 `continual-standard-v1` 与 `v6`（11 月末） | 在三条外部公开序列（Fashion/PMNIST 延迟与 RotMNIST 旋转）做 `n=20` 严格隔离评测，并在 `A=8` 试探 PoU 分支解锁 | `v6` 消除了 `A=8` 掌握期负迁移死锁、保住 `93%–94%` 旧独有规则，并在高干扰延迟轨 `seq_pmnist_delay` 跑赢同骨架 BPTT；但 `A=8` 恢复速度仍未胜过冷启动，零延迟 `seq_rotmnist` 仍落后全反传天际线 | [v6 证据报告](docs/evidence/self-evolving-v6/README.md) · [外标基线报告](docs/evidence/continual-standard-v1/README.md) · [基准标准 v1](docs/benchmark-standard-v1.md) |
| **已封存基线**：手写自主演化 `v1–v5` 与同质可塑图（11 月中–末） | 拆掉外挂 GRU，在端口盲、零辅助损失和 NVRTC 内核上叠加模块化、好奇心、顶树突与 Akrout 权重镜像 | 顶树突确实保住了长延时记忆，纯前向权重镜像在静态 MLP 外标接近带反传 OWM；但无回放睡眠会冲刷早先记忆，手写规则难以进一步泛化 | [v5](docs/evidence/self-evolving-v5/README.md) · [v4](docs/evidence/self-evolving-v4/README.md) · [v3](docs/evidence/self-evolving-v3/README.md) · [v2](docs/evidence/self-evolving-v2/README.md) · [v1](docs/evidence/self-evolving-v1/README.md) · [同质可塑图 v3](docs/evidence/unified-plastic-v3/README.md) |
| **已封存早期研究**：SNN / GRU 与两地点任务（10 月–11 月中） | 从脉冲稳态出发，到连续状态介入、局部迹改写、生长删边与无向图 RTRL，在受控两地点任务验证记忆与行动分离 | 证明单次局部写入能真实改变后续选择，但手工拓扑与纯状态干预无法跨边界自主迁移 | [研究脉络](docs/experiments.md#研究脉络) · [两地点基准 v1](docs/two-site-v1.md) · [证据总览](agi.md#当前证据) |

<a id="文档与目录"></a>

## 当前主线与历史归档怎么找

| 你想看什么 | 入口（区分活跃主线与已封存资料） |
|---|---|
| **活跃主线**：同参数基因发育 `genomic-agent-v2`、外标与 `v6` 报告 | [genomic-agent-v2 报告](docs/evidence/genomic-agent-v2/README.md) · [genomic-agent-v1 报告](docs/evidence/genomic-agent-v1/README.md) · [现行设计与路线转向](docs/design.md) · [外部统一基准代码](experiments/continual_benchmark/README.md) · [v6 证据报告](docs/evidence/self-evolving-v6/README.md) · [外标基准标准 v1](docs/benchmark-standard-v1.md) |
| **全局导航**：研究背景、问题清单与历轮证据地图 | [研究目标与当前判断](agi.md) · [实验总索引](docs/experiments.md) · [证据与数据地图](docs/evidence/README.md) · [文档目录](docs/README.md) · [变更记录](CHANGELOG.md) |
| **代码与运行**：各实验入口、神经元框架与单机调度 | [全部实验代码](experiments/README.md) · [Pulse game 导航](experiments/pulse_game/INDEX.md) · [神经元模块](src/neurons/README.md) · [维护与调度工具](scripts/README.md) |
| **已封存历史与数据包**：10–11 月分主题报告与打包档案 | [分主题报告](docs/reports/README.md) · [两地点数据包](docs/evidence/two-site-v1/two-site-v1.zip) · [11 月 19 日 CPU 运行包](data/pulse-game/morning-20261119/README.md) · [11 月 20 日复算包](docs/evidence/reproduce-2026-11-20.md) · [本机数据索引](data/README.md) |

<a id="最少命令"></a>

## 本机查看与校验

在仓库根目录运行以下命令，分别校验全仓文档链接、列出共享框架配置和查看游戏脚本参数：

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py
.\.venv\Scripts\python.exe -B scripts/run.py list
.\.venv\Scripts\python.exe -B -m experiments.pulse_game.lifelong_agent --help
```
