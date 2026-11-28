# 分主题研究报告

[实验总览](../experiments.md)汇总研究结论和适用边界，[证据索引](../evidence/README.md)定位协议、读数和原始档案。新报告按问题放入相应主题目录，可在下方添加入口。已进入发布或完成清单的报告及这些报告依赖的相对链接保留原址。

按时间阅读可从[研究脉络](../experiments.md#研究脉络)进入。核验 11 月 20 日的正式读数可查[复算数据包](../evidence/reproduce-2026-11-20.md)。

- [脉冲游戏、真实反馈与跨游戏迁移](#pulse-game)
- [局部可塑性、拓扑和原生习得](#structure)
- [初始化搜索和执行性能](#initialization)
- [内容、行动与时机](#actions)
- [记忆读写、规则保持与复习](#memory)
- [连续状态、时间信用与规划](#continuous-state)

<a id="pulse-game"></a>

## 脉冲游戏、真实反馈与跨游戏迁移

- 11-28 [去形式化自主演化 self-evolving-v1](../evidence/self-evolving-v1/README.md) 去掉人工任务辅助损失与 BPTT，在两地点纯奖励冷启动（含全端口洗牌）和连续 4 时代演化流中验证自主结构生长与 3.17× 正向迁移。
- 11-27 [同质可塑图 v1](../evidence/unified-plastic-v1/README.md) · [v2 速度基准与中间扫描](../evidence/unified-plastic-v2/README.md) · [v3 异构加速与抗键塌缩](../evidence/unified-plastic-v3/README.md) 消除外挂 GRU，在副机 GPU+CPU 上实现 83.4× 加速与 14/14 验证双对 99.49%–99.50%。
- 11-26 [训练经历何时让两地读取分开](../learning-fork-2026-11-26.md)检验分岔时点、窗口互换，以及在新前史和新后续上的迁移。
- 11-21 [两拍写入为什么同时改变两地的选择](../cross-write-2026-11-21.md)对照失败个体、成功同伴和新的实收训练。
- 11-21 [当看见的终点和真正收益相反](../receipt-order-2026-11-21.md)检验闭环行动、两种信号的独立作用及新事件顺序。
- 11-21 [迟到的反馈能否找到原地点](../delayed-binding-2026-11-21.md)追踪回执前的身体状态、持续痕迹与两个地点的真实选择。
- 11-21 [切回旧地点时如何用对回执](../motor-binding-2026-11-21.md)区分最近访问、物理地点和按地点写入的动作倾向。
- 11-21 [运行中的身体怎样学下一件事](../running-start-2026-11-21.md)检验双复查、连续两地的私有门表，以及同一状态中的行动和可读内容。
- 11-21 [长等待后能否用对首笔事实](../wait-curriculum-2026-11-21.md)比较等预算课程、冻结读数与等待位置。
- 11-20 [双复查](../double-visit-2026-11-20.md)和[局部改道](../reroute-2026-11-20.md)用第一次真实选门衡量两笔旧事实有无共同起作用。
- 11-20 [本体如何向克隆区发问](../fork-lesson-2026-11-20.md)和[无外界线索时的整图计算](../native-rehearsal-2026-11-20.md)比较条件预测、回流和真实行动。
- 11-20 [该改动哪条边](../edge-site-2026-11-20.md)用同剂量写入和旧反馈回放检验不同落点的得失。
- 11-20 [按未来机会复习与决定是否写入](../active-review-2026-11-20.md)比较原生身体、少量读出系数、生命内的新提示关联和真实回执。[证据与复算入口](../evidence/active-review-20261120/README.md)
- 11-20 [一张持续可写的图能同时学会几件事](../interleaved-learning-2026-11-20.md)涵盖旧记忆与新学习的冲突、陌生对象首次行动，以及从实际味觉习得的非线性反应。[逐项证据](../evidence/interleaved-learning-2026-11-20/README.md)
- 11-19 [晨间结果](../pulse-game-morning-2026-11-19.md)汇总 12 个独立训练出生、实际反馈学习、情境冲突、回访、主动探查和长生命验证。
- 11-19 [夜间实验记录](../pulse-game-night-2026-11-19.md)按路线保留研究问题、对照、负结果与后续检查。
- 11-19 [异步回执与跨游戏迁移](../pulse-game-transfer-boundaries-2026-11-19.md)涵盖回执归因、物体辨别和同一生命反复切换。
- 11-19 [证据与复现入口](../pulse-game-evidence-2026-11-19.md)和[本机数据入口](../../data/pulse-game/README.md)提供逐路线证据、发布包与校验信息。

<a id="structure"></a>

## 局部可塑性、拓扑和原生习得

- 11-27–28 [同质三因子 Delta 可塑图 v1](../evidence/unified-plastic-v1/README.md) · [v3 抗塌缩](../evidence/unified-plastic-v3/README.md) · [去形式化运动传出自主演化](../evidence/self-evolving-v1/README.md) 将局部三因子可塑性从 BPTT 辅损推进到无梯度、端口盲、休眠神经元自主募集的连续演化。
- 11-19 [局部活动迹与写入位置](../local-trace-feedback-2026-11-19.md) · [启蒙与写入端移植](../self-writing-bootstrap-2026-11-19.md) · [样本剂量与写入权限](../self-edit-dose-2026-11-19.md)。
- 11-19 [自由拓扑与分环生长](../free-graph-2026-11-19.md) · [统一无端图](../end-free-learning-2026-11-19.md) · [稀疏二阶交互](../sparse-native-learning-2026-11-19.md)。
- 11-19 [有向图局部可塑性与回执记忆](../local-rule-experiment-2026-11-19.md)记录三组 128 代终点、配对留出和回执分叉。
- 11-02 [启动覆盖、删边候选与 FP64 速度](structure/coverage-exit-experiment-2026-11-02.md)研究成功启动后怎样选退出候选。
- 10-30 [共享无向图的实验设计](../undirected-experiment-2026-10-30.md) · [完整对照结果](../undirected-results-2026-10-30.md)。
- 10-30 [原生习得与功能性组织](../organization-experiment-2026-10-30.md)对照非线性支路、嵌套耦合、生长和退出。
- 10-29 [随机出生后的交错课程与长间隔返回](../lifelong-experiment-2026-10-29.md) · [收缩、连接资格、退出与空闲损失](../factors-experiment-2026-10-29.md)。
- 10-28 [已有回路与非线性扩展](../loops-experiment-2026-10-28.md) · [连接渐退与再生长](../rewiring-experiment-2026-10-28.md)。

<a id="initialization"></a>

## 初始化搜索和执行性能

- 11-16–18 [从无向出生到有向图与私有符号](../../experiments/undirected/README.md#连续图搜索的终代记录)保留四群交叉、下坡选择和继承反事实的原始留出。
- 11-11 [搜索协议与恢复入口](initialization/seed-evolution-experiment-2026-11-11.md) · [FP32 审计通过的完整结果](../evidence/seed-evolution-2026-11-11-large/report.md) · [CPU/GPU 执行与性能](initialization/seed-evolution-performance-2026-11-11.md)。
- 11-15 BF16 扩展在 11-16 暂停，已记录 17,224／23,424 个候选。[进度](../../data/seed-evolution/2026-11-15-scale-bf16-v1/progress.json) · [暂停记录](../../data/seed-evolution/2026-11-15-scale-bf16-v1/pause-20261116.json)。

<a id="actions"></a>

## 内容、行动与时机

- 11-06 [实际教师的结束时机](../teacher-timing-experiment-2026-11-06.md) · [时间读出与原策略](../remaining-time-experiment-2026-11-06.md)。
- 11-05 [分开训练时机与动作内容](actions/action-split-experiment-2026-11-05.md)。
- 11-04 [相邻时间边界与内容读出](actions/timing-boundary-experiment-2026-11-04.md)。
- 11-03 [等待监督放在哪一步](actions/wait-position-experiment-2026-11-03.md) · [首次合法就教结束的影响](../finish-position-experiment-2026-11-03.md)。
- 11-03 [何时读错结束内容](actions/content-timing-experiment-2026-11-03.md) · [等待中学习结束内容](actions/wait-content-experiment-2026-11-03.md)。
- 11-03 [可读状态、行动与旧任务返回](actions/action-return-experiment-2026-11-03.md) · [从读出接到自主 BEGIN](actions/action-return-readout-2026-11-03.md)。

<a id="memory"></a>

## 记忆读写、规则保持与复习

- 11-10 [固定循环特征，只训练记忆读写](memory/frozen-trace-experiment-2026-11-10.md)。
- 11-07 [学习请求绑定与读写地址](memory/learned-binding-experiment-2026-11-07.md) · [关联状态及共享地址](../associative-state-experiment-2026-11-07.md) · [MemT 来源与适用边界](../memt-research-2026-11-07.md)。
- 11-07 [旧经历复习及后缀保持](memory/episodic-review-experiment-2026-11-07.md) · [时长覆盖及旧规则撤出](../coverage-retention-experiment-2026-11-07.md)。
- 11-03 [长任务习得和旧规则保持](memory/learn-remember-experiment-2026-11-03.md) · [旧经历对新规则的迁移](memory/experience-transfer-experiment-2026-11-03.md) · [等预算复习选哪些旧请求](memory/review-selection-experiment-2026-11-03.md)。
- 10-26 [反复经历与巩固](memory/consolidation-experiment-2026-10-26.md) · [持续记忆与原生循环](../persistent-experiment-2026-10-26.md)。
- 10-26 [持续输入、学习读写与结构渐变](../streaming-experiment-2026-10-26.md) · [局部活动学习补充](../streaming-local-notes-2026-10-26.md)。

<a id="continuous-state"></a>

## 连续状态、时间信用与规划

- 10-27 [完整连续状态、长等待与经验重放](../continuity-experiment-2026-10-27.md) · [内容、时间与局部共激活](../integration-experiment-2026-10-27.md) · [前向信用与独立读出](../credit-experiment-2026-10-27.md)。
- 10-26 [持续动力学与双任务时间控制](../dynamics-experiment-2026-10-26.md) · [消耗式规划与共享内部计算](../planning-experiment-2026-10-26.md)。
