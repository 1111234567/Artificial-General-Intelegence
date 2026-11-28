# 两地点闭环任务数据集 v1

这套数据用于检验同一生命能否用自己走门得到的反馈学习两套规则，并在离开、等待和局部改门后继续用对。每一条样本是一整条生命的**环境计划**。左右动作都有确定的物理后果，实际选哪扇门、收到哪份反馈，由参加训练或评估的模型决定。完整字段、分片大小和哈希保存在数据目录的 `manifest.json`。

| 分区 | 生命 | 配对家族 | 每生访问 | 实际走完的访问总数 | 用途 |
|---|---:|---:|---|---:|---|
| `train` | 49,152 | 3,072 | 12 | 589,824 | 训练出生参数和学习规则 |
| `validation` | 6,144 | 384 | 12 | 73,728 | 在同分布新生命上选模型、选学习率或比较候选 |
| `extension` | 7,680 | 192 | 24 或 48 | 276,480 | 模型与选择规则定下后，检查长程、长等待、反复冲突 |

共 62,976 条生命、940,032 次访问。家族内有多个配对条件，统计不确定性时应保留家族整体。比较学习算法时，训练出生也应作为重复单位。整个数据集有 48 个 NumPy 压缩分片，清单的 SHA-256 是 `a111125df413659997d747f9512bde081c08302cd67ef3905abef8637de2287d`。

## 三种分区学什么、考什么

训练和验证各有四种等量场景。两处的初始好门相互独立，四种隐藏门表在相同的地点提示、访问次序、事件时刻与抽签上完整配对。

| 场景 | 私有好门 | 显示的终点 |
|---|---|---|
| `stable_truthful` | 两地都稳定 | 两地都如实显示 |
| `stable_fixed_misleading` | 两地都稳定 | 指定地点始终暗示相反收益，另一地显示可信 |
| `reversal_truthful` | 一地在生命中翻转一次 | 显示随真规则更新 |
| `reversal_stale` | 相同的一地翻转一次 | 显示一直沿用旧门表 |

规则在第 **5–9 次访问开始前**的一个可行位置改变，对应数组下标 4–8。模型通过随后实际到访才有机会知道发生了变化。取样保证每个规则阶段都能在去过另一地后再访被改地点。A/B 的物理标记、门与房间的对应、首先访问哪里、被改的是哪里均有对照。不同数据分区使用不同随机流，并排除了整条生命的同序重复，包括把所有 A、B 名字对调以后仍相同的路线和双事件时钟。时长、单个刺激、初始门表等基本成分会在训练和验证中重复，这是同分布验证所需的共享支持。

拓展集共有 **20 种场景**。用 24／48 次访问、16／48 拍结算窗口组合成四个面板，每个面板每种场景 384 条生命。名称前缀 `horizon_24`、`horizon_48` 对应普通窗口，`long_wait_24`、`long_wait_48` 对应长窗口。后缀为：

- `stable_truthful`、`stable_fixed_misleading` 检查同一规则能保持多久。
- `repeated_truthful`、`repeated_stale` 在靠近四分之一、二分之一、四分之三生命的位置各翻转**同一地点**，另一地维持原规则。每处时点在可行的前后一次访问范围内变化。陈旧显示始终保留最初门表，有些阶段会重新与真规则一致。
- `repeated_persistent_conflict` 同样翻转三次，但被改地点的视觉每次都暗示当前真实收益的反面，另一地点如实显示。

在相同访问长度下，普通与长等待面板共享家族、真门表、视觉门表、路线和动作抽签。视觉／味觉两拍信号在结算窗口中的起始偏移从 0、6、12 映射到 0、20、46。这里既改变了部分事件间隔，也延长了总窗口。对 24 和 48 次访问的比较使用相应的不同生命。每条生命仍然只有两个地点，每个动作均在下一次访问前完成结算。

## 一次访问如何运行

1. 交给模型 15 拍、每拍 10 维的感觉流。前两拍为地点标记，接着三拍为本生的目标排序，然后三拍准备、七拍内部试探；后十拍外部输入为零。原图在准备结束后自行选一个内部试探门。
2. 模型实际选左门 0 或右门 1。环境先发送一拍所选门、两拍到房、三拍空白，再发送完整的 16 或 48 拍结算窗口。两拍视觉终点和两拍真实味觉可以按任一先后或同时出现。
3. 真正的收益只由**该地点当前真好门与所选门**决定，每次为 +1 或 −1。在视觉误导条件下，显示的终点和实际收益可以相矛盾。把所有反馈拍送入同一模型状态，再开始下一次访问。生命结束才初始化下一条生命。

感觉端口 0–1 表示门，2–3 表示地点或房间，4–6 表示目标排序或视觉终点，7 表示目标正在展示，8–9 分别为正、负味觉。一次普通访问共 37 拍，长等待访问共 69 拍。没有向模型提供回合编号或倒计时。

## 快速使用

在数据包解压出的根目录，或本项目根目录，用带 NumPy 的 Python 执行以下命令。解压包只需要 Python 与 NumPy，项目示例已在 Python 3.14.5、NumPy 2.5.4 上实跑。

```shell
python -m experiments.pulse_game.two_site_data verify
python -m experiments.pulse_game.two_site_example
```

第二条命令从训练集抽取 768 条生命，用实收训练四个动作参数，再冻结参数，在每种验证场景的 96 条生命上走门。示例自带“按可见地点记上次动作和味觉”的两格记忆，展示如何把数据接进策略。全量训练、验证或测试自己的模型时可直接调用下面的接口。

```python
from experiments.pulse_game.two_site_data import Dataset
from experiments.pulse_game.two_site_env import TwoSiteEnv

dataset = Dataset("data/two-site-v1")
batch = next(dataset.batches("train", batch_size=48, shuffle_seed=42))
env = TwoSiteEnv(batch, row=0)
prompt = env.reset()
# 此处是一个始终往左的示例。自己的模型在这里初始化一次。
while prompt is not None:
    # 将 prompt 的每一拍顺序送入自己的模型，再从模型的动作读出选门。
    step = env.step(0)
    # 将 step.feedback 按顺序送入同一个模型；step.reward 是这次已到账的实收。
    prompt = step.next_prompt
```

若策略输出概率，可用 `env.step_probability(p_right)` 复用数据内的马达抽签。需要内部试探的策略还可用 `env.sample_query(p_query_right)` 复用试探抽签。每个数组分片均可用 `numpy.load(path, allow_pickle=False)` 打开。[环境接口](../experiments/pulse_game/two_site_env.py) · [无需旧检查点的训练示例](../experiments/pulse_game/two_site_example.py)

## 分片字段

令 N 表示分片的生命数、T 表示每条生命的访问数。

| 字段 | 形状 | 用途 |
|---|---|---|
| `case_id`、`family_id` | N | 唯一生命 ID、配对比较的家族 ID |
| `goal` | N | 0–5，索引清单中的六种目标排列 |
| `site_flip`、`room_flip` | N | 地点到可见标记、门到可见房间的二值重命名 |
| `site` | N×T | 每次实际到访哪个地点 |
| `best`、`visual_best` | N×T×2 | 每次行动前两地的真实好门、显示为好的门；最后一维依次为 A、B |
| `starts` | N×T×2 | 从路线六拍前缀结束起算的视觉、味觉起始时刻，下标从 0 起 |
| `draws` | N×T×2 | 在 `[0,1)` 的试探抽签与选门抽签，浮点数 |

上述数组由环境或审计器读取。模型的观测接口是 `prompt` 和已走门的 `feedback`；若将 `best`、整个 `visual_best` 或未来的 `site`、`starts` 当成网络输入，会提前泄露答案或时序。为使一条前史能被不同策略重新体验，文件存放外部世界和均匀抽签，每种策略自行产生自己的动作账本。

## 怎样读分数

先看全体访问，再分别看第一次到地点、两地好门相反时切回旧地、上次看到的终点误导时切回、得到一笔新回执后的再次访问，以及另一地旧规则的保持。改门发生后、第一次得到新回执前的错误与学到新信息后仍犯的错误应分别计。报告成功数、适用访问数和生命数；没有对应事件的场景记为空。要测“两地能否同时答对”，从同一回执后状态分别探测两地，在每条生命内计算联合概率，再跨生命平均。

训练过程中以验证集选检查点。定下模型和选择规则后再使用拓展集，分别报告时间长度、窗口和冲突类型。拓展集的部分场景共享同一家族，不宜把所有配对变体当作新的独立训练种子。

完整 AGI 仓库还提供下列命令，用现有 40 节点身体和八单元感觉控制器训练与评分。这个训练入口需要本机已有的 `independent_mixed` 起始权重及其加载依赖。读取新训练的 PyTorch 检查点还需要相应出生的原始图文件，例如 732 的 `data/interleaved-learning-20261120/retention-objective/birth_732/odor/uniform/checkpoint_8000.npz`。轻量数据包中的 NumPy 接口、训练示例和校验均可独立运行。

```shell
python -m experiments.pulse_game.two_site_benchmark train --birth 732 --output data/two-site-runs/first.pt
python -m experiments.pulse_game.two_site_benchmark evaluate --checkpoint data/two-site-runs/first.pt --split validation --dual-probe --output data/two-site-runs/validation.json
python -m experiments.pulse_game.two_site_benchmark evaluate --checkpoint data/two-site-runs/first.pt --split extension --dual-probe --output data/two-site-runs/extension.json
```

数据版本、物理任务和三个分区已固定。要在另一个目录重建同一版本，可执行 `python -m experiments.pulse_game.two_site_data build --root data/rebuilt-two-site-v1`。文件校验与数组重放均由 `verify` 入口执行。[生成器和数据读取器](../experiments/pulse_game/two_site_data.py)
