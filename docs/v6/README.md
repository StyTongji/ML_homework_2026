# 第六轮实验 · MathQA 全量测试与按需推理

[本轮代码](../../experiments/v6/) · [各轮入口](../../experiments/README.md)

本轮把两个决策分开。原有带动作约束的 Dueling DQN 决定三次 Agent 调用，解题 Agent 内部增加一个独立的 DQN，决定是否接受轻量解法、调用 Qwen 或继续推理。外层网络沿用第三轮权重，内层网络用本轮数据训练。所有测量都是离线回放。没有微调 Qwen。

## 本轮主要读数

| 策略 | 测试准确率 | 调用 Qwen 的题目占比 | 每题平均生成 token |
|---|---:|---:|---:|
| 每题均用 Qwen，上限 1,536 | 81.41% | 100.00% | 451.0 |
| V3 轻量求解器留空时调用 | 80.97% | 32.82% | 163.6 |
| 轻量候选可靠性低于 0.75 时调用 | 84.72% | 44.40% | 216.9 |
| 内层 Double + Dueling DQN，验证集选定 | 84.51% | 45.59% | 218.6 |
| 相同调用次数，先覆盖空答再随机分配 | 81.07% | 45.59% | 217.1 |

验证集选出 8,192 回放容量并对参数做指数滑动平均的方案。它比每题调用 Qwen 高 3.10 个百分点，配对区间为 [1.98, 4.29]，平均生成量低 51.53%。比仅留空才调用高 3.54 个百分点，但平均每题多用 55.0 个生成 token。与可靠性阈值相比差值为 −0.21 个百分点，区间 [−0.57, 0.16]，没有证据表明 DQN 更准。外层改用固定规则、保留内层学习策略时为 84.56%。去掉成本惩罚的消融达到 84.84%，每题需要 354.1 个生成 token。没有按测试集最高分重新选模型。

验证集选定的策略在检索库见过的题干模板上为 86.55%，未见模板上为 78.04%。完全排除训练及验证模板的 669 题上为 77.76%。对照每题使用 Qwen 在这 669 题上的 77.28%，总体增益没有等幅延续到新模板。

旧式求解器在三条准备路径之间最多只能多答对 14 题（1,709 对 1,695）。本轮新增近似候选在固定规则下补答 91 题，答对 76 题，单独准确率升至 59.33%。谨慎诊断在 692 道合成试算上把正确首步的误报从 13 降至 4，同时运算符错误检出数从 593 降至 586。

[方法对比](comparison.png) · [训练曲线](curves.png) · [成本消融](cost.png)

在 SVAMP 无选项数值测试上，Qwen 答对 924/1,000，其中 4 题因未解析到明确数值而计错。V3 神经程序求解器为 88/1,000。这里不评估调度器，也无法排除预训练数据重合。按运算统计时合并了一条 Common-Divison 拼写变体。

## 数据与对照

| 用途 | 题数 | 划分 |
|---|---:|---|
| 检索库及神经公式模型 | 23,837 | 训练集前段，沿用 V3 |
| 估计轻量候选可靠性 | 3,952 | 训练集最后 6,000 题中未抽入内层 DQN 训练的部分 |
| 内层 DQN | 2,048 | 训练集最后 6,000 题内无放回抽样，NumPy 种子 621 |
| 选择内层网络和阈值 | 1,024 | 验证集抽样，种子 622 |
| 最终评测 | 2,985 | 原测试集全部题目，种子 623 只控制处理顺序 |

外层网络此前已在这 6,000 道训练题上学习。轻量求解器及诊断模块也单独在完整验证集上检查。测试集在以往多轮实验中用过，本轮结果属于探索性对照。按题干数字归一化检查与训练库的重合，不能判断预训练语料是否包含同题。

## 模型与训练

- 在 V3 轻量求解器留空时，检查神经预测的第一条公式。最高公式概率至少为 0.5，至少三个可解析选项，最近选项的相对差不超过 2.5%，次近距离至少为最近距离的两倍且不少于 1%。满足这些条件才补入近似候选。可靠性由 L2 正则逻辑回归估计，只用训练题的执行、相似度、公式投票等特征。
- Qwen2.5-Math-1.5B-Instruct 使用本地 BF16 权重，固定提示和贪心解码。输入仅含题干与选项。每题生成一次，在 512、768、1,536 个新 token 处沿用 V4 的五选一评分。达到上限仍保留在分母。512 和 1,536 用于调度，768 是固定上限对照。
- 解题初始状态仅用已选准备路径的轻量特征、题型、难度和输入长度。首次调用后才加入已用长度、结束标记、选项概率、两种解法的一致性。动作约束禁止接收空候选或继续已结束的生成。内层一次最多三步，首次可选轻量答案或调用 Qwen 到 512，第二步可采用任一有效结果或延长到 1,536，最后选一种答案。模型只在训练回报里接触正确选项。
- 内层训练枚举每道训练题全部可达的合法转移，按种子打乱两轮，按先进先出的回放池训练。每四个转移更新一次，热身 256，批大小 64，Huber 损失，折扣为 1。主对照为 Double + Dueling，64 × 64 隐藏层，Adam 学习率 0.001，回放容量 2,048，目标网络每 100 次优化同步。五个种子为 13、42、87、101、202。训练回报为最终答对得 1 分，每生成 512 tokens 扣 λ 分，默认 λ = 0.1。外层教学结构奖励沿用 V3。
- 先比较 17 种配置。观察到训练后期调用率波动后，追加低学习率、指数滑动平均、扩池结合滑动平均、再降低学习率四组。指数滑动平均衰减为 0.995，用于评估权重，训练目标仍按原计划更新。在主对照、扩池及四个稳定性方案中按验证集五种子平均效用选择，保留所有结果。相同验证集另在 0 至 1 的 0.05 间隔网格上选择可靠性阈值。成本消融各自按不同 λ 训练，表中统一按 λ = 0.1 计算效用，单位为百分制。
- 全题预生成便于比较，表中的调用数和 token 用量模拟每个策略会使用的部分。只计生成 token，未计输入、重打分、缓存、解码填充、其他模型以及控制器本身。不能把节省比例当作墙钟时间或电费降幅。用 Qwen 判定选项没有额外计入可验证的分步提示。模拟试算与结构分不能证明实际教学效果。

## 查表

| 文件 | 含义 |
|---|---|
| [summary.csv](summary.csv) · [seeds.csv](seeds.csv) | 全部对照、逐种子明细。selected 和选中的网络是同一结果。sd 为种子间准确率样本标准差。rescued 和 spoiled 仅统计有轻量候选时的改对、改错，blank_solved 单列留空补答。 |
| [contrasts.csv](contrasts.csv) | 前者减后者，差值和区间以百分点计。先对同一题跨种子平均，再按数字归一化题干模板配对重采样 5,000 次，取 95% 百分位区间。区间不含重训方差，未校正多重比较。 |
| [slices.csv](slices.csv) | seen / unseen 针对 23,837 题检索库，novel 排除全部训练和验证模板。challenge 为官方挑战子集。pilot 为第五轮 256 题。各分组有重叠。 |
| [paths.csv](paths.csv) | 前四行是互斥路径。continued、unfinished_stop 的改对改错相对 512 token 处选项，其余相对轻量答案。formula_available 为存在与最终判断相容的候选列式，不能据此确认列式逻辑。 |
| [lengths.csv](lengths.csv) · [drift.csv](drift.csv) | 各长度的生成结束、选项分布和准确率，以及旧 256 题子集在两种推理实现间的变化。 |
| [training.csv](training.csv) · [stability.csv](stability.csv) | 105 个配置与种子组合、训练更新次数和验证集稳定性。late_train_call_sd 为各次训练最后五次评估的调用率总体标准差再取平均。 |
| [masks.csv](masks.csv) · [outer.csv](outer.csv) | 内层在实际访问状态上屏蔽前的非法偏好数与执行错配数，外层错配、诊断调用和旧结构分。屏蔽后零违规来自硬约束。 |
| [light.csv](light.csv) · [calibration.csv](calibration.csv) · [oracle.csv](oracle.csv) | 固定规则下的轻量求解率、已答题可靠性、通道间差异和事后上限。上限用标签计算，无法部署。 |
| [diagnosis.csv](diagnosis.csv) | 基于 V3 已核验首步的合成试算，加测加乘交换与减除颠倒。reference 和 equivalent 的提示是误报，其他列观察检出数。cautious 按验证集正确首步误报不超过 1% 选择冲突阈值。 |
| [transfer.csv](transfer.csv) | SVAMP 1,000 道无选项题。仅比较求解器，V3 取首个可执行数字，Qwen 取明确标出的数值，无法解析算错误。没有跨数据集运行选择题 DQN。 |

主要对照中 v3_fallback_1536 为原求解器仅留空才回退，round_fallback_1536 增加近似匹配。confidence 使用验证集阈值，ridge 通过线性回归拟合长推理相对轻量解法的净回报。matched_random 和 matched_confidence 先覆盖所有空答案，再按内层 DQN 的同等调用次数随机分配或优先处理低可靠性候选，均采用 1,536 上限。这两项匹配调用次数，生成量可能不同。fixed_outer 只把外层换成固定规则，内层仍用所选 DQN。训练消融中的 main 为未经稳定化的 Double + Dueling。

## 本地复现

首次运行需完成 [第三轮的数据与模型准备](../v3/README.md) 并执行 `python3 -m experiments.v3.transfer`，使用 `python3 -m tutor.qwen.download` 下载校验权重。环境沿用 requirements-v3.txt，实测为 Python 3.13、PyTorch 2.7.1+cu118、Transformers 4.57.6、RTX 4060 Laptop 8 GB。[GPU 解码模块](../../tutor/qwen/decode.py) 依赖该版本的 ATen FlashAttention 接口、CUDA Graph 和 BF16。无需安装外部推理服务。不同分批、浮点计算和断点位置可能改变贪心解码结果。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 WORKERS=5
python3 -m unittest -q
python3 -m experiments.v6.light
python3 -m experiments.v6.diagnosis
python3 -m experiments.v6.infer
python3 -m experiments.v6.episodes
python3 -m experiments.v6.train
python3 -m experiments.v6.evaluate
python3 -m experiments.v6.paths
python3 -m experiments.v6.check
python3 -m experiments.v6.plot
python3 -m experiments.v6.check_decode
python3 -m experiments.v6.transfer
python3 -m experiments.v6.demo --id 0
```

`python3 -m experiments.v6.infer` 按题号和提示词指纹续跑。模型、选项格式或解码实现改变时需另存原缓存后重建。已有第六轮 episodes 缓存、内层权重和训练曲线时，可以从 `python3 -m experiments.v6.evaluate` 开始在 CPU 复算主表。`python3 -m experiments.v6.check` 优先读取本地 V5 缓存，缺少时使用仓库中的 [V5 逐题记录](../v5/replay.csv) 复核跨轮差异。`python3 -m experiments.v6.demo` 回放测试题，额外依赖 V3 环境及预测缓存，只输出提示和调度信息。当 Qwen 与原列式冲突时，演示隐藏原列式。

推理过程中曾在 244 题后从已保存记录续跑。评估时校验模型版本、输入指纹、题号唯一性和完整覆盖。[58 个固定前缀检查点](decode_check.csv) 的下一 token 均与 Hugging Face 前向一致。长序列仍可能因数值精度和分批发生变化，V5 的 256 道题在 1,536 上限下有 17 题的选择改变，答对数从 203 变为 201。主表所有方法共享同一份 V6 缓存。

独立历史复核命令为 `python3 -m experiments.v6.audit --v1 旧版首轮结果路径`、`python3 -m experiments.v3.check` 及 `python3 -m experiments.v4.check`。历史复核需要各轮本地缓存，未覆盖原实验。
