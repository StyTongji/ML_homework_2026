# 第二轮实验运行记录

[本轮代码](../../experiments/v2/) · [各轮入口](../../experiments/README.md)

保留原版训练脚本、权重与报告。下列命令都从仓库根目录运行。首轮 3 个种子，第二轮 5 个种子，请勿混用。新增权重、曲线和逐题数据写入 `results/v2/`，汇总写入 `docs/experiments/`。

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WORKERS=5
python -m unittest -v
python -m tutor.prepare
python -m experiments.v2.scale
python -m experiments.v2.expand
python -m experiments.v2.routing
python -m experiments.v2.stabilize
python -m experiments.v2.evaluate
python -m experiments.v2.probes
python -m experiments.v2.plot
python -m experiments.v2.demo --method mask12 --seed 13
```

将本轮实验压缩包中的缓存和结果放入当前仓库后，已有 65 份权重和原始预测，可执行 `python3 -m tutor.prepare` 后用 `python3 -m experiments.v2.expand --cache-only` 仅重建扩展缓存，再执行 `python3 -m experiments.v2.evaluate`，无需重新训练。

```bash
python -m tutor.prepare
python -m experiments.v2.expand --cache-only
python -m experiments.v2.evaluate
```

`python -m experiments.v2.demo --method ruleR12` 无需权重。大模型演示使用 `--method d256`、`--method deep` 或 `--method mask12`。预设种子 13，选择第一组以避免挑分。首次获取 MathQA 需要联网，`python3 -m experiments.v2.probes` 另下载 [SVAMP 原始文件](https://github.com/arkilpatel/SVAMP/blob/main/SVAMP.json)，两个数据源均校验 SHA-256。绘图字体为 Noto Sans CJK JP。

## 配置及公平性

- [模型与耗时](runs.csv) 为扩容和传统消融的 40 次训练。d64、d128、d256 的两个隐藏层分别同宽，deep 为 256 → 256 → 128。每个种子使用相同训练顺序和探索日程，均为 12,000 题次、36,000 转移、8,937 次优化。每次训练耗时受并行负载影响，不能当作单核推理基准。所有方法均使用末轮权重。
- DQN 默认回放 2,048，目标网络更新间隔 100 次优化，学习率 0.001。buf256、buf8192、sync20、sync500 每次只改 d256 一个参数。观察错配后另加 lowLR，学习率 0.0003。d64 与 d256 的对比用于检验容量，计算量不同。五次训练使用 13、42、87、101、202。
- ruleR 有试算时走读题、解题、诊断，ruleK 把读题换为定位。无试算都走读题、定位、解题。wide12 是重训的 d256，每个检索通道保留原 6 条并补到最多 12 条。ruleR12 和 ruleK12 使用同样的扩展候选。两路都选时最多 24 条。同分时保留原前缀，和第一轮架构实验直接取前 12 条再截断的做法略有差异。
- mask64、mask256、mask12、maskPPO 在推理时只允许能以三次有效调用完成解题的路径，分别复用 d64、d256、wide12、ppo。约束只看角色历史和有无试算，未使用标签。错配为零是硬约束的结果，仍可能不调用诊断。
- [MAO-ARAG](https://arxiv.org/abs/2508.01005) 采用 PPO 和成本惩罚。这里的 ppo 和 ppo_cost 使用两层 64 单元的 actor 和独立 critic，状态与 DQN 相同，三步折扣回报，裁剪 0.2，100 题一批，每批 4 轮，批内 75 步一次更新。ppo_cost 每次选择检索动作另扣 0.10。动作次数是成本代理，预计算使其不能代表真实延迟。未使用原论文的 LLM、F1、token 成本或工具集。PPO 与 DQN 环境交互次数相同，优化次数和训练参数量不同。
- [MasRouter](https://aclanthology.org/2025.acl-long.757/) 依次选择协作方式、角色和语言模型。这里的 cascade 用两个输出分别决定是否诊断、诊断时选哪条检索通道。无试算固定双路。有试算时用三个合法方案的训练奖励最大化期望效用，训练 20 轮，见到的反馈多于在线 DQN。没有语言模型选择。它在所有种子测试时均走出规则 R 的路线。上述为本地机制对照，不能用于给原论文系统排名。

## 复核入口

- [均值与样本标准差](summary.csv) 和 [逐种子结果](seeds.csv) 包含验证集及测试集。acc、coverage、diagnosis 均为百分数，分别衡量全题判对、返回选项、有试算时成功调用诊断。bad 为无效调用总次数，missed_solve 为缺少解题的题数。friendly 是讲解结构完整度，utility 为不折扣的正确指示值 + 0.6 × 结构分 − 0.3 × 错配数，统一不扣检索费。params 仅计推理网络。
- [配对差值](contrasts.csv) 为前一方案减参照方案，单位为百分点。wins、losses 为每次平均独对题数。按相同题干句式聚类，先对固定的配对种子取题均差，再抽样 5,000 次，给出百分位区间。区间不含重训不确定性，需结合 seed_pp 逐种子差值判断。未校正多重比较。测试集在首轮已使用，后追加的配置为探索性分析。
- [轨迹](routes.csv) 可查诊断遗漏和无效动作。[分组结果](slices.csv) 的 challenge 是原测试集子集，另有按句式、有无试算的分组。无试算组的诊断率字段用 0 占位。各维度不能累加。[事后上限](ceiling.csv) 使用标准答案判断三种通道组合是否至少一个正确，不能部署。
- [训练曲线](curves.png) 和 [方法对比](tradeoffs.png) 区分训练回报、测试准确率、错配以及诊断覆盖。
- [SVAMP](svamp.csv) 复用 MathQA 训练库，1000 道题没有选项。按相似度选择第一个可执行数值结果，绝对或相对误差不超过 1e-6。full 使用完整题，body_numbers 去掉问句文本但保留问句数字，body 只给背景。这里单独评估检索求解器，不是 DQN 的跨数据集准确率。[数值审计](numeric_audit.csv) 在观察低分后追加，比较完整检索库和只保留单步二元四则公式的库，附前两个数相减取绝对值的简易对照。oracle_any_correct 是候选中任一命中的事后计数。MathQA 对照仅含官方正确选项可解析为数值的 2,783 题，未把参考答案传给求解器。
- [诊断检查](feedback.csv) 用四种运算各 100 组整数，分别构建正确、结果加一和运算符替换但等式成立三种情形。检查独立的 Doctor 模块。它只收等式，不读取要求的运算，因此无法发现最后一类语义错误。不能等同于 [MathDial](https://aclanthology.org/2023.findings-emnlp.372/) 中学生是否能继续解题的互动评价。

## 本轮判断

扩容至 d256 的准确率变化为 +0.027 个百分点，5 次中仅 2 次上升。额外候选带来的变化更稳定，wide12 相对 d256 的五组差值都为正，但还落后于相同深度的规则 R。教学演示需要使用 DQN 时可选 mask12。追求本次最高准确率和诊断覆盖率时可选 ruleR12。两者均保留，原版默认入口不变。
