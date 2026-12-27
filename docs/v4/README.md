# Qwen 数学求解器消融复现

[本轮代码](../../experiments/v4/) · [各轮入口](../../experiments/README.md)

在仓库根目录运行。沿用 V3 的 MathQA 数据划分、四个 Agent、15 维状态和三次动作预算。使用 V3 的三份环境缓存和 20 个调度器权重。如需从头生成，先按 [第三轮说明](../v3/README.md) 运行至 `python3 -m experiments.v3.evaluate`。推理使用支持 BF16 的 CUDA 显卡，下载使用 curl 和 Python 3.13。

```bash
python3 -m pip install -r requirements-v3.txt
python3 -m tutor.qwen.download
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python3 -m experiments.v4.infer
python3 -m experiments.v4.train
python3 -m experiments.v4.evaluate
python3 -m experiments.v4.check
python3 -m experiments.v4.bias
python3 -m experiments.v4.budget
python3 -m experiments.v4.check_budget
python3 -m experiments.v4.plot
python3 -m unittest -q
```

已有预测和权重时，可直接运行 `python3 -m experiments.v4.evaluate` 和 `python3 -m experiments.v4.plot` 重算统计与作图。`tutor.prepare.load` 在缺失 MathQA.zip 时会下载并校验。`python3 -m experiments.v4.check` 还需本地分词器以重建每条输入的哈希。首次运行 `python3 -m tutor.qwen.download` 会下载约 3.1 GB 权重并校验哈希。模型固定为 Qwen/Qwen2.5-Math-1.5B-Instruct，版本见 [下载脚本](../../tutor/qwen/download.py)。更换模型、模板或推理设置后，请另存旧预测并使用空的 results/v4 目录。

## 读表

- test_summary.csv 和 dev_summary.csv 汇总准确率、种子间样本标准差、覆盖率、每轮模拟所需的 Qwen 调用次数、补答正确数、无效动作数、诊断覆盖率及结构友好度。调用次数按条件回退计算。为公平比较，离线预先推理了全部题目。模型计算开销没有纳入三次调度动作预算。
- qwen 单独答题。ruleR 和 ruleK 分别优先读题与知识定位。mask 限制有效动作前缀。both 为 Double + Dueling。refit 在 6000 道训练题的直接打分回退环境上重训调度器，每种方法 5 个种子、2 轮，回放池 2048，目标网络每 100 次更新同步。refit 配合 reason 测的是跨推理方式迁移。其余调度器沿用 V3 权重。
- base 保留空答案。uniform 为五选一均匀猜测的解析期望。direct 在 Answer: 后比较带前导空格的五个字母 token。reason 贪心生成至多 192 个 token，取首次 Answer: 之前的内容，使用同一前缀和五选一评分。输出达到上限时也强制评分。模型输入只有题干和选项，未使用参考解析、公式或答案。未微调 Qwen。
- 仅调用了解题且原求解器留空时回退，已有答案不覆盖。离线评估只保存选项和受限概率，不展示模型草稿，也不把补答记为新增教学步骤。调度状态不含答案，故可对相同轨迹做配对回放。在种子 13 上另用真实环境逐题复核轨迹与回退。
- contrasts 中 pp 为前者减后者的准确率百分点。先跨种子平均每题差，再按数字归一化题干模板配对重采样 5000 次，给出 95% 百分位区间，不覆盖重训方差，未校正多重比较。slices 按检索库是否包含同模板题分组，无法据此确定 Qwen 预训练语料是否包含 MathQA。seeds 保存逐种子指标。
- choice_bias.csv 为发现直接打分偏向 E 后做的探索性检查。centered 从各选项的对数概率中扣除该选项在训练集的对数概率均值。该校正未用于主表。
- budget.csv 仅为探索性预算消融。全量运行中发现大量样本触及上限后，使用 NumPy 随机种子 2026 从全部测试题中无放回抽取 256 题。每题只生成一次，分别截取前 192 和 768 个 token，再以相同规则强制打分。finished 为观察到结束标记的题数，hybrid 为带掩码的冻结 Dueling DQN 五种子均值。分批方式和浮点精度可能导致短预算与全量缓存中同一题的输出有微小差异。该子集与全量重叠，不能作为独立验证。
- choice_bias.csv 的 hybrid 是掩码 Dueling DQN 五种子平均准确率，fixed 是 ruleR，vs_uniform_pp 及其区间衡量相对随机补答期望值的差异。
