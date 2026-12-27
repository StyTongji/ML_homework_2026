# 超过 768 tokens 后的配对实验

[本轮代码](../../experiments/v5/) · [各轮入口](../../experiments/README.md)

沿用 V4 的 256 道 MathQA 测试题，NumPy 种子 2026 无放回抽样。Qwen2.5-Math-1.5B-Instruct 使用 BF16、贪心解码和同一套五选一评分规则。固定原有带动作掩码的 Dueling DQN，五个种子，原求解器留空时才回退。固定规则沿用 ruleR。

先前仅重跑 V4 中未结束的 15 题时，截取到 768 tokens 有 2 题选项与原记录不同。因此本轮对全部 256 题重新推理，统一批大小 16，逐题评分。每题只生成一次，最高 2048 tokens，使用同一条输出的前缀做四组评分。已出现结束符的题复用其答案。未完成的题也强制五选一并计入分母。跨轮的分批和评分批大小有差异，不能把两轮间的漂移归因于推理长度。

先按 V4 说明生成 results/v4/budget.jsonl、V3 环境缓存和调度权重，再从仓库根目录运行。脚本可按整批续跑，改变模型或采样配置时需另存旧缓存。

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python3 -m experiments.v5.infer
python3 -m experiments.v5.evaluate
```

- summary.csv 列出同轮配对结果。finished 按出现结束标记计数。mean_tokens 是每题实际生成长度，hybrid_tokens_per_question 按五个种子的回退需求折算，仅计生成 token，不含填充、输入与打分开销。extra_tokens 为全部 256 题相对同轮 768 上限多生成的 token 总数。
- contrasts.csv 使用本轮 768 作参照。gains 和 losses 为改对和改错的题数，调度器按种子平均。pp、lo、hi 是准确率差及按题干模板配对重采样 5000 次的 95% 百分位区间，单位为百分点。少数变化题会限制推断，未校正多重比较。
- reference.csv 记录 V4 的 768 结果，仅用于复核。replay.csv 保存选项及结束位置，end 为 0 表示到 2048 仍未结束。没有保存推理草稿。
