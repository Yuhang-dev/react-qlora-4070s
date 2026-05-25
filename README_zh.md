# ReAct QLoRA：工具调用 Agent 微调实验

本项目使用 4-bit QLoRA 微调 `Qwen2.5-7B-Instruct`，目标是提升模型在
ReAct 风格工具调用任务中的结构化输出能力：

```text
Thought -> Action -> tool response -> Thought -> Final Answer
```

这不是一个生产级通用 Agent 项目，而是一个围绕数据生成、QLoRA 训练、严格
held-out 评估、失败样例分析和 targeted 数据迭代的受控实验。

![ReAct QLoRA evaluation summary](docs/figures/react_qlora_eval_summary_readme.svg)

## 主要结果

当前主要评估集是 `data/eval/heldout_cases_600.json`：一个模板生成的 600 条
held-out suite，每个类别 100 条。评估器使用 mock 工具返回，并严格检查工具
名、工具参数、答案 grounding、Observation 幻觉和不必要工具调用。

| 模型 | Strict pass | Tool name | Tool args | Answer | No obs hall | No-tool unnecessary |
|---|---:|---:|---:|---:|---:|---:|
| v2 masked SFT | 38.2% | 83.8% | 74.7% | 69.5% | 100.0% | 76.0% |
| v6 generic err/no-tool mix | 44.3% | 88.7% | 80.0% | 66.2% | 100.0% | 80.8% |
| **v7 targeted failure data** | **48.0%** | **93.8%** | **84.0%** | **73.7%** | **100.0%** | 77.5% |

分类别通过率：

| 类别 | v2 | v6 | v7 |
|---|---:|---:|---:|
| Single-tool | 81% | 78% | 75% |
| Multi-tool | 69% | 68% | **76%** |
| Error recovery | 10% | 1% | **43%** |
| No-tool | 15% | **44%** | 19% |
| Ambiguous args | 40% | 41% | **43%** |
| Unseen tool | 14% | **34%** | 32% |

在更大的 600-case benchmark 上，v7 是整体最强模型。它的提升主要集中在 targeted
数据希望修复的方向：多工具调用和工具错误恢复。v6 在 no-tool 行为上仍然更强。

## 实验概览

| 版本 | 训练数据 | 主要目的 | 结果 |
|---|---|---|---|
| v1 | 原始 8,640 条样本，full-text SFT | 第一个 ReAct SFT baseline | 学到基础工具调用格式 |
| v2 | 原始 8,640 条样本，assistant-loss masking | 验证 loss masking | 与 v1 接近 |
| v3 | 大比例 no-tool 数据混入 | 减少过度工具调用 | multi-tool 能力回退 |
| v5 | 仅修正为 Qwen 原生 tool role | 隔离格式修复影响 | 没有突破平台期 |
| v6 | 通用 error-recovery + 小比例 no-tool | 改善错误恢复和 no-tool | no-tool 更好，recovery 弱 |
| v7 | targeted failure-mode 数据 | 修复 v6 失败模式 | 整体最佳，错误恢复明显提升 |
| shadow-v8 | Base 模型 LoRA graft 到 Instruct | Shadow-FT-inspired 消融 | 明显低于 v7，不用于 demo |

历史 200-case 消融结果：

| 模型 | Strict pass |
|---|---:|
| base zero-shot | 11% |
| base few-shot | 8% |
| v1 full-text SFT | 36% |
| v2 masked SFT | 34% |
| v3 heavy no-tool mix | 32% |
| v5 native tool role | 31.5% |
| v6 generic mix | 35% |
| v7 targeted data | 43% |
| shadow-v8 graft | 16.5% |

200-case 评估集适合快速迭代。当前报告 v2/v6/v7 时，优先使用 600-case
benchmark，但它应被视为内部受控评估集，而不是公开 benchmark。

## 数据

v7 使用的训练文件是 `data/processed/train_v7.jsonl`：

| 数据组成 | 样本数 |
|---|---:|
| 原始 ReAct 轨迹 | 8,640 |
| Targeted error-recovery | 700 |
| Targeted no-tool | 450 |
| Targeted ambiguous-query | 300 |
| Targeted multi-tool reinforcement | 450 |
| **总计** | **10,540** |

targeted 数据由 `scripts/07_generate_v7_targeted.py` 生成，生成前先分析了 v6
在 held-out 评估中的失败样例。核心修正是分布匹配：v6 经常学成
“工具报错 -> 继续 fallback 调工具”，而严格 benchmark 通常期望
“一次工具失败 -> 基于错误信息给出可靠解释”。

## 训练

```bash
python scripts/07_generate_v7_targeted.py

torchrun --nproc_per_node=2 scripts/04_train.py \
  --experiment_name test_v7_targeted \
  --mask_observation \
  --train_file data/processed/train_v7.jsonl \
  --val_file data/processed/val.jsonl \
  --output_dir outputs
```

关键配置：

| 项目 | 值 |
|---|---|
| Base model | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` |
| 微调方式 | QLoRA, LoRA r=32, alpha=64 |
| 训练设置 | 2 epochs, effective batch 16 |
| v7 train loss | ~0.155 |

## 评估

单进程评估：

```bash
python scripts/eval_heldout.py \
  --models ft_v2,ft_v6,ft_v7 \
  --checkpoints "ft_v2:outputs/test_2x4090_20260524_1015/checkpoint-1000,ft_v6:outputs/test_v6_errrec_notool_20260524_2223/final_lora,ft_v7:outputs/test_v7_targeted_20260525_0050/final_lora" \
  --cases data/eval/heldout_cases_600.json \
  --output outputs/eval_600_v2_v6_v7_results.json
```

双 GPU 分片评估：

```bash
bash scripts/run_eval_600_sharded.sh
```

分片评估会把 case 切成互不重叠的 shard，再用
`scripts/merge_eval_shards.py` 合并 JSON rows 并统计结果。

## Demo

Gradio demo 会在只加载一份 4-bit base model 的情况下，对比 v2 和 v7，并顺序切换
LoRA adapter：

```bash
python -m src.demo.app
```

Demo 使用本地 mock tools，不调用真实天气、股票或网页搜索 API。

## 项目结构

```text
configs/                         训练和 DeepSpeed 配置
data/eval/heldout_cases.json      原始 200-case benchmark
data/eval/heldout_cases_600.json  当前 600-case benchmark
scripts/04_train.py               QLoRA 训练入口
scripts/07_generate_v7_targeted.py
scripts/10_generate_heldout_600.py
scripts/eval_heldout.py
scripts/merge_eval_shards.py
src/data/react_format.py          ReAct 解析和校验工具
src/demo/app.py                   双轨 Gradio demo
```

## 局限性

- no-tool 行为仍未彻底解决。v6 在 no-tool 上更强，而 v7 整体更强，并且错误恢复
  明显更好。
- 严格 exact matching 可能惩罚语义上可接受的搜索 query 或算术格式变体。
- benchmark 使用 mock 工具返回，因此评估的是结构化工具调用行为，不是实时 API
  稳定性。
- 600-case suite 仍然是模板生成的。为了增强外部泛化说服力，后续应加入公开
  或半公开 benchmark，例如 BFCL / ToolBench 子集，或人工标注的真实用户问题集。
- 结果应表述为受控 ReAct/tool-use 可靠性提升，而不是广义 Agent 推理能力提升。

完整实验时间线和注意事项见 `FULL_EXPERIMENT_REPORT.md`。
