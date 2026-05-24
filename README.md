# ReAct QLoRA Fine-tuning on Qwen2.5-7B-Instruct

Fine-tune `Qwen2.5-7B-Instruct` with 4-bit QLoRA to improve ReAct-style tool-use reliability:

```text
Thought -> Action -> tool response -> Thought -> Final Answer
```

The project focuses on a realistic experimental loop for a small tool-using agent: data generation, QLoRA training, strict held-out evaluation, failure analysis, and targeted data iteration.

## Current Strict Results

Evaluation uses `data/eval/heldout_cases.json`: 200 held-out cases across single-tool, multi-tool, error-recovery, no-tool, ambiguous-argument, and unseen-tool categories.

| Model | Strict Pass | Tool Name | Tool Args | Answer | No Obs Hall | No Tool Unnec |
|-------|-------------|-----------|-----------|--------|-------------|----------------|
| v2 masked SFT | 34% | 88% | 68% | 62% | 100% | 82% |
| v6 template err/no-tool mix | 35% | 88% | 68% | 62% | 100% | 82% |
| **v7 targeted failure data** | **43%** | **95%** | **76%** | **70%** | **100%** | **82%** |

By category, v7 improved the two areas targeted by failure analysis:

| Category | v6 | v7 |
|----------|----|----|
| Single-tool | 70% | 70% |
| Multi-tool | 54% | **64%** |
| Error recovery | 0% | **25%** |
| No-tool | 5% | 0% |
| Ambiguous args | 10% | **20%** |
| Unseen tool | 25% | 25% |

The important finding: blind template mixing did not help, but inspecting v6 failures and generating targeted v7 examples improved strict pass by +8 points in the same eval run.

## What Was Fixed

- Native Qwen `tool` role formatting for training trajectories.
- PEFT adapter loading to avoid adapter nesting/pollution during eval.
- Tool-argument scoring bug that inflated earlier metrics.
- Few-shot prompt observation hallucination.
- Failure-analysis workflow via `scripts/09_analyze_eval_failures.py`.

## Training

```bash
cd /root/autodl-tmp/ReAct-Qlora
source /root/autodl-tmp/react_env/bin/activate

python scripts/07_generate_v7_targeted.py

torchrun --nproc_per_node=2 scripts/04_train.py \
  --experiment_name test_v7_targeted \
  --mask_observation \
  --train_file data/processed/train_v7.jsonl \
  --val_file data/processed/val.jsonl \
  --output_dir outputs
```

Training setup:

| Metric | Value |
|--------|-------|
| Base model | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` |
| Method | QLoRA, LoRA r=32, alpha=64 |
| Hardware | 2x NVIDIA RTX 4090D |
| Effective batch | 16 |
| Epochs | 2 |
| v7 train data | 10,540 samples |
| v7 train loss | 0.155 |

## Evaluation

```bash
python scripts/eval_heldout.py \
  --models ft_v2,ft_v5,ft_v6,ft_v7 \
  --checkpoints "ft_v2:outputs/test_2x4090_20260524_1015/checkpoint-1000,ft_v5:outputs/test_v5_fixed_format_20260524_2045/final_lora,ft_v6:outputs/test_v6_errrec_notool_20260524_2223/final_lora,ft_v7:outputs/test_v7_targeted_20260525_0050/final_lora" \
  --output outputs/eval_v7_results.json
```

Analyze failures:

```bash
python scripts/09_analyze_eval_failures.py \
  --results outputs/eval_v7_results.json \
  --model ft_v7
```

## Project Structure

```text
configs/                    training and DeepSpeed configs
data/eval/heldout_cases.json strict 200-case held-out benchmark
scripts/04_train.py          QLoRA training entrypoint
scripts/07_generate_v7_targeted.py
scripts/09_analyze_eval_failures.py
src/data/react_format.py     ReAct parsing and validation helpers
tests/                       format/parser tests
```

## Limitations

- No-tool behavior remains weak under the current tool-heavy eval system prompt.
- Strict exact string matching penalizes semantically reasonable argument variants.
- This is an experimental 7B ReAct/tool-use reliability project, not a production-grade general agent.

See `FULL_EXPERIMENT_REPORT.md` for the complete experiment timeline and caveats.
