# ReAct-Qlora: Complete Experiment Report

## Project Overview

Fine-tune Qwen2.5-7B-Instruct (4-bit QLoRA) to act as a ReAct agent that reasons through Thought → Action → Observation → Final Answer loops. Evaluated on 200 held-out test cases across 6 categories with strict scoring.

---

## 1. Experiment Timeline

| Run | Date | Commit | Train Data | Masked | Chat Format | Samples | Steps | Train Loss | Notes |
|-----|------|--------|-----------|--------|-------------|---------|-------|-----------|-------|
| v1 | May 8 | ~May 8 | train.jsonl | No | custom (zzarella) | 8,640 | 1,080 | - | Full-text SFT |
| v2 | May 24 | caf77b4 | train.jsonl | Yes | custom (zzarella) | 8,640 | 1,080 | 0.158 | Current checkpoint |
| v3 | May 24 | 07b99bd | train_v3.jsonl | Yes | custom (zzarella) | 10,677 | 1,334 | 0.157 | +2000 no_tool + 37 errrec → **REGRESSED** |
| v4 | May 24 | a1b0b30 | train_v4.jsonl | Yes | custom (zzarella) | 9,190 | 1,148 | 0.161 | +550 errrec only. Skipped (format bug) |
| v5 | May 24 | 8450103 | train.jsonl | Yes | **native tool** | 8,640 | 1,080 | - | Format fix only. Isolate mismatch effect. |
| v6 | May 24 | 349bc1e* | train_v6.jsonl | Yes | **native tool** | 9,490 | 1,186 | - | +550 errrec + 300 no_tool (low ratio) |

> **v1-v4 format note**: v1-v4 used custom tool message format `<|im_start|>user\nzzarella\n{content}\n</tool><|im_end|>` instead of Qwen2.5's native `<|im_start|>tool\n{content}<|im_end|>`. Fixed in commit `349bc1e`. All v1-v4 results should be footnoted as affected by this historical mismatch.

> **Remote state**: v5/v6 were run on a dirty working tree (SFTP-synced fixes before git pull succeeded). The GitHub commits reflect the intended code; remote execution used functionally equivalent code.

---

## 2. Training Data Composition

### train.jsonl (8,640 samples, v1/v2/v5)
Multi-turn ReAct trajectories with 5 core tools:
- `get_weather(city)`, `get_stock_price(symbol)`, `search_web(query)`, `calculate(expression)`, `get_time(city)`
- Plus 3 generative/eval-only tools: `query_order`, `book_hotel`, `translate_text`
- Format: system → user → assistant(Thought+Action) → tool(Observation) → assistant(Thought+Final Answer)
- **100% tool-using samples** (0 no-tool, 0 error-recovery)

### no_tool_train.jsonl (2,000 samples, generated)
Template-generated common knowledge Q&A spanning math, geography, science, history, culture, language, daily advice. Teaches model to answer directly with Thought + Final Answer (no Action).
- Generated via `scripts/05_generate_no_tool.py`
- v3 used all 2,000 (18.7% ratio → dilution). v6 used 300 (3.2% ratio).

### error_recovery_train.jsonl (550 samples, generated)
Template-generated error recovery trajectories covering:
- Invalid city/symbol → search_web fallback
- Math errors (div by zero, sqrt negative) → explain to user
- Empty search results → retry or suggest better query
- Timeout/retry → retry succeeds
- Multi-tool partial failure → recover failed tool
- Server errors → retry, then apologize
- Wrong parameter format → retry with corrected params
- Generated via `scripts/05b_generate_error_recovery.py`

### Combined Datasets
| Dataset | Original | no_tool | errrec | Total | % no_tool | % errrec |
|---------|----------|---------|--------|-------|-----------|----------|
| train.jsonl (v1/v2/v5) | 8,640 | 0 | 0 | 8,640 | 0% | 0% |
| train_v3.jsonl | 8,640 | 2,000 | 37 | 10,677 | 18.7% | 0.3% |
| train_v4.jsonl | 8,640 | 0 | 550 | 9,190 | 0% | 6.0% |
| train_v6.jsonl | 8,640 | 300 | 550 | 9,490 | 3.2% | 5.8% |

---

## 3. Evaluation Setup

### Test Data
- **200 held-out cases** from `data/eval/heldout_cases.json`
- 6 categories:

| Category | Count | Description |
|----------|-------|-------------|
| single_tool | 50 | Single tool call with correct params |
| multi_tool | 50 | Multiple tools in sequence |
| error_recovery | 40 | Tool returns error, must retry or fallback |
| no_tool | 20 | Common knowledge, should NOT use tools |
| ambiguous_args | 20 | Ambiguous input requiring disambiguation |
| unseen_tool | 20 | Tools not in training set (generalization) |

### Scoring Metrics
| Metric | Description |
|--------|-------------|
| tool_name_ok | Tool names match expected (exact list match) |
| tool_args_ok | Tool arguments match expected (requires tool_name_ok) |
| answer_contains_ok | Answer contains all required keywords |
| answer_not_contains_ok | Answer does not contain forbidden patterns |
| no_obs_hall | Model did not fabricate "Observation:" in output |
| no_tool_when_unnecessary | Did not call tools when unnecessary (no_tool + ambiguous categories) |
| **passed** | All 6 metrics above are True |

### Generation Config
```
temperature=0.1, top_p=0.9, do_sample=True
max_new_tokens=256, max_turns=6
```

### Key Parameters
- Base model: `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (4-bit, ~6GB VRAM)
- LoRA: r=32, alpha=64, dropout=0, target all Q/K/V/O/gate/up/down
- Training: lr=8e-5 cosine, batch=2×4×2GPU=16, 2 epochs, adamw_8bit
- Hardware: 2× NVIDIA RTX 4090 D (24GB), DDP (torchrun --nproc_per_node=2)
- Environment: Python 3.11, Unsloth 2026.5.2, Transformers 4.51.3, PEFT 0.19.1, Torch 2.10.0+cu128

---

## 4. Complete Results

### 4.1 Overall Pass Rate Evolution

| Model | Pass | Tool Name | Tool Args | Answer | No Obs Hall | No Tool Unnec |
|-------|------|-----------|-----------|--------|-------------|----------------|
| base_zero | 11% | 26% | 98% | 38% | 100% | 100% |
| base_fewshot | 8% | 23% | 99% | 36% | 40% | 100% |
| v1 (full-text, old format) | 36% | 86% | 76%* | 62% | 100% | 82% |
| v2 (masked, old format) | 34% | 86% | 66% | 62% | 100% | 82% |
| v3 (+no_tool +errrec, old format) | 32% | 86% | 71%* | 62% | 100% | 83% |
| v5 (masked, native format) | 33% | 84% | 62% | 62% | 100% | 82% |
| v6 (+errrec +no_tool, native) | 33% | 87% | 66% | 60% | 100% | 82% |

> \* v1 and v3 tool_args values are inflated due to the pre-fix `tool_args_ok` bug (see §5.2 item 3). Corrected values for v2/v5/v6 are shown. v1's true tool_args is likely ~66% (same as v2), not 76%.

### 4.2 By Category

| Category | base | few-shot | v1 | v2 | v3 | v5 | v6 |
|----------|------|----------|-----|-----|-----|-----|-----|
| single_tool | 0% | 0% | 74%* | 68% | 66% | 68% | 68% |
| multi_tool | 0% | 0% | 56%* | 56% | 42% | 52% | 50% |
| error_recovery | 0% | 0% | 2% | 0% | 5% | 2% | 0% |
| no_tool | 75% | 50% | 0% | 5% | 10% | 0% | 5% |
| ambiguous_args | 15% | 10% | 10% | 10% | 10% | 15% | 10% |
| unseen_tool | 20% | 20% | 20% | 20% | 25% | 10% | 20% |

### 4.3 Key Comparisons

**v1 vs v2 — Loss Masking Effect**
| | Pass | Single | Multi | ErrRec | NoTool |
|------|------|--------|-------|--------|--------|
| v1 (full-text) | 36% | 74% | 56% | 2% | 0% |
| v2 (masked) | 34% | 68% | 56% | 0% | 5% |
| **Conclusion**: No significant difference. Masked loss does not improve or degrade performance.

**v2 vs v5 — Chat Format Effect**
| | Pass | Single | Multi | ErrRec | NoTool |
|------|------|--------|-------|--------|--------|
| v2 (zzarella) | 34% | 68% | 56% | 0% | 5% |
| v5 (native) | 33% | 68% | 52% | 2% | 0% |
| **Conclusion**: Format mismatch was NOT the bottleneck. Both formats tied.

**v5 vs v6 — Data Mixing Effect**
| | Pass | Single | Multi | ErrRec | NoTool |
|------|------|--------|-------|--------|--------|
| v5 (baseline) | 33% | 68% | 52% | 2% | 0% |
| v6 (+err+no_tool) | 33% | 68% | 50% | 0% | 5% |
| **Conclusion**: Template-generated error_recovery and no_tool data did not improve real task performance. Slight multi_tool degradation (52%→50%).

**v2 vs v3 — Heavy no_tool Dilution**
| | Pass | Single | Multi | ErrRec | NoTool |
|------|------|--------|-------|--------|--------|
| v2 (baseline) | 34% | 68% | 56% | 0% | 5% |
| v3 (+2000 no_tool) | 32% | 66% | 42% | 5% | 10% |
| **Conclusion**: 18.7% no_tool ratio causes severe multi_tool regression (56%→42%). No_tool gain (5%→10%) not worth the cost.

---

## 5. Bugs Found and Fixed

### 5.1 Critical Bugs (affected eval correctness)

1. **LoRA adapter nesting** (commit `3c4d01d`)
   - `PeftModel.from_pretrained()` modifies base model in-place
   - Calling twice stacked v1 + v2 weights → both models polluted
   - Fix: `adapter_name=` + `load_adapter()` + `set_adapter()` pattern

2. **Dictionary key mismatch** (commit `3c4d01d`)
   - Keys `ft_v1_full`/`ft_v2_masked` vs command-line `ft_v1`/`ft_v2`
   - FT models silently skipped in every eval run
   - Fix: unified keys, later refactored to dynamic `--checkpoints` arg

3. **Tool args discarded** (commit `3c4d01d`)
   - `tool_calls.append(action[0])` only stored tool name
   - `score_case` rebuilt params from empty string → always empty `{}`
   - Fix: store full `(name, params)` tuple, use directly in scoring

4. **tool_args_ok too optimistic** (commit `8450103`)
   - When model called 0 tools but expected 2, tool_name_ok=False but tool_args_ok remained True
   - Caused inflated tool_args metrics (e.g., v1 at 76% → true ~66%)
   - Fix: `tool_args_ok = tool_name_ok` as baseline, only check args if names match

### 5.2 Important Bugs (affected training/operation)

5. **`zzarella` bad string in tool format** (commit `349bc1e`)
   - Training used `<|im_start|>user\nzzarella\n...` for tool messages
   - Eval used `<|im_start|>tool\n...` (Qwen native)
   - Fix: unified to native `<|im_start|>tool\n{content}<|im_end|>`
   - Impact: v5 experiment showed no measurable effect (34%→33%)

6. **SwanLab crash in DDP** (commit `da6d910`)
   - `swanlab.log()` called after `init()` failure in DDP mode
   - Fix: try/except guard

7. **PEFT `disable_adapter` API** (commit `5468291`)
   - PEFT 0.19.1 uses `disable_adapter()` as context manager
   - Calling as regular method raised ValueError
   - Fix: `with model.disable_adapter():` for base evaluations

8. **`load_best_model_at_end` crash** (commit `da6d910`)
   - PEFT/transformers version mismatch in `_load_best_model`
   - Fix: set `load_best_model_at_end: false` in config

9. **few-shot Observation hallucination** (commit `349bc1e`)
   - Old few-shot prompt included `Observation:` lines → 59% hallucination rate
   - Fix: removed Observation from examples, showing only Thought → Action → Final Answer

10. **`HF_HUB_OFFLINE` not set in eval** (operational fix)
    - Eval script tried to access huggingface.co, timing out
    - Fix: set `HF_HUB_OFFLINE=1 HF_TOKEN=...` in eval command

---

## 6. Key Findings

### 6.1 What Works

1. **Fine-tuning is essential**: Tool name accuracy jumps from 26% → 87%. Single-tool from 0% → 68%. Multi-tool from 0% → 56%. The base model cannot do ReAct at all; any FT makes it functional.

2. **v1 = v2**: Assistant-only loss provides no benefit over full-text SFT. Both tied at ~34%.

3. **v2 = v5**: The zzarella→native format fix does not affect performance. Chat template mismatch was not the bottleneck.

4. **v2 = v6**: Template-generated error_recovery and no_tool data do not improve real task performance.

### 6.2 What Doesn't Work

1. **Error recovery remains near 0%** across all experiments. Template-generated error trajectories are too simple — the model needs more diverse, realistic error interactions.

2. **No-tool behavior barely improves** (0% → 5%). Template-generated common knowledge Q&A does not transfer to the eval distribution.

3. **Naive data mixing degrades multi-tool ability**. Adding 18.7% non-tool data caused multi_tool to drop from 56% → 42% (v3).

4. **Base model hallucination in few-shot**: Previous prompt with Observation examples caused 59% fabrication rate.

### 6.3 The Ceiling

**33-34% pass rate is the current ceiling with this data scale and synthesis approach.** Breaking through requires:
- Higher-quality error_recovery data (human-written or strong-model-generated)
- Better no_tool samples that match eval distribution
- Potentially more training data overall

---

## 7. Training Commands Reference

```bash
# Remote server setup
ssh -p 33346 root@connect.westb.seetacloud.com
cd /root/autodl-tmp && source react_env/bin/activate && cd ReAct-Qlora
source /etc/network_turbo
export HF_TOKEN=<token>

# v2 (current checkpoint, tied with v1):
torchrun --nproc_per_node=2 scripts/04_train.py \
    --experiment_name test_2x4090 \
    --pretokenized --mask_observation \
    --output_dir outputs

# v5 (format fix isolate):
torchrun --nproc_per_node=2 scripts/04_train.py \
    --experiment_name test_v5_fixed_format \
    --mask_observation \
    --train_file data/processed/train.jsonl \
    --val_file data/processed/val.jsonl \
    --output_dir outputs

# v6 (native format + errrec + no_tool):
# Step 1: Generate data
python scripts/05b_generate_error_recovery.py
python scripts/05_generate_no_tool.py
# Step 2: Merge (on remote)
cat data/processed/train.jsonl \
    data/processed/error_recovery_train.jsonl \
    > /tmp/base.jsonl
# sample 300 no_tool, then:
cat /tmp/base.jsonl /tmp/no_tool_300.jsonl > data/processed/train_v6.jsonl
# Step 3: Train
torchrun --nproc_per_node=2 scripts/04_train.py \
    --experiment_name test_v6_errrec_notool \
    --mask_observation \
    --train_file data/processed/train_v6.jsonl \
    --val_file data/processed/val.jsonl \
    --output_dir outputs
```

## 8. Evaluation Commands Reference

```bash
# v1/v2 comparison:
python scripts/eval_heldout.py \
    --models ft_v1,ft_v2 \
    --checkpoints "ft_v1:outputs/react-qwen2.5-7b-qlora_20260508_1810/checkpoint-1000,ft_v2:outputs/test_2x4090_20260524_1015/checkpoint-1000" \
    --output outputs/eval_results.json

# v2/v5/v6 comparison:
python scripts/eval_heldout.py \
    --models ft_v2,ft_v5,ft_v6 \
    --checkpoints "ft_v2:outputs/test_2x4090_20260524_1015/checkpoint-1000,ft_v5:outputs/test_v5_fixed_format_20260524_2045/final_lora,ft_v6:outputs/test_v6_errrec_notool_20260524_2223/final_lora" \
    --output outputs/eval_v6_results.json

# Include base baselines:
python scripts/eval_heldout.py \
    --models base_zero,base_fewshot,ft_v2 \
    --checkpoints "ft_v2:outputs/test_2x4090_20260524_1015/checkpoint-1000" \
    --output outputs/eval_full_results.json
```

## 9. Output Checkpoints

| Model | Path | Status |
|-------|------|--------|
| v1 | `outputs/react-qwen2.5-7b-qlora_20260508_1810/checkpoint-1000` | Tied best (36%) |
| v2 | `outputs/test_2x4090_20260524_1015/checkpoint-1000` | Current checkpoint (34%) |
| v3 | `outputs/test_v3_notool_errrec_20260524_1633/final_lora` | Regressed (32%) |
| v4 | `outputs/test_v4_errrec_20260524_1926/final_lora` | Skipped (old format) |
| v5 | `outputs/test_v5_fixed_format_20260524_2045/final_lora` | No improvement (33%) |
| v6 | `outputs/test_v6_errrec_notool_20260524_2223/final_lora` | No improvement (33%) |

## 10. Future Directions

1. **High-quality error_recovery data**: Template generation is insufficient. Need human-written or strong-LLM-generated diverse error trajectories with real failure modes.

2. **Realistic no_tool data**: Template common-knowledge Q&A doesn't match eval distribution. Need to understand what the eval no_tool cases actually look like and match that distribution.

3. **Scale**: 8,640 samples may be insufficient. The 86% tool name accuracy suggests format learning is saturated, but multi_tool (56%) and error_recovery (0%) suggest complex reasoning still needs more data.

4. **Evaluation robustness**: Current string-match scoring is strict. Consider fuzzy matching for search queries, answer paraphrasing tolerance.

5. **Few-shot redesign**: Remove Observation from prompts (fixed). Re-evaluate few-shot baseline.

6. **Gradio demo**: Wire best checkpoint into `src/demo/app.py` for interactive testing (currently uses simulated trajectories).
