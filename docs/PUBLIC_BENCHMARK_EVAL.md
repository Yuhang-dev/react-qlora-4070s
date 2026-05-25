# Public-Derived Benchmark Evaluation

This note tracks the public benchmark adaptation used alongside the internal
600-case ReAct suite.

## Scope

- **BFCL-derived**: sampled from the public HuggingFace BFCL v1 files for
  simple, relevance, multiple, parallel, and parallel-multiple function calling.
- **ToolBench-Static-derived**: sampled from ToolBench-Static in-domain and
  out-of-domain rows.
- The protocol is a **ReAct-format adaptation**. It is not an official BFCL or
  ToolBench leaderboard submission.
- README is intentionally not updated until results are stable.

## Files

```text
data/eval/public_bfcl_react_600.json
data/eval/public_toolbench_static_react_600.json
scripts/11_generate_public_eval.py
scripts/eval_public_react.py
scripts/run_public_eval_sharded.sh
```

Raw downloaded public data is cached under `data/raw_public/`, which is
gitignored.

## Method

- Each public case is converted into a chat-style ReAct prompt with dynamic tool
  definitions.
- The model must emit the first next action as:

```text
Thought: ...
Action: tool_name(param="value")
```

- Scoring checks tool name exact match, argument exact match when labels are
  available, no Observation hallucination, and no unnecessary tool call for
  relevance/no-tool cases.
- ToolBench-Static target rows provide exact next-action labels.
- BFCL HF v1 raw files do not include official `possible_answer` labels in the
  sampled files, so this adapter evaluates function-selection behavior and marks
  those rows as `selection_only`.

## Commands

Generate converted cases:

```bash
python scripts/11_generate_public_eval.py
```

Run a small local/remote dry run:

```bash
python scripts/eval_public_react.py \
  --cases data/eval/public_toolbench_static_react_600.json \
  --models ft_v7 \
  --checkpoints ft_v7:outputs/test_v7_targeted_20260525_0050/final_lora \
  --limit 10 \
  --output outputs/eval_public_toolbench_v7_dryrun.json
```

Run 2-GPU sharded public eval on the remote:

```bash
source /etc/network_turbo  # optional on AutoDL, speeds up GitHub/HuggingFace access

CASES=data/eval/public_toolbench_static_react_600.json \
SHARD_DIR=outputs/eval_public_toolbench_shards \
MERGED_OUTPUT=outputs/eval_public_toolbench_results.json \
EXPECTED_CASES=600 \
EXPECTED_MODELS=4 \
bash scripts/run_public_eval_sharded.sh
```

## Results

Completed on the remote 2x RTX 4090 D machine with two case-level shards.

Local result artifacts:

```text
outputs/eval_public_toolbench_results.json
outputs/eval_public_toolbench_shards/merge.log
outputs/eval_public_bfcl_results.json
outputs/eval_public_bfcl_shards/merge.log
```

These output files are under `outputs/` and are not committed.

### ToolBench-Static-Derived

600 cases: 400 in-domain, 200 out-of-domain.

| Model | Strict pass | Tool name | Tool args | In-domain | Out-of-domain |
|---|---:|---:|---:|---:|---:|
| base_zero | 201/600 = 33.5% | 51.3% | 33.5% | 33.5% | 33.5% |
| ft_v2 | 186/600 = 31.0% | 45.2% | 31.0% | 29.0% | 35.0% |
| ft_v6 | 190/600 = 31.7% | 46.2% | 31.7% | 31.0% | 33.0% |
| ft_v7 | 182/600 = 30.3% | 43.3% | 30.3% | 29.2% | 32.5% |

Interpretation:

- Fine-tuned checkpoints do not beat the base model on this public-derived
  ToolBench next-action adaptation.
- The main failure is wrong tool selection in a much broader API namespace, not
  observation hallucination.
- This suggests the internal v7 gain is targeted to the project's controlled
  tool family and failure policies, not broad ToolBench-style API
  generalization.

### BFCL-Derived

600 cases sampled from BFCL v1 public files. Important caveat: the raw
HuggingFace files used here do not include official `possible_answer` labels, so
this adapter measures function selection / relevance behavior and is not
official BFCL scoring.

| Model | Strict pass | Simple | Relevance | Multiple | Parallel | Parallel-multiple |
|---|---:|---:|---:|---:|---:|---:|
| base_zero | 440/600 = 73.3% | 99.4% | 79.2% | 36.0% | 100.0% | 36.4% |
| ft_v2 | 343/600 = 57.2% | 98.8% | 4.2% | 36.0% | 100.0% | 30.9% |
| ft_v6 | 348/600 = 58.0% | 98.1% | 6.7% | 36.0% | 99.1% | 34.5% |
| ft_v7 | 345/600 = 57.5% | 97.5% | 2.5% | 36.0% | 100.0% | 36.4% |

Interpretation:

- Base zero-shot is strongest overall because it is much better on the
  relevance/no-tool subset.
- The fine-tuned checkpoints keep high simple/parallel function selection, but
  strongly over-call tools when the relevant BFCL file expects no call.
- This aligns with the project's existing limitation: no-tool behavior remains
  hard after tool-heavy ReAct SFT.

## Takeaways

- Public-derived evaluation is less favorable than the internal 600-case suite.
- v7 remains useful as a controlled ReAct/tool-recovery demo model, but current
  evidence does not support claiming broad public tool-use benchmark gains.
- The next research step should target public-style API generalization and
  no-tool/relevance calibration, ideally using official BFCL labels or a
  stronger ToolBench/StableToolBench scoring setup.
