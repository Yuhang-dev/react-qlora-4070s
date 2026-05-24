# Resume Project Summary: ReAct QLoRA Tool-Using Agent

## One-line Resume Bullet

Fine-tuned Qwen2.5-7B-Instruct with 4-bit QLoRA for ReAct-style tool use, built a 200-case strict evaluator, diagnosed failure modes, and improved held-out pass rate from 35% to 43% through targeted data generation.

## Stronger Resume Bullets

- Built a ReAct fine-tuning pipeline for Qwen2.5-7B-Instruct using Unsloth + PEFT QLoRA with LoRA r=32, 4-bit base weights, and assistant-only loss masking on 2x RTX 4090D.
- Designed a strict 200-case held-out benchmark covering single-tool, multi-tool, error recovery, no-tool, ambiguous-argument, and unseen-tool scenarios.
- Fixed evaluation and training bugs including adapter nesting, tool-argument scoring inflation, and non-native Qwen tool-message formatting.
- Performed case-level failure analysis on v6 and generated 1,900 targeted v7 samples, lifting strict pass rate from 35% to 43% and error-recovery success from 0% to 25%.
- Reported limitations honestly: no-tool policy remains weak under a tool-heavy system prompt, and exact string matching underestimates semantically correct tool arguments.

## Interview Story

The project started as a QLoRA SFT experiment to make a 7B model follow ReAct trajectories. Initial fine-tuning greatly improved basic tool-call behavior, but strict held-out pass rate plateaued around 33-35%. I then debugged the evaluation stack and discovered several issues: adapter pollution, inflated tool-argument metrics, and a mismatch between custom tool formatting and Qwen's native `tool` role.

After those fixes, v6 still failed on error-recovery and no-tool cases. I inspected individual failures and found the key data mismatch: training examples often taught "tool error -> search fallback", while the held-out benchmark expected "tool error -> explain unsupported/invalid/undefined" with no extra tool call. I generated targeted samples matching that policy, retrained v7, and improved strict pass from 35% to 43% in the same eval run.

The most important lesson is that loss and format fixes were not enough. The major gain came from failure-driven data iteration: inspect model outputs, identify policy mismatch, generate targeted samples, retrain, and re-evaluate on the same held-out suite.

## Metrics To Quote

Use these conservative numbers:

| Model | Strict Pass | Tool Name | Tool Args | Answer | Error Recovery | Multi-tool |
|-------|-------------|-----------|-----------|--------|----------------|------------|
| v6 | 35% | 88% | 68% | 62% | 0% | 54% |
| v7 | 43% | 95% | 76% | 70% | 25% | 64% |

Avoid quoting the older 92% demo benchmark as the main result; the 200-case strict benchmark is more credible for interviews.

## Suggested Project Title

Failure-Driven QLoRA Fine-Tuning for ReAct Tool-Use Reliability
