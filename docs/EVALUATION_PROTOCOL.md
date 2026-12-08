# Evaluation Protocol

## 1. Performance metrics

### Time to first token (TTFT)

Measure wall-clock time from the moment a complete request is submitted to the runtime until the first user-visible output token is available to the caller. Include queueing, routing, prompt processing, and runtime overhead. Report p50 and p95 over at least 100 warm and 100 cold requests, separately. Publish input token counts and concurrency.

A fast placeholder or filler token must not be treated as evidence of fast useful response. Also report **time to first substantive content**, defined by a predeclared task-specific rule that excludes empty acknowledgments, status filler, and formatting-only output.

Target: raw TTFT <= 2.0 seconds. The substantive-content latency must be reported alongside it. A claim must specify the prompt-length range and hardware configuration.

### Sustained single-request decode throughput

Measure accepted output tokens divided by elapsed decode time for one request, after the first token and excluding prompt prefill. Report median and p10 over at least 30 runs, with a sufficiently long output (preferably >= 1,000 tokens when the model supports it).

Target: >= 200 tokens/second. Do not use batch aggregate throughput, concurrent-request throughput, speculative draft tokens, or prompt-processing throughput as substitutes.

**Quality-constrained throughput:** count throughput as a target achievement only on tasks that pass a predeclared correctness/quality threshold. Report raw tokens/s and the task pass rate together. High-speed filler, repetition, or incorrect output does not count as successful performance.

### Completion latency

Measure wall-clock time from request submission until a complete answer or action sequence passes the task's correctness criteria. Report separately from TTFT and decode throughput. This prevents a system from appearing fast by streaming early but taking much longer to solve the task.

### Resource metrics

Record peak and steady-state RAM, VRAM, model storage, CPU/GPU utilization, power draw when measurable, thermal/power mode, and context length.

## 2. Intelligence and generality

No single benchmark establishes AGI. Maintain a portfolio with disjoint task families:

- basic language understanding and instruction following;
- multi-step deduction and constraint satisfaction;
- causal reasoning and intervention prediction;
- counterfactual reasoning;
- compositional generalization with unseen combinations;
- few-shot and zero-shot transfer to new domains;
- learning from interaction and retaining acquired skills;
- long-horizon planning with delayed consequences;
- world-state prediction and correction;
- tool-use reliability and recovery from errors;
- calibration, uncertainty, and abstention when evidence is insufficient;
- autonomous discovery of subgoals and useful experiments.

For each suite, publish dataset/task version, examples or generator, scoring rubric, contamination controls, sample count, confidence intervals, and per-category scores.

## 3. Baseline comparisons

- Pin exact model identifiers and versions. "DeepSeek V4" alone is not a reproducible baseline identifier.
- Compare under matched prompts, task data, context budgets, and evaluation rules.
- Report both quality and resource cost.
- Include small transparent baselines and strong contemporary baselines where access permits.
- Use independent scoring for tasks where model-as-judge bias is material.

## 4. Experiment record

Every experiment should record:
- experiment ID and hypothesis;
- commit SHA and environment/dependency lock;
- hardware and runtime configuration;
- data/task suite identifiers and hashes;
- random seeds;
- baseline and ablation configurations;
- raw measurements and derived metrics;
- pass/fail criteria fixed before execution;
- artifacts, logs, and reproduction command.

## 5. Promotion criteria

A component is not promoted based on one favorable run. Require repeatability, ablation evidence, no critical regression in previously passing suites, and an explanation of compute/resource trade-offs.

Report negative results. If a metric cannot be measured reliably, mark it unavailable rather than estimating it.
