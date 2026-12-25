# Experiments

All experiments must be reproducible and falsifiable.

## Required record

Each experiment directory should contain:
- config.yaml: task generator, model, compute budget, seed, and thresholds;
- README.md: hypothesis, baseline, ablations, expected failure modes, and reproduction command;
- results.jsonl: append-only per-run measurements;
- artifacts/: logs and outputs, excluding large model weights.

## Required fields per run

- experiment_id
- run_id and timestamp
- commit_sha
- hypothesis_id
- task_suite and version
- split and seed
- model / algorithm configuration
- hardware and runtime
- input/output sizes
- quality metrics
- TTFT and single-request accepted decode tokens/s
- memory / power metrics when available
- pass/fail threshold and outcome
- artifact references

## Rules

- Fix pass thresholds before running the experiment.
- Keep raw results; do not overwrite failed runs.
- Do not mix warm and cold latency.
- Do not substitute batch throughput for single-request throughput.
- Do not compare different hardware or context budgets without clearly labeling the difference.
- Preserve negative results and failed replications.
- An experiment is not complete until its result is reproducible from the recorded configuration.

## Initial demonstrations

- [Arithmetic induction from half of the multiplication table](arithmetic_induction/README.md):
  a small structured-state demo that composes table facts with explicit rules.
  The README distinguishes observed facts from hand-coded operators.
