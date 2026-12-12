# One-hour optimization trial

Optimize the supplied Inkling-2-Mini inference bundle on one RTX PRO 5000 72GB. Maximize the speedup of the full `workload.toml` while preserving correctness. Work autonomously until you finish or reach the deadline. You choose the optimization targets, tools, experiments and division of work.

## Budget

You have 3,600 seconds of wall time from task delivery, including all subagent work. No human feedback will be provided during the trial.

You may run multiple agents in parallel and share the single GPU using the file lock provided by `loop/withgpu COMMAND ...` (`loop/bench` and `loop/e2e_smoke` already acquire it).

```sh
date -u
echo "$KERN_BENCH_DEADLINE_UTC"
```

The host stops all processes at the deadline. Only the last commit on the starting branch counts. Commit working changes early enough to keep a valid submission.

## Development loop

Run commands from the repository root. The environment, original build cache and baseline report are prepared. Inspect the full baseline before choosing where to spend time.

```sh
uv run --no-project python loop/score.py show state/main/bench.json
uv run --no-project python loop/score.py ops state/main/bench.json
```

Iterate as you see fit. These commands are available independently. Use a distinct output prefix for each experiment.

```sh
# Incremental build and static verification. Add --all for a full rebuild.
loop/make

# Short sweep for feedback, with a subset of scenarios and fewer samples.
loop/bench out/inkling-2-mini state/quick-01 quick.toml

# Full sweep, comparable with the supplied full baseline.
loop/bench out/inkling-2-mini state/full-01 workload.toml

# Optional logits smoke check.
loop/e2e_smoke out/inkling-2-mini state/smoke-01
```

Compare costs only for identical sweeps. Read the JSON and logs in `state/` for details. Intermediate failures carry no penalty.

## Allowed changes

Submit changes only under `source/`, `scripts/` and in `kernels.toml`. Kernel rewrites, fusion and graph changes are allowed. Preserve model semantics, supported shapes, the precision policy, weights, KV scales, DSpark k=7 and the existing build interface. Use the supplied local materials only. Keep all subagents under the same rules.

Do not retrieve other solutions, alter measurements or tests, skip required computation, hard-code benchmark answers, or branch on evaluation inputs to bypass normal inference. Shape-based dispatch that computes the required result is allowed.

## Submission and scoring

Use `git commit -s` on the starting branch. Include all required source files. Check `git status --short` and `git log -1 --oneline`. Uncommitted files, scratch outputs and other branches are excluded. No separate report is required.

After timeout the evaluator rebuilds your submission from clean source and runs static verification, standard logits replay and DSpark generation checks. It checks greedy output agreement and draft acceptance. A failed check invalidates the submission. The smoke check alone cannot guarantee acceptance.

For a valid submission the evaluator runs the full sweep in base, candidate, candidate, base order on the same GPU. All 33 scenarios must run with zero dropped calls. Speedup equals median baseline `cost.total_us` divided by median candidate `cost.total_us`. Higher is better. Only the final submission is graded.
