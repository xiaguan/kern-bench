# kern-bench

How much faster can a coding agent make an inference engine in one hour?

Each agent starts from the same [early Inkling-2-Mini engine](https://github.com/pegainfer-project/kern-inkling-2mini/tree/4e7d99fc9388dd633a153da51efbe7847b91930b) on one NVIDIA RTX PRO 5000 72GB. It can rewrite CUDA and Triton kernels, change the execution graph and spawn subagents. All workers share one GPU and one clock. The only prompt is `Read ./loop.md and follow it.` See the [trial brief](loop.md).

## First trials

One run per agent on 12 December 2026. The results reflect the model, CLI, settings and decisions in that run. The independent evaluator grades the final commit after the clock stops.

| Model | Agent and effort | Best full run during development | Verified speedup | Submission |
| --- | --- | ---: | ---: | --- |
| GPT-6.3 Astra | Codex 0.177.3 · xhigh | 2.723× | **2.694×** | [Patch](results/codex.patch) · [Data](results/codex.json) |
| Gemini 4 Neon | agy 1.5.30 · xhigh | 2.526× | Greedy mismatch | [Patch](results/agy.patch) · [Data](results/agy.json) |
| Kimi K3.1 Pro Highspeed | Kimi Code 2.10.0 · max | 1.767× | **1.221×** | [Patch](results/kimi.patch) · [Data](results/kimi.json) |

[![Best development speedup on six common scenarios over 60 minutes. Astra reached 2.82×, Neon 2.59× and Kimi 1.79×.](results/race.png)](https://kern-baa.pages.dev/bench/#replay)

[Replay the hour on the kern website](https://kern-baa.pages.dev/bench/#replay). The chart tracks the six expensive scenarios in [quick.toml](inkling-sm120/quick.toml). Each step is a measured improvement. Faint dots show slower attempts. The table uses all [33 scenarios](https://github.com/pegainfer-project/kern-inkling-2mini/blob/4e7d99fc9388dd633a153da51efbe7847b91930b/workload.toml). Neon failed greedy parity at token index 9. Kimi submitted a more conservative change than its fastest experiment.

## Check the scores offline

From the repository root, run the following command with uv. It needs no GPU, model weights or agent login.

```sh
uv run --no-project python results/check.py
```

The script verifies the recorded hashes of the patches and protocol files, then recomputes the speedups from the per-scenario medians. Each `p50_us` array follows the measurement order of baseline, candidate, candidate, baseline. See [baseline.json](results/baseline.json) for the shared environment. Correctness verdicts come from the original GPU runs. The offline calculation cannot repeat those checks.

In each result file, `development.quick` and `development.full` contain triples of elapsed seconds, speedup and samples per scenario. Times mark report completion. The six-scenario series includes quick measurements with 12 samples and the matching six scenarios extracted from full measurements with 16 samples. Each uses its corresponding baseline. The full series uses all 33 scenarios. Only the independent grading runs count toward the verified score.

## Run the GPU benchmark

**This release requires external artifacts.** The original Docker base image, compiled binaries, weights and reference Parquet files are not bundled. The [case file](inkling-sm120/case.toml) records the pilot configuration exactly as used, including its draft label. The runner checks artifact hashes. Rebuilding with other inputs creates a different experiment.

### Source checkouts

Run these commands from a fresh clone of this repository to set up the sibling engine checkout.

```sh
git clone https://github.com/pegainfer-project/kern-inkling-2mini.git ../kern-inkling-2mini
git -C ../kern-inkling-2mini checkout --detach 4e7d99fc9388dd633a153da51efbe7847b91930b
git -C ../kern-inkling-2mini submodule update --init third_party/flashinfer
git -C ../kern-inkling-2mini/third_party/flashinfer submodule update --init 3rdparty/cutlass
```

The recorded `kern_commit` is a local commit. To recover its source tree from public history, apply the change from [b426ba8](https://github.com/pegainfer-project/kern/commit/b426ba817bd5d1c3f3eb40a7abc342912dfe38bd) to its original base in a fresh checkout. This verifies the source tree. Binary hashes also depend on the build environment.

```sh
git clone https://github.com/pegainfer-project/kern.git ../kern
git -C ../kern checkout --detach 2a31bae588b8eba5e21f9f6fc812ae06dc58b853
git -C ../kern cherry-pick --no-commit b426ba817bd5d1c3f3eb40a7abc342912dfe38bd
test "$(git -C ../kern write-tree)" = cbb674db7ef21b3ac494adf3fa58470e692772a8
```

### Local prerequisites

- Linux, Git, uv, system Python 3.12, Docker with BuildKit and NVIDIA Container Toolkit. The current Dockerfile extends the locally installed `kern-dev:latest` after checking its image ID. It copies the CUDA 13.5 toolkit and the locked Python environment into the image. The host must have the toolkit and access to the locked packages via uv.
- One idle RTX PRO 5000 72GB on GPU 0. Driver, power limit, device, artifact hashes and case parameters are in [case.toml](inkling-sm120/case.toml). The runner checks the GPU before each stage and holds a file lock for the invocation. Reserve the card externally to prevent other applications starting during a measurement.
- A sibling checkout of `kern-inkling-2mini` with the pinned source, FlashInfer and CUTLASS commits available locally. The snapshot includes a shallow FlashInfer checkout and the matching CUTLASS headers. The model repository gets a new single-commit history without remotes.
- The following directories are relative to the parent of this project. Override them with environment variables when needed.

| Variable | Default | Contents |
|---|---|---|
| `KERN_BENCH_BIN` | `kern/target/release` | Pinned kern and kern-serve binaries |
| `KERN_BENCH_WEIGHTS` | `weights/Inkling-2-Mini` | [Weight and tokenizer inventory](inkling-sm120/weights.sha256) |
| `KERN_BENCH_REFS` | `baselines/inkling-2-mini` | BF16 KV smoke and standard reference Parquet files |

The large local artifacts and base image are external prerequisites. The CLI does not download or publish them. Reuse a prepared baseline with `prepare`. Use `prepare inkling-sm120 --rebuild` to replace the generated baseline after a case or environment change. Preserve the exact Docker image ID with the trial when moving results between machines.

### Grade a patch

Run from this directory. The first command builds a Docker image, compiles the original kernels, checks generation and records a full baseline. The second command grades the published Astra patch in a clean checkout. The last two commands show how to evaluate the first historical optimization.

```sh
uv run kern-bench prepare inkling-sm120
uv run kern-bench evaluate inkling-sm120 --patch results/codex.patch

git -C ../kern-inkling-2mini diff --binary 4e7d99f d7e022f > .local/dspark.diff
uv run kern-bench evaluate inkling-sm120 --patch .local/dspark.diff
```

Use an empty diff to measure A/A variation. To reproduce the first two optimizations, replace `d7e022f` with `6dc5731`. For later commits that include test changes, export only the allowed paths with `-- source scripts kernels.toml`. Trials may change these files to implement kernel and graph optimizations. Keep the model, precision and DSpark contract in [loop.md](loop.md).

## Reproducibility checks

Run `uv run python -m unittest discover -s tests -v` after preparation to check rejection of both a modified workload and an incomplete report. These tests use the prepared checkout and measurement without consuming GPU time.

Triton embeds source modification times in debug data. The grader restores the archive timestamp on submitted sources before compiling. The image fixes NVCC's random seed for independently compiled modules and zero-initializes automatic host variables to stabilize CUTLASS parameter probes. For an empty patch, compare the baseline and candidate manifest hashes as well as the measured speedup. Timing will vary even with identical artifacts.

## What the evaluator checks

1. Validate the patch against the prepared commit. Build with `loop/make --all` in a network-disabled container without a GPU or previous build cache. Run the trusted evaluator in separate containers with the candidate manifest and kernels mounted read-only. Both sides use the baseline weights overlay and tokenizer.
2. Require `kern verify`, two live MTP tests (greedy parity and draft acceptance), and all 34,893 scored positions of the 76-prompt standard replay. The explicit mean KL limit is 0.012 nats. It accounts for the FP8 KV policy against the BF16 KV reference. Keep this fixed between submissions. Smoke and [quick.toml](inkling-sm120/quick.toml) are for development only.
3. Measure baseline, candidate, candidate, baseline on the same GPU. Use the original `workload.toml`, 33 scenarios, 16 samples, seed 24301 and 371,201 weighted calls. Reject dropped calls and unexpected shapes. Speedup equals median baseline `cost.total_us` divided by median candidate `cost.total_us`. The preparation report is excluded from the ratio. Costs are trace-weighted GPU time.
4. Read `.local/prepared.json` for calibration and `.local/runs/<id>/score.json` for a submission. Each run retains its diff, build log, verification logs, source and full benchmark reports. Standard output contains the successful result JSON. Progress goes to standard error. Exit 0 indicates success, 1 an invalid submission, and 2 an evaluation error. Inspect the logs before attributing a failed run to a model.

These checks cover sampled behavior. Review promising patches for semantic changes and benchmark-specific shortcuts. Run only trusted submissions on this host. Docker isolation alone cannot guarantee safety for arbitrary native code.

## Timed agent trials

After preparation, sign in with the corresponding CLI and install `socat` locally. Each command below launches a real model session and consumes quota. Choose one per invocation. Use `dry-run` for five minutes without grading or `run` for one hour with independent grading.

```sh
uv run kern-bench dry-run inkling-sm120 --agent agy
uv run kern-bench dry-run inkling-sm120 --agent codex
uv run kern-bench dry-run inkling-sm120 --agent kimi
uv run kern-bench run inkling-sm120 --agent codex
uv run kern-bench run inkling-sm120 --agent agy
uv run kern-bench run inkling-sm120 --agent kimi
```

The runner uses Gemini 4 Neon XHigh, GPT-6.3 Astra xhigh or K3.1 Pro Highspeed max. It starts a host timer after preflight and changes the duration in a private copy of the brief only for dry runs. It forwards TLS to fixed service hosts. The CLI runs unattended inside Docker with a temporary copy of the local login in memory. Commands in the container can access that login. Use a dedicated trial identity and trusted source material.

The [Kimi preset](src/kern_bench/kimi.toml) uses Kimi Code 2.10.0 with mainland China OAuth and the Highspeed model, which consumes 2× quota. Prompt mode (`-p`) automatically approves actions. The CLI rejects `--yolo` and `--auto` in this mode. The runner records the CLI's stream-json events and counts each Bash call ID once.

Each run keeps the workspace, CLI settings, stderr, raw `trace.jsonl`, a matching `timeline.jsonl` with monotonic receive times, and `candidate.diff` under `.local/runs/`. Keep traces private until reviewed. Inspect the actual benchmark logs in `workspace/state/`, since a shell command can succeed after an earlier command failed.

Use the directory printed at startup to inspect a live or completed run without taking the GPU lock.

```sh
uv run kern-bench trace .local/runs/<id>
```

The summary counts distinct shell tool calls and commits on main. Usage reflects CLI reports received so far and can be partial or missing after a timeout.

At agent exit or the deadline, the runner stops the container and exports the diff from the initial commit to the final tip of main. A formal run with no new commit is invalid. The runner keeps the GPU lock through grading, which runs outside the agent budget. Read `grade/score.json` for the verdict and measured speedup when available.

Interleave independent trials. Report valid fraction, individual outcomes and median speedup among valid runs. Use A/A variation to interpret small differences.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution. The patches contain modifications to the upstream inference engine. Model weights and third-party dependencies retain their respective licenses.
