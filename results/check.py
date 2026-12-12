"""Recompute the published speedups from the four per-scenario medians."""

import hashlib
import json
import math
import statistics
import tomllib
from pathlib import Path

results = Path(__file__).resolve().parent
root = results.parent
case = root / "inkling-sm120"
baseline = json.loads((results / "baseline.json").read_text())
spec = tomllib.loads((case / "case.toml").read_text())


def check_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


check_hash(case / "case.toml", baseline["case_sha256"])
check_hash(root / "loop.md", baseline["brief_sha256"])
check_hash(case / "quick.toml", baseline["quick_sha256"])
check_hash(root / "Dockerfile", baseline["dockerfile_sha256"])
check_hash(root / "src/kern_bench/mtp.py", baseline["mtp_sha256"])

for agent in ("codex", "agy", "kimi"):
    run = json.loads((results / f"{agent}.json").read_text())
    check_hash(results / f"{agent}.patch", run["patch_sha256"])
    if run["status"] == "invalid":
        print(f"{agent}  invalid  {run['reason']}")
        continue
    if run["status"] != "pass" or not 0 <= run["mean_kl"] <= spec["correctness"]["standard_mean_kl_max"]:
        raise ValueError(f"Unexpected grading result for {agent}")
    rows = run["scenarios"].values()
    calls = sum(r["weight"] for r in rows)
    if len(rows) != spec["bench"]["expected_scenarios"] or calls != spec["bench"]["expected_calls"]:
        raise ValueError(f"Incomplete workload for {agent}")
    weighted = [[r["weight"] * t for t in r["p50_us"]] for r in rows]
    a1, b1, b2, a2 = map(sum, zip(*weighted, strict=True))
    speedup = statistics.median([a1, a2]) / statistics.median([b1, b2])
    if not math.isclose(speedup, run["speedup"], rel_tol=1e-12):
        raise ValueError(f"Speedup mismatch for {agent}")
    print(f"{agent}  {speedup:.6f}x")
