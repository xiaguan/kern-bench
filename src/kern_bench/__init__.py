"""Single-GPU Inkling trial preparation and independent grading."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess as sp
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "inkling-sm120"
CFG = tomllib.loads((CASE / "case.toml").read_text())
ENV = CFG["environment"]
BENCH = CFG["bench"]
CHECK = CFG["correctness"]
LOCAL = ROOT / ".local"
BASE = LOCAL / "base"
READY = LOCAL / "prepared.json"
SOURCE = ROOT.parent / CFG["source"]
WEIGHTS = Path(os.environ.get("KERN_BENCH_WEIGHTS", ROOT.parent / "weights/Inkling-2-Mini")).resolve()
REFS = Path(os.environ.get("KERN_BENCH_REFS", ROOT.parent / "baselines/inkling-2-mini")).resolve()
BIN = Path(os.environ.get("KERN_BENCH_BIN", ROOT.parent / "kern/target/release"))
BUNDLE = Path("out/inkling-2-mini")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def output(*command, cwd=None):
    return sp.check_output(command, cwd=cwd, text=True).strip()


class InvalidSubmission(RuntimeError):
    pass


def logged(command, log, *, invalid=False, **kwargs):
    print(log.relative_to(LOCAL), file=sys.stderr, flush=True)
    with log.open("w") as stream:
        result = sp.run(command, check=False, stdout=stream, stderr=sp.STDOUT, **kwargs)
    if result.returncode:
        error = InvalidSubmission if invalid and result.returncode == 1 else RuntimeError
        raise error(f"{log} (exit {result.returncode})\n{log.read_text(errors='replace')[-1600:]}")


def export(repo, revision, dest, *paths):
    dest.mkdir(parents=True, exist_ok=True)
    with sp.Popen(["git", "archive", revision, *paths], cwd=repo, stdout=sp.PIPE) as archive:
        sp.run(["tar", "-xC", dest], stdin=archive.stdout, check=True)
        require(archive.wait() == 0, f"Could not export {revision}")


def snapshot(tree):
    export(
        SOURCE,
        CFG["commit"],
        tree,
        "source",
        "scripts",
        "tests",
        "loop",
        "results/kv-scales.json",
        "kernels.toml",
        "precision.toml",
        "workload.toml",
        "pyproject.toml",
        "uv.lock",
        ".gitignore",
    )
    for name, sha in (
        ("uv.lock", ENV["uv_lock_sha256"]),
        ("results/kv-scales.json", ENV["kv_scales_sha256"]),
        ("workload.toml", BENCH["workload_sha256"]),
    ):
        require(digest(tree / name) == sha, f"Unexpected {name}")
    fi = Path("third_party/flashinfer")
    cutlass = "3rdparty/cutlass"
    upstream = tree / fi
    sp.run(["git", "init", "-q", upstream], check=True)
    sp.run(["git", "fetch", "-q", "--depth=1", str(SOURCE / fi), ENV["flashinfer"]], cwd=upstream, check=True)
    sp.run(["git", "checkout", "-q", "--detach", "FETCH_HEAD"], cwd=upstream, check=True)
    (upstream / ".git/FETCH_HEAD").unlink()
    revision = output("git", "rev-parse", ENV["flashinfer"] + ":" + cutlass, cwd=SOURCE / fi)
    export(SOURCE / fi / cutlass, revision, tree / fi / cutlass, "include", "LICENSE.txt")
    shutil.copy(CASE / CFG["brief"], tree / "loop.md")
    shutil.copy(CASE / BENCH["quick"], tree / "quick.toml")
    sp.run(["git", "init", "-q", "-b", "main"], cwd=tree, check=True)
    (tree / ".git/info/exclude").write_text("third_party/\n")
    sp.run(["git", "add", "."], cwd=tree, check=True)
    sp.run(
        [
            "git",
            "-c",
            "user.name=kern-bench",
            "-c",
            "user.email=bench@example.invalid",
            "commit",
            "-qs",
            "-m",
            "Prepare isolated trial snapshot",
        ],
        cwd=tree,
        check=True,
    )


def container(image, mounts, *args, gpu=False):
    command = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--read-only",
        "--tmpfs",
        "/tmp:exec,mode=1777",
        "--shm-size=1g",
    ]
    if gpu:
        command += ["--gpus", "device=0"]
    for src, dest in [(WEIGHTS, "/weights/Inkling-2-Mini:ro"), *mounts]:
        command += ["-v", f"{src}:{dest}"]
    return [*command, image, *args]


def build(image, tree, log):
    mounts = [(tree, "/work")]
    if tree != BASE:
        mounts.append((BASE / "third_party", "/work/third_party:ro"))
    logged(container(image, mounts, "timeout", "1200", "loop/make", "--all"), log, invalid=tree != BASE)


def gpu_status():
    apps = output("nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader")
    require(not apps, f"GPU 0 busy (PIDs {apps})")
    status = output(
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=name,driver_version,power.limit",
        "--format=csv,noheader,nounits",
    )
    require(status == f"{ENV['gpu']}, {ENV['driver']}, {ENV['power_limit_w']:.2f}", f"GPU mismatch: {status}")
    return status


def target(bundle):
    for item in (bundle / "model.json", bundle / "kernels"):
        if item.resolve(strict=True) != item or any(p.is_symlink() for p in item.rglob("*")):
            raise InvalidSubmission(f"Unexpected symlink: {item.name}")
    return [
        (bundle / "model.json", "/model.json:ro"),
        (bundle / "kernels", "/kernels:ro"),
        (BASE / BUNDLE / "weights_inkling_1m", "/inkling:ro"),
    ]


MODEL = ["--manifest", "/model.json", "--kernels", "/kernels", "--weights", "/inkling"]


def measure(image, bundle, report):
    gpu_status()
    report.parent.mkdir(parents=True, exist_ok=True)
    workload = BASE / "workload.toml"
    require(digest(workload) == BENCH["workload_sha256"], "Workload changed")
    mounts = [*target(bundle), (workload, "/workload.toml:ro"), (report.parent, "/results")]
    logged(
        container(
            image,
            mounts,
            "kern",
            "bench",
            *MODEL,
            "--tokenizer",
            "/inkling/tokenizer.json",
            "--workload",
            "/workload.toml",
            "--out",
            f"/results/{report.name}",
            gpu=True,
        ),
        report.with_suffix(".log"),
    )
    return read_cost(report, bundle)


def read_cost(report, bundle):
    data = json.loads(report.read_bytes())
    spec = tomllib.loads((BASE / "workload.toml").read_text())
    plan = data["workload"]
    require(
        data["manifest_sha256"] == digest(bundle / "model.json")
        and data["runner_sha256"] == ENV["kern_sha256"],
        "Wrong binary or model",
    )
    require(
        not plan["dropped"]
        and data["cost"]["dropped_calls"] == 0
        and data["cost"]["calls"] == BENCH["expected_calls"],
        "Incomplete workload",
    )
    require(
        plan["samples"] == spec["samples"]
        and plan["seed"] == spec["seed"]
        and len(data["scenarios"]) == BENCH["expected_scenarios"],
        "Invalid sweep",
    )
    total = 0
    for s, result, shape in zip(spec["sweep"], data["scenarios"], plan["scenarios"], strict=True):
        groups, context = s["groups"][0], s["context"][0]
        program, field, label = ("prefill", "chunk", "c") if "chunk" in s else ("round", "rows", "r")
        rows = s[field][0]
        expected = {
            "id": f"{program}-g{groups}-{label}{rows}-kv{context}",
            "groups": groups,
            "context": [context] * groups,
            "rows": rows,
            "chunk": field == "chunk",
            "weight": s["weight"],
            "program": program,
        }
        require(
            result["scenario"] == shape == expected
            and result["program"] == program
            and len(result["graph"]["samples_us"]) == spec["samples"],
            f"Invalid scenario {shape}",
        )
        total += s["weight"] * result["graph"]["stats"]["p50"]
    cost = data["cost"]["total_us"]
    require(cost > 0 and abs(total - cost) < 0.01, "Invalid cost")
    return cost


def inputs():
    for name in ("smoke", "standard"):
        require(digest(REFS / CHECK[name]) == CHECK[name + "_sha256"], f"Wrong {name} reference")
    weights = CASE / "weights.sha256"
    require(digest(weights) == ENV["weights_sha256"], "Wrong weight inventory")
    files = {line.split("  ./")[1] for line in weights.read_text().splitlines()}
    actual = {
        str(p.relative_to(WEIGHTS))
        for p in WEIGHTS.rglob("*")
        if p.is_file() and not str(p.relative_to(WEIGHTS)).startswith(".")
    }
    require(actual == files, "Weight snapshot contents changed")
    logged(["sha256sum", "--check", weights], LOCAL / "weights.log", cwd=WEIGHTS)


def build_image():
    require(
        output("docker", "image", "inspect", "kern-dev:latest", "--format={{.Id}}") == ENV["base_image_id"],
        "Unexpected kern-dev base image",
    )
    context = LOCAL / "image"
    context.mkdir(exist_ok=True)
    for name in ("kern", "kern-serve"):
        binary = BIN / name
        require(digest(binary) == ENV[name.replace("-", "_") + "_sha256"], f"Wrong {name} binary")
        shutil.copy2(binary, context / name)
    env = LOCAL / "env"
    export(SOURCE, CFG["commit"], env, "uv.lock", "pyproject.toml")
    require(digest(env / "uv.lock") == ENV["uv_lock_sha256"], "Wrong lockfile")
    logged(
        ["uv", "sync", "--locked", "--python", "/usr/bin/python" + ENV["python"]],
        LOCAL / "sync.log",
        cwd=env,
        env={k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")},
    )
    image_id = LOCAL / "image.id"
    logged(
        [
            "docker",
            "build",
            "--network=none",
            "--build-context",
            "cuda=/usr/local/cuda-13.5",
            "--build-context",
            f"pyenv={env}/.venv",
            "--iidfile",
            image_id,
            "-f",
            ROOT / "Dockerfile",
            context,
        ],
        LOCAL / "docker.log",
    )
    image = image_id.read_text().strip()
    sp.run(["docker", "tag", image, f"kern-bench:{image[7:19]}"], check=True)
    return image


def verify(image, bundle, run):
    gpu_status()
    mounts = target(bundle)
    candidate = run != LOCAL
    logged(container(image, mounts, "kern", "verify", "/model.json"), run / "verify.log", invalid=candidate)
    logged(
        container(
            image,
            [*mounts, (BASE / "tests", "/work/tests:ro"), (Path(__file__).with_name("mtp.py"), "/mtp.py:ro")],
            "/opt/venv/bin/python",
            "/mtp.py",
            *CHECK["mtp_tests"],
            gpu=True,
        ),
        run / "mtp.log",
        invalid=candidate,
    )
    log = run / "standard.log"
    logged(
        container(
            image,
            [*mounts, (REFS / CHECK["standard"], "/standard.parquet:ro")],
            "kern",
            "test",
            "e2e-logits",
            *MODEL,
            "--reference",
            "/standard.parquet",
            "--kl",
            str(CHECK["standard_mean_kl_max"]),
            gpu=True,
        ),
        log,
        invalid=candidate,
    )
    match = re.search(r"PASS\s+mean KL (\S+) .* over (\d+) scored positions", log.read_text())
    require(match and int(match[2]) == CHECK["standard_positions"], "Incomplete standard replay")
    return float(match[1])


def apply_patch(tree, patch):
    sp.run(["git", "clone", "-q", "--no-local", BASE, tree], check=True)
    sp.run(["git", "remote", "remove", "origin"], cwd=tree, check=True)
    if sp.run(["git", "apply", "--allow-empty", "--index", patch], cwd=tree, check=False).returncode:
        raise InvalidSubmission("Patch does not apply to the prepared source")
    paths = sp.check_output(["git", "diff", "--cached", "--no-renames", "--name-only", "-z"], cwd=tree)
    for path in paths.decode().split("\0")[:-1]:
        if not (path == "kernels.toml" or path.startswith(("source/", "scripts/"))):
            raise InvalidSubmission(f"Forbidden patch path: {path}")
        if (tree / path).is_symlink():
            raise InvalidSubmission(f"Symlink in patch: {path}")
    # Triton records source mtimes in cubin line tables. Match git archive's commit time.
    stamp = (BASE / "workload.toml").stat().st_mtime_ns
    for folder in ("source", "scripts"):
        for file in (tree / folder).rglob("*"):
            if file.is_file():
                os.utime(file, ns=(stamp, stamp))
    (tree / "third_party").mkdir()


def identity():
    return {
        "case": CFG["id"],
        "commit": CFG["commit"],
        "case_sha256": digest(CASE / "case.toml"),
        "brief_sha256": digest(CASE / CFG["brief"]),
        "quick_sha256": digest(CASE / BENCH["quick"]),
        "dockerfile_sha256": digest(ROOT / "Dockerfile"),
        "mtp_sha256": digest(Path(__file__).with_name("mtp.py")),
        "image": (LOCAL / "image.id").read_text().strip(),
        "tree": output("git", "rev-parse", "HEAD^{tree}", cwd=BASE),
        "manifest_sha256": digest(BASE / BUNDLE / "model.json"),
        "gpu": gpu_status(),
    }


def calibrate(image):
    base = BASE / BUNDLE
    # Build regenerates the local module hashes in kernels.toml.
    sp.run(["git", "restore", "kernels.toml"], cwd=BASE, check=True)
    info = identity()
    info["mean_kl"] = verify(image, base, LOCAL)
    info["cost_us"] = measure(image, base, BASE / "state/main/bench.json")
    READY.write_text(json.dumps(info, indent=2) + "\n")
    return info


def prepare():
    READY.unlink(missing_ok=True)
    if BASE.exists():
        shutil.rmtree(BASE)
    snapshot(BASE)
    image = build_image()
    build(image, BASE, LOCAL / "build.log")
    return calibrate(image)


def prepared():
    require(READY.is_file(), "Run prepare first")
    info = json.loads(READY.read_text())
    require(identity().items() <= info.items(), "Prepared inputs changed. Run prepare --rebuild")
    require(not output("git", "status", "--porcelain", cwd=BASE), "Prepared source changed")
    require(
        output("docker", "image", "inspect", info["image"], "--format={{.Id}}") == info["image"],
        "Missing image. Run prepare --rebuild",
    )
    require(
        read_cost(BASE / "state/main/bench.json", BASE / BUNDLE) == info["cost_us"], "Changed baseline report"
    )
    return info


def evaluate(patch, *, run=None):
    info = prepared()
    image = info["image"]
    if run is None:
        runs = LOCAL / "runs"
        runs.mkdir(exist_ok=True)
        run = Path(tempfile.mkdtemp(dir=runs))
    else:
        run.mkdir()
    print(f"Score: {run / 'score.json'}", file=sys.stderr, flush=True)
    patch = Path(shutil.copyfile(patch, run / "candidate.diff"))
    score = {"baseline": info, "patch_sha256": digest(patch), "status": "error"}
    try:
        tree = run / "source"
        apply_patch(tree, patch)
        build(image, tree, run / "build.log")
        candidate = tree / BUNDLE
        score["mean_kl"] = verify(image, candidate, run)
        score["manifest_sha256"] = digest(candidate / "model.json")
        bundles = {"base": BASE / BUNDLE, "candidate": candidate}
        costs = {"base": [], "candidate": []}
        for i, side in enumerate(BENCH["order"]):
            cost = measure(image, bundles[side], run / f"{i}-{side}.json")
            costs[side].append(cost)
        score.update(
            status="pass",
            costs_us=costs,
            speedup=statistics.median(costs["base"]) / statistics.median(costs["candidate"]),
        )
    except InvalidSubmission as error:
        score.update(status="invalid", reason=str(error).splitlines()[0])
        raise
    except (RuntimeError, OSError, sp.CalledProcessError, ValueError) as error:
        score["reason"] = str(error).splitlines()[0]
        raise
    finally:
        (run / "score.json").write_text(json.dumps(score, indent=2) + "\n")
    return score


def main():
    from .trial import MODELS, run_trial

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Build and calibrate the reference")
    prep.add_argument("--rebuild", action="store_true", help="Replace the generated baseline")
    grade = commands.add_parser("evaluate", help="Rebuild and measure a Git patch")
    grade.add_argument("--patch", type=Path, required=True)
    dry = commands.add_parser("dry-run", help="Run an agent for five minutes without grading")
    trial = commands.add_parser("run", help="Run an agent for one hour and grade its final submission")
    trace = commands.add_parser("trace", help="Summarize a live or finished trial")
    trace.add_argument("directory", type=Path)
    for command in (dry, trial):
        command.add_argument("--agent", choices=MODELS, required=True)
    for command in (prep, grade, dry, trial):
        command.add_argument("case", choices=[CASE.name])
    args = parser.parse_args()
    LOCAL.mkdir(exist_ok=True)
    try:
        if args.command == "trace":
            from .trace import summarize

            print(json.dumps(summarize(args.directory), indent=2))
            return 0
        with (LOCAL / "gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu_status()
            inputs()
            if args.command == "prepare":
                result = prepared() if READY.exists() and not args.rebuild else prepare()
            elif args.command in ("dry-run", "run"):
                result = run_trial(args.agent, dry=args.command == "dry-run")
            else:
                result = evaluate(args.patch.resolve(strict=True))
            print(json.dumps(result, indent=2))
    except InvalidSubmission as error:
        print(error, file=sys.stderr)
        return 1
    except (OSError, RuntimeError, sp.CalledProcessError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
