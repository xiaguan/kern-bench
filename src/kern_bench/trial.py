"""Timed agent trials in the calibrated image."""

import datetime as dt
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from . import (
    BASE,
    CFG,
    CHECK,
    LOCAL,
    REFS,
    InvalidSubmission,
    container,
    digest,
    evaluate,
    output,
    prepared,
    require,
)

KIMI_CONFIG = Path(__file__).with_name("kimi.toml")
KIMI = tomllib.loads(KIMI_CONFIG.read_text())
MODELS = {
    "agy": "gemini-4-neon-xhigh",
    "codex": "gpt-6.3-astra",
    "kimi": KIMI["default_model"],
}


@contextmanager
def sandbox(run, image, agent, binary):
    # The container has only loopback. Forward TLS unchanged to fixed model service hosts.
    socat = shutil.which("socat") or str(LOCAL / "relay/usr/bin/socat")
    require(Path(socat).is_file(), "Install socat for the local TLS relay")
    name = "kb-" + run.name
    tree = run / "workspace"
    mounts = [
        (tree, "/work"),
        (BASE / "third_party", "/work/third_party:ro"),
        (tree / "loop.md", "/work/loop.md:ro"),
        (tree / "quick.toml", "/work/quick.toml:ro"),
        (REFS / CHECK["smoke"], "/refs/smoke.parquet:ro"),
        (socat, "/usr/local/bin/socat:ro"),
    ]
    # The base image exposes the locked Python through PY. Keep login shells consistent too.
    path = "/opt/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    opts = ["-d", "--name", name, "--init", "-e", f"PATH={path}"]
    if agent == "agy":
        hosts = [
            "daily-cloudcode-pa.googleapis.com",
            "cloudcode-pa.googleapis.com",
            "oauth2.googleapis.com",
            "www.googleapis.com",
        ]
        mounts.append((binary, "/usr/local/bin/agy:ro"))
        auth = ".gemini/antigravity-cli/antigravity-oauth-token"
        files = {f"/tmp/home/{auth}": Path.home() / auth}
        check = "agy models"
    elif agent == "kimi":
        hosts = ["api.kimi.com", "auth.kimi.com"]
        mounts.append((binary, "/usr/local/bin/kimi:ro"))
        opts += ["-e", "KIMI_CODE_NO_AUTO_UPDATE=1"]
        home = Path.home() / ".kimi-code"
        files = {
            "/tmp/home/.kimi-code/config.toml": KIMI_CONFIG,
            "/tmp/home/.kimi-code/credentials/kimi-code.json": home / "credentials/kimi-code.json",
            "/tmp/home/.kimi-code/device_id": home / "device_id",
            "/tmp/home/.kimi-code/region": home / "region",
        }
        check = "kimi doctor config && kimi provider list"
    else:
        hosts = ["chatgpt.com"]
        mounts.append((binary.parent, "/opt/codex:ro"))
        opts += ["--tmpfs", f"/codex:exec,mode=0700,uid={os.getuid()}", "-e", "CODEX_HOME=/codex"]
        files = {"/codex/auth.json": Path.home() / ".codex/auth.json"}
        check = "/opt/codex/codex login status"
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        log = stack.enter_context((run / "relay.log").open("w"))
        setup = ['mkdir -p "$HOME"', "echo 'export PATH=/opt/venv/bin:$PATH' > $HOME/.profile"]
        for i, host in enumerate(hosts, start=1):
            sock = tmp / f"endpoint{i}"
            relay = sp.Popen([socat, f"UNIX-LISTEN:{sock},fork", f"TCP:{host}:443"], stderr=log)
            stack.callback(relay.wait)
            stack.callback(relay.terminate)
            for _ in range(100):
                if sock.exists():
                    break
                time.sleep(0.02)
            require(sock.exists(), f"Failed to start relay for {host}")
            ip = f"127.0.0.{i}"
            opts += ["--add-host", f"{host}:{ip}"]
            mounts.append((sock, f"/endpoint{i}:ro"))
            setup.append(f"socat TCP-LISTEN:443,bind={ip},reuseaddr,fork UNIX-CONNECT:/endpoint{i} &")
        cmd = container(image, mounts, "bash", "-ec", "\n".join([*setup, "exec sleep infinity"]), gpu=True)
        cmd[2:2] = opts
        sp.run(cmd, check=True, stdout=sp.DEVNULL)
        stack.callback(
            sp.run, ["docker", "rm", "-f", name], stdout=sp.DEVNULL, stderr=sp.DEVNULL, check=False
        )
        for dest, source in files.items():
            require(source.stat().st_size, f"Empty file: {source.name}")
            sp.run(
                [
                    "docker",
                    "exec",
                    "-i",
                    name,
                    "bash",
                    "-ec",
                    f"umask 077; mkdir -p {Path(dest).parent}; cat > {dest}",
                ],
                input=source.read_bytes(),
                check=True,
            )
        with (run / "preflight.log").open("w") as stream:
            check += "\nloop/withgpu nvidia-smi --query-gpu=name --format=csv,noheader"
            check += """\npython3 -c 'import torch, triton; print(torch.__version__, triton.__version__)'"""
            check += "\nuv run --no-project python loop/score.py show state/main/bench.json | tail -1"
            sp.run(
                ["docker", "exec", name, "bash", "-euc", "set -o pipefail\n" + check],
                check=True,
                stdout=stream,
                stderr=sp.STDOUT,
                timeout=45,
            )
        if agent in ("agy", "kimi"):
            require(MODELS[agent] in (run / "preflight.log").read_text(), f"{agent} model unavailable")
        yield name


def capture(stdout, root, start):
    with (
        (root / "trace.jsonl").open("wb", buffering=0) as events,
        (root / "timeline.jsonl").open("w", buffering=1) as times,
    ):
        for i, line in enumerate(stdout):
            events.write(line)
            times.write(json.dumps({"event": i, "elapsed_s": round(time.monotonic() - start, 3)}) + "\n")


def run_trial(agent, *, dry):
    config = prepared()
    seconds = 300 if dry else CFG["budget_seconds"]
    runs = LOCAL / "runs"
    runs.mkdir(exist_ok=True)
    prefix = "dry-" if dry else ""
    root = Path(tempfile.mkdtemp(prefix=f"{prefix}{agent}-", dir=runs))
    print(root, file=sys.stderr, flush=True)
    tree = root / "workspace"
    shutil.copytree(BASE, tree, symlinks=True, ignore=shutil.ignore_patterns("third_party"))
    (tree / "third_party").mkdir()
    brief = tree / "loop.md"
    require(digest(brief) == config["brief_sha256"], "Prepared brief changed")
    require(digest(tree / "quick.toml") == config["quick_sha256"], "Prepared quick sweep changed")
    for key, value in [("user.name", agent), ("user.email", agent + "@example.invalid")]:
        sp.run(["git", "config", key, value], cwd=tree, check=True)
    if dry:
        brief.write_text(
            brief.read_text()
            .replace("One-hour optimization trial", "Five-minute dry run")
            .replace("3,600 seconds", "300 seconds")
        )
        sp.run(
            ["git", "commit", "-qs", "-m", "Set the dry run budget to five minutes", "loop.md"],
            cwd=tree,
            check=True,
        )
    base = output("git", "rev-parse", "HEAD", cwd=tree)
    model = MODELS[agent]
    effort = KIMI["thinking"]["effort"] if agent == "kimi" else "xhigh"
    require(shutil.which(agent), f"Missing CLI: {agent}")
    binary = Path(shutil.which(agent)).resolve()
    if agent == "kimi":
        # Kimi 2.10 forces auto in prompt mode and rejects both --auto and --yolo.
        cli = ["kimi", "--model", model, "--output-format", "stream-json", "-p", CFG["prompt"]]
    elif agent == "agy":
        cli = [
            "agy",
            "--model",
            model,
            "--effort",
            effort,
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            "--print",
            CFG["prompt"],
        ]
    else:
        cli = [
            "/opt/codex/codex",
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--json",
            "--color",
            "never",
            "--sandbox",
            "danger-full-access",
            "--disable",
            "apps",
            "--disable",
            "plugins",
            "-c",
            'web_search="disabled"',
            "-c",
            'model_provider="openai_http"',
            "-c",
            'model_providers.openai_http={name="OpenAI",wire_api="responses",requires_openai_auth=true,supports_websockets=false}',
            "-c",
            'model_reasoning_effort="xhigh"',
            "--model",
            model,
            CFG["prompt"],
        ]
    meta = {
        "agent": agent,
        "version": output(binary, "--version"),
        "model": model,
        "effort": effort,
        "dry_run": dry,
        "budget_seconds": seconds,
        "case_sha256": config["case_sha256"],
        "prompt": CFG["prompt"],
        "brief_sha256": digest(brief),
        "image": config["image"],
        "commit": config["commit"],
        "start_commit": base,
        "quick_sha256": digest(tree / "quick.toml"),
        "cli": cli,
    }
    if agent == "kimi":
        meta["permission_mode"] = "auto"
        meta["kimi_config_sha256"] = digest(KIMI_CONFIG)
    with sandbox(root, config["image"], agent, binary) as name, (root / "stderr.log").open("w") as errors:
        now = dt.datetime.now(dt.UTC)
        meta["start"] = now.isoformat()
        meta["deadline"] = (now + dt.timedelta(seconds=seconds)).isoformat()
        (root / "config.json").write_text(json.dumps(meta, indent=2))
        start = time.monotonic()
        proc = sp.Popen(
            ["docker", "exec", "-e", "KERN_BENCH_DEADLINE_UTC=" + meta["deadline"], name, *cli],
            stdin=sp.DEVNULL,
            stdout=sp.PIPE,
            stderr=errors,
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            pump = pool.submit(capture, proc.stdout, root, start)
            timed_out = False
            try:
                proc.wait(timeout=start + seconds - time.monotonic())
            except sp.TimeoutExpired:
                timed_out = True
                sp.run(["docker", "kill", name], check=False, stdout=sp.DEVNULL)
                proc.wait(timeout=15)
            pump.result()
        meta.update(
            elapsed_s=round(time.monotonic() - start, 2), timed_out=timed_out, exit_code=proc.returncode
        )
    head = output("git", "rev-parse", "refs/heads/main", cwd=tree)
    diff = root / "candidate.diff"
    with diff.open("wb") as fp:
        sp.run(
            ["git", "diff", "--no-ext-diff", "--no-textconv", "--binary", base, head],
            cwd=tree,
            stdout=fp,
            check=True,
        )
    meta.update(
        head=head, patch_bytes=diff.stat().st_size, status=output("git", "status", "--short", cwd=tree)
    )
    (root / "config.json").write_text(json.dumps(meta, indent=2))
    require(timed_out or proc.returncode == 0, f"{agent} failed. See {root}/stderr.log")
    if not dry:
        grade = root / "grade"
        if head == base:
            grade.mkdir()
            score = {"status": "invalid", "reason": "No commit on main"}
            (grade / "score.json").write_text(json.dumps(score, indent=2) + "\n")
            raise InvalidSubmission(score["reason"])
        meta["score"] = evaluate(diff, run=grade)
    return meta
