"""Run the pinned speculative decoding tests inside the offline GPU container."""

import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from xml.etree import ElementTree

tests = sys.argv[1:]
model = ["--manifest", "/model.json", "--weights", "/inkling", "--kernels", "/kernels"]
server = subprocess.Popen(
    [
        "kern-serve",
        *model,
        "--port",
        "8000",
        "--rows",
        "8",
        "--capacity",
        "131072",
        "--chunk",
        "2048",
        "--max-seqs",
        "8",
        "--seq-slots",
        "32",
    ]
)
try:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"kern-serve exited with {server.returncode}")
        try:
            with urlopen("http://127.0.0.1:8000/health", timeout=3):
                break
        except URLError:
            time.sleep(1)
    else:
        raise TimeoutError("kern-serve did not become healthy")

    report = Path("/tmp/mtp.xml")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            *model,
            "--strict-cli",
            "--kern-bin",
            "/usr/local/bin/kern",
            "--junitxml",
            report,
            *(f"tests/e2e/test_tier1_features.py::{name}" for name in tests),
        ],
        check=True,
    )
    suite = ElementTree.parse(report)
    if suite.findall(".//skipped") or [t.get("name") for t in suite.iter("testcase")] != tests:
        raise RuntimeError("Incomplete MTP checks")
finally:
    server.terminate()
    server.wait(timeout=15)
