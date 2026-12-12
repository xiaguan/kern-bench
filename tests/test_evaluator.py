"""Offline integration checks using the real artifacts produced by prepare."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from kern_bench import BASE, BUNDLE, InvalidSubmission, apply_patch, read_cost


class EvaluatorTest(unittest.TestCase):
    def test_patch_cannot_edit_scoring_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            patch = root / "change.diff"
            patch.touch()
            checkout = root / "checkout"
            apply_patch(checkout, patch)
            workload = checkout / "workload.toml"
            workload.write_text(workload.read_text().replace("samples = 16", "samples = 1"))
            patch.write_bytes(subprocess.check_output(["git", "diff"], cwd=checkout))
            with self.assertRaisesRegex(InvalidSubmission, "Forbidden patch path"):
                apply_patch(root / "candidate", patch)

    def test_incomplete_measurement_cannot_win(self):
        report = BASE / "state/main/bench.json"
        bundle = BASE / BUNDLE
        data = json.loads(report.read_bytes())
        self.assertEqual(read_cost(report, bundle), data["cost"]["total_us"])
        data["scenarios"].pop()
        with tempfile.TemporaryDirectory() as tmp:
            incomplete = Path(tmp) / "missing.json"
            incomplete.write_text(json.dumps(data))
            with self.assertRaisesRegex(RuntimeError, "Invalid sweep"):
                read_cost(incomplete, bundle)
