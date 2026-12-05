"""End-to-end CLI tests: run the real executable path with --demo."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE = REPO_ROOT / "examples" / "fda_rare_disease_excerpt.txt"


def _run(args, stdin_text=None):
    env = dict(os.environ)
    env.pop("XAI_API_KEY", None)  # prove the demo needs no key
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "reg_intel_grok", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=120,
    )


class CliTests(unittest.TestCase):
    def test_version(self):
        result = _run(["--version"])
        self.assertEqual(result.returncode, 0)
        self.assertIn("reg-intel-grok 0.1.0", result.stdout)

    def test_help_without_subcommand(self):
        result = _run([])
        self.assertEqual(result.returncode, 0)
        self.assertIn("analyze", result.stdout)

    def test_demo_json_to_stdout(self):
        result = _run(["analyze", str(SAMPLE), "--demo", "--format", "json"])
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)  # stdout must be clean JSON
        self.assertEqual(payload["meta"]["engine"], "heuristic")
        self.assertGreater(len(payload["requirements"]), 0)
        self.assertEqual(payload["document"]["agency_context"], "FDA")

    def test_demo_without_path_uses_bundled_example(self):
        result = _run(["analyze", "--demo"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("# Regulatory analysis", result.stdout)

    def test_demo_writes_markdown_to_out_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "report.md"
            result = _run(["analyze", str(SAMPLE), "--demo", "--out", str(target), "--quiet"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "")
            text = target.read_text(encoding="utf-8")
            self.assertIn("## 4. Submission-readiness checklist", text)

    def test_out_directory_gets_default_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = _run(["analyze", str(SAMPLE), "--demo", "--format", "json", "--out", tmp, "--quiet"])
            self.assertEqual(result.returncode, 0, result.stderr)
            produced = list(Path(tmp).glob("reg-intel-report.json"))
            self.assertEqual(len(produced), 1)
            json.loads(produced[0].read_text(encoding="utf-8"))

    def test_stdin_input(self):
        result = _run(
            ["analyze", "-", "--demo", "--format", "json"],
            stdin_text="1. Scope\n\nThe sponsor must submit a stability protocol with the application.\n",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["document"]["source"], "<stdin>")

    def test_missing_file_exits_2(self):
        result = _run(["analyze", "does-not-exist.txt", "--demo"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("not found", result.stderr)

    def test_empty_stdin_exits_2(self):
        result = _run(["analyze", "-", "--demo"], stdin_text="")
        self.assertEqual(result.returncode, 2)
        self.assertIn("empty", result.stderr)

    def test_require_model_without_key_exits_2(self):
        result = _run(["analyze", str(SAMPLE), "--require-model"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("XAI_API_KEY", result.stderr)

    def test_agency_choice_is_validated(self):
        result = _run(["analyze", str(SAMPLE), "--demo", "--agency", "XYZ"])
        self.assertEqual(result.returncode, 2)

    def test_ema_agency_changes_output(self):
        result = _run(["analyze", str(SAMPLE), "--demo", "--agency", "EMA", "--format", "json"])
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["document"]["agency_context"], "EMA")
        self.assertIn("EMA", payload["scope"]["agencies"])


class PackagingTests(unittest.TestCase):
    def test_bundled_demo_matches_repo_example(self):
        """The installable copy and the browsable example must not drift."""
        bundled = REPO_ROOT / "src" / "reg_intel_grok" / "data" / "fda_rare_disease_excerpt.txt"
        self.assertTrue(bundled.is_file())
        self.assertEqual(bundled.read_text(encoding="utf-8"), SAMPLE.read_text(encoding="utf-8"))

    def test_default_example_resolves(self):
        from reg_intel_grok.cli import DEFAULT_EXAMPLE

        self.assertTrue(DEFAULT_EXAMPLE.is_file())


if __name__ == "__main__":
    unittest.main()
