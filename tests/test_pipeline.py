"""Offline end-to-end check of the documented data path.

The test builds a tiny synthetic MLVU tree, plans training rounds with
`bifocal prepare`, runs `bifocal collect` with the scripted smoke client, and
validates the run directory. It needs no model, video decoder, or GPU: the model
and adapter are placeholder files, and the scripted client answers every call.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TASKS = ("1_plotQA", "2_needle", "3_ego", "4_count", "5_order",
         "6_anomaly_reco", "7_topic_reasoning")


def bifocal(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run(
        [sys.executable, "-m", "bifocal.cli", *map(str, args)],
        capture_output=True, text=True, env=env)


def write_mlvu(data_root, videos=12):
    """Write the layout `bifocal prepare --data` expects: two questions per video."""
    base = Path(data_root) / "mlvu" / "MLVU"
    (base / "json").mkdir(parents=True)
    rows = {task: [] for task in TASKS}
    for index in range(videos):
        name = "video%d.mp4" % index
        folder = base / "video" / TASKS[index % len(TASKS)]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"placeholder")
        for offset in range(2):
            rows[TASKS[(index + offset) % len(TASKS)]].append({
                "video": name, "duration": 120.0 + index,
                "question": "What color is the sky in scene %d.%d?" % (index, offset),
                "candidates": ["white", "blue", "gray", "red"], "answer": "blue",
            })
    for task, task_rows in rows.items():
        (base / "json" / (task + ".json")).write_text(json.dumps(task_rows))


class PipelineTests(unittest.TestCase):
    def test_prepare_then_scripted_collect_then_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_mlvu(tmp / "benchmarks")
            plan = tmp / "plan"
            result = bifocal("prepare", "--data", tmp / "benchmarks",
                             "--out-dir", plan, "--questions-per-round", 4)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = plan / "manifest-round-1.json"
            self.assertTrue(manifest.is_file())

            model = tmp / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            adapter = tmp / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"placeholder")
            model_sha = bifocal("hash-model", model).stdout.strip()
            adapter_sha = bifocal("hash-adapter", adapter).stdout.strip()
            self.assertEqual(len(model_sha), 64)
            self.assertEqual(len(adapter_sha), 64)

            common = [
                "--model", model,
                "--model-sha256", model_sha, "--adapter", adapter,
                "--adapter-sha256", adapter_sha,
                "--card-list-visible", "--card-local-visible",
                "--card-global-visible", "--cards-per-scope", 2,
                "--force-card-check", "--budget-answer",
            ]
            smoke = [*common, "--manifest", manifest, "--smoke", "--limit-videos", 2,
                     "--scripted-smoke-client", "--diagnostic-only"]
            # The default of six questions per sequence does not fit the
            # two-question groups that `prepare` writes.
            wrong = bifocal("collect", *smoke, "--out", tmp / "wrong",
                            "--run-id", "wrong")
            self.assertEqual(wrong.returncode, 2)
            self.assertIn("different question count", wrong.stderr)

            out = tmp / "collect"
            result = bifocal("collect", *smoke, "--out", out,
                             "--run-id", "smoke", "--questions-per-sequence", 2)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads((out / "RUN.json").read_text())
            self.assertEqual(record["questions_per_sequence"], 2)
            self.assertEqual(record["videos"], 2)
            self.assertEqual(record["question_episodes"], 16)
            self.assertGreater(record["frames"], 0)
            self.assertTrue((out / "question-ledger.jsonl").is_file())

            report = json.loads(bifocal("validate-run", out).stdout)
            self.assertTrue(report["ok"])

            self.check_evaluation(manifest, common, tmp / "eval")

    def check_evaluation(self, training_manifest, common, out):
        from bifocal.cli import main
        from bifocal.memory.artifacts import canonical_sha256
        from bifocal.rl.scripted_client import ScriptedFrames, ScriptedSmokeClient

        source = json.loads(training_manifest.read_text())
        source["test_items"] = source.pop("train_states")
        source["test_sequences"] = source.pop("train_sequences")
        source["training_allowed"] = False
        source.pop("manifest_sha256")
        manifest = out.with_suffix(".json")
        args = ["evaluate", *map(str, common), "--manifest", str(manifest),
                "--out", str(out), "--run-id", "eval", "--evaluation-split", "test",
                "--questions-per-sequence", "0"]

        # The scripted client has no PPO replay data. Completed evaluations
        # still keep their memory and ledger rows across the video sequence.
        source["manifest_sha256"] = canonical_sha256(source)
        manifest.write_text(json.dumps(source))
        with (mock.patch("bifocal.rl.collect_sequence._make_client",
                         return_value=ScriptedSmokeClient()),
              mock.patch("bifocal.harness.frames.Frames",
                         side_effect=lambda path, cache: ScriptedFrames(path)),
              mock.patch("builtins.print")):
            self.assertEqual(main(args), 0)
        rows = [json.loads(line) for line in (out / "question-ledger.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["clean"] for row in rows), rows)

    def test_prepare_rejects_the_mlvu_subfolder_as_data_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_mlvu(tmp / "benchmarks")
            result = bifocal("prepare", "--data", tmp / "benchmarks" / "mlvu",
                             "--out-dir", tmp / "plan",
                             "--questions-per-round", 4)
            self.assertEqual(result.returncode, 2)
            self.assertIn("video directory is missing", result.stderr)


if __name__ == "__main__":
    unittest.main()
