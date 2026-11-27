"""Wiring check for `bifocal campaign --execute`, with the GPU jobs replaced.

The fake runner writes the files that each phase would produce. The test then checks
the command order, how adapters chain from phase to phase and round to round, the
state file, and `--resume`.
"""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from bifocal.rl import campaign
from bifocal.serving import lanes
from bifocal.serving import vllm
from bifocal.workflows import selection

TASKS = ("1_plotQA", "2_needle", "3_ego", "4_count", "5_order",
         "6_anomaly_reco", "7_topic_reasoning")
VIDEOS = 900


def write_mlvu(data_root, videos=VIDEOS):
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
                "video": name, "duration": 120.0, "question": "q",
                "candidates": ["a", "b"], "answer": "a"})
    for task, task_rows in rows.items():
        (base / "json" / (task + ".json")).write_text(json.dumps(task_rows))


def value(command, flag):
    return command[command.index(flag) + 1]


class FakeRunner:
    """Stands in for `campaign._run` and records every command it receives."""

    def __init__(self):
        self.commands = []
        self.counter = 0
        self.validation_items = []

    def adapter(self, directory):
        self.counter += 1
        os.makedirs(directory, exist_ok=True)
        data = ("adapter-%d" % self.counter).encode()
        Path(directory, "adapter_model.safetensors").write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def __call__(self, command, log_path, cwd):
        self.commands.append(list(command))
        module = command[2]
        if module == "bifocal.rl.collect_sequence":
            out = value(command, "--out")
            os.makedirs(out)
            if value(command, "--mode") == "evaluate":
                self.write_validation(out)
            else:
                Path(out, "RUN.json").write_text(
                    json.dumps({"admitted_sequences": 300}))
        elif module == "bifocal.workflows.prepare":
            Path(value(command, "--out")).write_text(
                json.dumps({"training": {"world_size": 1}}))
        elif module in ("bifocal.rl.train_o", "bifocal.rl.train_reader"):
            if "--dry-run" not in command:
                out = value(command, "--out")
                checkpoint = os.path.join(out, "adapter")
                digest = self.adapter(checkpoint)
                if module.endswith("train_o"):
                    record = {"checkpoints": [{"checkpoint": checkpoint}],
                              "adapter_sha256": digest}
                    name = "ONLINE_O_TRAINING.json"
                else:
                    record = {"checkpoint": checkpoint,
                              "adapter_sha256": digest}
                    name = "ONLINE_READER_TRAINING.json"
                Path(out, name).write_text(json.dumps(record))
        return {"command": command, "returncode": 0, "log": log_path,
                "elapsed_seconds": 0.0}

    def write_validation(self, out):
        correct = not out.endswith("round-1/validation_candidate")
        record = {"mode": "evaluate", "evaluation_split": "dev", "ledger_clean": True,
                  "manifest_sha256": "manifest", "model_sha256": "model", "budget": {},
                  "rollout_seeds": [1], "temperature": 0, "off_menu_probability": 0,
                  "ledger": {"prompt_revision": "revision"}, "memory_protocol": {}}
        Path(out, "RUN.json").write_text(json.dumps(record))
        with (Path(out, "question-ledger.jsonl").open("w") as ledger,
              Path(out, "eval-only.jsonl").open("w") as labels):
            for item in self.validation_items:
                uid = item["uid"]
                ledger.write(json.dumps({"video_id": item["video"], "question_id": uid,
                                         "rollout_index": 0, "row_id": uid,
                                         "terminal_type": "correct" if correct else "wrong"}) + "\n")
                labels.write(json.dumps({"row_id": uid, "gold": item["answer"],
                                         "correct": correct}) + "\n")


class CampaignWiringTests(unittest.TestCase):
    def test_checkpoint_gate_scores_protocol_failure_and_checks_full_coverage(self):
        items = [{"video": "v", "uid": "q", "answer": "B"}]
        run = {"mode": "evaluate", "evaluation_split": "dev", "ledger_clean": True,
               "manifest_sha256": "manifest", "model_sha256": "model",
               "budget": {}, "rollout_seeds": [1], "temperature": 0,
               "off_menu_probability": 0, "memory_protocol": {},
               "ledger": {"prompt_revision": "revision"}}
        with tempfile.TemporaryDirectory() as tmp:
            parent, candidate = Path(tmp) / "parent", Path(tmp) / "candidate"
            for directory, kind in ((parent, "correct"), (candidate, "protocol_failure")):
                directory.mkdir()
                (directory / "RUN.json").write_text(json.dumps(run))
                (directory / "question-ledger.jsonl").write_text(json.dumps({
                    "video_id": "v", "question_id": "q", "rollout_index": 0,
                    "terminal_type": kind, "row_id": "r",
                }) + "\n")
                (directory / "eval-only.jsonl").write_text(json.dumps({
                    "row_id": "r", "gold": "B", "correct": kind == "correct",
                }) + "\n")
            result = selection.decide(parent, candidate, items, 0.02, seed=0)
            self.assertEqual(result["candidate_accuracy"], 0)
            self.assertEqual(result["disposition"], "rolled_back")
            result = selection.decide(parent, parent, items, 0.02, seed=0)
            self.assertEqual(result["disposition"], "accepted")
            (candidate / "question-ledger.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "cover the frozen"):
                selection.decide(parent, candidate, items, 0.02, seed=0)

    def test_rollout_routes_the_frozen_reader_adapter_to_vllm(self):
        config = lanes.load_config(Path(campaign.DEFAULT_ROOT) / "configs/role-lanes.json")
        transport = mock.Mock(return_value={"choices": [{
            "message": {"content": "reply"}, "finish_reason": "stop"}]})
        remote = vllm.RoleClient({
            "role_config": config, "profile": "single",
            "lanes": {"shared": config["lanes"]["shared"]},
            "adapters": {"reader": {"name": "bifocal-reader", "path": "/reader"}},
        }, transport=transport)
        local = mock.Mock()
        adapters = {"turn": "o", "loopread": "reader"}
        client = vllm.RolloutClient(local, remote, train_reader=False)
        client.use_adapter_role("loopread-1", adapters)
        client.chat("prompt", role="loopread-1", request_id="read")
        self.assertEqual(transport.call_args.args[1]["model"], "bifocal-reader")
        self.assertEqual(client.last_metadata["adapter_name"], "reader")
        client.use_adapter_role("review-1", adapters)
        client.chat("prompt", role="review-1", request_id="review")
        self.assertEqual(transport.call_args.args[1]["model"], "qwen3-vl-8b")
        client.chat("prompt", role="turn")
        local.chat.assert_called_once_with("prompt", (), role="turn")
        client = vllm.RolloutClient(local, remote, train_reader=True)
        client.chat("prompt", role="loopread-1")
        self.assertEqual(transport.call_count, 2)

    def test_execute_chains_phases_rounds_and_resumes(self):
        from bifocal.memory.artifacts import canonical_sha256
        from bifocal.workflows import manifest, mlvu
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_mlvu(tmp / "benchmarks", videos=VIDEOS + 1)
            plan = tmp / "plan"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(manifest.main([
                    "--data", str(tmp / "benchmarks"),
                    "--out-dir", str(plan)]), 0)
            model = tmp / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            runner = FakeRunner()
            o_init, reader_init = tmp / "o-init", tmp / "reader-init"
            o_sha = runner.adapter(o_init)
            reader_sha = runner.adapter(reader_init)
            commands = runner.commands
            argv = [
                "--plan-dir", str(plan), "--run-root", str(tmp / "campaign"),
                "--model", str(model),
                "--model-sha256", lanes.model_content_sha256(str(model)),
                "--o-init-adapter", str(o_init), "--o-init-sha256", o_sha,
                "--reader-init-adapter", str(reader_init),
                "--reader-init-sha256", reader_sha,
            ]
            with mock.patch.object(campaign, "_run", runner), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(campaign.main(argv + ["--execute"]), 0)

                modules = [command[2].split(".")[-1] for command in commands]
                one_round = ["collect_sequence", "prepare", "train_o",
                             "train_o", "collect_sequence", "prepare",
                             "train_reader"]
                self.assertEqual(modules, one_round * 3)

                state = json.loads((tmp / "campaign" / "STATE.json").read_text())
                self.assertTrue(state["complete"])
                self.assertEqual([row["round"] for row in state["rounds"]],
                                 [1, 2, 3])

                for index in range(3):
                    block = commands[index * 7:(index + 1) * 7]
                    o_collect, o_dry, o_train = block[0], block[2], block[3]
                    reader_collect, reader_train = block[4], block[6]
                    self.assertIn("--dry-run", o_dry)
                    self.assertNotIn("--dry-run", o_train)
                    self.assertEqual(value(o_collect, "--required-admitted"),
                                     "300")
                    self.assertNotIn("--reader-policy", o_collect)
                    self.assertIn("--reader-policy", reader_collect)
                    self.assertEqual(value(o_collect, "--questions-per-sequence"),
                                     "2")
                    # Reader collection runs with the O adapter just trained.
                    trained_o = state["rounds"][index]["o_adapter"]
                    self.assertEqual(value(reader_collect, "--adapter"), trained_o)
                    self.assertEqual(value(o_dry, "--init-adapter"),
                                     value(o_train, "--init-adapter"))
                    if index == 0:
                        self.assertEqual(value(o_collect, "--adapter"),
                                         str(o_init))
                        self.assertEqual(
                            value(reader_collect, "--reader-adapter"),
                            str(reader_init))
                        self.assertEqual(value(reader_train, "--init-adapter"),
                                         str(reader_init))
                    else:
                        # Each round starts from the previous round's adapters.
                        previous = state["rounds"][index - 1]
                        self.assertEqual(value(o_collect, "--adapter"),
                                         previous["o_adapter"])
                        self.assertEqual(
                            value(reader_collect, "--reader-adapter"),
                            previous["reader_adapter"])

                # A finished run root is protected and can only be resumed.
                before = len(commands)
                self.assertEqual(campaign.main(argv + ["--execute"]), 2)
                self.assertEqual(
                    campaign.main(argv + ["--execute", "--resume"]), 0)
                self.assertEqual(len(commands), before)

                # The selection campaign starts round two from the parent
                # when round one's candidate regresses on the held-out video.
                rounds = [json.loads((plan / ("manifest-round-%d.json" % index)).read_text())
                          for index in (1, 2, 3)]
                training_videos = {item["video"] for round_ in rounds
                                   for item in round_["train_states"]}
                all_items, _ = mlvu.load_all_mcq_items(str(tmp / "benchmarks"))
                held_out = [item for item in all_items if item["video"] not in training_videos]
                states, sequence = manifest._states_for_video(held_out[0]["video"], held_out)
                runner.validation_items = states
                validation = {key: rounds[0][key] for key in (
                    "schema_version", "layout_version", "benchmark", "source")}
                validation["training_allowed"] = False
                validation.update({"dev_items": states, "dev_sequences": [sequence]})
                validation["manifest_sha256"] = canonical_sha256(validation)
                validation_file = tmp / "validation.json"
                validation_file.write_text(json.dumps(validation))
                selected = tmp / "selected"
                selection_args = list(argv)
                selection_args[selection_args.index("--run-root") + 1] = str(selected)
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}):
                    self.assertEqual(campaign.main([
                        *selection_args, "--execute", "--validation-manifest", str(validation_file),
                        "--keep-margin", "0.02", "--rollout-vllm", "vllm", "--rollout-gpus", "0,1",
                    ]), 0)
                records = json.loads((selected / "STATE.json").read_text())["rounds"]
                self.assertEqual(records[0]["checkpoint_selection"]["disposition"], "rolled_back")
                self.assertEqual(records[1]["checkpoint_selection"]["parent_adapter_sha256"],
                                 {"o": o_sha, "reader": reader_sha})
                self.assertEqual(records[1]["checkpoint_selection"]["disposition"], "accepted")
                first_events = {event["phase"]: event["command"] for event in records[0]["events"]}
                self.assertEqual(value(first_events["o_collect_serve_up"], "--reader-adapter"),
                                 str(reader_init))
                self.assertEqual(value(first_events["o_collect"], "--vllm-runtime"),
                                 value(first_events["o_collect_serve_down"], "--runtime"))

                same_video = next(item for item in all_items if item["video"] in training_videos)
                alias = "renamed-validation-video"
                aliased_items, aliased_sequence = manifest._states_for_video(
                    alias, [dict(same_video, video=alias)])
                validation.update(dev_items=aliased_items, dev_sequences=[aliased_sequence])
                del validation["manifest_sha256"]
                validation["manifest_sha256"] = canonical_sha256(validation)
                validation_file.write_text(json.dumps(validation))
                before = len(commands)
                with contextlib.redirect_stderr(io.StringIO()) as error:
                    self.assertEqual(campaign.main([
                        *selection_args, "--execute", "--validation-manifest",
                        str(validation_file), "--keep-margin", "0.02",
                    ]), 2)
                self.assertIn("validation videos overlap training round", error.getvalue())
                self.assertEqual(len(commands), before)


if __name__ == "__main__":
    unittest.main()
