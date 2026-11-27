"""Paired non-regression check for the frozen development block."""

import json
from pathlib import Path

from .compare import bootstrap


def _validation_scores(directory, expected):
    root = Path(directory)
    with (root / "RUN.json").open(encoding="utf-8") as handle:
        run = json.load(handle)
    if (run.get("mode") != "evaluate" or run.get("evaluation_split") != "dev"
            or run.get("ledger_clean") is not True
            or any(run.get(key) for key in ("diagnostic_only", "smoke_mode",
                                            "forced_failure", "limit_questions"))):
        raise ValueError("invalid validation run: %s" % root)
    with (root / "eval-only.jsonl").open(encoding="utf-8") as handle:
        labels = {row["row_id"]: row for row in map(json.loads, handle)}
    scores = {}
    with (root / "question-ledger.jsonl").open(encoding="utf-8") as handle:
        for row in map(json.loads, handle):
            key = (str(row["video_id"]), str(row["question_id"]))
            if key not in expected or key in scores or row["rollout_index"] != 0:
                raise ValueError("unexpected or duplicate validation question: %s" % (key,))
            kind = row.get("terminal_type")
            if kind not in ("correct", "wrong", "abstain", "protocol_failure"):
                raise ValueError("rerun validation after %s on %s" % (kind, key))
            label = labels.get(row["row_id"])
            if not label or label.get("gold") != expected[key]:
                raise ValueError("missing or changed validation label: %s" % (key,))
            scores[key] = int(kind == "correct" and label.get("correct") is True)
    if scores.keys() != expected.keys():
        raise ValueError("validation run does not cover the frozen development block")
    return run, scores


def decide(parent_dir, candidate_dir, items, keep_margin, seed):
    expected = {(str(item["video"]), str(item["uid"])): str(item["answer"])
                for item in items}
    parent_run, parent = _validation_scores(parent_dir, expected)
    candidate_run, candidate = _validation_scores(candidate_dir, expected)
    for field in ("manifest_sha256", "model_sha256", "budget", "rollout_seeds",
                  "temperature", "off_menu_probability", "memory_protocol"):
        if parent_run[field] != candidate_run[field]:
            raise ValueError("validation runs differ in %s" % field)
    if parent_run["ledger"]["prompt_revision"] != candidate_run["ledger"]["prompt_revision"]:
        raise ValueError("validation runs differ in prompt revision")
    totals = {}
    for key, parent_score in parent.items():
        total = totals.setdefault(key[0], [0, 0])
        total[0] += 1
        total[1] += candidate[key] - parent_score
    result = bootstrap(totals, seed=seed)
    result.update({
        "parent_accuracy": sum(parent.values()) / len(parent),
        "candidate_accuracy": sum(candidate.values()) / len(candidate),
        "keep_margin": keep_margin,
        "bootstrap_seed": seed,
        "disposition": ("accepted" if result["interval"][0] >= -keep_margin
                        else "rolled_back"),
    })
    return result
