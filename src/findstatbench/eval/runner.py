"""Submission loading and evaluation orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from findstatbench.config import EvalSettings
from findstatbench.eval.ast_checks import run_ast_checks
from findstatbench.eval.hidden_tests import hidden_test_cases
from findstatbench.eval.sandbox import run_code_in_sandbox
from findstatbench.eval.score import aggregate_results, score_row
from findstatbench.utils.io import iter_jsonl, read_json, read_jsonl, read_text


def _load_structured_submission(path: Path) -> dict[str, str]:
    if path.suffix == ".json":
        payload = read_json(path)
        if isinstance(payload, dict):
            if "task_id" in payload and "code" in payload:
                return {str(payload["task_id"]): str(payload["code"])}
            return {str(task_id): str(code) for task_id, code in payload.items()}
        if isinstance(payload, list):
            return {str(item["task_id"]): str(item["code"]) for item in payload}
    if path.suffix == ".jsonl":
        rows = read_jsonl(path)
        return {str(row["task_id"]): str(row["code"]) for row in rows}
    raise ValueError(f"Unsupported structured submission format: {path}")


def load_submission(path_or_code: str) -> dict[str, Any]:
    """Load a submission from a file path or raw code string."""
    path = Path(path_or_code)
    if path.exists():
        if path.suffix in {".json", ".jsonl"}:
            return {"mode": "multi", "codes": _load_structured_submission(path)}
        return {"mode": "single", "code": read_text(path)}
    return {"mode": "single", "code": path_or_code}


def _task_bundle_lookup_for_split(split_path: Path) -> dict[str, Mapping[str, Any]]:
    benchmark_dir = split_path.resolve().parents[1]
    bundle_path = benchmark_dir / "task_bundles.jsonl"
    if not bundle_path.exists():
        return {}
    return {row["task_id"]: row for row in read_jsonl(bundle_path)}


def _resolve_split_rows(split_path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(split_path)
    if not rows:
        return []
    if "evaluation_input" in rows[0]:
        return hidden_test_cases(rows)

    task_ids = {str(row["task_id"]) for row in rows if "task_id" in row}
    hidden_instances_path = split_path.resolve().parents[1] / "instance_prompts_hidden.jsonl"
    selected_rows = [row for row in iter_jsonl(hidden_instances_path) if str(row.get("task_id")) in task_ids]
    return hidden_test_cases(selected_rows)


def evaluate_submission(
    submission: str,
    split_path: str,
    settings: EvalSettings,
) -> dict[str, Any]:
    """Evaluate a submission against a hidden split file."""
    split_file = Path(split_path)
    split_rows = _resolve_split_rows(split_file)
    task_bundles = _task_bundle_lookup_for_split(split_file)
    submission_payload = load_submission(submission)

    grouped_rows: dict[str, list[Mapping[str, Any]]] = {}
    for row in split_rows:
        grouped_rows.setdefault(row["task_id"], []).append(row)

    all_results = []
    ast_reports: dict[str, Any] = {}
    missing_tasks: list[str] = []

    for task_id, rows in grouped_rows.items():
        if submission_payload["mode"] == "single":
            code = submission_payload["code"]
        else:
            codes = submission_payload["codes"]
            code = codes.get(task_id)
            if code is None:
                missing_tasks.append(task_id)
                for row in rows:
                    all_results.append(
                        score_row(
                            row,
                            {"ok": False, "result": None, "error": f"Missing code for task {task_id}"},
                        )
                    )
                continue

        public_examples = rows[0].get("public_examples") or task_bundles.get(task_id, {}).get("public_examples", [])
        ast_report = run_ast_checks(code, public_examples=public_examples)
        ast_reports[task_id] = ast_report
        if ast_report["syntax_error"] is not None:
            for row in rows:
                all_results.append(
                    score_row(
                        row,
                        {"ok": False, "result": None, "error": ast_report["syntax_error"]},
                    )
                )
            continue

        sandbox_outcome = run_code_in_sandbox(code, rows, settings)
        for row, sandbox_result in zip(rows, sandbox_outcome["results"], strict=True):
            try:
                all_results.append(score_row(row, sandbox_result))
            except Exception as exc:  # noqa: BLE001
                all_results.append(score_row(row, {"ok": False, "result": None, "error": str(exc)}))

    aggregate = aggregate_results(all_results)
    return {
        "submission_mode": submission_payload["mode"],
        "split_path": split_path,
        "aggregate": aggregate,
        "ast_reports": ast_reports,
        "missing_tasks": missing_tasks,
        "results": [asdict(result) for result in all_results],
    }
