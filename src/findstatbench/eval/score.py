"""Scoring helpers for FindStatBench evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

from findstatbench.parsing.schema import EvalInstanceResult
from findstatbench.utils.canonicalize import canonicalize_python_value
from findstatbench.utils.object_forms import render_output


def score_row(row: Mapping[str, Any], sandbox_result: Mapping[str, Any]) -> EvalInstanceResult:
    """Score a single hidden instance row against one sandbox result.

    When the gold answer is an object the dataset left unparsed, a structured return value
    is first rendered to that object's canonical text.
    """
    result = sandbox_result.get("result")
    if row["task_type"] != "statistic" and sandbox_result.get("ok") and result is not None:
        gold = row.get("gold_output_object") or {}
        if gold.get("parsed") is None:
            text = render_output(result.get("value"), result.get("kind"), gold.get("collection_hint"))
            if text is not None:
                sandbox_result = {**sandbox_result, "result": {"kind": "str", "value": text}}
    return _score_row_parsed(row, sandbox_result)


def _score_row_parsed(row: Mapping[str, Any], sandbox_result: Mapping[str, Any]) -> EvalInstanceResult:
    """Score one row against its gold answer."""
    task_type = row["task_type"]
    expected_raw = row["gold_output_raw"]
    predicted_raw: str | None = None
    predicted_canonical: str | None = None
    error = sandbox_result.get("error")
    passed = False

    if sandbox_result.get("ok") and sandbox_result.get("result") is not None:
        result_payload = sandbox_result["result"]
        predicted_value = result_payload.get("value")
        predicted_kind = result_payload.get("kind")
        if task_type == "statistic":
            if predicted_kind in {"int", "bool"}:
                predicted_int = int(predicted_value)
            elif predicted_kind == "str":
                predicted_int = int(str(predicted_value).strip())
            else:
                raise ValueError(f"Statistic output was not integer-like: {predicted_kind}")
            predicted_raw = str(predicted_int)
            predicted_canonical = predicted_raw
            passed = predicted_int == row["gold_output_int"]
        else:
            codomain_hint = row["metadata"].get("codomain_name")
            predicted_canonical, parsed_value, _ = canonicalize_python_value(predicted_value, codomain_hint)
            expected_object = row.get("gold_output_object")
            expected_canonical = expected_object["normalized"] if expected_object else expected_raw
            predicted_raw = str(predicted_value)
            if predicted_canonical == expected_canonical:
                passed = True
            elif expected_object and parsed_value is not None and parsed_value == expected_object.get("parsed"):
                passed = True

    expected_output_object = row.get("gold_output_object") or {}
    expected_canonical = str(row["gold_output_int"]) if task_type == "statistic" else expected_output_object.get(
        "normalized",
        expected_raw,
    )
    return EvalInstanceResult(
        instance_id=row["instance_id"],
        task_id=row["task_id"],
        task_type=task_type,
        passed=passed,
        predicted_raw=predicted_raw,
        predicted_canonical=predicted_canonical,
        expected_raw=expected_raw,
        expected_canonical=expected_canonical,
        error=error,
    )


def aggregate_results(results: list[EvalInstanceResult]) -> dict[str, Any]:
    """Aggregate per-instance results to task-level and overall metrics."""
    per_task: dict[str, list[EvalInstanceResult]] = defaultdict(list)
    per_type: dict[str, list[EvalInstanceResult]] = defaultdict(list)
    for result in results:
        per_task[result.task_id].append(result)
        per_type[result.task_type].append(result)

    total_instances = len(results)
    passed_instances = sum(1 for result in results if result.passed)
    task_passes = {task_id: all(result.passed for result in task_results) for task_id, task_results in per_task.items()}

    return {
        "total_instances": total_instances,
        "passed_instances": passed_instances,
        "instance_accuracy": (passed_instances / total_instances) if total_instances else 0.0,
        "total_tasks": len(per_task),
        "passed_tasks": sum(1 for passed in task_passes.values() if passed),
        "task_accuracy": (sum(1 for passed in task_passes.values() if passed) / len(per_task)) if per_task else 0.0,
        "per_task": {
            task_id: {
                "instances": len(task_results),
                "passed_instances": sum(1 for result in task_results if result.passed),
                "all_passed": task_passes[task_id],
            }
            for task_id, task_results in sorted(per_task.items())
        },
        "per_task_type": {
            task_type: {
                "instances": len(task_results),
                "passed_instances": sum(1 for result in task_results if result.passed),
                "instance_accuracy": (
                    sum(1 for result in task_results if result.passed) / len(task_results)
                    if task_results
                    else 0.0
                ),
            }
            for task_type, task_results in sorted(per_type.items())
        },
    }
