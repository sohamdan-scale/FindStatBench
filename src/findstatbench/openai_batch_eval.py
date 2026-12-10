"""Resumable OpenAI Batch API generation and evaluation for FindStatBench."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

import requests

from findstatbench.config import EvalSettings, default_paths
from findstatbench.eval.ast_checks import run_ast_checks
from findstatbench.eval.sandbox import run_code_in_sandbox
from findstatbench.eval.score import score_row
from findstatbench.openai_eval import DEFAULT_SYSTEM_PROMPT, _extract_output_text, normalize_model_code
from findstatbench.utils.io import ensure_dir, ensure_parent, iter_jsonl, read_json, read_jsonl, write_json
from findstatbench.utils.logging_utils import setup_logging


LOGGER = logging.getLogger(__name__)

ACTIVE_BATCH_STATUSES = {"validating", "in_progress", "finalizing", "cancelling"}
TERMINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}


@dataclass(slots=True)
class OpenAIBatchRunSettings:
    """Settings for a resumable batch-mode OpenAI generation run."""

    model: str = "gpt-5.4-mini"
    api_base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    prompts_path: Path | None = None
    split_path: Path | None = None
    output_dir: Path | None = None
    max_output_tokens: int = 65536
    request_timeout_seconds: float = 180.0
    reasoning_effort: str | None = "low"
    text_verbosity: str = "low"
    completion_window: str = "24h"
    submit_remaining: bool = True
    limit: int | None = None
    python_executable: str = sys.executable
    eval_timeout_seconds: float = 2.0
    eval_memory_limit_mb: int = 256
    poll_once: bool = True


def _utc_now() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat()


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_json_dumps(row))
        handle.write("\n")


def _load_submission_codes(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    codes: dict[str, str] = {}
    for row in iter_jsonl(path):
        codes[str(row["task_id"])] = str(row["code"])
    return codes


def _load_failure_entries(path: Path) -> set[tuple[str, str]]:
    entries: set[tuple[str, str]] = set()
    if not path.exists():
        return entries
    for row in iter_jsonl(path):
        entries.add((str(row.get("task_id", "")), str(row.get("error", ""))))
    return entries


def _default_output_dir(root: Path, model: str) -> Path:
    return root / "data" / "benchmark" / "runs" / f"{model.replace('/', '_')}-batch-full"


def _state_path(output_dir: Path) -> Path:
    return output_dir / "batch_state.json"


def _submission_path(output_dir: Path) -> Path:
    return output_dir / "submission.jsonl"


def _failures_path(output_dir: Path) -> Path:
    return output_dir / "failures.jsonl"


def _generation_report_path(output_dir: Path) -> Path:
    return output_dir / "generation_report.json"


def _evaluation_report_path(output_dir: Path) -> Path:
    return output_dir / "evaluation_report.json"


def _completed_hidden_split_path(output_dir: Path) -> Path:
    return output_dir / "completed_hidden_instances.jsonl"


def _batch_artifacts_dir(output_dir: Path) -> Path:
    return output_dir / "batches"


def _batch_input_path(output_dir: Path, batch_index: int) -> Path:
    return _batch_artifacts_dir(output_dir) / f"batch_input_{batch_index:04d}.jsonl"


def _batch_object_path(output_dir: Path, batch_id: str) -> Path:
    return _batch_artifacts_dir(output_dir) / f"{batch_id}.json"


def _batch_output_path(output_dir: Path, batch_id: str) -> Path:
    return _batch_artifacts_dir(output_dir) / f"{batch_id}_output.jsonl"


def _batch_error_path(output_dir: Path, batch_id: str) -> Path:
    return _batch_artifacts_dir(output_dir) / f"{batch_id}_error.jsonl"


class OpenAIBatchClient:
    """Minimal requests-based Batch API client."""

    def __init__(self, *, api_key: str, api_base_url: str, request_timeout_seconds: float) -> None:
        self._request_timeout_seconds = request_timeout_seconds
        self._api_base_url = api_base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {api_key}"})

    def upload_batch_file(self, path: Path) -> dict[str, Any]:
        with path.open("rb") as handle:
            response = self._session.post(
                f"{self._api_base_url}/files",
                data={
                    "purpose": "batch",
                    "expires_after[anchor]": "created_at",
                    "expires_after[seconds]": str(60 * 60 * 24 * 30),
                },
                files={"file": (path.name, handle, "application/jsonl")},
                timeout=self._request_timeout_seconds,
            )
        self._raise_for_status(response)
        return response.json()

    def create_batch(self, *, input_file_id: str, model: str) -> dict[str, Any]:
        response = self._session.post(
            f"{self._api_base_url}/batches",
            headers={"Content-Type": "application/json"},
            data=json.dumps(
                {
                    "input_file_id": input_file_id,
                    "endpoint": "/v1/responses",
                    "completion_window": "24h",
                    "metadata": {
                        "dataset": "findstatbench",
                        "model": model,
                    },
                }
            ),
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(response)
        return response.json()

    def retrieve_batch(self, batch_id: str) -> dict[str, Any]:
        response = self._session.get(
            f"{self._api_base_url}/batches/{batch_id}",
            headers={"Content-Type": "application/json"},
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(response)
        return response.json()

    def retrieve_file_content(self, file_id: str) -> str:
        response = self._session.get(
            f"{self._api_base_url}/files/{file_id}/content",
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(response)
        return response.text

    @staticmethod
    def _raise_for_status(response: requests.Response) -> None:
        if response.status_code >= 400:
            raise requests.HTTPError(
                f"OpenAI error {response.status_code}: {response.text[:2000]}",
                response=response,
            )


def _empty_state(settings: OpenAIBatchRunSettings, paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "created_at": _utc_now(),
        "model": settings.model,
        "prompts_path": str(paths["prompts"]),
        "split_path": str(paths["split"]),
        "output_dir": str(paths["output_dir"]),
        "batches": [],
    }


def _load_state(path: Path, settings: OpenAIBatchRunSettings, paths: dict[str, Path]) -> dict[str, Any]:
    if path.exists():
        return read_json(path)
    state = _empty_state(settings, paths)
    write_json(path, state)
    return state


def _write_state(path: Path, state: dict[str, Any]) -> None:
    write_json(path, state)


def _batch_request_body(settings: OpenAIBatchRunSettings, prompt: str, task_id: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": settings.model,
        "instructions": DEFAULT_SYSTEM_PROMPT,
        "input": prompt,
        "max_output_tokens": settings.max_output_tokens,
        "store": False,
        "metadata": {
            "task_id": task_id,
            "dataset": "findstatbench",
        },
        "text": {
            "format": {"type": "text"},
            "verbosity": settings.text_verbosity,
        },
    }
    if settings.reasoning_effort is not None:
        body["reasoning"] = {"effort": settings.reasoning_effort}
    return body


def _write_batch_input_file(
    *,
    settings: OpenAIBatchRunSettings,
    input_path: Path,
    prompts_path: Path,
    task_ids: set[str],
) -> None:
    ensure_dir(input_path.parent)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=input_path.parent) as handle:
        for row in iter_jsonl(prompts_path):
            task_id = str(row["task_id"])
            if task_id not in task_ids:
                continue
            request_row = {
                "custom_id": task_id,
                "method": "POST",
                "url": "/v1/responses",
                "body": _batch_request_body(settings, str(row["prompt"]), task_id),
            }
            handle.write(_json_dumps(request_row))
            handle.write("\n")
        temp_path = Path(handle.name)
    temp_path.replace(input_path)


def _task_ids_from_prompts(prompts_path: Path, limit: int | None) -> list[str]:
    task_ids: list[str] = []
    for row in iter_jsonl(prompts_path):
        task_ids.append(str(row["task_id"]))
        if limit is not None and len(task_ids) >= limit:
            break
    return task_ids


def _completed_task_ids(submission_path: Path) -> set[str]:
    return set(_load_submission_codes(submission_path))


def _active_enqueued_task_ids(state: dict[str, Any]) -> set[str]:
    task_ids: set[str] = set()
    for batch in state.get("batches", []):
        if batch.get("status") in ACTIVE_BATCH_STATUSES:
            task_ids.update(str(task_id) for task_id in batch.get("task_ids", []))
    return task_ids


def _download_if_needed(client: OpenAIBatchClient, file_id: str, target_path: Path) -> None:
    if target_path.exists():
        return
    ensure_parent(target_path)
    target_path.write_text(client.retrieve_file_content(file_id), encoding="utf-8")


def _record_failure(
    *,
    failures_path: Path,
    existing_failures: set[tuple[str, str]],
    task_id: str,
    error: str,
    batch_id: str | None = None,
) -> None:
    key = (task_id, error)
    if key in existing_failures:
        return
    row = {"task_id": task_id, "error": error, "timestamp": _utc_now()}
    if batch_id is not None:
        row["batch_id"] = batch_id
    _append_jsonl(failures_path, row)
    existing_failures.add(key)


def _sync_output_file(
    *,
    output_path: Path,
    batch_id: str,
    submission_path: Path,
    failures_path: Path,
    existing_failures: set[tuple[str, str]],
) -> None:
    completed_codes = _load_submission_codes(submission_path)
    for row in iter_jsonl(output_path):
        task_id = str(row.get("custom_id"))
        response = row.get("response") or {}
        if int(response.get("status_code", 0) or 0) != 200:
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error=f"Batch HTTP error {response.get('status_code')}: {response}",
                batch_id=batch_id,
            )
            continue
        body = response.get("body")
        if not isinstance(body, dict):
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error="Batch response body missing.",
                batch_id=batch_id,
            )
            continue
        try:
            code = normalize_model_code(_extract_output_text(body))
        except Exception as exc:  # noqa: BLE001
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error=str(exc),
                batch_id=batch_id,
            )
            continue
        if task_id in completed_codes:
            continue
        _append_jsonl(
            submission_path,
            {
                "task_id": task_id,
                "code": code,
                "model": body.get("model"),
                "batch_id": batch_id,
            },
        )
        completed_codes[task_id] = code


def _sync_error_file(
    *,
    error_path: Path,
    batch_id: str,
    failures_path: Path,
    existing_failures: set[tuple[str, str]],
) -> None:
    for row in iter_jsonl(error_path):
        task_id = str(row.get("custom_id"))
        error_obj = row.get("error") or {}
        error_message = str(error_obj.get("message") or error_obj or "Unknown batch error")
        _record_failure(
            failures_path=failures_path,
            existing_failures=existing_failures,
            task_id=task_id,
            error=error_message,
            batch_id=batch_id,
        )


def _write_completed_hidden_split(split_source: Path, submission_path: Path, target_path: Path) -> int:
    completed = _completed_task_ids(submission_path)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=target_path.parent) as handle:
        count = 0
        for row in iter_jsonl(split_source):
            if str(row.get("task_id")) not in completed:
                continue
            handle.write(_json_dumps(row))
            handle.write("\n")
            count += 1
        temp_path = Path(handle.name)
    temp_path.replace(target_path)
    return count


def _evaluate_completed_subset(settings: OpenAIBatchRunSettings, paths: dict[str, Path]) -> dict[str, Any] | None:
    if not paths["submission"].exists():
        return None
    completed_instances = _write_completed_hidden_split(paths["split"], paths["submission"], paths["completed_split"])
    if completed_instances == 0:
        return None
    evaluation = _evaluate_completed_subset_streaming(settings, paths)
    write_json(paths["evaluation_report"], evaluation)
    return evaluation


def _task_bundle_lookup() -> dict[str, dict[str, Any]]:
    bundle_path = default_paths().task_bundles_path
    if not bundle_path.exists():
        return {}
    return {str(row["task_id"]): row for row in read_jsonl(bundle_path)}


def _finalize_group(
    *,
    task_id: str,
    rows: list[dict[str, Any]],
    codes: dict[str, str],
    task_bundles: dict[str, dict[str, Any]],
    settings: OpenAIBatchRunSettings,
    ast_reports: dict[str, Any],
    missing_tasks: list[str],
    per_task: dict[str, dict[str, Any]],
    per_type: dict[str, dict[str, int]],
) -> tuple[int, int]:
    if not rows:
        return 0, 0
    code = codes.get(task_id)
    if code is None:
        missing_tasks.append(task_id)
        per_task[task_id] = {"instances": len(rows), "passed_instances": 0, "all_passed": False}
        task_type = str(rows[0]["task_type"])
        bucket = per_type.setdefault(task_type, {"instances": 0, "passed_instances": 0})
        bucket["instances"] += len(rows)
        return len(rows), 0

    public_examples = rows[0].get("public_examples") or task_bundles.get(task_id, {}).get("public_examples", [])
    ast_report = run_ast_checks(code, public_examples=public_examples)
    ast_reports[task_id] = ast_report

    task_instances = len(rows)
    task_passed = 0
    if ast_report["syntax_error"] is not None:
        pass
    else:
        sandbox_outcome = run_code_in_sandbox(
            code,
            rows,
            EvalSettings(
                timeout_seconds=settings.eval_timeout_seconds,
                memory_limit_mb=settings.eval_memory_limit_mb,
                python_executable=settings.python_executable,
            ),
        )
        for row, sandbox_result in zip(rows, sandbox_outcome["results"], strict=True):
            try:
                result = score_row(row, sandbox_result)
            except Exception as exc:  # noqa: BLE001
                result = score_row(row, {"ok": False, "result": None, "error": str(exc)})
            if result.passed:
                task_passed += 1

    per_task[task_id] = {
        "instances": task_instances,
        "passed_instances": task_passed,
        "all_passed": task_passed == task_instances,
    }
    task_type = str(rows[0]["task_type"])
    bucket = per_type.setdefault(task_type, {"instances": 0, "passed_instances": 0})
    bucket["instances"] += task_instances
    bucket["passed_instances"] += task_passed
    return task_instances, task_passed


def _evaluate_completed_subset_streaming(settings: OpenAIBatchRunSettings, paths: dict[str, Path]) -> dict[str, Any]:
    codes = _load_submission_codes(paths["submission"])
    task_bundles = _task_bundle_lookup()
    ast_reports: dict[str, Any] = {}
    missing_tasks: list[str] = []
    per_task: dict[str, dict[str, Any]] = {}
    per_type: dict[str, dict[str, int]] = defaultdict(lambda: {"instances": 0, "passed_instances": 0})

    total_instances = 0
    passed_instances = 0
    current_task_id: str | None = None
    current_rows: list[dict[str, Any]] = []

    for row in iter_jsonl(paths["completed_split"]):
        task_id = str(row["task_id"])
        if current_task_id is None:
            current_task_id = task_id
        if task_id != current_task_id:
            task_total, task_passed = _finalize_group(
                task_id=current_task_id,
                rows=current_rows,
                codes=codes,
                task_bundles=task_bundles,
                settings=settings,
                ast_reports=ast_reports,
                missing_tasks=missing_tasks,
                per_task=per_task,
                per_type=per_type,
            )
            total_instances += task_total
            passed_instances += task_passed
            current_task_id = task_id
            current_rows = []
        current_rows.append(row)

    if current_task_id is not None and current_rows:
        task_total, task_passed = _finalize_group(
            task_id=current_task_id,
            rows=current_rows,
            codes=codes,
            task_bundles=task_bundles,
            settings=settings,
            ast_reports=ast_reports,
            missing_tasks=missing_tasks,
            per_task=per_task,
            per_type=per_type,
        )
        total_instances += task_total
        passed_instances += task_passed

    total_tasks = len(per_task)
    passed_tasks = sum(1 for row in per_task.values() if row["all_passed"])
    aggregate = {
        "total_instances": total_instances,
        "passed_instances": passed_instances,
        "instance_accuracy": (passed_instances / total_instances) if total_instances else 0.0,
        "total_tasks": total_tasks,
        "passed_tasks": passed_tasks,
        "task_accuracy": (passed_tasks / total_tasks) if total_tasks else 0.0,
        "per_task": dict(sorted(per_task.items())),
        "per_task_type": {
            task_type: {
                "instances": bucket["instances"],
                "passed_instances": bucket["passed_instances"],
                "instance_accuracy": (bucket["passed_instances"] / bucket["instances"]) if bucket["instances"] else 0.0,
            }
            for task_type, bucket in sorted(per_type.items())
        },
    }
    return {
        "submission_mode": "multi",
        "split_path": str(paths["completed_split"]),
        "aggregate": aggregate,
        "ast_reports": ast_reports,
        "missing_tasks": missing_tasks,
        "results_omitted": True,
    }


def _sync_existing_batches(
    *,
    client: OpenAIBatchClient,
    state: dict[str, Any],
    output_dir: Path,
    submission_path: Path,
    failures_path: Path,
) -> None:
    existing_failures = _load_failure_entries(failures_path)
    for batch in state.get("batches", []):
        batch_id = str(batch["batch_id"])
        batch_obj = client.retrieve_batch(batch_id)
        batch.update(
            {
                "status": batch_obj.get("status"),
                "input_file_id": batch_obj.get("input_file_id"),
                "output_file_id": batch_obj.get("output_file_id"),
                "error_file_id": batch_obj.get("error_file_id"),
                "request_counts": batch_obj.get("request_counts"),
                "usage": batch_obj.get("usage"),
                "updated_at": _utc_now(),
            }
        )
        write_json(_batch_object_path(output_dir, batch_id), batch_obj)
        output_file_id = batch_obj.get("output_file_id")
        if output_file_id:
            output_path = _batch_output_path(output_dir, batch_id)
            _download_if_needed(client, str(output_file_id), output_path)
            _sync_output_file(
                output_path=output_path,
                batch_id=batch_id,
                submission_path=submission_path,
                failures_path=failures_path,
                existing_failures=existing_failures,
            )
        error_file_id = batch_obj.get("error_file_id")
        if error_file_id:
            error_path = _batch_error_path(output_dir, batch_id)
            _download_if_needed(client, str(error_file_id), error_path)
            _sync_error_file(
                error_path=error_path,
                batch_id=batch_id,
                failures_path=failures_path,
                existing_failures=existing_failures,
            )


def _submit_new_batch_if_needed(
    *,
    client: OpenAIBatchClient,
    settings: OpenAIBatchRunSettings,
    paths: dict[str, Path],
    state: dict[str, Any],
) -> dict[str, Any] | None:
    if not settings.submit_remaining:
        return None
    if any(batch.get("status") in ACTIVE_BATCH_STATUSES for batch in state.get("batches", [])):
        return None

    all_task_ids = _task_ids_from_prompts(paths["prompts"], settings.limit)
    completed = _completed_task_ids(paths["submission"])
    remaining = [task_id for task_id in all_task_ids if task_id not in completed]
    if not remaining:
        return None

    batch_index = len(state.get("batches", [])) + 1
    input_path = _batch_input_path(paths["output_dir"], batch_index)
    remaining_set = set(remaining)
    _write_batch_input_file(
        settings=settings,
        input_path=input_path,
        prompts_path=paths["prompts"],
        task_ids=remaining_set,
    )
    file_obj = client.upload_batch_file(input_path)
    batch_obj = client.create_batch(input_file_id=str(file_obj["id"]), model=settings.model)
    state.setdefault("batches", []).append(
        {
            "batch_id": batch_obj["id"],
            "input_file_id": file_obj["id"],
            "input_file_path": str(input_path),
            "task_ids": remaining,
            "status": batch_obj.get("status"),
            "output_file_id": batch_obj.get("output_file_id"),
            "error_file_id": batch_obj.get("error_file_id"),
            "request_counts": batch_obj.get("request_counts"),
            "usage": batch_obj.get("usage"),
            "submitted_at": _utc_now(),
            "updated_at": _utc_now(),
        }
    )
    write_json(_batch_object_path(paths["output_dir"], str(batch_obj["id"])), batch_obj)
    return batch_obj


def _build_paths(settings: OpenAIBatchRunSettings) -> dict[str, Path]:
    defaults = default_paths()
    output_dir = settings.output_dir or _default_output_dir(defaults.root, settings.model)
    return {
        "prompts": settings.prompts_path or defaults.closed_book_tasks_path,
        "split": settings.split_path or defaults.instance_prompts_hidden_path,
        "output_dir": output_dir,
        "state": _state_path(output_dir),
        "submission": _submission_path(output_dir),
        "failures": _failures_path(output_dir),
        "generation_report": _generation_report_path(output_dir),
        "evaluation_report": _evaluation_report_path(output_dir),
        "completed_split": _completed_hidden_split_path(output_dir),
    }


def run_openai_batch_eval(settings: OpenAIBatchRunSettings) -> dict[str, Any]:
    """Sync, submit, and evaluate a resumable OpenAI batch run."""
    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise RuntimeError(f"Environment variable {settings.api_key_env} is not set.")

    paths = _build_paths(settings)
    ensure_dir(paths["output_dir"])
    ensure_dir(_batch_artifacts_dir(paths["output_dir"]))

    state = _load_state(paths["state"], settings, paths)
    client = OpenAIBatchClient(
        api_key=api_key,
        api_base_url=settings.api_base_url,
        request_timeout_seconds=settings.request_timeout_seconds,
    )

    _sync_existing_batches(
        client=client,
        state=state,
        output_dir=paths["output_dir"],
        submission_path=paths["submission"],
        failures_path=paths["failures"],
    )
    created_batch = _submit_new_batch_if_needed(client=client, settings=settings, paths=paths, state=state)
    if created_batch is not None and settings.poll_once:
        # Refresh once so callers see the initial post-submit state.
        _sync_existing_batches(
            client=client,
            state=state,
            output_dir=paths["output_dir"],
            submission_path=paths["submission"],
            failures_path=paths["failures"],
        )

    _write_state(paths["state"], state)
    evaluation = _evaluate_completed_subset(settings, paths)

    generation_report = {
        "model": settings.model,
        "prompts_path": str(paths["prompts"]),
        "split_path": str(paths["split"]),
        "output_dir": str(paths["output_dir"]),
        "state_path": str(paths["state"]),
        "submission_path": str(paths["submission"]),
        "failures_path": str(paths["failures"]),
        "batch_count": len(state.get("batches", [])),
        "active_batch_ids": [
            batch["batch_id"]
            for batch in state.get("batches", [])
            if batch.get("status") in ACTIVE_BATCH_STATUSES
        ],
        "terminal_batch_ids": [
            batch["batch_id"]
            for batch in state.get("batches", [])
            if batch.get("status") in TERMINAL_BATCH_STATUSES
        ],
        "generated_task_count": len(_completed_task_ids(paths["submission"])),
        "generation_failure_count": len(_load_failure_entries(paths["failures"])),
        "updated_at": _utc_now(),
        "batches": state.get("batches", []),
    }
    write_json(paths["generation_report"], generation_report)

    return {
        "generation_report_path": str(paths["generation_report"]),
        "evaluation_report_path": str(paths["evaluation_report"]),
        "state_path": str(paths["state"]),
        "submission_path": str(paths["submission"]),
        "failures_path": str(paths["failures"]),
        "generation": generation_report,
        "evaluation": evaluation["aggregate"] if evaluation is not None else None,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the batch runner CLI parser."""
    defaults = default_paths()
    parser = argparse.ArgumentParser(
        prog="run_openai_batch_eval.py",
        description="Submit and resume OpenAI Batch API runs for FindStatBench.",
    )
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--prompts", type=Path, default=defaults.closed_book_tasks_path)
    parser.add_argument("--split", type=Path, default=defaults.instance_prompts_hidden_path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-output-tokens", type=int, default=65536)
    parser.add_argument("--request-timeout", type=float, default=180.0)
    parser.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"], default="low")
    parser.add_argument("--text-verbosity", choices=["low", "medium", "high"], default="low")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sync-only", action="store_true", help="Do not submit new work; only sync existing batches.")
    parser.add_argument("--no-poll-on-submit", action="store_true", help="Skip the immediate post-submit status refresh.")
    parser.add_argument("--python-executable", default=os.environ.get("PYTHON", sys.executable))
    parser.add_argument("--eval-timeout", type=float, default=2.0)
    parser.add_argument("--eval-memory-limit-mb", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    result = run_openai_batch_eval(
        OpenAIBatchRunSettings(
            model=args.model,
            prompts_path=args.prompts,
            split_path=args.split,
            output_dir=args.output_dir,
            max_output_tokens=args.max_output_tokens,
            request_timeout_seconds=args.request_timeout,
            reasoning_effort=args.reasoning_effort,
            text_verbosity=args.text_verbosity,
            submit_remaining=not args.sync_only,
            limit=args.limit,
            python_executable=args.python_executable,
            eval_timeout_seconds=args.eval_timeout,
            eval_memory_limit_mb=args.eval_memory_limit_mb,
            poll_once=not args.no_poll_on_submit,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
