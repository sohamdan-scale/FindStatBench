"""Resumable Anthropic Message Batches generation and evaluation for FindStatBench."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import requests

from findstatbench.config import default_paths
from findstatbench.openai_batch_eval import (
    _append_jsonl,
    _completed_task_ids,
    _evaluate_completed_subset,
    _load_failure_entries,
    _load_state,
    _task_ids_from_prompts,
    _write_state,
    _utc_now,
)
from findstatbench.openai_eval import DEFAULT_SYSTEM_PROMPT, normalize_model_code
from findstatbench.utils.io import ensure_dir, ensure_parent, iter_jsonl, read_jsonl, write_json
from findstatbench.utils.logging_utils import setup_logging


LOGGER = logging.getLogger(__name__)

ACTIVE_BATCH_STATUSES = {"in_progress", "canceling"}
TERMINAL_BATCH_STATUSES = {"ended"}


@dataclass(slots=True)
class AnthropicBatchRunSettings:
    """Settings for a resumable batch-mode Anthropic generation run."""

    model: str = "claude-haiku-4-5-20251001"
    api_base_url: str = "https://api.anthropic.com/v1"
    api_key_env: str = "ANTHROPIC_API_KEY"
    anthropic_version: str = "2023-06-01"
    prompts_path: Path | None = None
    split_path: Path | None = None
    output_dir: Path | None = None
    max_output_tokens: int = 64000
    request_timeout_seconds: float = 180.0
    thinking_budget_tokens: int | None = None
    thinking_display: str = "omitted"
    temperature: float | None = None
    submit_remaining: bool = True
    limit: int | None = None
    python_executable: str = sys.executable
    eval_timeout_seconds: float = 2.0
    eval_memory_limit_mb: int = 256
    poll_once: bool = True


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


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _anthropic_custom_id(task_id: str) -> str:
    return task_id.replace("::", "__")


def _task_id_from_custom_id(custom_id: str) -> str:
    if custom_id.startswith("statistic__"):
        return custom_id.replace("__", "::", 1)
    if custom_id.startswith("map__"):
        return custom_id.replace("__", "::", 1)
    return custom_id


def _error_message(error_obj: Any) -> str:
    if isinstance(error_obj, dict):
        message = error_obj.get("message")
        if isinstance(message, str) and message.strip():
            return message
        nested = error_obj.get("error")
        if nested is not None:
            nested_message = _error_message(nested)
            if nested_message:
                return nested_message
        return json.dumps(error_obj, sort_keys=True, ensure_ascii=False)
    if error_obj is None:
        return ""
    return str(error_obj)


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


def _extract_anthropic_text(message: dict[str, Any]) -> str:
    chunks: list[str] = []
    for block in message.get("content", []):
        if not isinstance(block, dict):
            continue
        if block.get("type") != "text":
            continue
        text = block.get("text")
        if isinstance(text, str) and text.strip():
            chunks.append(text)
    if chunks:
        return "\n".join(chunks)
    raise ValueError("Anthropic batch response did not contain any text blocks.")


def _batch_request_body(settings: AnthropicBatchRunSettings, prompt: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": settings.model,
        "system": DEFAULT_SYSTEM_PROMPT,
        "max_tokens": settings.max_output_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if settings.thinking_budget_tokens is not None:
        if settings.max_output_tokens <= settings.thinking_budget_tokens:
            raise ValueError("max_output_tokens must exceed thinking_budget_tokens for Anthropic thinking.")
        body["thinking"] = {
            "type": "enabled",
            "budget_tokens": settings.thinking_budget_tokens,
            "display": settings.thinking_display,
        }
        if settings.temperature is not None and settings.temperature != 1.0:
            raise ValueError("Anthropic requires temperature=1 when thinking is enabled; omit temperature or set it to 1.0.")
    if settings.temperature is not None:
        body["temperature"] = settings.temperature
    return body


def _write_batch_input_file(
    *,
    settings: AnthropicBatchRunSettings,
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
                "custom_id": _anthropic_custom_id(task_id),
                "params": _batch_request_body(settings, str(row["prompt"])),
            }
            handle.write(_json_dumps(request_row))
            handle.write("\n")
        temp_path = Path(handle.name)
    temp_path.replace(input_path)


class AnthropicBatchClient:
    """Minimal requests-based Anthropic Message Batches client."""

    def __init__(
        self,
        *,
        api_key: str,
        api_base_url: str,
        anthropic_version: str,
        request_timeout_seconds: float,
    ) -> None:
        self._request_timeout_seconds = request_timeout_seconds
        self._api_base_url = api_base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update(
            {
                "x-api-key": api_key,
                "anthropic-version": anthropic_version,
                "content-type": "application/json",
            }
        )

    def create_batch(self, *, requests_payload: list[dict[str, Any]]) -> dict[str, Any]:
        response = self._session.post(
            f"{self._api_base_url}/messages/batches",
            data=json.dumps({"requests": requests_payload}),
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(response)
        return response.json()

    def retrieve_batch(self, batch_id: str) -> dict[str, Any]:
        response = self._session.get(
            f"{self._api_base_url}/messages/batches/{batch_id}",
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(response)
        return response.json()

    def retrieve_results(self, results_url: str) -> str:
        response = self._session.get(results_url, timeout=self._request_timeout_seconds)
        self._raise_for_status(response)
        return response.text

    @staticmethod
    def _raise_for_status(response: requests.Response) -> None:
        if response.status_code >= 400:
            raise requests.HTTPError(
                f"Anthropic error {response.status_code}: {response.text[:2000]}",
                response=response,
            )


def _download_if_needed(client: AnthropicBatchClient, results_url: str, target_path: Path) -> None:
    if target_path.exists():
        return
    ensure_parent(target_path)
    target_path.write_text(client.retrieve_results(results_url), encoding="utf-8")


def _sync_output_file(
    *,
    output_path: Path,
    batch_id: str,
    submission_path: Path,
    failures_path: Path,
    existing_failures: set[tuple[str, str]],
) -> None:
    completed_codes = {}
    if submission_path.exists():
        for row in iter_jsonl(submission_path):
            completed_codes[str(row["task_id"])] = str(row["code"])

    for row in iter_jsonl(output_path):
        task_id = _task_id_from_custom_id(str(row.get("custom_id") or ""))
        if not task_id:
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id="",
                error=f"Batch output row missing custom_id: {row}",
                batch_id=batch_id,
            )
            continue
        result = row.get("result")
        if not isinstance(result, dict):
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error="Anthropic batch row missing result object.",
                batch_id=batch_id,
            )
            continue
        result_type = str(result.get("type") or "")
        if result_type != "succeeded":
            error_obj = result.get("error") or result
            error_message = _error_message(error_obj)
            if not error_message:
                error_message = f"Anthropic batch result type: {result_type or 'unknown'}"
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error=error_message,
                batch_id=batch_id,
            )
            continue
        message = result.get("message")
        if not isinstance(message, dict):
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error="Anthropic batch success row missing message object.",
                batch_id=batch_id,
            )
            continue
        try:
            code = normalize_model_code(_extract_anthropic_text(message))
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
                "model": message.get("model"),
                "batch_id": batch_id,
            },
        )
        completed_codes[task_id] = code


def _sync_existing_batches(
    *,
    client: AnthropicBatchClient,
    state: dict[str, Any],
    output_dir: Path,
    submission_path: Path,
    failures_path: Path,
) -> None:
    existing_failures = _load_failure_entries(failures_path)
    for batch in state.get("batches", []):
        batch_id = str(batch["batch_id"])
        batch_obj = client.retrieve_batch(batch_id)
        status = str(batch_obj.get("processing_status") or "")
        batch.update(
            {
                "status": status,
                "results_url": batch_obj.get("results_url"),
                "request_counts": batch_obj.get("request_counts"),
                "updated_at": _utc_now(),
            }
        )
        write_json(_batch_object_path(output_dir, batch_id), batch_obj)
        results_url = batch_obj.get("results_url")
        if isinstance(results_url, str) and results_url:
            output_path = _batch_output_path(output_dir, batch_id)
            _download_if_needed(client, results_url, output_path)
            _sync_output_file(
                output_path=output_path,
                batch_id=batch_id,
                submission_path=submission_path,
                failures_path=failures_path,
                existing_failures=existing_failures,
            )
        elif status == "ended":
            for task_id in batch.get("task_ids", []):
                _record_failure(
                    failures_path=failures_path,
                    existing_failures=existing_failures,
                    task_id=str(task_id),
                    error="Anthropic batch ended without results_url.",
                    batch_id=batch_id,
                )


def _submit_new_batch_if_needed(
    *,
    client: AnthropicBatchClient,
    settings: AnthropicBatchRunSettings,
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
    _write_batch_input_file(
        settings=settings,
        input_path=input_path,
        prompts_path=paths["prompts"],
        task_ids=set(remaining),
    )
    requests_payload = read_jsonl(input_path)
    batch_obj = client.create_batch(requests_payload=requests_payload)
    batch_id = str(batch_obj["id"])
    state.setdefault("batches", []).append(
        {
            "batch_id": batch_id,
            "input_file_path": str(input_path),
            "task_ids": remaining,
            "status": batch_obj.get("processing_status"),
            "results_url": batch_obj.get("results_url"),
            "request_counts": batch_obj.get("request_counts"),
            "submitted_at": _utc_now(),
            "updated_at": _utc_now(),
        }
    )
    write_json(_batch_object_path(paths["output_dir"], batch_id), batch_obj)
    return batch_obj


def _build_paths(settings: AnthropicBatchRunSettings) -> dict[str, Path]:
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


def run_anthropic_batch_eval(settings: AnthropicBatchRunSettings) -> dict[str, Any]:
    """Sync, submit, and evaluate a resumable Anthropic batch run."""
    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise RuntimeError(f"Environment variable {settings.api_key_env} is not set.")

    paths = _build_paths(settings)
    ensure_dir(paths["output_dir"])
    ensure_dir(_batch_artifacts_dir(paths["output_dir"]))

    state = _load_state(paths["state"], settings, paths)
    client = AnthropicBatchClient(
        api_key=api_key,
        api_base_url=settings.api_base_url,
        anthropic_version=settings.anthropic_version,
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
        prog="run_anthropic_batch_eval.py",
        description="Submit and resume Anthropic Message Batches for FindStatBench.",
    )
    parser.add_argument("--model", default="claude-haiku-4-5-20251001")
    parser.add_argument("--prompts", type=Path, default=defaults.closed_book_tasks_path)
    parser.add_argument("--split", type=Path, default=defaults.instance_prompts_hidden_path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-output-tokens", type=int, default=64000)
    parser.add_argument("--thinking-budget", type=int)
    parser.add_argument("--thinking-display", choices=["summarized", "omitted"], default="omitted")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--request-timeout", type=float, default=180.0)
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

    result = run_anthropic_batch_eval(
        AnthropicBatchRunSettings(
            model=args.model,
            prompts_path=args.prompts,
            split_path=args.split,
            output_dir=args.output_dir,
            max_output_tokens=args.max_output_tokens,
            thinking_budget_tokens=args.thinking_budget,
            thinking_display=args.thinking_display,
            temperature=args.temperature,
            request_timeout_seconds=args.request_timeout,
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
