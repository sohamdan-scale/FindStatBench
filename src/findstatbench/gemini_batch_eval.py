"""Resumable Gemini Batch API generation and evaluation for FindStatBench."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import requests

from findstatbench.config import EvalSettings, default_paths
from findstatbench.openai_batch_eval import (
    _append_jsonl,
    _completed_task_ids,
    _evaluate_completed_subset,
    _load_failure_entries,
    _load_state,
    _task_ids_from_prompts,
    _write_state,
    _write_completed_hidden_split,
    _utc_now,
)
from findstatbench.openai_eval import DEFAULT_SYSTEM_PROMPT, normalize_model_code
from findstatbench.utils.io import ensure_dir, ensure_parent, iter_jsonl, read_json, write_json
from findstatbench.utils.logging_utils import setup_logging


LOGGER = logging.getLogger(__name__)

ACTIVE_BATCH_STATUSES = {
    "BATCH_STATE_PENDING",
    "BATCH_STATE_RUNNING",
    "JOB_STATE_PENDING",
    "JOB_STATE_RUNNING",
}
TERMINAL_BATCH_STATUSES = {
    "BATCH_STATE_SUCCEEDED",
    "BATCH_STATE_FAILED",
    "BATCH_STATE_CANCELLED",
    "BATCH_STATE_EXPIRED",
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


@dataclass(slots=True)
class GeminiBatchRunSettings:
    """Settings for a resumable batch-mode Gemini generation run."""

    model: str = "gemini-2.5-flash"
    api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    upload_base_url: str = "https://generativelanguage.googleapis.com/upload/v1beta"
    download_base_url: str = "https://generativelanguage.googleapis.com/download/v1beta"
    api_key_env: str = "GEMINI_API_KEY"
    prompts_path: Path | None = None
    split_path: Path | None = None
    output_dir: Path | None = None
    max_output_tokens: int = 65536
    request_timeout_seconds: float = 180.0
    thinking_budget: int | None = 256
    temperature: float = 0.0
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


def _safe_batch_name(batch_name: str) -> str:
    return batch_name.replace("/", "__")


def _batch_object_path(output_dir: Path, batch_name: str) -> Path:
    return _batch_artifacts_dir(output_dir) / f"{_safe_batch_name(batch_name)}.json"


def _batch_output_path(output_dir: Path, batch_name: str) -> Path:
    return _batch_artifacts_dir(output_dir) / f"{_safe_batch_name(batch_name)}_output.jsonl"


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _record_failure(
    *,
    failures_path: Path,
    existing_failures: set[tuple[str, str]],
    task_id: str,
    error: str,
    batch_name: str | None = None,
) -> None:
    key = (task_id, error)
    if key in existing_failures:
        return
    row = {"task_id": task_id, "error": error, "timestamp": _utc_now()}
    if batch_name is not None:
        row["batch_name"] = batch_name
    _append_jsonl(failures_path, row)
    existing_failures.add(key)


def _extract_gemini_text(body: dict[str, Any]) -> str:
    for candidate in body.get("candidates", []):
        content = candidate.get("content") or {}
        for part in content.get("parts", []):
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                return text
    for candidate in body.get("candidates", []):
        finish_message = candidate.get("finishMessage")
        if not isinstance(finish_message, str) or not finish_message.strip():
            continue
        fenced = re.search(r"```(?:python)?\s*(.*?)```", finish_message, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            return fenced.group(1).strip()
        solve_start = finish_message.find("def solve(obj):")
        if solve_start >= 0:
            return finish_message[solve_start:].strip()
    raise ValueError("Gemini batch response did not contain any output text.")


def _batch_request_body(settings: GeminiBatchRunSettings, prompt: str) -> dict[str, Any]:
    request: dict[str, Any] = {
        "system_instruction": {
            "parts": [{"text": DEFAULT_SYSTEM_PROMPT}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generation_config": {
            "temperature": settings.temperature,
            "max_output_tokens": settings.max_output_tokens,
        },
    }
    if settings.thinking_budget is not None:
        request["generation_config"]["thinking_config"] = {
            "thinking_budget": settings.thinking_budget,
        }
    return request


def _write_batch_input_file(
    *,
    settings: GeminiBatchRunSettings,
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
                "key": task_id,
                "request": _batch_request_body(settings, str(row["prompt"])),
            }
            handle.write(_json_dumps(request_row))
            handle.write("\n")
        temp_path = Path(handle.name)
    temp_path.replace(input_path)


def _batch_state(batch_obj: dict[str, Any]) -> str | None:
    return (
        batch_obj.get("state")
        or batch_obj.get("metadata", {}).get("state")
        or batch_obj.get("response", {}).get("state")
    )


def _batch_dest_file_name(batch_obj: dict[str, Any]) -> str | None:
    return (
        batch_obj.get("dest", {}).get("fileName")
        or batch_obj.get("metadata", {}).get("dest", {}).get("fileName")
        or batch_obj.get("response", {}).get("dest", {}).get("fileName")
        or batch_obj.get("output", {}).get("responsesFile")
        or batch_obj.get("metadata", {}).get("output", {}).get("responsesFile")
        or batch_obj.get("response", {}).get("responsesFile")
    )


def _batch_error_message(batch_obj: dict[str, Any]) -> str | None:
    error_obj = batch_obj.get("error") or batch_obj.get("metadata", {}).get("error") or batch_obj.get("response", {}).get("error")
    if isinstance(error_obj, dict):
        return str(error_obj.get("message") or error_obj)
    if error_obj:
        return str(error_obj)
    return None


def _batch_stats(batch_obj: dict[str, Any]) -> dict[str, Any]:
    return batch_obj.get("batchStats") or batch_obj.get("metadata", {}).get("batchStats") or {}


class GeminiBatchClient:
    """Minimal requests-based Gemini Batch API client."""

    def __init__(
        self,
        *,
        api_key: str,
        api_base_url: str,
        upload_base_url: str,
        download_base_url: str,
        request_timeout_seconds: float,
    ) -> None:
        self._api_key = api_key
        self._api_base_url = api_base_url.rstrip("/")
        self._upload_base_url = upload_base_url.rstrip("/")
        self._download_base_url = download_base_url.rstrip("/")
        self._request_timeout_seconds = request_timeout_seconds
        self._session = requests.Session()
        self._session.headers.update({"x-goog-api-key": api_key})

    def upload_batch_file(self, path: Path, *, display_name: str) -> dict[str, Any]:
        start = self._session.post(
            f"{self._upload_base_url}/files",
            headers={
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(path.stat().st_size),
                "X-Goog-Upload-Header-Content-Type": "application/jsonl",
                "Content-Type": "application/json",
            },
            json={"file": {"display_name": display_name}},
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(start)
        upload_url = start.headers["X-Goog-Upload-URL"]
        finalize = self._session.post(
            upload_url,
            headers={
                "Content-Length": str(path.stat().st_size),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            data=path.read_bytes(),
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(finalize)
        return finalize.json()

    def create_batch(self, *, input_file_name: str, model: str, display_name: str) -> dict[str, Any]:
        response = self._session.post(
            f"{self._api_base_url}/models/{model}:batchGenerateContent",
            headers={"Content-Type": "application/json"},
            json={
                "batch": {
                    "display_name": display_name,
                    "input_config": {"file_name": input_file_name},
                }
            },
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(response)
        return response.json()

    def retrieve_batch(self, batch_name: str) -> dict[str, Any]:
        response = self._session.get(
            f"{self._api_base_url}/{batch_name}",
            headers={"Content-Type": "application/json"},
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(response)
        return response.json()

    def retrieve_file_content(self, file_name: str) -> str:
        response = self._session.get(
            f"{self._download_base_url}/{file_name}:download?alt=media",
            timeout=self._request_timeout_seconds,
        )
        self._raise_for_status(response)
        return response.text

    @staticmethod
    def _raise_for_status(response: requests.Response) -> None:
        if response.status_code >= 400:
            raise requests.HTTPError(
                f"Gemini error {response.status_code}: {response.text[:2000]}",
                response=response,
            )


def _download_if_needed(client: GeminiBatchClient, file_name: str, target_path: Path) -> None:
    if target_path.exists():
        return
    ensure_parent(target_path)
    target_path.write_text(client.retrieve_file_content(file_name), encoding="utf-8")


def _sync_output_file(
    *,
    output_path: Path,
    batch_name: str,
    submission_path: Path,
    failures_path: Path,
    existing_failures: set[tuple[str, str]],
    model_name: str,
) -> None:
    completed_codes = {}
    if submission_path.exists():
        for row in iter_jsonl(submission_path):
            completed_codes[str(row["task_id"])] = str(row["code"])
    for row in iter_jsonl(output_path):
        task_id = str(row.get("key") or row.get("metadata", {}).get("key") or "")
        if not task_id:
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id="",
                error=f"Batch output row missing key: {row}",
                batch_name=batch_name,
            )
            continue
        if row.get("error"):
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error=str(row["error"]),
                batch_name=batch_name,
            )
            continue
        body = row.get("response")
        if not isinstance(body, dict):
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error="Gemini batch response body missing.",
                batch_name=batch_name,
            )
            continue
        try:
            code = normalize_model_code(_extract_gemini_text(body))
        except Exception as exc:  # noqa: BLE001
            _record_failure(
                failures_path=failures_path,
                existing_failures=existing_failures,
                task_id=task_id,
                error=str(exc),
                batch_name=batch_name,
            )
            continue
        if task_id in completed_codes:
            continue
        _append_jsonl(
            submission_path,
            {
                "task_id": task_id,
                "code": code,
                "model": body.get("modelVersion") or model_name,
                "batch_name": batch_name,
            },
        )
        completed_codes[task_id] = code


def _sync_existing_batches(
    *,
    client: GeminiBatchClient,
    state: dict[str, Any],
    output_dir: Path,
    submission_path: Path,
    failures_path: Path,
    model_name: str,
) -> None:
    existing_failures = _load_failure_entries(failures_path)
    for batch in state.get("batches", []):
        batch_name = str(batch["batch_name"])
        batch_obj = client.retrieve_batch(batch_name)
        status = _batch_state(batch_obj)
        batch.update(
            {
                "status": status,
                "input_file_name": batch.get("input_file_name") or batch_obj.get("metadata", {}).get("inputConfig", {}).get("fileName"),
                "output_file_name": _batch_dest_file_name(batch_obj),
                "batch_stats": _batch_stats(batch_obj),
                "error": _batch_error_message(batch_obj),
                "updated_at": _utc_now(),
            }
        )
        write_json(_batch_object_path(output_dir, batch_name), batch_obj)
        output_file_name = _batch_dest_file_name(batch_obj)
        if output_file_name:
            output_path = _batch_output_path(output_dir, batch_name)
            _download_if_needed(client, output_file_name, output_path)
            _sync_output_file(
                output_path=output_path,
                batch_name=batch_name,
                submission_path=submission_path,
                failures_path=failures_path,
                existing_failures=existing_failures,
                model_name=model_name,
            )
        if status in {"BATCH_STATE_FAILED", "JOB_STATE_FAILED"}:
            batch_error = _batch_error_message(batch_obj) or "Unknown Gemini batch error"
            for task_id in batch.get("task_ids", []):
                _record_failure(
                    failures_path=failures_path,
                    existing_failures=existing_failures,
                    task_id=str(task_id),
                    error=batch_error,
                    batch_name=batch_name,
                )


def _submit_new_batch_if_needed(
    *,
    client: GeminiBatchClient,
    settings: GeminiBatchRunSettings,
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
    file_obj = client.upload_batch_file(input_path, display_name=f"findstatbench-gemini-batch-{batch_index}")
    file_name = str(file_obj["file"]["name"])
    batch_obj = client.create_batch(
        input_file_name=file_name,
        model=settings.model,
        display_name=f"findstatbench-gemini-{settings.model}-batch-{batch_index}",
    )
    batch_name = str(batch_obj["name"])
    state.setdefault("batches", []).append(
        {
            "batch_name": batch_name,
            "input_file_name": file_name,
            "input_file_path": str(input_path),
            "task_ids": remaining,
            "status": _batch_state(batch_obj),
            "output_file_name": _batch_dest_file_name(batch_obj),
            "batch_stats": _batch_stats(batch_obj),
            "error": _batch_error_message(batch_obj),
            "submitted_at": _utc_now(),
            "updated_at": _utc_now(),
        }
    )
    write_json(_batch_object_path(paths["output_dir"], batch_name), batch_obj)
    return batch_obj


def _build_paths(settings: GeminiBatchRunSettings) -> dict[str, Path]:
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


def run_gemini_batch_eval(settings: GeminiBatchRunSettings) -> dict[str, Any]:
    """Sync, submit, and evaluate a resumable Gemini batch run."""
    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise RuntimeError(f"Environment variable {settings.api_key_env} is not set.")

    paths = _build_paths(settings)
    ensure_dir(paths["output_dir"])
    ensure_dir(_batch_artifacts_dir(paths["output_dir"]))

    state = _load_state(paths["state"], settings, paths)
    client = GeminiBatchClient(
        api_key=api_key,
        api_base_url=settings.api_base_url,
        upload_base_url=settings.upload_base_url,
        download_base_url=settings.download_base_url,
        request_timeout_seconds=settings.request_timeout_seconds,
    )

    _sync_existing_batches(
        client=client,
        state=state,
        output_dir=paths["output_dir"],
        submission_path=paths["submission"],
        failures_path=paths["failures"],
        model_name=settings.model,
    )
    created_batch = _submit_new_batch_if_needed(client=client, settings=settings, paths=paths, state=state)
    if created_batch is not None and settings.poll_once:
        _sync_existing_batches(
            client=client,
            state=state,
            output_dir=paths["output_dir"],
            submission_path=paths["submission"],
            failures_path=paths["failures"],
            model_name=settings.model,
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
        "active_batch_names": [
            batch["batch_name"]
            for batch in state.get("batches", [])
            if batch.get("status") in ACTIVE_BATCH_STATUSES
        ],
        "terminal_batch_names": [
            batch["batch_name"]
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
        prog="run_gemini_batch_eval.py",
        description="Submit and resume Gemini Batch API runs for FindStatBench.",
    )
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--prompts", type=Path, default=defaults.closed_book_tasks_path)
    parser.add_argument("--split", type=Path, default=defaults.instance_prompts_hidden_path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-output-tokens", type=int, default=65536)
    parser.add_argument("--thinking-budget", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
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

    result = run_gemini_batch_eval(
        GeminiBatchRunSettings(
            model=args.model,
            prompts_path=args.prompts,
            split_path=args.split,
            output_dir=args.output_dir,
            max_output_tokens=args.max_output_tokens,
            thinking_budget=args.thinking_budget,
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
