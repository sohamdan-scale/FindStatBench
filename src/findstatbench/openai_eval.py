"""Run a full prompt-generation pass with OpenAI and evaluate the result."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

import requests

from findstatbench.config import EvalSettings, default_paths
from findstatbench.eval.runner import evaluate_submission
from findstatbench.utils.io import ensure_dir, ensure_parent, iter_jsonl, write_json
from findstatbench.utils.logging_utils import setup_logging


LOGGER = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You write Python benchmark solutions. "
    "Return only valid Python source code defining def solve(obj):. "
    "Do not include Markdown, prose, tests, or any surrounding explanation. "
    "Use only the Python standard library. "
    "The evaluation sandbox only allows these imports: bisect, collections, decimal, fractions, functools, heapq, itertools, math, operator, statistics. "
    "Do not import sys, os, pathlib, subprocess, requests, socket, urllib, or other modules."
)

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(slots=True)
class OpenAIRunSettings:
    """Settings for a resumable OpenAI generation + evaluation run."""

    model: str = "gpt-5-mini"
    api_base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    prompts_path: Path | None = None
    split_path: Path | None = None
    output_dir: Path | None = None
    max_output_tokens: int = 65536
    request_timeout_seconds: float = 180.0
    max_retries: int = 5
    backoff_base_seconds: float = 2.0
    sleep_seconds: float = 0.0
    reasoning_effort: str | None = "low"
    text_verbosity: str = "low"
    temperature: float | None = None
    generation_attempts_per_task: int = 3
    overwrite: bool = False
    limit: int | None = None
    python_executable: str = sys.executable
    eval_timeout_seconds: float = 2.0
    eval_memory_limit_mb: int = 256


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
        task_id = str(row["task_id"])
        codes[task_id] = str(row["code"])
    return codes


def _extract_output_text(response_json: dict[str, Any]) -> str:
    output_text = response_json.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    chunks: list[str] = []
    for item in response_json.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if not isinstance(content, dict):
                continue
            text = content.get("text")
            if isinstance(text, str) and text.strip():
                chunks.append(text)
    if chunks:
        return "\n".join(chunks)
    raise ValueError("OpenAI response did not contain any output text.")


def _strip_code_fences(text: str) -> str:
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


_BUILTIN_NAMES = set(dir(__import__("builtins")))


def _defines_solve(tree: ast.Module) -> bool:
    return any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body)


def _prefix_is_code(tree: ast.Module) -> bool:
    """Top-level statements outside defs/classes may only read names bound by then.

    Rejects prose that happens to parse, e.g. `result = sum(partition) - partition[0]`.
    """
    bound = set(_BUILTIN_NAMES)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
            continue
        local = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local.add(sub.id)
            elif isinstance(sub, ast.arg):
                local.add(sub.arg)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in bound | local:
                return False
        bound |= local
    return True


def normalize_model_code(text: str) -> str:
    """Normalize model output into raw Python code.

    Keeps code written above `def solve(` (imports, helpers, constants): the earliest line from
    which the rest parses, defines solve at top level, and reads no unbound names. Falls back to
    slicing at `def solve(` when no such line exists.
    """
    sliced = _slice_at_solve(text)
    lines = _strip_code_fences(text).splitlines(keepends=True)
    solve_line = next((i for i, line in enumerate(lines) if "def solve(" in line), None)
    if solve_line is None:
        return sliced
    for start in range(solve_line + 1):
        chunk = "".join(lines[start:]).strip()
        try:
            tree = ast.parse(chunk)
        except SyntaxError:
            continue
        if _defines_solve(tree) and _prefix_is_code(tree):
            return chunk
    return sliced


def _slice_at_solve(text: str) -> str:
    """Keep only the text from `def solve(` onward."""
    candidate = _strip_code_fences(text)

    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("code"), str):
            candidate = str(payload["code"]).strip()

    solve_index = candidate.find("def solve(")
    if solve_index != -1:
        candidate = candidate[solve_index:]

    candidate = candidate.strip()
    if "def solve(" not in candidate:
        raise ValueError("Model output did not define def solve(obj):")
    return candidate


def _assert_parses_as_python(code: str) -> None:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Generated code is not valid Python: {exc.msg}") from exc


def _usage_from_response(response_json: dict[str, Any]) -> dict[str, int]:
    usage = response_json.get("usage", {})
    if not isinstance(usage, dict):
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    return {
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }


class OpenAIResponsesClient:
    """Small requests-based client for the OpenAI Responses API."""

    def __init__(
        self,
        *,
        api_key: str,
        api_base_url: str,
        request_timeout_seconds: float,
        max_retries: int,
        backoff_base_seconds: float,
    ) -> None:
        self._request_timeout_seconds = request_timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._endpoint = api_base_url.rstrip("/") + "/responses"
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def create_response(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str,
        max_output_tokens: int,
        reasoning_effort: str | None,
        text_verbosity: str,
        temperature: float | None,
        metadata: dict[str, str],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "instructions": system_prompt,
            "input": prompt,
            "max_output_tokens": max_output_tokens,
            "store": False,
            "metadata": metadata,
            "temperature": temperature,
            "text": {
                "format": {"type": "text"},
                "verbosity": text_verbosity,
            },
        }
        if reasoning_effort is not None:
            payload["reasoning"] = {"effort": reasoning_effort}
        if temperature is not None:
            payload["temperature"] = temperature

        last_error: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._session.post(
                    self._endpoint,
                    data=json.dumps(payload),
                    timeout=self._request_timeout_seconds,
                )
                if response.status_code in {408, 409, 429, 500, 502, 503, 504}:
                    raise requests.HTTPError(
                        f"Transient OpenAI error {response.status_code}: {response.text[:500]}",
                        response=response,
                    )
                if response.status_code >= 400:
                    raise requests.HTTPError(
                        f"OpenAI error {response.status_code}: {response.text[:2000]}",
                        response=response,
                    )
                return response.json()
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_error = exc
                response = getattr(exc, "response", None)
                status_code = getattr(response, "status_code", None)
                if isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in {408, 409, 429}:
                    break
                if attempt >= self._max_retries:
                    break
                sleep_seconds = self._backoff_base_seconds ** (attempt - 1)
                LOGGER.warning(
                    "OpenAI request failed on attempt %s/%s; retrying in %.1fs: %s",
                    attempt,
                    self._max_retries,
                    sleep_seconds,
                    exc,
                )
                time.sleep(sleep_seconds)
        raise RuntimeError(f"OpenAI request failed after {self._max_retries} attempts: {last_error}") from last_error


def _iter_prompt_rows(prompts_path: Path, limit: int | None) -> Iterable[dict[str, Any]]:
    count = 0
    for row in iter_jsonl(prompts_path):
        yield row
        count += 1
        if limit is not None and count >= limit:
            break


def _default_output_dir(paths_root: Path, model: str) -> Path:
    safe_model = model.replace("/", "_")
    return paths_root / "data" / "benchmark" / "runs" / safe_model


def _build_run_paths(settings: OpenAIRunSettings) -> dict[str, Path]:
    paths = default_paths()
    prompts_path = settings.prompts_path or paths.closed_book_tasks_path
    split_path = settings.split_path or paths.instance_prompts_hidden_path
    output_dir = settings.output_dir or _default_output_dir(paths.root, settings.model)
    responses_dir = output_dir / "responses"
    return {
        "prompts": prompts_path,
        "split": split_path,
        "output_dir": output_dir,
        "responses_dir": responses_dir,
        "submission": output_dir / "submission.jsonl",
        "failures": output_dir / "failures.jsonl",
        "generation_report": output_dir / "generation_report.json",
        "evaluation_report": output_dir / "evaluation_report.json",
    }


def _task_split_manifest_path(output_dir: Path) -> Path:
    return output_dir / "smoke_split_tasks.jsonl"


def _filtered_hidden_split_path(output_dir: Path) -> Path:
    return output_dir / "smoke_hidden_instances.jsonl"


def _response_incomplete_due_to_max_output_tokens(response_json: dict[str, Any]) -> bool:
    return (
        str(response_json.get("status")) == "incomplete"
        and str((response_json.get("incomplete_details") or {}).get("reason")) == "max_output_tokens"
    )


def _generate_code_for_task(
    *,
    client: OpenAIResponsesClient,
    settings: OpenAIRunSettings,
    task_id: str,
    prompt: str,
    response_dump_path: Path,
) -> tuple[str, dict[str, int]]:
    last_error: Exception | None = None
    max_output_tokens = settings.max_output_tokens
    usage_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    for attempt in range(1, settings.generation_attempts_per_task + 1):
        response_json = client.create_response(
            model=settings.model,
            prompt=prompt,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            max_output_tokens=max_output_tokens,
            reasoning_effort=settings.reasoning_effort,
            text_verbosity=settings.text_verbosity,
            temperature=settings.temperature,
            metadata={
                "task_id": task_id,
                "dataset": "findstatbench",
            },
        )
        response_dump_path.write_text(json.dumps(response_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        usage = _usage_from_response(response_json)
        for key in usage_totals:
            usage_totals[key] += usage[key]

        try:
            code = normalize_model_code(_extract_output_text(response_json))
            _assert_parses_as_python(code)
            return code, usage_totals
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if _response_incomplete_due_to_max_output_tokens(response_json) and attempt < settings.generation_attempts_per_task:
                # fixed budget: retry at the same max_output_tokens instead of doubling past the cap
                LOGGER.warning(
                    "Retrying %s after incomplete max_output_tokens response at %s tokens (attempt %s/%s).",
                    task_id,
                    max_output_tokens,
                    attempt + 1,
                    settings.generation_attempts_per_task,
                )
                continue
            raise

    raise RuntimeError(f"Failed to generate valid code for {task_id}: {last_error}") from last_error


def run_openai_full_eval(settings: OpenAIRunSettings) -> dict[str, Any]:
    """Generate code for every task prompt and evaluate it."""
    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise RuntimeError(f"Environment variable {settings.api_key_env} is not set.")

    paths = _build_run_paths(settings)
    ensure_dir(paths["output_dir"])
    ensure_dir(paths["responses_dir"])

    if settings.overwrite:
        if paths["responses_dir"].exists():
            shutil.rmtree(paths["responses_dir"])
            ensure_dir(paths["responses_dir"])
        for key in ("submission", "failures", "generation_report", "evaluation_report"):
            if paths[key].exists():
                paths[key].unlink()

    existing_codes = _load_submission_codes(paths["submission"])
    completed_task_ids = set(existing_codes)
    client = OpenAIResponsesClient(
        api_key=api_key,
        api_base_url=settings.api_base_url,
        request_timeout_seconds=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
        backoff_base_seconds=settings.backoff_base_seconds,
    )

    started_at = _utc_now()
    attempted = 0
    generated = 0
    skipped = 0
    failed = 0
    usage_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    for row in _iter_prompt_rows(paths["prompts"], settings.limit):
        task_id = str(row["task_id"])
        prompt = str(row["prompt"])
        response_dump_path = paths["responses_dir"] / f"{task_id.replace(':', '__')}.json"

        if task_id in completed_task_ids and response_dump_path.exists() and not settings.overwrite:
            skipped += 1
            continue
        if task_id in completed_task_ids and not settings.overwrite:
            skipped += 1
            continue

        attempted += 1
        LOGGER.info("Generating solution for %s", task_id)
        try:
            code, usage = _generate_code_for_task(
                client=client,
                settings=settings,
                task_id=task_id,
                prompt=prompt,
                response_dump_path=response_dump_path,
            )
            _append_jsonl(
                paths["submission"],
                {
                    "task_id": task_id,
                    "code": code,
                    "model": settings.model,
                },
            )
            for key in usage_totals:
                usage_totals[key] += usage[key]
            completed_task_ids.add(task_id)
            generated += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            LOGGER.exception("Generation failed for %s", task_id)
            _append_jsonl(
                paths["failures"],
                {
                    "task_id": task_id,
                    "error": str(exc),
                    "timestamp": _utc_now(),
                },
            )
        if settings.sleep_seconds > 0:
            time.sleep(settings.sleep_seconds)

    generation_report = {
        "model": settings.model,
        "prompts_path": str(paths["prompts"]),
        "split_path": str(paths["split"]),
        "submission_path": str(paths["submission"]),
        "responses_dir": str(paths["responses_dir"]),
        "failures_path": str(paths["failures"]),
        "started_at": started_at,
        "finished_at": _utc_now(),
        "attempted_generation_calls": attempted,
        "generated_task_count": generated,
        "skipped_existing_task_count": skipped,
        "generation_failure_count": failed,
        "usage": usage_totals,
    }
    write_json(paths["generation_report"], generation_report)

    evaluation_split_path = paths["split"]
    if settings.limit is not None:
        generated_task_ids = sorted(_load_submission_codes(paths["submission"]))
        if generated_task_ids:
            hidden_task_ids = set(generated_task_ids)
            filtered_split_path = _filtered_hidden_split_path(paths["output_dir"])
            with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=paths["output_dir"]) as handle:
                for row in iter_jsonl(paths["split"]):
                    if str(row.get("task_id")) not in hidden_task_ids:
                        continue
                    handle.write(_json_dumps(row))
                    handle.write("\n")
                temp_split_path = Path(handle.name)
            temp_split_path.replace(filtered_split_path)
            evaluation_split_path = filtered_split_path
    elif paths["split"] == default_paths().instance_prompts_hidden_path:
        generated_task_ids = sorted(_load_submission_codes(paths["submission"]))
        if generated_task_ids:
            split_manifest_path = _task_split_manifest_path(paths["output_dir"])
            split_rows = [{"task_id": task_id} for task_id in generated_task_ids]
            with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=paths["output_dir"]) as handle:
                for row in split_rows:
                    handle.write(_json_dumps(row))
                    handle.write("\n")
                temp_manifest_path = Path(handle.name)
            temp_manifest_path.replace(split_manifest_path)
            evaluation_split_path = split_manifest_path

    evaluation = evaluate_submission(
        submission=str(paths["submission"]),
        split_path=str(evaluation_split_path),
        settings=EvalSettings(
            timeout_seconds=settings.eval_timeout_seconds,
            memory_limit_mb=settings.eval_memory_limit_mb,
            python_executable=settings.python_executable,
        ),
    )
    write_json(paths["evaluation_report"], evaluation)

    return {
        "generation_report_path": str(paths["generation_report"]),
        "evaluation_report_path": str(paths["evaluation_report"]),
        "submission_path": str(paths["submission"]),
        "failures_path": str(paths["failures"]),
        "generation": generation_report,
        "evaluation": evaluation["aggregate"],
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the OpenAI full-run helper."""
    paths = default_paths()
    parser = argparse.ArgumentParser(
        prog="run_gpt5mini_eval.py",
        description="Generate one solution per FindStatBench task with OpenAI and evaluate the result.",
    )
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--prompts", type=Path, default=paths.closed_book_tasks_path)
    parser.add_argument("--split", type=Path, default=paths.instance_prompts_hidden_path)
    parser.add_argument("--output-dir", type=Path, help="Directory for submission, response dumps, and reports.")
    parser.add_argument("--max-output-tokens", type=int, default=65536)
    parser.add_argument("--request-timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--backoff-base-seconds", type=float, default=2.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"], default="low")
    parser.add_argument("--text-verbosity", choices=["low", "medium", "high"], default="low")
    parser.add_argument("--temperature", type=float, help="Sampling temperature. Leave unset for GPT-5 family compatibility.")
    parser.add_argument("--generation-attempts-per-task", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Generate for only the first N tasks.")
    parser.add_argument("--overwrite", action="store_true", help="Start a fresh run in the output directory.")
    parser.add_argument("--python-executable", default=os.environ.get("PYTHON", sys.executable))
    parser.add_argument("--eval-timeout", type=float, default=2.0)
    parser.add_argument("--eval-memory-limit-mb", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    result = run_openai_full_eval(
        OpenAIRunSettings(
            model=args.model,
            prompts_path=args.prompts,
            split_path=args.split,
            output_dir=args.output_dir,
            max_output_tokens=args.max_output_tokens,
            request_timeout_seconds=args.request_timeout,
            max_retries=args.max_retries,
            backoff_base_seconds=args.backoff_base_seconds,
            sleep_seconds=args.sleep_seconds,
            reasoning_effort=args.reasoning_effort,
            text_verbosity=args.text_verbosity,
            temperature=args.temperature,
            generation_attempts_per_task=args.generation_attempts_per_task,
            overwrite=args.overwrite,
            limit=args.limit,
            python_executable=args.python_executable,
            eval_timeout_seconds=args.eval_timeout,
            eval_memory_limit_mb=args.eval_memory_limit_mb,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
