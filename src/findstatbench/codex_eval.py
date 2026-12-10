"""Run a full prompt-generation pass with plan-backed Codex and evaluate the result."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

from findstatbench.config import EvalSettings, default_paths
from findstatbench.eval.runner import evaluate_submission
from findstatbench.openai_eval import normalize_model_code
from findstatbench.utils.io import ensure_dir, ensure_parent, iter_jsonl, write_json
from findstatbench.utils.logging_utils import setup_logging


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class CodexRunSettings:
    """Settings for a resumable Codex-plan generation + evaluation run."""

    model: str = "gpt-5.4-mini"
    prompts_path: Path | None = None
    split_path: Path | None = None
    output_dir: Path | None = None
    helper_script: Path | None = None
    codex_workdir: Path | None = None
    codex_sandbox: str = "read-only"
    task_timeout_seconds: float = 900.0
    generation_attempts_per_task: int = 1
    parallel_workers: int = 3
    reasoning_effort: str | None = "medium"
    ephemeral: bool = True
    sleep_seconds: float = 0.0
    overwrite: bool = False
    limit: int | None = None
    allow_unsupported_model: bool = False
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
        codes[str(row["task_id"])] = str(row["code"])
    return codes


def _iter_prompt_rows(prompts_path: Path, limit: int | None) -> Iterable[dict[str, Any]]:
    count = 0
    for row in iter_jsonl(prompts_path):
        yield row
        count += 1
        if limit is not None and count >= limit:
            break


def _default_output_dir(paths_root: Path, model: str) -> Path:
    safe_model = model.replace("/", "_")
    return paths_root / "data" / "benchmark" / "runs" / f"codex-{safe_model}"


def _default_helper_script(paths_root: Path) -> Path:
    return paths_root.parent / "codex-plan-run.sh"


def _build_run_paths(settings: CodexRunSettings) -> dict[str, Path]:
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


def _assert_parses_as_python(code: str) -> None:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Generated code is not valid Python: {exc.msg}") from exc


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _write_generation_report(
    *,
    path: Path,
    settings: CodexRunSettings,
    run_paths: dict[str, Path],
    started_at: str,
    attempted: int,
    generated: int,
    skipped: int,
    failed: int,
) -> dict[str, Any]:
    report = {
        "model": settings.model,
        "mode": "codex-plan",
        "prompts_path": str(run_paths["prompts"]),
        "split_path": str(run_paths["split"]),
        "submission_path": str(run_paths["submission"]),
        "responses_dir": str(run_paths["responses_dir"]),
        "failures_path": str(run_paths["failures"]),
        "helper_script": str((settings.helper_script or _default_helper_script(default_paths().root)).resolve()),
        "codex_workdir": str((settings.codex_workdir or default_paths().root).resolve()),
        "codex_sandbox": settings.codex_sandbox,
        "reasoning_effort": settings.reasoning_effort,
        "ephemeral": settings.ephemeral,
        "parallel_workers": settings.parallel_workers,
        "task_timeout_seconds": settings.task_timeout_seconds,
        "allow_unsupported_model": settings.allow_unsupported_model,
        "started_at": started_at,
        "updated_at": _utc_now(),
        "attempted_generation_calls": attempted,
        "generated_task_count": generated,
        "skipped_existing_task_count": skipped,
        "generation_failure_count": failed,
        "limit": settings.limit,
    }
    write_json(path, report)
    return report


def _run_codex_prompt(
    *,
    settings: CodexRunSettings,
    prompt: str,
    response_dump_path: Path,
) -> str:
    helper_script = (settings.helper_script or _default_helper_script(default_paths().root)).resolve()
    codex_workdir = (settings.codex_workdir or default_paths().root).resolve()
    if not helper_script.exists():
        raise FileNotFoundError(f"Codex helper script does not exist: {helper_script}")

    command = [
        str(helper_script),
        "-m",
        settings.model,
        "-s",
        settings.codex_sandbox,
        "-C",
        str(codex_workdir),
    ]
    if settings.reasoning_effort:
        command.extend(["--reasoning-effort", settings.reasoning_effort])
    if settings.ephemeral:
        command.append("--ephemeral")
    env = os.environ.copy()
    if settings.allow_unsupported_model:
        env["ALLOW_UNSUPPORTED_MODEL"] = "1"

    last_error: Exception | None = None
    for attempt in range(1, settings.generation_attempts_per_task + 1):
        started_at = _utc_now()
        try:
            completed = subprocess.run(
                command,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=settings.task_timeout_seconds,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            payload = {
                "attempt": attempt,
                "command": command,
                "started_at": started_at,
                "finished_at": _utc_now(),
                "stdout": _coerce_text(exc.stdout),
                "stderr": _coerce_text(exc.stderr),
                "timeout_seconds": settings.task_timeout_seconds,
            }
            response_dump_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            last_error = RuntimeError(f"Codex generation timed out after {settings.task_timeout_seconds:.1f}s")
        else:
            payload = {
                "attempt": attempt,
                "command": command,
                "started_at": started_at,
                "finished_at": _utc_now(),
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
            response_dump_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            if completed.returncode != 0:
                stderr = completed.stderr.strip() or completed.stdout.strip()
                last_error = RuntimeError(f"Codex helper failed with exit code {completed.returncode}: {stderr}")
            else:
                code = normalize_model_code(completed.stdout)
                _assert_parses_as_python(code)
                return code

        if attempt < settings.generation_attempts_per_task:
            LOGGER.warning(
                "Retrying Codex generation after attempt %s/%s failed.",
                attempt,
                settings.generation_attempts_per_task,
            )
            if settings.sleep_seconds > 0:
                time.sleep(settings.sleep_seconds)

    raise RuntimeError(f"Failed to generate valid code with Codex: {last_error}") from last_error


def run_codex_full_eval(settings: CodexRunSettings) -> dict[str, Any]:
    """Generate code for every task prompt via Codex plan usage and evaluate the result."""
    run_paths = _build_run_paths(settings)
    ensure_dir(run_paths["output_dir"])
    ensure_dir(run_paths["responses_dir"])

    if settings.overwrite:
        if run_paths["responses_dir"].exists():
            shutil.rmtree(run_paths["responses_dir"])
            ensure_dir(run_paths["responses_dir"])
        for key in ("submission", "failures", "generation_report", "evaluation_report"):
            if run_paths[key].exists():
                run_paths[key].unlink()

    existing_codes = _load_submission_codes(run_paths["submission"])
    completed_task_ids = set(existing_codes)

    started_at = _utc_now()
    attempted = 0
    generated = 0
    skipped = 0
    failed = 0

    _write_generation_report(
        path=run_paths["generation_report"],
        settings=settings,
        run_paths=run_paths,
        started_at=started_at,
        attempted=attempted,
        generated=generated,
        skipped=skipped,
        failed=failed,
    )

    pending_rows: list[dict[str, Any]] = []
    for row in _iter_prompt_rows(run_paths["prompts"], settings.limit):
        task_id = str(row["task_id"])
        if task_id in completed_task_ids and not settings.overwrite:
            skipped += 1
        else:
            pending_rows.append(row)

    _write_generation_report(
        path=run_paths["generation_report"],
        settings=settings,
        run_paths=run_paths,
        started_at=started_at,
        attempted=attempted,
        generated=generated,
        skipped=skipped,
        failed=failed,
    )

    max_workers = max(1, settings.parallel_workers)
    futures: dict[Future[tuple[str, str]], str] = {}
    next_index = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        while next_index < len(pending_rows) or futures:
            while next_index < len(pending_rows) and len(futures) < max_workers:
                row = pending_rows[next_index]
                next_index += 1
                task_id = str(row["task_id"])
                prompt = str(row["prompt"])
                response_dump_path = run_paths["responses_dir"] / f"{task_id.replace(':', '__')}.json"
                attempted += 1
                LOGGER.info("Generating solution for %s", task_id)
                future = executor.submit(
                    _run_codex_prompt,
                    settings=settings,
                    prompt=prompt,
                    response_dump_path=response_dump_path,
                )
                futures[future] = task_id

            done, _ = wait(futures.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                task_id = futures.pop(future)
                try:
                    code = future.result()
                    _append_jsonl(
                        run_paths["submission"],
                        {
                            "task_id": task_id,
                            "code": code,
                            "model": settings.model,
                            "provider": "codex-plan",
                        },
                    )
                    completed_task_ids.add(task_id)
                    generated += 1
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    LOGGER.exception("Generation failed for %s", task_id)
                    _append_jsonl(
                        run_paths["failures"],
                        {
                            "task_id": task_id,
                            "error": str(exc),
                            "timestamp": _utc_now(),
                        },
                    )
                _write_generation_report(
                    path=run_paths["generation_report"],
                    settings=settings,
                    run_paths=run_paths,
                    started_at=started_at,
                    attempted=attempted,
                    generated=generated,
                    skipped=skipped,
                    failed=failed,
                )
                if settings.sleep_seconds > 0:
                    time.sleep(settings.sleep_seconds)

    evaluation_split_path = run_paths["split"]
    generated_task_ids = sorted(_load_submission_codes(run_paths["submission"]))
    if settings.limit is not None:
        if generated_task_ids:
            hidden_task_ids = set(generated_task_ids)
            filtered_split_path = _filtered_hidden_split_path(run_paths["output_dir"])
            with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=run_paths["output_dir"]) as handle:
                for row in iter_jsonl(run_paths["split"]):
                    if str(row.get("task_id")) not in hidden_task_ids:
                        continue
                    handle.write(_json_dumps(row))
                    handle.write("\n")
                temp_split_path = Path(handle.name)
            temp_split_path.replace(filtered_split_path)
            evaluation_split_path = filtered_split_path
    elif run_paths["split"] == default_paths().instance_prompts_hidden_path:
        if generated_task_ids:
            split_manifest_path = _task_split_manifest_path(run_paths["output_dir"])
            with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=run_paths["output_dir"]) as handle:
                for task_id in generated_task_ids:
                    handle.write(_json_dumps({"task_id": task_id}))
                    handle.write("\n")
                temp_manifest_path = Path(handle.name)
            temp_manifest_path.replace(split_manifest_path)
            evaluation_split_path = split_manifest_path

    evaluation = evaluate_submission(
        submission=str(run_paths["submission"]),
        split_path=str(evaluation_split_path),
        settings=EvalSettings(
            timeout_seconds=settings.eval_timeout_seconds,
            memory_limit_mb=settings.eval_memory_limit_mb,
            python_executable=settings.python_executable,
        ),
    )
    write_json(run_paths["evaluation_report"], evaluation)

    generation_report = _write_generation_report(
        path=run_paths["generation_report"],
        settings=settings,
        run_paths=run_paths,
        started_at=started_at,
        attempted=attempted,
        generated=generated,
        skipped=skipped,
        failed=failed,
    )

    return {
        "generation_report_path": str(run_paths["generation_report"]),
        "evaluation_report_path": str(run_paths["evaluation_report"]),
        "submission_path": str(run_paths["submission"]),
        "failures_path": str(run_paths["failures"]),
        "generation": generation_report,
        "evaluation": evaluation["aggregate"],
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the Codex full-run helper."""
    paths = default_paths()
    parser = argparse.ArgumentParser(
        prog="run_codex_eval.py",
        description="Generate one solution per FindStatBench task with plan-backed Codex and evaluate the result.",
    )
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--prompts", type=Path, default=paths.closed_book_tasks_path)
    parser.add_argument("--split", type=Path, default=paths.instance_prompts_hidden_path)
    parser.add_argument("--output-dir", type=Path, help="Directory for submission, response dumps, and reports.")
    parser.add_argument("--helper-script", type=Path, default=_default_helper_script(paths.root))
    parser.add_argument("--codex-workdir", type=Path, default=paths.root)
    parser.add_argument("--codex-sandbox", choices=["read-only", "workspace-write", "danger-full-access"], default="read-only")
    parser.add_argument("--task-timeout", type=float, default=900.0)
    parser.add_argument("--generation-attempts-per-task", type=int, default=1)
    parser.add_argument("--parallel-workers", type=int, default=3)
    parser.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high", "xhigh"], default="medium")
    parser.add_argument("--ephemeral", action="store_true", default=True)
    parser.add_argument("--no-ephemeral", action="store_false", dest="ephemeral")
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--limit", type=int, help="Generate for only the first N tasks.")
    parser.add_argument("--overwrite", action="store_true", help="Start a fresh run in the output directory.")
    parser.add_argument("--allow-unsupported-model", action="store_true", help="Pass ALLOW_UNSUPPORTED_MODEL=1 to the helper script.")
    parser.add_argument("--python-executable", default=os.environ.get("PYTHON", sys.executable))
    parser.add_argument("--eval-timeout", type=float, default=2.0)
    parser.add_argument("--eval-memory-limit-mb", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    result = run_codex_full_eval(
        CodexRunSettings(
            model=args.model,
            prompts_path=args.prompts,
            split_path=args.split,
            output_dir=args.output_dir,
            helper_script=args.helper_script,
            codex_workdir=args.codex_workdir,
            codex_sandbox=args.codex_sandbox,
            task_timeout_seconds=args.task_timeout,
            generation_attempts_per_task=args.generation_attempts_per_task,
            parallel_workers=args.parallel_workers,
            reasoning_effort=args.reasoning_effort,
            ephemeral=args.ephemeral,
            sleep_seconds=args.sleep_seconds,
            overwrite=args.overwrite,
            limit=args.limit,
            allow_unsupported_model=args.allow_unsupported_model,
            python_executable=args.python_executable,
            eval_timeout_seconds=args.eval_timeout,
            eval_memory_limit_mb=args.eval_memory_limit_mb,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
