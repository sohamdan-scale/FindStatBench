"""Constrained subprocess execution for model-generated code."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any, Iterable, Mapping

from findstatbench.config import EvalSettings
from findstatbench.utils.object_forms import input_forms


CHILD_SCRIPT = r"""
import contextlib
import io
import json
import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)
payload = json.loads(sys.stdin.read())
code = payload["code"]
cases = payload["cases"]
allowed_imports = set(payload["allowed_imports"])
memory_limit_mb = payload.get("memory_limit_mb")
cpu_seconds = int(payload["task_cap_seconds"])

try:
    import resource  # type: ignore
except Exception:
    resource = None

if resource is not None:
    try:
        if memory_limit_mb and hasattr(resource, "RLIMIT_AS"):
            memory_bytes = int(memory_limit_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    except Exception:
        pass  # not supported on macOS
    try:
        if hasattr(resource, "RLIMIT_CPU"):
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except Exception:
        pass

def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in allowed_imports:
        raise ImportError(f"Import not allowed: {name}")
    return __import__(name, globals, locals, fromlist, level)

safe_builtins = {
    "__import__": _guarded_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "Exception": Exception,
    "filter": filter,
    "float": float,
    "int": int,
    "NameError": __import__("builtins").NameError,
    "UnboundLocalError": __import__("builtins").UnboundLocalError,
    "FloatingPointError": __import__("builtins").FloatingPointError,
    "EOFError": __import__("builtins").EOFError,
    "ImportError": __import__("builtins").ImportError,
    "ModuleNotFoundError": __import__("builtins").ModuleNotFoundError,
    "MemoryError": __import__("builtins").MemoryError,
    "OSError": __import__("builtins").OSError,
    "SyntaxError": __import__("builtins").SyntaxError,
    "SystemError": __import__("builtins").SystemError,
    "UnicodeError": __import__("builtins").UnicodeError,
    "UnicodeDecodeError": __import__("builtins").UnicodeDecodeError,
    "UnicodeEncodeError": __import__("builtins").UnicodeEncodeError,
    "BufferError": __import__("builtins").BufferError,
    "GeneratorExit": __import__("builtins").GeneratorExit,
    "StopAsyncIteration": __import__("builtins").StopAsyncIteration,
    "Warning": __import__("builtins").Warning,
    "DeprecationWarning": __import__("builtins").DeprecationWarning,
    "RuntimeWarning": __import__("builtins").RuntimeWarning,
    "UserWarning": __import__("builtins").UserWarning,
    "Ellipsis": __import__("builtins").Ellipsis,
    "id": __import__("builtins").id,
    "globals": __import__("builtins").globals,
    "locals": __import__("builtins").locals,
    "vars": __import__("builtins").vars,
    "dir": __import__("builtins").dir,
    "setattr": __import__("builtins").setattr,
    "delattr": __import__("builtins").delattr,
    "isinstance": __import__("builtins").isinstance,
    "issubclass": __import__("builtins").issubclass,
    "type": __import__("builtins").type,
    "object": __import__("builtins").object,
    "bytes": __import__("builtins").bytes,
    "bytearray": __import__("builtins").bytearray,
    "next": __import__("builtins").next,
    "iter": __import__("builtins").iter,
    "frozenset": __import__("builtins").frozenset,
    "divmod": __import__("builtins").divmod,
    "ord": __import__("builtins").ord,
    "chr": __import__("builtins").chr,
    "print": __import__("builtins").print,
    "repr": __import__("builtins").repr,
    "hash": __import__("builtins").hash,
    "bin": __import__("builtins").bin,
    "hex": __import__("builtins").hex,
    "oct": __import__("builtins").oct,
    "slice": __import__("builtins").slice,
    "complex": __import__("builtins").complex,
    "format": __import__("builtins").format,
    "callable": __import__("builtins").callable,
    "hasattr": __import__("builtins").hasattr,
    "getattr": __import__("builtins").getattr,
    "super": __import__("builtins").super,
    "property": __import__("builtins").property,
    "staticmethod": __import__("builtins").staticmethod,
    "classmethod": __import__("builtins").classmethod,
    "ascii": __import__("builtins").ascii,
    "__build_class__": __import__("builtins").__build_class__,
    "BaseException": __import__("builtins").BaseException,
    "ArithmeticError": __import__("builtins").ArithmeticError,
    "AssertionError": __import__("builtins").AssertionError,
    "AttributeError": __import__("builtins").AttributeError,
    "IndexError": __import__("builtins").IndexError,
    "KeyError": __import__("builtins").KeyError,
    "LookupError": __import__("builtins").LookupError,
    "NotImplementedError": __import__("builtins").NotImplementedError,
    "OverflowError": __import__("builtins").OverflowError,
    "RecursionError": __import__("builtins").RecursionError,
    "RuntimeError": __import__("builtins").RuntimeError,
    "StopIteration": __import__("builtins").StopIteration,
    "ZeroDivisionError": __import__("builtins").ZeroDivisionError,
    "NotImplemented": __import__("builtins").NotImplemented,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "zip": zip,
}

safe_globals = {"__builtins__": safe_builtins, "__name__": "submission"}

def _jsonable(value):
    if isinstance(value, bool):
        return {"kind": "bool", "value": int(value)}
    if isinstance(value, int):
        return {"kind": "int", "value": value}
    if isinstance(value, str):
        return {"kind": "str", "value": value}
    if isinstance(value, tuple):
        return {"kind": "sequence", "value": [_jsonable(v)["value"] if isinstance(_jsonable(v), dict) and "value" in _jsonable(v) and _jsonable(v)["kind"] in {"bool","int","str"} else _coerce(v) for v in value]}
    if isinstance(value, list):
        return {"kind": "sequence", "value": [_coerce(v) for v in value]}
    if isinstance(value, dict):
        try:
            return {"kind": "mapping", "value": {str(k): _coerce(v) for k, v in value.items()}}
        except Exception:
            return {"kind": "repr", "value": repr(value)}
    return {"kind": "repr", "value": repr(value)}

def _coerce(value):
    if isinstance(value, (bool, int, str)):
        return int(value) if isinstance(value, bool) else value
    if isinstance(value, tuple):
        return [_coerce(v) for v in value]
    if isinstance(value, list):
        return [_coerce(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _coerce(v) for k, v in value.items()}
    return repr(value)

stdout = io.StringIO()
stderr = io.StringIO()

results = []
with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
    try:
        exec(compile(code, "<submission>", "exec"), safe_globals, safe_globals)
        solve = safe_globals.get("solve")
        if not callable(solve):
            raise RuntimeError("Submission did not define a callable solve(obj).")
        import signal as _signal
        class _InstanceTimeout(BaseException):
            pass
        def _on_prof(signum, frame):
            raise _InstanceTimeout()
        _signal.signal(_signal.SIGPROF, _on_prof)
        _per = float(payload["per_instance_seconds"])
        def _materialize(form):
            value, sets = form["value"], form.get("sets")
            if sets == "set_partition":
                return set(frozenset(block) for block in value)
            if sets == "ordered_set_partition":
                return [frozenset(block) for block in value]
            return value
        for case in cases:
            # an input may come in several forms; the first one solve() accepts without raising is scored
            forms = case.get("forms") or [{"value": case["input"]}]
            item = None
            for _form in forms:
                try:
                    _arg = _materialize(_form)
                    _signal.setitimer(_signal.ITIMER_PROF, _per)
                    try:
                        output = solve(_arg)
                    finally:
                        _signal.setitimer(_signal.ITIMER_PROF, 0)
                    item = {"ok": True, "result": _jsonable(output), "error": None}
                    break
                except _InstanceTimeout:
                    item = {"ok": False, "result": None, "error": "InstanceTimeout"}
                    break
                except Exception as exc:
                    if item is None:  # report the error of the first form
                        item = {"ok": False, "result": None, "error": f"{type(exc).__name__}: {exc}"}
            results.append(item)
            sys.__stdout__.write("R:" + json.dumps(item) + "\n")
            sys.__stdout__.flush()
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        results = [{"ok": False, "result": None, "error": message} for _ in cases]

print(json.dumps({"results": results, "captured_stdout": stdout.getvalue(), "captured_stderr": stderr.getvalue()}))
"""


ALLOWED_IMPORTS = {
    "bisect",
    "collections",
    "decimal",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "operator",
    "statistics",
    # more pure-computation modules, and CPython's internal big-int helper
    "abc",
    "array",
    "cmath",
    "copy",
    "dataclasses",
    "enum",
    "numbers",
    "random",
    "re",
    "string",
    "typing",
    "_pylong",
}


def _case_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    evaluation_input = row["evaluation_input"]
    if evaluation_input.get("parsed") is not None:
        input_value = evaluation_input["parsed"]
    else:
        input_value = evaluation_input["normalized"]
    payload = {"input": input_value}
    forms = input_forms(evaluation_input)  # forms to try, in order, for an unparsed input
    if forms:
        payload["forms"] = forms
    return payload


def _parse_results(stdout: str, n: int, fallback_error: str) -> list[dict[str, Any]]:
    """Final JSON line if complete; otherwise the per-instance R: lines, padded with fallback_error."""
    lines = stdout.splitlines()
    if lines:
        try:
            final = json.loads(lines[-1])
            if isinstance(final, dict) and len(final.get("results", [])) == n:
                return final["results"]
        except ValueError:
            pass
    partial = []
    for line in lines:
        if line.startswith("R:"):
            try:
                partial.append(json.loads(line[2:]))
            except ValueError:  # e.g. an int too large for the parent to read
                partial.append({"ok": False, "result": None, "error": "ValueError: result could not be read"})
    return partial + [{"ok": False, "result": None, "error": fallback_error}] * (n - len(partial))


def run_code_in_sandbox(
    code: str,
    rows: Iterable[Mapping[str, Any]],
    settings: EvalSettings,
) -> dict[str, Any]:
    """Execute `solve(obj)` on each row: settings.per_instance_seconds of CPU per instance, and
    a task cap of per_instance_seconds x instances + task_overhead_seconds, which only a process
    that is already over budget can reach. An instance over budget fails alone ("InstanceTimeout");
    instances not reached before the task cap fail as "TaskTimeout"."""
    cases = [_case_payload(row) for row in rows]
    task_cap = int(settings.per_instance_seconds * len(cases) + settings.task_overhead_seconds)
    payload = {
        "code": code,
        "cases": cases,
        "allowed_imports": sorted(ALLOWED_IMPORTS),
        "memory_limit_mb": settings.memory_limit_mb,
        "timeout_seconds": settings.timeout_seconds,
        "per_instance_seconds": settings.per_instance_seconds,
        "task_cap_seconds": task_cap,
    }
    command = [settings.python_executable or sys.executable, "-c", CHILD_SCRIPT]
    try:
        completed = subprocess.run(
            command,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=2.0 * task_cap,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return {"results": _parse_results(out, len(cases), "TaskTimeout"), "stdout": "", "stderr": ""}
    except OSError as exc:
        return {
            "results": [{"ok": False, "result": None, "error": f"OSError: {exc}"} for _ in cases],
            "stdout": "",
            "stderr": "",
        }
    if completed.returncode in (-24, -9):  # SIGXCPU / SIGKILL: task cap reached
        error = "TaskTimeout"
    else:
        error = completed.stderr.strip()[-300:] or f"Subprocess exited {completed.returncode}"
    return {
        "results": _parse_results(completed.stdout, len(cases), error),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }
