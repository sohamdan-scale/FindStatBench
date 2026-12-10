"""FindStatBench runner: generate with an OpenAI-compatible chat endpoint, score with the evaluator.

Generation: system = DEFAULT_SYSTEM_PROMPT, user = the dataset's `prompts.prompt` (closed-book),
max_tokens 65,536 by default, streamed.
Scoring: the findstatbench package in src/. Each instance gets 2 s of CPU time; a task passes only
if every hidden instance passes.

  python run.py dry   --n 20              # no API calls: floors must score 0, a lookup oracle 100%
  python run.py gen   --n 20 --workers 8  # generate; resumable, appends to generations/<--cache>
  python run.py score --n 20              # score the generations on disk
  --n 0 means all 2,329 tasks.
"""
from __future__ import annotations

import argparse, ast, json, os, random, sys, time, concurrent.futures as cf
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"  # scores (not tracked)
GEN = HERE / "generations"  # model outputs, one JSON row per attempt
sys.path.insert(0, str(HERE / "src"))

from findstatbench.openai_eval import DEFAULT_SYSTEM_PROMPT, normalize_model_code  # noqa: E402
from findstatbench.config import EvalSettings  # noqa: E402
from findstatbench.eval.ast_checks import run_ast_checks  # noqa: E402
import findstatbench.eval.sandbox as sandbox_mod  # noqa: E402
import findstatbench.eval.score as score_mod  # noqa: E402

MODEL = os.environ.get("MODEL", "")
REASONING_EFFORT = ""
SEED = 20261205


def load_env():
    """Read .env. Needs OPENAI_BASE_URL and OPENAI_API_KEY."""
    env = HERE / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_generations() -> dict[str, dict]:
    """Best row per task over the generation folder: a row with code wins, then the latest row that
    failed for a reason of its own (truncated, no solve), then an API error."""
    def rank(r):
        return 2 if r.get("code") else 0 if str(r.get("gen_error") or "").startswith("api:") else 1

    best: dict[str, dict] = {}
    for f in sorted(GEN.glob("*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r["task_id"] not in best or rank(r) >= rank(best[r["task_id"]]):
                best[r["task_id"]] = r
    return best


def needs_retry(row: dict, truncated_too: bool) -> bool:
    """API failures are always retried. Truncated outputs only with --retry-truncated."""
    err = str(row.get("gen_error") or "")
    if row.get("code"):
        return False
    if err.startswith("api:"):
        return True
    truncated = err.startswith("truncated:") or (err.startswith("extract: Model output did not define") and not row.get("raw"))
    return truncated_too and truncated


def read_parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def sample_tasks(n: int) -> list[dict]:
    prompts = read_parquet(DATA / "prompts/test-00000-of-00001.parquet")
    if n == 0:
        return prompts
    rng = random.Random(SEED)
    stat = [p for p in prompts if p["task_id"].startswith("statistic::")]
    maps = [p for p in prompts if p["task_id"].startswith("map::")]
    n_map = max(1, round(n * len(maps) / len(prompts)))  # proportional (~14% maps)
    n_map = min(n_map, len(maps), n)
    picked = rng.sample(stat, min(n - n_map, len(stat))) + rng.sample(maps, n_map)
    assert len(picked) == n and len({p["task_id"] for p in picked}) == n
    return picked


def load_hidden(task_ids: set[str]) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
    grouped: dict[str, list[dict]] = {}
    for f in sorted((DATA / "hidden").glob("*.parquet")):
        t = pq.read_table(f)
        t = t.filter(pc.is_in(t["task_id"], value_set=pa.array(sorted(task_ids))))
        for r in t.to_pylist():
            for k in ("evaluation_input", "gold_output_object", "metadata"):
                v = r.pop(k + "_json")
                r[k] = None if v is None else json.loads(v)
            grouped.setdefault(r["task_id"], []).append(r)
    return grouped


def public_examples() -> dict[str, list]:
    return {r["task_id"]: json.loads(r["public_examples_json"])
            for r in read_parquet(DATA / "tasks/test-00000-of-00001.parquet")}


# ---------------------------------------------------------------- generation
MAX_TOKENS = 65536
TOTAL_CAP = 3600
ATTEMPTS = 3


def call_model(prompt: str, chunk_timeout=120, total_cap=None) -> dict:
    """Streaming call (the model decodes ~30 tok/s and can reason >15 min, so a non-streaming
    read timeout kills long generations). Returns a dict shaped like a non-streaming response."""
    import requests
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}]}
    if REASONING_EFFORT:
        body["reasoning_effort"] = REASONING_EFFORT
    if MAX_TOKENS:
        body["max_tokens"] = MAX_TOKENS
    total_cap = total_cap or TOTAL_CAP
    t0 = time.time()
    content, reasoning_chars, finish, usage, served = [], 0, None, {}, None
    with requests.post(os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
                       headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                       json=body, stream=True, timeout=(30, chunk_timeout)) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        for line in r.iter_lines():
            if time.time() - t0 > total_cap:
                finish = "client_cap"
                break
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                break
            d = json.loads(line[6:])
            served = d.get("model") or served
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                de = ch.get("delta") or {}
                content.append(de.get("content") or "")
                reasoning_chars += len(de.get("reasoning_content") or "")
                finish = ch.get("finish_reason") or finish
    if finish is None:
        raise RuntimeError("stream ended without finish_reason")
    return {"model": served, "usage": usage, "reasoning_chars": reasoning_chars,
            "choices": [{"finish_reason": finish, "message": {"content": "".join(content)}}]}


def gen_one(task: dict) -> dict:
    """Up to ATTEMPTS calls. Retries API errors and truncated outputs (finish_reason "length", the
    paper's rule); any other output without usable code is final."""
    last_err, row = None, None
    for attempt in range(1, ATTEMPTS + 1):
        t0 = time.time()
        try:
            resp = call_model(task["prompt"])
        except Exception as e:  # network / 429 / 5xx
            last_err = f"api: {e}"
            time.sleep(5 * attempt)
            continue
        ch = resp["choices"][0]
        text = ch["message"].get("content") or ""
        usage = resp.get("usage") or {}
        row = {"task_id": task["task_id"], "attempt": attempt, "finish_reason": ch.get("finish_reason"),
               "raw": text, "latency_s": round(time.time() - t0, 1),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
               "reasoning_chars": resp.get("reasoning_chars"), "served_model": resp.get("model")}
        try:
            code = normalize_model_code(text)
            ast.parse(code)
            row.update(code=code, gen_error=None)
            return row
        except Exception as e:
            last_err = f"extract: {e}"
            row.update(code=None, gen_error=last_err)
            if ch.get("finish_reason") == "client_cap":  # hit the per-call time cap: a failure, no retry
                row["gen_error"] = f"capped: {TOTAL_CAP} s per-call limit"
                return row
            if ch.get("finish_reason") != "length":
                return row
            row["gen_error"] = last_err = f"truncated: hit max_tokens ({MAX_TOKENS}) on attempt {attempt}"
    if row is not None and str(last_err).startswith("truncated:"):
        return row  # keeps the partial text and token counts of the last attempt
    return {"task_id": task["task_id"], "code": None, "gen_error": last_err, "attempt": ATTEMPTS}


def cmd_gen(args):
    load_env()
    GEN.mkdir(parents=True, exist_ok=True)
    cache = GEN / args.cache
    best = load_generations()
    done = {t for t, r in best.items() if not needs_retry(r, args.retry_truncated)}
    if args.retry_truncated and cache.exists():  # a truncated task already tried in this file is not tried again
        for line in cache.open():
            r = json.loads(line)
            if not str(r.get("gen_error") or "").startswith("api:"):
                done.add(r["task_id"])
    done |= set(args.exclude.split(",")) if args.exclude else set()
    todo = [t for t in sample_tasks(args.n) if t["task_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"todo {len(todo)} (cached {len(done)})", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as ex, cache.open("a") as fh:
        futs = [ex.submit(gen_one, t) for t in todo]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            row = fut.result()
            fh.write(json.dumps(row) + "\n"); fh.flush()
            print(f"[{i}/{len(todo)}] {row['task_id']} reason={row.get('reasoning_tokens')} "
                  f"lat={row.get('latency_s')} err={row.get('gen_error')}", flush=True)


# ---------------------------------------------------------------- scoring
def _score_task(tid, rows, code, pub, settings):
    if code is None:
        res = [{"ok": False, "result": None, "error": "no code"}] * len(rows)
    else:
        ast_rep = run_ast_checks(code, public_examples=pub)
        if ast_rep["syntax_error"] is not None:
            res = [{"ok": False, "result": None, "error": ast_rep["syntax_error"]}] * len(rows)
        else:
            res = sandbox_mod.run_code_in_sandbox(code, rows, settings)["results"]
    passed, errs = 0, {}
    for row, r in zip(rows, res, strict=True):
        try:
            s = score_mod.score_row(row, r)
        except Exception as exc:  # same fallback as findstatbench.eval.runner
            s = score_mod.score_row(row, {"ok": False, "result": None, "error": str(exc)})
        passed += s.passed
        if s.error:
            errs[s.error[:80]] = errs.get(s.error[:80], 0) + 1
    return tid, rows[0]["task_type"], len(rows), passed, sorted(errs.items(), key=lambda x: -x[1])[:6]


def score(codes: dict[str, str | None], task_ids: list[str], workers: int = 1) -> dict:
    """Streams the hidden shards and keeps only per-task counts, so memory stays at about one shard.
    Same metrics as findstatbench.eval.score.aggregate_results."""
    import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
    want = set(task_ids)
    pub = public_examples()
    settings = EvalSettings(python_executable=sys.executable)
    shards = sorted((DATA / "hidden").glob("*.parquet"))
    last_shard = {}
    for i, f in enumerate(shards):
        for t in set(pq.read_table(f, columns=["task_id"])["task_id"].to_pylist()) & want:
            last_shard[t] = i
    per_task, carry = {}, {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, f in enumerate(shards):
            t = pq.read_table(f)
            t = t.filter(pc.is_in(t["task_id"], value_set=pa.array(sorted(want))))
            for r in t.to_pylist():
                for k in ("evaluation_input", "gold_output_object", "metadata"):
                    v = r.pop(k + "_json")
                    r[k] = None if v is None else json.loads(v)
                carry.setdefault(r["task_id"], []).append(r)
            del t
            ready = [tid for tid in carry if last_shard[tid] == i]
            futs = [ex.submit(_score_task, tid, carry[tid], codes.get(tid), pub[tid], settings) for tid in ready]
            for fut in cf.as_completed(futs):
                tid, ttype, n, p, top = fut.result()
                per_task[tid] = {"task_type": ttype, "instances": n, "passed_instances": p,
                                 "all_passed": p == n, "top_errors": top}
            for tid in ready:
                del carry[tid]
            print(f"  shard {i + 1}/{len(shards)} done, {len(per_task)}/{len(want)} tasks scored", file=sys.stderr, flush=True)
    assert set(per_task) == want, f"tasks without hidden rows: {sorted(want - set(per_task))[:5]}"
    tot = sum(v["instances"] for v in per_task.values())
    pas = sum(v["passed_instances"] for v in per_task.values())
    ntp = sum(v["all_passed"] for v in per_task.values())
    types = {}
    for v in per_task.values():
        d = types.setdefault(v["task_type"], {"instances": 0, "passed_instances": 0})
        d["instances"] += v["instances"]; d["passed_instances"] += v["passed_instances"]
    for d in types.values():
        d["instance_accuracy"] = d["passed_instances"] / d["instances"] if d["instances"] else 0.0
    return {"total_instances": tot, "passed_instances": pas, "instance_accuracy": pas / tot if tot else 0.0,
            "total_tasks": len(per_task), "passed_tasks": ntp, "task_accuracy": ntp / len(per_task) if per_task else 0.0,
            "per_task": {k: {kk: v[kk] for kk in ("instances", "passed_instances", "all_passed")} for k, v in sorted(per_task.items())},
            "per_task_type": types, "top_errors": {k: v["top_errors"] for k, v in per_task.items()}}


def report(agg, label):
    print(f"== {label}: task acc {agg['passed_tasks']}/{agg['total_tasks']} = {agg['task_accuracy']:.3f} | "
          f"instance acc {agg['passed_instances']}/{agg['total_instances']} = {agg['instance_accuracy']:.3f}")


def cmd_dry(args):
    tasks = sample_tasks(args.n)
    ids = [t["task_id"] for t in tasks]
    print(f"sampled {len(ids)}: {sum(i.startswith('map') for i in ids)} map / "
          f"{sum(i.startswith('stat') for i in ids)} statistic")
    print("---- rendered system prompt ----\n" + DEFAULT_SYSTEM_PROMPT)
    print("---- rendered user prompt (first task, tail) ----\n" + tasks[0]["prompt"][-700:])
    # extraction checks
    assert normalize_model_code("```python\ndef solve(obj):\n    return 1\n```") == "def solve(obj):\n    return 1"
    kept = normalize_model_code("import math\ndef solve(obj):\n    return 1")
    assert kept.startswith("import math"), kept
    # floors: trivial programs must score ~0; a crash program must score exactly 0
    report(score({t: "def solve(obj):\n    return 0" for t in ids}, ids), "floor return-0")
    report(score({t: "def solve(obj):\n    raise ValueError" for t in ids}, ids), "floor crash")
    report(score({}, ids), "floor missing")
    # ceiling: a lookup oracle built from hidden gold must score 100% (validates input passing + scoring)
    hidden = load_hidden(set(ids))
    oracle = {}
    # json is not on the sandbox import allowlist, so the lookup table is keyed on str(input)
    for tid in ids:
        table = {}
        for r in hidden[tid]:
            ev = r["evaluation_input"]
            inp = ev["parsed"] if ev.get("parsed") is not None else ev["normalized"]
            val = r["gold_output_int"] if r["task_type"] == "statistic" else (
                r["gold_output_object"]["parsed"] if r["gold_output_object"] and r["gold_output_object"].get("parsed") is not None
                else (r["gold_output_object"] or {}).get("normalized", r["gold_output_raw"]))
            table[str(inp)] = val
        oracle[tid] = "T = " + repr(table) + "\ndef solve(obj):\n    return T[str(obj)]\n"
    agg = score(oracle, ids)
    report(agg, "ceiling lookup-oracle")
    for tid, e in agg["top_errors"].items():
        if e:
            print("   oracle err", tid, e)


def cmd_score(args):
    tasks = sample_tasks(args.n)
    ids = [t["task_id"] for t in tasks]
    gens = load_generations()
    have = [t for t in ids if t in gens]
    capped = sum(1 for t in have if str(gens[t].get("gen_error") or "").startswith("capped"))
    print(f"coverage {len(have)}/{len(ids)}; no code {sum(1 for t in have if gens[t].get('code') is None)} "
          f"(of which hit the per-call time cap: {capped})")
    rt = [gens[t].get("reasoning_tokens") or 0 for t in have]
    lat = [gens[t].get("latency_s") or 0 for t in have]
    if rt:
        print(f"reasoning tokens: min {min(rt)} median {sorted(rt)[len(rt)//2]} max {max(rt)}; "
              f"latency median {sorted(lat)[len(lat)//2]}s max {max(lat)}s")
    codes = {}
    for t in have:  # re-extract from the raw text with the loaded evaluator's extraction
        try:
            codes[t] = normalize_model_code(gens[t].get("raw") or "")
        except Exception:
            codes[t] = None
    OUT.mkdir(exist_ok=True)
    agg = score(codes, ids, workers=args.workers)
    report(agg, MODEL or "generations")
    json.dump(agg, (OUT / f"score_n{args.n}.json").open("w"), indent=1, default=str)
    if args.n and args.n <= 50 or args.verbose:
        for tid in ids:
            r = agg["per_task"][tid]
            print(f"  {'PASS' if r['all_passed'] else 'fail'} {tid:24s} {r['passed_instances']}/{r['instances']} "
                  f"{agg['top_errors'][tid][:1]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "gen", "score"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--model", default=MODEL, help="model id sent to the endpoint (or set MODEL)")
    ap.add_argument("--reasoning-effort", default="", help="sent as reasoning_effort when set, e.g. high")
    ap.add_argument("--gen-dir", default=str(GEN), help="folder of generation files; use one folder per model")
    ap.add_argument("--cache", default="gen.jsonl", help="file in the generation folder that new rows are appended to")
    ap.add_argument("--exclude", default="", help="comma-separated task ids to skip")
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--cap-s", type=int, default=3600, help="wall-clock cap per call, seconds")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--retry-truncated", action="store_true", help="also retry tasks whose output hit max_tokens")
    ap.add_argument("--limit", type=int, default=0, help="generate at most this many tasks")
    a = ap.parse_args()
    MODEL, MAX_TOKENS, TOTAL_CAP, ATTEMPTS = a.model, a.max_tokens, a.cap_s, a.attempts
    REASONING_EFFORT = a.reasoning_effort
    if a.cmd == "gen" and not MODEL:
        ap.error("gen needs --model")
    GEN = Path(a.gen_dir)
    {"dry": cmd_dry, "gen": cmd_gen, "score": cmd_score}[a.cmd](a)
