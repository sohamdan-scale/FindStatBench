# FindStatBench

FindStatBench tests whether a language model can write a correct program for a combinatorial
statistic or map from the [FindStat](https://www.findstat.org) database. For each task the model
gets a description and a few public examples, and must return Python code that defines
`solve(obj)`. The code is run on hidden instances and compared exactly with the reference values.

| | |
|---|---|
| Tasks | 2,329 (1,993 statistics, 336 maps) |
| Hidden instances | 5,517,046 |
| Dataset | [sdan021/FindStatBench](https://huggingface.co/datasets/sdan021/FindStatBench) on Hugging Face |
| Main metric | task accuracy: a task passes only if every hidden instance passes |
| Second metric | instance accuracy: share of hidden instances passed |

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Download the dataset (about 190 MB) into `data/`:

```bash
.venv/bin/hf download sdan021/FindStatBench --repo-type dataset --include "data/*" --local-dir .
```

This gives `data/prompts` (one prompt per task), `data/tasks` and `data/hidden` (the hidden
instances with their reference values).

## Run the evaluation

All commands run from the repository root.

**1. Check the setup.** No API calls. Trivial programs must score 0%, and a lookup table built from
the reference values must score 100%.

```bash
.venv/bin/python run.py dry --n 20
```

**2. Generate solutions.** Copy `.env.example` to `.env` and fill in an OpenAI-compatible endpoint
and key. Try 20 tasks first, then all of them (`--n 0`).

```bash
.venv/bin/python run.py gen --model YOUR_MODEL --n 20 --workers 8
```

```bash
.venv/bin/python run.py gen --model YOUR_MODEL --n 0 --workers 32
```

Outputs are appended to `generations/gen.jsonl`, one JSON row per task. A run can be stopped and
restarted: finished tasks are skipped and failed API calls are retried. Use a separate
`--gen-dir` for each model.

**3. Score.**

```bash
.venv/bin/python run.py score --n 0 --workers 10
```

This prints task accuracy and instance accuracy and writes per-task results to
`out/score_n0.json`. A full pass runs 5.5 million instances and takes a few hours on a laptop.

## Scoring your own outputs

To score code you generated elsewhere, write one JSON line per task to a file in `generations/`:

```json
{"task_id": "statistic::St000001", "raw": "def solve(obj):\n    return 0\n", "code": "def solve(obj):\n    return 0\n"}
```

`raw` is the model's full reply; the scorer extracts the code from it. Then run step 3.

## Rules a solution must follow

- Define `def solve(obj):` and return the answer: an integer for a statistic, the mapped object
  for a map.
- Use the Python standard library only. Computation modules such as `math`, `itertools`,
  `collections`, `functools`, `fractions` and `re` can be imported. Modules that reach the system
  (`os`, `sys`, `io`, `subprocess`, ...) and third-party packages (`numpy`, ...) are refused.
- Each hidden instance gets 2 seconds of CPU time. An instance that runs over fails on its own.
- `obj` is a Python value: a list for most object types, a string for binary words. Set partitions
  and ordered set partitions arrive as a list of blocks (`[[1, 2], [3]]`), binary trees as nested
  lists with `"."` for an empty tree (`[[".", "."], "."]`), and decorated permutations as a list
  of integers and `"+"` / `"-"`.

## Useful options

| Option | Meaning |
|---|---|
| `--n N` | sample N tasks with a fixed seed; `0` means all |
| `--workers N` | parallel API calls (`gen`) or parallel tasks (`score`) |
| `--max-tokens N` | output-token limit per call, default 65,536 |
| `--reasoning-effort high` | passed to the endpoint when set |
| `--retry-truncated` | also retry tasks whose output hit the token limit |
| `--gen-dir DIR` | folder of generation files, default `generations/` |

## Layout

```
run.py               dry / gen / score
src/findstatbench/   evaluator: code extraction, sandbox, scoring
requirements.txt
.env.example
```

Model code runs in a restricted subprocess. That is not a security boundary: score untrusted
outputs inside a container or a virtual machine.

## License

The code is MIT-licensed (`LICENSE`). The dataset has its own terms; see the dataset card.
