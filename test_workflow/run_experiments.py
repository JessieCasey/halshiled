"""The thesis experiment protocol as small runs, estimated first and capped at --total USD together (default 3).

CORE (default, under 3 USD in all): three runs on one app, test_workflow/workflow.py, each with the same three
configs: none (the app as written), opt+guardian (PromptOptimizer + Guardian on the researcher and the writer)
and opt+guardian+critic (Guardian with a critic that reviews every sentence of both agents in one call). The
runs go in parallel (--parallel, default 3), each logging to <out>/<run>.log.
  C1  Does the library improve the app? 92 cases.
  C2  Does it stop an upstream agent's error? The researcher writes one wrong fact (planted in its output,
      before its guard): how often the wrong fact reaches the customer.
  C3  Does it hold on public data? HotpotQA (100 hard multi-hop questions).
  Every core run uses the same judge (gpt-4.1-mini; --judge-model gpt-4.1 for a stricter, ~5x dearer one) and
  Guardian checks with gpt-4.1-mini (--check-model), a step above the gpt-4o-mini agents.

EXTENDED (optional, run with --only):

python test_workflow/run_experiments.py --estimate                 # cost of each run, nothing is run
python test_workflow/run_experiments.py --dry-run --limit 4        # rehearse everything offline (simulated LLM)
python test_workflow/run_experiments.py --only E1                  # one run (about 1-2 USD)
python test_workflow/run_experiments.py --only E1 --tag r2         # the same run again: a second repeat
python test_workflow/analyze.py results/thesis/e1_single.jsonl results/thesis/e1_single_r2.jsonl --as-repeats

Runs (one repeat each; add repeats with --tag when the budget allows):
  E0   THE HEADLINE: a plain multi-agent RAG app (test_workflow/workflow.py) as written, vs the same app with guard()
       on its agents (one line per agent). 92-case bench
  E1   single agent, 92-case bench: no protection vs each method and level (incl. ADAPTIVE, CalcCheck)
  E2a  multi-agent: placements none/exit/exit_max x fault injection none/between
  E2b  multi-agent: placements entry/handoff/full x fault injection none/between
  E2c  multi-agent: placement adaptive_all x fault injection none/between
       (analyse E2 together: analyze.py e2a_mas.jsonl e2b_mas.jsonl e2c_mas.jsonl --reference none/none)
  E3   multi-agent, where hallucinations start: stage judge, placements none/full, 60 cases
  E4a  HotpotQA (100 hard questions), single agent
  E4b  HotpotQA, multi-agent
  E5   a second generator model (gpt-4.1-nano) on E1's main configs
  E6   judge validation sample (export for manual labels; second judge separately)
Every run also stops itself at --budget (run_eval --max-usd), keeping the cases every config finished.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

import _bootstrap  # noqa: F401 - finds halshield/src without an install

import analyze
import run_eval
from evaluation.costs import usd
from paths import RESULTS, THESIS
from run_eval import TEAM_NAMES

HERE = Path(__file__).parent
DRY_RUN = RESULTS / "dry_run"
LARGE = HERE / "bench_large.json"
HOTPOT = HERE / "bench_hotpot.json"

# Generator tokens per answer (measured in the November 2026 runs where available, extrapolated otherwise), the
# part of them spent on Guardian's checks (priced at --check-model), and judge prompt sizes plus the answer.
GEN_TOKENS = {"baseline": 330, "+grounding(rewrite)": 1100, "+grounding+calc": 900, "minimal": 740,
              "medium": 2600, "maximum": 3800, "maximum+calc": 4300, "adaptive": 1800, "mas": 3300,
              "mas_shielded": 6500, "team": 1650, "team+guard_cheap": 1700, "team+guard_writer": 2900,
              "team+guard": 5200, "team+guard+calc": 5600, "team+guard+local": 5200,
              "team+rewrite": 5200, "team+opt": 1650, "team+opt+guardian": 3900,
              "team+opt+guardian+cove": 6800, "team+opt+guardian+critic": 5100,
              "team+opt+guardian+critic_rewrite": 5100,
              "+grounding(reorder,expand)": 900}  # fmt: skip
CHECK_TOKENS = {
    "team+opt+guardian": 2300,
    "team+opt+guardian+cove": 5300,
    "team+opt+guardian+critic": 3400,
    "team+opt+guardian+critic_rewrite": 3600,
}
# Measured: judge prompts are longer than the documents alone, and fewer of them hit the cache than hoped.
JUDGE_TOKENS = {LARGE: 3800, HOTPOT: 3700}
CASES = {LARGE: 92, HOTPOT: 100}
CACHE_SHARE = {LARGE: 0.4, HOTPOT: 0.1}  # share of judge prompt tokens served from the prompt cache
CHECK_MODEL = "gpt-4.1-mini"  # Guardian checks with a stronger model than the gpt-4o-mini agents

SINGLE = (
    "baseline",
    "minimal",
    "+grounding(reorder,expand)",
    "medium",
    "maximum",
    "adaptive",
    "+grounding+calc",
    "maximum+calc",
)
HOTPOT_SINGLE = ("baseline", "minimal", "medium", "adaptive", "maximum")


@dataclass
class Run:
    """One run_eval invocation and where its results go."""

    name: str
    args: list[str]
    configs: tuple[str, ...]  # cost class of each config, for the estimate
    judge_calls: int = 1  # judge calls per answer
    bench: Path = LARGE
    cases: int | None = None  # cap on cases (None: the whole bench)
    model: str | None = None  # generator override
    judge: str | None = None  # judge override (default: --judge-model)
    analyze_args: list[str] = field(default_factory=list)


def _mas(placements: tuple[str, ...], injections: tuple[str, ...]) -> tuple[str, ...]:
    return tuple("mas" if p == "none" else "mas_shielded" for _ in injections for p in placements)


CORE = ("none", "opt+guardian", "opt+guardian+critic")
C1 = CORE
# One judge for every core run, so their scores compare. gpt-4.1-mini: 5x cheaper than gpt-4.1, which keeps the
# whole core (every case) under 3 USD; the judge dominates the cost (about 90% with gpt-4.1).
JUDGE_DEFAULT = "gpt-4.1-mini"


def plan() -> dict[str, Run]:
    """Return the protocol: run id -> run."""
    large, hotpot = ["--bench", str(LARGE)], ["--bench", str(HOTPOT), "--writer", "assistant"]
    e2a, e2b, inject = ("none", "exit", "exit_max"), ("entry", "handoff", "full"), ("none", "between")
    mas = ["--pipeline", "mas", "--inject", ",".join(inject)]
    return {
        "C1": Run("c1_main", [*large, "--pipeline", "team", "--protections", ",".join(C1)],
                  tuple(TEAM_NAMES[p] for p in C1), analyze_args=["--reference", "team"]),
        "C2": Run("c2_cascade", [*large, "--pipeline", "team", "--protections", ",".join(CORE),
                                 "--inject", "researcher"],
                  tuple(TEAM_NAMES[p] for p in CORE), analyze_args=["--reference", "team/fault_researcher"]),
        "C3": Run("c3_hotpot", ["--bench", str(HOTPOT), "--writer", "assistant", "--pipeline", "team",
                                "--protections", ",".join(CORE)],
                  tuple(TEAM_NAMES[p] for p in CORE), bench=HOTPOT,
                  analyze_args=["--reference", "team"]),
        "E0": Run("e0_team", [*large, "--pipeline", "team", "--protections",
                              "none,cheap,writer,all,all+calc,all+local,all-rewrite,opt,opt+guardian"],
                  ("team", "team+guard_cheap", "team+guard_writer", "team+guard", "team+guard+calc",
                   "team+guard+local", "team+rewrite", "team+opt", "team+opt+guardian"),
                  analyze_args=["--reference", "team"]),
        "E1": Run("e1_single", [*large, "--configs", ",".join(SINGLE)], SINGLE,
                  analyze_args=["--reference", "baseline", "--adaptive", "minimal:maximum"]),
        "E2a": Run("e2a_mas", [*large, *mas, "--placements", ",".join(e2a)], _mas(e2a, inject),
                   analyze_args=["--reference", "none/none"]),
        "E2b": Run("e2b_mas", [*large, *mas, "--placements", ",".join(e2b)], _mas(e2b, inject),
                   analyze_args=["--reference", "entry/none"]),
        "E2c": Run("e2c_mas", [*large, *mas, "--placements", "adaptive_all"], _mas(("adaptive_all",), inject),
                   analyze_args=["--reference", "adaptive_all/none"]),
        "E3": Run("e3_stages", [*large, *mas, "--placements", "none,full", "--stage-judge"],
                  _mas(("none", "full"), inject), judge_calls=3, cases=60,
                  analyze_args=["--reference", "none/none"]),
        "E4a": Run("e4a_hotpot_single", [*hotpot, "--configs", ",".join(HOTPOT_SINGLE)], HOTPOT_SINGLE, bench=HOTPOT,
                   analyze_args=["--reference", "baseline", "--adaptive", "minimal:maximum"]),
        "E4b": Run("e4b_hotpot_mas", [*hotpot, "--pipeline", "mas", "--placements", "none,exit,full"],
                   _mas(("none", "exit", "full"), ("none",)), bench=HOTPOT, analyze_args=["--reference", "none/none"]),
        "E5": Run("e5_second_model", [*large, "--configs", "baseline,minimal,adaptive,maximum"],
                  ("baseline", "minimal", "adaptive", "maximum"), model="gpt-4.1-nano",
                  analyze_args=["--reference", "baseline"]),
    }  # fmt: skip


def judge_for(run: Run, chosen: str | None) -> str:
    """Return the judge of a run: --judge-model if given, else the run's own, else gpt-4.1."""
    return chosen or run.judge or JUDGE_DEFAULT


def estimate_run(
    run: Run, model: str, judge: str, limit: int | None, check: str | None = None
) -> tuple[int, float, float]:
    """Return (answers, generator USD, judge USD) for one run."""
    cases = min(x for x in (limit, run.cases, CASES[run.bench]) if x)
    answers = cases * len(run.configs)
    check_tokens = cases * sum(CHECK_TOKENS.get(config.split("/")[0], 0) for config in run.configs)
    tokens = cases * sum(GEN_TOKENS[config] for config in run.configs) - check_tokens
    prompt, reply = JUDGE_TOKENS[run.bench], 120  # the judge now lists only unsupported claims
    judge_tokens = answers * run.judge_calls * (prompt + reply)
    # OpenAI caches identical prompt prefixes (the documents come first): on the shared-corpus bench nearly every
    # judge call after the first reuses them; on HotpotQA only the configs of the same case do.
    cached = answers * run.judge_calls * prompt * CACHE_SHARE[run.bench]
    generator = usd(run.model or model, tokens) + usd(check or run.model or model, check_tokens)
    return answers, generator, usd(judge, judge_tokens, prompt / (prompt + reply), cached)


def estimate(
    runs: dict[str, Run], model: str, judge: str | None, check: str | None, limit: int | None, budget: float
) -> dict[str, float]:
    """Print each run's estimate and return {run id: USD}."""
    costs = {}
    print(f"{'run':<24}{'answers':>8}{'generator $':>13}{'judge $':>9}{'total $':>9}")
    for key, run in runs.items():
        answers, generator, judging = estimate_run(run, model, judge_for(run, judge), limit, check)
        costs[key] = generator + judging
        flag = "  > budget" if costs[key] > budget else ""
        print(f"{key + ' ' + run.name:<24}{answers:>8}{generator:>13.2f}{judging:>9.2f}{costs[key]:>9.2f}{flag}")
    print(f"{'all selected runs':<24}{'':>39}{sum(costs.values()):>.2f}  (judge cache makes re-runs cheaper)")
    return costs


_PROGRESS_EVERY = 30  # seconds between progress lines of parallel runs
_DONE_LINE = re.compile(r"^(\d+)/(\d+)\s", re.MULTILINE)


def _progress(log: Path) -> str:
    """Return "answered/total" from a run's log ("?" if there is no log yet, "starting" before the first answer)."""
    try:
        found = _DONE_LINE.findall(log.read_text(encoding="utf-8", errors="replace")[-20000:])
    except OSError:
        return "?"
    return f"{found[-1][0]}/{found[-1][1]}" if found else "starting"


def run_parallel(jobs: list[tuple[str, Run, Path, list[str]]], parallel: int) -> list[str]:
    """Run each job's run_eval.py in its own process, `parallel` at a time; return the ids of failed runs.

    Each run writes its own results file and log (<out>/<run>.log); they share only the judge cache (one SQLite
    file). Prints a line as each run starts and ends, and every run's progress
    every 30 seconds.
    """
    import subprocess
    import time

    script = Path(run_eval.__file__).resolve()
    pending, running, failed = list(jobs), [], []
    started = last_report = time.perf_counter()
    while pending or running:
        if running and time.perf_counter() - last_report >= _PROGRESS_EVERY:
            last_report = time.perf_counter()
            print(" · ".join(f"{key} {_progress(log)}" for key, _, _, _, log in running), flush=True)
        while pending and len(running) < parallel:
            key, run, out, run_args = pending.pop(0)
            log = out.with_suffix(".log")
            handle = log.open("w", encoding="utf-8")
            command = [sys.executable, "-u", str(script), *run_args]  # unbuffered: the log fills as answers come
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
            running.append((key, run, process, handle, log))
            print(f"started {key} {run.name}: log {log}", flush=True)
        time.sleep(1)
        for item in list(running):
            key, run, process, handle, log = item
            if process.poll() is None:
                continue
            handle.close()
            running.remove(item)
            minutes = (time.perf_counter() - started) / 60
            status = "done" if process.returncode == 0 else f"FAILED (exit {process.returncode})"
            print(f"{status}: {key} {run.name} after {minutes:.1f} min", flush=True)
            if process.returncode != 0:
                failed.append(key)
                print("".join(log.read_text(encoding="utf-8").splitlines(keepends=True)[-15:]), file=sys.stderr)
    return failed


def main(argv: list[str] | None = None) -> int:
    """Run the selected runs and analyse each."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="C1,C2,C3", help="comma-separated run ids")
    parser.add_argument(
        "--out", type=Path, default=None, help=f"results folder (default {THESIS}; with --dry-run {DRY_RUN})"
    )
    parser.add_argument("--tag", default="", help="suffix for the results files, e.g. r2 for a second repeat")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--check-model", default=CHECK_MODEL, help="the model Guardian checks with ('' = --model)")
    parser.add_argument(
        "--judge-model",
        default=None,
        help="judge for every run (default gpt-4.1-mini)",
    )
    parser.add_argument("--budget", type=float, default=2.5, help="max USD per run (estimate and hard stop)")
    parser.add_argument(
        "--total",
        type=float,
        default=3.0,
        help="max USD for all selected runs together: each run's hard stop is its share of it",
    )
    parser.add_argument("--force", action="store_true", help="also start runs whose estimate exceeds --budget")
    parser.add_argument("--limit", type=int, default=None, help="cases per run (pilot)")
    parser.add_argument("--workers", type=int, default=8, help="answers in flight per run")
    parser.add_argument("--parallel", type=int, default=3, help="runs at the same time (1: one after another)")
    parser.add_argument("--dry-run", action="store_true", help="simulated LLM, no cost")
    parser.add_argument("--estimate", action="store_true", help="only print the cost estimate")
    args = parser.parse_args(argv)
    if args.out is None:  # a rehearsal must never overwrite the real results
        args.out = DRY_RUN if args.dry_run else THESIS
    chosen = [item.strip() for item in args.only.split(",") if item.strip()]
    known = {key.lower(): key for key in [*plan(), "E6"]}
    if args.only.strip().lower() == "all":
        chosen = [key for key in plan() if key.startswith("E")] + ["E6"]
    if unknown := [item for item in chosen if item.lower() not in known]:
        parser.error(f"unknown runs {unknown}; choose from {list(known.values())}")
    chosen = [known[item.lower()] for item in chosen]
    runs = {key: run for key, run in plan().items() if key in chosen}
    costs = estimate(runs, args.model, args.judge_model, args.check_model, args.limit, args.budget)
    if args.estimate:
        return 0
    if not args.dry_run and not args.force and (over := [key for key, cost in costs.items() if cost > args.budget]):
        print(f"skipping {over}: estimated above --budget {args.budget:.2f} USD (use --limit, or --force)")
        runs = {key: run for key, run in runs.items() if key not in over}
    if any(run.bench == HOTPOT for run in runs.values()) and not HOTPOT.exists():
        if args.dry_run:
            print(f"skipping HotpotQA runs: {HOTPOT.name} missing (build it with external/hotpotqa.py)")
            runs = {key: run for key, run in runs.items() if run.bench != HOTPOT}
        else:
            from external import hotpotqa

            hotpotqa.main(["--n", "100", "--level", "hard", "--out", str(HOTPOT)])
    args.out.mkdir(parents=True, exist_ok=True)
    common = ["--workers", str(args.workers)]
    common += ["--judge-cache", str(args.out / "judge_cache.sqlite")]
    common += ["--dry-run"] if args.dry_run else []
    suffix = f"_{args.tag}" if args.tag else ""
    finished: list[Path] = []
    planned = sum(costs[key] for key in runs) or 1.0
    if args.total and planned > args.total and not args.dry_run:
        print(f"note: the estimate {planned:.2f} USD is above --total {args.total:.2f}: runs stop early at their share")
    jobs: list[tuple[str, Run, Path, list[str]]] = []
    for key, run in runs.items():
        # Hard stop of this run: its share of --total (never above --budget), so all runs together stay under it.
        cap = min(args.budget, args.total * costs[key] / planned) if args.total else args.budget
        out = args.out / f"{run.name}{suffix}.jsonl"
        cases = [x for x in (args.limit, run.cases) if x]
        judge = judge_for(run, args.judge_model)
        run_args = [*run.args, *common, "--model", run.model or args.model, "--judge-model", judge, "--out", str(out)]
        run_args += ["--max-usd", f"{cap:.2f}"]
        run_args += ["--check-model", args.check_model] if args.check_model and "--pipeline" in run.args else []
        run_args += ["--limit", str(min(cases))] if cases else []
        jobs.append((key, run, out, run_args))
    failed: list[str] = []
    if args.parallel > 1 and len(jobs) > 1:
        failed = run_parallel(jobs, args.parallel)
    else:
        for key, run, _, run_args in jobs:
            print(f"\n=== {key} {run.name}{suffix}: run_eval.py {shlex.join(run_args)}\n", flush=True)
            if (code := run_eval.main(run_args)) != 0:
                print(f"{run.name} failed with exit code {code}; stopping", file=sys.stderr)
                return code
    for key, run, out, _ in jobs:
        if key in failed or not out.exists():
            continue
        analyze.main([str(out), *run.analyze_args, "--out-dir", str(args.out / f"{run.name}{suffix}")])
        finished.append(out)
    if failed:
        print(f"\nfailed runs: {failed} (see their logs in {args.out})", file=sys.stderr)
    if "E6" in chosen:
        import judge_validation

        source = finished[0] if finished else args.out / f"e1_single{suffix}.jsonl"
        if source.exists():
            sample = args.out / "judge_sample.csv"
            judge_validation.export([source], 80, sample, LARGE)
            print(f"\nE6: label {sample}, then: python test_workflow/judge_validation.py score {sample}")
        else:
            print("E6: run E1 first, it provides the answers to sample")
    print(f"\nDone. Reports: {args.out}/*/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
