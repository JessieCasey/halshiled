"""Compare layer stacks (single agent) or shield placements (multi-agent) on a bench with an LLM judge.

Single agent (retriever -> shielded writer):
    python test_workflow/run_eval.py --levels --repeats 3
    python test_workflow/run_eval.py --configs baseline,minimal,adaptive,maximum,maximum+calc --repeats 3
    python test_workflow/run_eval.py --out results/after.jsonl --compare results/before.jsonl

Multi-agent (planner -> researchers -> analyst -> writer), with optional fault injection:
    python test_workflow/run_eval.py --pipeline mas --placements none,exit,entry,handoff,full --inject none,between
    python test_workflow/run_eval.py --pipeline mas --stage-judge --placements none,full

Offline rehearsal of any command (simulated LLM, no key, no cost; numbers are meaningless):
    python test_workflow/run_eval.py --dry-run --pipeline mas --limit 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401 - finds halshield/src without an install

from halshield import CachedLLM, HalshieldError, LLMClient, OpenAILLM, Protection, RunContext, set_llm

from evaluation import Bench, BenchFormatError, EvalReport, Evaluator, HallucinationJudge, RunComparison, StageJudge
from evaluation.costs import set_check_model, usage_usd, usd
from evaluation.evaluator import DEFAULT_WORKERS, print_answers
from evaluation.simulated_llm import SimulatedLLM
from multiagent import PLACEMENT_HELP, MultiAgentPipeline, placements
from paths import JUDGE_CACHE
from pipeline import STYLES, KeywordRetriever
from workflow import STYLE as TEAM_STYLE
from workflow import TeamPipeline

BENCH_PATH = Path(__file__).with_name("bench.json")
INJECTIONS = ("none", "between", "inside", "researcher")
TEAM_FAULTS = {"none": "", "between": "/fault", "researcher": "/fault_researcher"}  # --inject -> config suffix
TEAM_PROTECTIONS = (
    "none",
    "cheap",
    "writer",
    "all",
    "all+calc",
    "all+local",
    "all-rewrite",
    "opt",
    "opt+guardian",
    "opt+guardian+cove",
    "opt+guardian+critic",
)
TEAM_NAMES = {
    "none": "team", "cheap": "team+guard_cheap", "writer": "team+guard_writer", "all": "team+guard",
    "all+calc": "team+guard+calc", "all+local": "team+guard+local", "all-rewrite": "team+rewrite",
    "opt": "team+opt",
    "opt+guardian": "team+opt+guardian",
    "opt+guardian+cove": "team+opt+guardian+cove",
    "opt+guardian+critic": "team+opt+guardian+critic",
    "opt+guardian+critic_rewrite": "team+opt+guardian+critic_rewrite",
}  # fmt: skip


def _csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare halshield configurations on a bench.", formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--bench", type=Path, default=BENCH_PATH)
    parser.add_argument("--limit", type=int, default=None, help="evaluate at most N cases")
    parser.add_argument("--categories", type=_csv, default=(), help="comma-separated case categories")
    parser.add_argument("--cases", type=_csv, default=(), help="comma-separated case ids")
    parser.add_argument(
        "--pipeline",
        choices=("single", "mas", "team"),
        default="single",
        help="single agent, the contract-based multi-agent graph, or the plain app of test_workflow/workflow.py",
    )
    parser.add_argument(
        "--protections",
        type=_csv,
        default=TEAM_PROTECTIONS,
        help="team: " + ", ".join(TEAM_PROTECTIONS) + " (see test_workflow/workflow.py PROTECTIONS)",
    )
    parser.add_argument("--configs", type=_csv, default=(), help="single agent: config names (default: all)")
    parser.add_argument(
        "--levels",
        action="store_true",
        help=f"single agent: baseline and the protection levels ({', '.join(level.value for level in Protection)})",
    )
    parser.add_argument(
        "--placements",
        type=_csv,
        default=("none", "exit", "exit_max", "entry", "handoff", "full"),
        help="mas: shield placements, from:\n" + "\n".join(f"  {k}: {v}" for k, v in PLACEMENT_HELP.items()),
    )
    parser.add_argument("--inject", type=_csv, default=("none",), help=f"mas: fault injection modes {INJECTIONS}")
    parser.add_argument(
        "--stage-judge", action="store_true", help="mas: also judge findings and notes (+2 judge calls)"
    )
    parser.add_argument("--repeats", type=int, default=1, help="answer every case N times (reports spread)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="answers evaluated in parallel")
    parser.add_argument("--threshold", type=float, default=0.7, help="Abstain threshold (maximum, adaptive)")
    parser.add_argument("--escalate-at", type=float, default=1.0, help="adaptive level's risk threshold")
    parser.add_argument("--writer", default="helpful", choices=sorted(STYLES), help="writer prompt style")
    parser.add_argument("--model", default=None, help="generator model (default: HALSHIELD_MODEL or gpt-4o-mini)")
    parser.add_argument(
        "--check-model", default=None, help="team: the model Guardian checks with (default: the generator's)"
    )
    parser.add_argument(
        "--judge-model", default=None, help="judge model (default: HALSHIELD_JUDGE_MODEL or gpt-4.1-mini)"
    )
    parser.add_argument(
        "--max-usd", type=float, default=2.0, help="stop starting new answers once the run has spent this (0: no limit)"
    )
    parser.add_argument(
        "--judge-cache",
        type=Path,
        default=JUDGE_CACHE,
        help="SQLite cache of judge verdicts ('' to disable)",
    )
    parser.add_argument("--dry-run", action="store_true", help="simulated LLM: rehearse the run offline, for free")
    parser.add_argument("--out", type=Path, default=Path("results.jsonl"), help="per-answer details file")
    parser.add_argument("--compare", type=Path, default=None, help="earlier results file to diff against")
    args = parser.parse_args(argv)
    if args.levels and args.configs:
        parser.error("pass either --levels or --configs, not both")
    if bad := set(args.inject) - set(INJECTIONS):
        parser.error(f"unknown --inject modes {sorted(bad)}; choose from {INJECTIONS}")
    if bad := set(args.placements) - set(PLACEMENT_HELP):
        parser.error(f"unknown placements {sorted(bad)}; choose from {list(PLACEMENT_HELP)}")
    return args


def build_clients(args: argparse.Namespace) -> tuple[LLMClient, LLMClient]:
    """Return the generator client and the judge client (separate usage counters: judging is not cost)."""
    if args.dry_run:
        return SimulatedLLM(), SimulatedLLM("simulated-judge")
    llm = OpenAILLM(model=args.model)
    judge: LLMClient = OpenAILLM(
        model=args.judge_model or os.getenv("HALSHIELD_JUDGE_MODEL", "gpt-4.1-mini"), usage=RunContext()
    )
    if judge.model == llm.model:
        print(f"warning: the judge and the generator are the same model ({llm.model})", file=sys.stderr)
    if str(args.judge_cache):
        judge = CachedLLM(judge, args.judge_cache)
    return llm, judge


def select(bench: Bench, args: argparse.Namespace) -> Bench:
    """Apply --categories, --cases and --limit."""
    bench = bench.select(args.categories)
    if args.cases:
        if unknown := set(args.cases) - {case.id for case in bench.cases}:
            raise ValueError(f"unknown case ids {sorted(unknown)}")
        bench = bench.only(args.cases)
    return bench.select(limit=args.limit)


def single_agent(args: argparse.Namespace, evaluator: Evaluator, llm: LLMClient, bench: Bench) -> EvalReport:
    """Run the single-agent configurations."""
    configs = Evaluator.standard_configs(llm, bench.docs, args.threshold, escalate_at=args.escalate_at)
    if unknown := set(args.configs) - configs.keys():
        raise ValueError(f"unknown configs {sorted(unknown)}; available: {list(configs)}")
    chosen = ("baseline", *(level.value for level in Protection)) if args.levels else args.configs
    if chosen:
        configs = {name: layers for name, layers in configs.items() if name in chosen}
    return evaluator.run(configs, args.repeats, args.workers)


def multi_agent(args: argparse.Namespace, evaluator: Evaluator, llm: LLMClient, bench: Bench) -> EvalReport:
    """Run every placement under every injection mode; configs are named "placement/injection"."""
    if "researcher" in args.inject:
        raise ValueError("--inject researcher is for --pipeline team; mas supports none, between and inside")
    strategies = placements(llm, bench.docs)
    pipelines = {
        f"{name}/{injection}": MultiAgentPipeline(
            llm, KeywordRetriever(bench.docs), strategies[name], injection=injection, writer_style=args.writer
        )
        for injection in args.inject
        for name in args.placements
    }
    return evaluator.run_pipelines(pipelines, args.repeats, args.workers)


def team(args: argparse.Namespace, evaluator: Evaluator, llm: LLMClient, bench: Bench) -> EvalReport:
    """Run the plain multi-agent app without and with guard() on its agents.

    `--inject researcher` also runs every protection with one fact corrupted in the researcher's own output,
    before its guard (configs "<name>/fault_researcher"); `--inject between` corrupts it after the guard, on the
    way to the analyst (configs "<name>/fault").
    """
    if bad := set(args.protections) - set(TEAM_PROTECTIONS):
        raise ValueError(f"unknown --protections {sorted(bad)}; choose from {TEAM_PROTECTIONS}")
    if bad := set(args.inject) - set(TEAM_FAULTS):
        raise ValueError(f"the team app supports --inject {sorted(TEAM_FAULTS)}, not {sorted(bad)}")
    style = STYLES["assistant"] if args.writer == "assistant" else TEAM_STYLE
    pipelines = {
        TEAM_NAMES[name] + TEAM_FAULTS[injection]: TeamPipeline(
            llm,
            bench.docs,
            name,
            style=style,
            inject_fault=False if injection == "none" else injection,
            check_model=args.check_model,
        )
        for injection in args.inject
        for name in args.protections
    }
    return evaluator.run_pipelines(pipelines, args.repeats, args.workers)


def main(argv: list[str] | None = None) -> int:
    """Run the configurations, print the tables and save per-answer details."""
    args = parse_args(argv)
    started = time.perf_counter()
    try:
        before = EvalReport.load_records(args.compare) if args.compare else None
        bench = select(Bench.load(args.bench), args)
        llm, judge_llm = build_clients(args)
        if args.check_model:  # price the checks' tokens at the model that served them
            set_check_model(args.check_model)
        set_llm(llm)  # layers built without an explicit client use the same one
        judge = HallucinationJudge(judge_llm, bench.docs)
        stage_judge = StageJudge(judge_llm, bench.docs) if args.stage_judge else None

        def spent() -> float:
            return usage_usd(llm.model, llm.usage.tokens_by_label(), llm.usage.cached_total()) + usd(
                judge_llm.model, judge_llm.usage.totals().tokens, cached=judge_llm.usage.cached_total()
            )

        limit = None if args.dry_run or not args.max_usd else args.max_usd
        evaluator = Evaluator(llm, judge, bench, args.writer, stage_judge=stage_judge, spent=spent, max_usd=limit)
        run = {"single": single_agent, "mas": multi_agent, "team": team}[args.pipeline]
        report = run(args, evaluator, llm, bench)
    except (BenchFormatError, HalshieldError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report.save(args.out)
    elapsed = time.perf_counter() - started
    runs = f"{len(bench.cases)} cases x {args.repeats} run(s)"
    print(f"\n{runs}, pipeline={args.pipeline}, model={llm.model}, writer={args.writer}, judge={judge_llm.model}")
    if isinstance(judge_llm, CachedLLM):
        print(f"Judge cache hits: {judge_llm.hits}")
    generator_usd = usage_usd(llm.model, llm.usage.tokens_by_label(), llm.usage.cached_total())
    judge_usd = usd(judge_llm.model, judge_llm.usage.totals().tokens, cached=judge_llm.usage.cached_total())
    if args.dry_run:
        print("Dry run: simulated LLM, nothing spent")
    else:
        print(f"Spent about {generator_usd + judge_usd:.2f} USD (generator {generator_usd:.2f}, judge {judge_usd:.2f})")
        if judge_llm.usage.cached_total():
            share = judge_llm.usage.cached_total() / max(judge_llm.usage.totals().tokens, 1)
            print(f"Judge prompt cache: {share:.0%} of its tokens were served cached")
    if evaluator.stopped_for_budget:
        print(f"Stopped at the --max-usd limit: {len(report.records)} answers kept (cases every config finished)")
    pipeline_minutes = report.total_seconds / 60
    print(f"Wall time {elapsed / 60:.1f} min with {args.workers} workers ({pipeline_minutes:.1f} min of pipeline time)")
    print("\nAll answers (by config, case, run)\n")
    print_answers(report.records)
    print()
    print(report.render())
    if before is not None:
        print(f"\n\nComparison with {args.compare}\n")
        print(RunComparison(before, report.records).render())
    print(f"\nPer-answer details: {args.out}\nStatistics and plots: python test_workflow/analyze.py {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
