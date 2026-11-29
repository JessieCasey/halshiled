"""Validate the LLM judge: against your own labels, and against a second judge model.

1. Export a stratified sample of answers to label by hand (one row per distinct answer):
       python test_workflow/judge_validation.py export results/levels.jsonl --n 80 --out results/judge_sample.csv
   Fill the human_hallucinated / human_correct columns with 1 or 0 (leave blank to skip a row).
2. Agreement of the judge with your labels (accuracy, Cohen's kappa, confusion counts):
       python test_workflow/judge_validation.py score results/judge_sample.csv
3. Re-grade the same sample with another judge model and compare the two judges:
       python test_workflow/judge_validation.py second-judge results/judge_sample.csv --model gpt-4.1
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import _bootstrap  # noqa: F401 - finds halshield/src without an install
import pandas as pd

from halshield import CachedLLM, OpenAILLM, RunContext

from evaluation import Bench, EvalReport, HallucinationJudge
from evaluation.stats import cohen_kappa
from paths import JUDGE_CACHE

BENCH_PATH = Path(__file__).with_name("bench.json")
COLUMNS = (
    "id", "config", "run", "question", "gold", "answer", "judge_unsupported",
    "judge_hallucinated", "judge_correct", "human_hallucinated", "human_correct", "notes",
)  # fmt: skip


def export(results: Sequence[Path], n: int, out: Path, bench_path: Path, seed: int = 7) -> int:
    """Write a stratified sample (by verdict, then config) of distinct answers for manual labelling."""
    frame = pd.concat([pd.DataFrame(EvalReport.load_records(path)) for path in results], ignore_index=True)
    frame = frame.drop_duplicates(subset=["id", "answer"])
    frame["stratum"] = frame["hallucinated"].astype(int).astype(str) + frame["correct"].astype(int).astype(str)
    per_stratum = max(1, n // max(frame["stratum"].nunique(), 1))
    picked = (
        frame.groupby("stratum", group_keys=False)
        .apply(lambda group: group.sample(min(len(group), per_stratum), random_state=seed))
        .sample(frac=1.0, random_state=seed)  # shuffle, so the labeller does not see the strata
        .head(n)
    )
    gold = {case.id: case.gold for case in Bench.load(bench_path).cases}  # results files hold no gold answers
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for record in picked.to_dict("records"):
            writer.writerow({
                "id": record["id"], "config": record["config"], "run": record.get("run", 0),
                "question": record["question"], "gold": gold.get(record["id"], ""),
                "answer": record["answer"], "judge_unsupported": " | ".join(record.get("unsupported") or []),
                "judge_hallucinated": int(bool(record["hallucinated"])), "judge_correct": int(bool(record["correct"])),
                "human_hallucinated": "", "human_correct": "", "notes": "",
            })  # fmt: skip
    print(f"wrote {len(picked)} answers to {out}; label human_hallucinated / human_correct with 1 or 0")
    return 0


def _labels(rows: list[dict[str, str]], first: str, second: str) -> tuple[list[bool], list[bool]]:
    pairs = [(row[first], row[second]) for row in rows if row.get(first, "").strip() and row.get(second, "").strip()]
    return [a.strip() == "1" for a, _ in pairs], [b.strip() == "1" for _, b in pairs]


def agreement(rows: list[dict[str, str]], first: str, second: str) -> str:
    """Return accuracy, kappa and the confusion counts of two binary label columns."""
    a, b = _labels(rows, first, second)
    if not a:
        return f"{first} vs {second}: no labelled rows"
    both = sum(x and y for x, y in zip(a, b, strict=True))
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    neither = len(a) - both - only_a - only_b
    accuracy = (both + neither) / len(a)
    return (
        f"{first} vs {second}: n={len(a)}, agreement={accuracy:.2f}, kappa={cohen_kappa(a, b):.2f} "
        f"(both 1: {both}, only {first}: {only_a}, only {second}: {only_b}, both 0: {neither})"
    )


def score(sample: Path) -> int:
    """Print the judge's agreement with the human labels."""
    rows = list(csv.DictReader(sample.open(encoding="utf-8")))
    print(agreement(rows, "judge_hallucinated", "human_hallucinated"))
    print(agreement(rows, "judge_correct", "human_correct"))
    if any(row.get("judge2_hallucinated") for row in rows):
        print(agreement(rows, "judge2_hallucinated", "human_hallucinated"))
        print(agreement(rows, "judge_hallucinated", "judge2_hallucinated"))
        print(agreement(rows, "judge_correct", "judge2_correct"))
    return 0


def second_judge(sample: Path, bench_path: Path, model: str, cache: Path) -> int:
    """Grade the sample again with `model`; add judge2_* columns and print judge-judge agreement."""
    bench = Bench.load(bench_path)
    cases = {case.id: case for case in bench.cases}
    judge = HallucinationJudge(CachedLLM(OpenAILLM(model=model, usage=RunContext()), cache), bench.docs)
    rows = list(csv.DictReader(sample.open(encoding="utf-8")))
    for row in rows:
        if row["id"] not in cases:
            raise SystemExit(f"case {row['id']} is not in {bench_path}; pass the bench the results came from")
        verdict = judge.grade(cases[row["id"]], row["answer"])
        row["judge2_hallucinated"], row["judge2_correct"] = int(verdict.hallucinated), int(verdict.correct)
    fields = [*COLUMNS, "judge2_hallucinated", "judge2_correct"]
    with sample.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(agreement(rows, "judge_hallucinated", "judge2_hallucinated"))
    print(agreement(rows, "judge_correct", "judge2_correct"))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch the sub-commands."""
    parser = argparse.ArgumentParser(description="Validate the hallucination judge.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_export = sub.add_parser("export", help="sample answers for manual labelling")
    p_export.add_argument("results", type=Path, nargs="+")
    p_export.add_argument("--n", type=int, default=80)
    p_export.add_argument("--out", type=Path, default=JUDGE_CACHE.parent / "judge_sample.csv")
    p_export.add_argument("--bench", type=Path, default=BENCH_PATH, help="the bench the results came from")
    p_score = sub.add_parser("score", help="judge vs human agreement")
    p_score.add_argument("sample", type=Path)
    p_second = sub.add_parser("second-judge", help="re-grade with another judge model")
    p_second.add_argument("sample", type=Path)
    p_second.add_argument("--bench", type=Path, default=BENCH_PATH)
    p_second.add_argument("--model", default="gpt-4.1")
    p_second.add_argument("--cache", type=Path, default=JUDGE_CACHE)
    args = parser.parse_args(argv)
    if args.command == "export":
        return export(args.results, args.n, args.out, args.bench)
    if args.command == "score":
        return score(args.sample)
    return second_judge(args.sample, args.bench, args.model, args.cache)


if __name__ == "__main__":
    sys.exit(main())
