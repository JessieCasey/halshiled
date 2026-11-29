"""Statistics helpers and the analysis tables."""

from __future__ import annotations

import pandas as pd
import pytest

from analyze import adaptive_sweep, cascade_table, origin_table, paired_table, risk_auroc, summary_with_ci
from evaluation.stats import bootstrap_mean, cohen_kappa, holm, mcnemar_exact, paired_test, sign_flip_p, wilson


def records(config: str, outcomes: dict[str, list[int]], **extra) -> list[dict]:
    rows = []
    for case_id, runs in outcomes.items():
        for run, ok in enumerate(runs):
            rows.append({
                "config": config, "id": case_id, "run": run, "category": "x", "clean_and_correct": float(ok),
                "hallucinated": float(not ok), "abstained": 0.0, "correct": float(ok), "tokens": 100, "calls": 1,
                "risk": 0.0, "risk_signals": [], **extra,
            })  # fmt: skip
    return rows


def test_basic_statistics():
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    interval = wilson(5, 10)
    assert interval.low < 0.5 < interval.high
    assert bootstrap_mean([1, 1, 1]).low == 1.0
    assert sign_flip_p([1.0] * 10) == pytest.approx(2 / 1024)
    assert sign_flip_p([0.0, 0.0]) == 1.0


def test_paired_test_pairs_by_case():
    frame = pd.DataFrame(
        records("base", {f"c{i}": [0, 0] for i in range(12)}) + records("new", {f"c{i}": [1, 1] for i in range(12)})
    )
    test = paired_test(frame, "clean_and_correct", "new", "base")
    assert test.difference.estimate == 1.0 and test.higher == 12 and test.p_permutation < 0.001
    table = paired_table(frame, ["base", "new"], "base")
    assert set(table["significant"]) == {"yes"}
    summary = summary_with_ci(frame, ["base", "new"])
    assert summary.loc["new", "clean & correct"] == 1.0


def test_adaptive_sweep_mixes_cheap_and_expensive_answers():
    cheap = records("cheap", {"a": [1], "b": [0]})
    cheap[1]["risk"] = 2.0  # the wrong cheap answer is the risky one
    expensive = records("exp", {"a": [1], "b": [1]})
    for row in expensive:
        row["tokens"] = 1000
    sweep = adaptive_sweep(pd.DataFrame(cheap + expensive), "cheap", "exp").set_index("threshold")
    assert sweep.loc[2.0, "clean_and_correct"] == 1.0 and sweep.loc[2.0, "tokens/q"] == 600
    assert sweep.loc[float("inf"), "clean_and_correct"] == 0.5 and sweep.loc[0.0, "escalated"] == 1.0
    assert risk_auroc(pd.DataFrame(cheap), "cheap") == 1.0


def test_cascade_and_origin_tables():
    fault = {"target": "f1", "kind": "number", "original": "52", "corrupted": "78", "relevant": True,
             "reached_analyst": True, "propagated": True, "recovered": False}  # fmt: skip
    rows = records("none/none", {"a": [1]}) + records("none/between", {"a": [0]}, faults=[fault])
    rows[0]["faults"] = []
    for row in rows:
        row["stage_unsupported"] = {"researcher": ["x"], "analyst": [], "writer": ["x"]}
    frame = pd.DataFrame(rows)
    cascade = cascade_table(frame)
    assert cascade.iloc[0]["propagated to answer"] == 1.0 and cascade.iloc[0]["Δ c&c from fault (pp)"] == -100
    origins = origin_table(frame)
    assert origins.iloc[0]["final halluc. started at researcher"] == 1.0


def test_load_as_repeats_shifts_runs(tmp_path):
    import json

    from analyze import load

    paths = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in records("cfg", {"c1": [1]})))
        paths.append(path)
    assert sorted(load(paths, as_repeats=True)["run"]) == [0, 1]
    assert set(load(paths)["config"]) == {"cfg", "b:cfg"}


def test_budget_stop_keeps_only_cases_every_config_finished():
    from evaluation import Bench, HallucinationJudge
    from evaluation.evaluator import Evaluator
    from evaluation.simulated_llm import SimulatedLLM

    bench = Bench.load("test_workflow/bench.json").select(limit=4)
    llm = SimulatedLLM()
    spent = iter([0.0] * 5 + [9.0] * 100)
    evaluator = Evaluator(llm, HallucinationJudge(SimulatedLLM(), bench.docs), bench,
                          spent=lambda: next(spent), max_usd=1.0)  # fmt: skip
    report = evaluator.run({"baseline": [], "other": []}, workers=1, verbose=False)
    assert evaluator.stopped_for_budget
    per_case = pd.DataFrame(report.records).groupby("id")["config"].nunique()
    assert len(per_case) >= 1 and (per_case == 2).all()


def test_progress_reads_the_last_answer_line_of_a_log(tmp_path):
    import run_experiments

    log = tmp_path / "run.log"
    assert run_experiments._progress(log) == "?"
    log.write_text("done     config  run\n1/276   team  0  c01  ok\n2/276   team  0  c02  ok\n", encoding="utf-8")
    assert run_experiments._progress(log) == "2/276"
    log.write_text("loading\n", encoding="utf-8")
    assert run_experiments._progress(log) == "starting"
