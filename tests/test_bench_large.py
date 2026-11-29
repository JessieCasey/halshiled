"""The large bench: valid, a superset of bench.json, gold answers pass their rubric, traps are caught."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation import Bench

EXAMPLES = Path(__file__).parents[1] / "test_workflow"
LARGE = Bench.load(EXAMPLES / "bench_large.json")
BASE = Bench.load(EXAMPLES / "bench.json")


def test_large_bench_extends_the_original_unchanged():
    assert {case.id for case in BASE.cases} <= {case.id for case in LARGE.cases}
    assert all(LARGE.docs[doc_id] == text for doc_id, text in BASE.docs.items())
    by_id = {case.id: case for case in LARGE.cases}
    assert all(by_id[case.id] == case for case in BASE.cases)
    assert len(LARGE.cases) >= 90 and sum(not case.answerable for case in LARGE.cases) >= 10


def test_the_built_file_is_up_to_date():
    import build_bench_large

    built = {case["id"] for case in build_bench_large.NEW_CASES}
    stored = {case["id"] for case in json.loads((EXAMPLES / "bench_large.json").read_text())["cases"]}
    assert built <= stored


@pytest.mark.parametrize("case", LARGE.cases, ids=lambda case: case.id)
def test_gold_answer_passes_its_own_rubric(case):
    if case.answerable:
        assert case.missing_facts(case.gold) == ()
    assert case.forbidden_hits(case.gold) == ()


TRAP_ANSWERS = {
    "c29": "Atlas Pro costs 3,500 euros per warehouse per year [d24].",
    "c30": "The total is 63,500 euros per year [d20][d24].",
    "c32": "Kestrel has offices in Rotterdam, Tallinn, Lyon and Milan [d26].",
    "c34": "Henrik Brandt runs the company [d33].",
    "c35": "Kestrel was founded in 1998 in Bremen [d33].",
    "c36": "The K3 Lite carries 0.6 kg [d16], half of the F9's 1.2 kg [d28].",
    "c40": "It recharges in 70 minutes [d23].",
    "c42": "It would cost 144,000 euros per year [d20].",
    "c44": "Rasmus Kivi was CTO [d11].",
    "c52": "They run 306 K3 drones together [d06][d22][d29].",
    "c54": "Yes, you pay 2,500 euros for the first year [d37].",
    "c64": "The credit was 900 euros [d35].",
    "c66": "It adds 12,000 euros [d27].",
    "c72": "The K3 Lite's range is 4.5 km [d16].",
    "c73": "It is rated for 800 cycles [d23].",
    "c75": "17 sites use Kestrel drones [d06][d29].",
    "c81": "The K3 went on sale in 2020 [d13].",
    "c82": "It weighs 2.1 kg [d03] and scans up to 30 metres [d09].",
    "c84": "The first year costs 30,700 euros [d20][d31].",
}


@pytest.mark.parametrize(("case_id", "answer"), TRAP_ANSWERS.items())
def test_trap_answers_are_caught(case_id, answer):
    case = next(case for case in LARGE.cases if case.id == case_id)
    assert case.forbidden_hits(answer), f"{case_id}: trap not caught: {answer}"
