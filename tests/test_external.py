"""HotpotQA conversion and per-case judge documents."""

from __future__ import annotations

import json

from evaluation import Bench, HallucinationJudge
from external.hotpotqa import convert, from_hf, sample, slug
from fakes import FakeLLM

ITEMS = [
    {
        "_id": "a1",
        "question": "Which magazine was started first, Arthur's Magazine or First for Women?",
        "answer": "Arthur's Magazine",
        "type": "comparison",
        "level": "hard",
        "supporting_facts": [["Arthur's Magazine", 0], ["First for Women", 0]],
        "context": [
            ["Arthur's Magazine", ["Arthur's Magazine (1844-1846) was an American literary periodical."]],
            ["First for Women", ["First for Women is a woman's magazine started in 1989."]],
            ["Radio City", ["Radio City is India's first private FM radio station."]],
        ],
    },
    {
        "_id": "a2",
        "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
        "answer": "yes",
        "type": "comparison",
        "level": "hard",
        "supporting_facts": [["Scott Derrickson", 0], ["Ed Wood", 0]],
        "context": [
            ["Scott Derrickson", ["Scott Derrickson is an American director."]],
            ["Ed Wood", ["Edward Davis Wood Jr. was an American filmmaker."]],
            ["Radio City", ["Radio City is India's first private FM radio station."]],
        ],
    },
]


def test_convert_builds_a_valid_bench_with_shared_corpus(tmp_path):
    path = tmp_path / "hotpot.json"
    path.write_text(json.dumps(convert(ITEMS)))
    bench = Bench.load(path)
    assert len(bench.docs) == 5  # the shared "Radio City" paragraph is stored once
    first, second = bench.cases
    assert first.must_include == (("Arthur's Magazine",),) and second.must_include == ()  # yes/no: judged
    assert first.evidence == ("arthur_s_magazine", "first_for_women") and len(first.docs) == 3
    assert "radio_city" in first.docs and "radio_city" in second.docs


def test_judge_sees_only_the_cases_documents(tmp_path):
    path = tmp_path / "hotpot.json"
    path.write_text(json.dumps(convert(ITEMS)))
    bench = Bench.load(path)
    llm = FakeLLM(lambda prompt: {"claims": [], "abstained": False, "trap_triggered": False, "correct": True})
    HallucinationJudge(llm, bench.docs).grade(bench.cases[1], "Yes, both are American.")
    prompt = llm.prompts[0][1]
    assert "Scott Derrickson is an American director" in prompt and "Arthur's Magazine (1844" not in prompt


def test_hf_rows_and_sampling():
    row = {
        "id": "x", "question": "q", "answer": "a", "type": "bridge", "level": "hard",
        "context": {"title": ["T"], "sentences": [["s."]]},
        "supporting_facts": {"title": ["T"], "sent_id": [0]},
    }  # fmt: skip
    assert from_hf(row)["context"] == [("T", ["s."])]
    assert len(sample(ITEMS * 5, 3, "hard", 1)) == 3 and slug("Ed Wood (film)") == "ed_wood_film"
