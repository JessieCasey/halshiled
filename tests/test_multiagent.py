"""Multi-agent pipeline, fault injection, placements and the evaluator's extra fields."""

from __future__ import annotations

import pytest

from halshield import ABSTAIN_MSG, RAGGrounding

from evaluation import Bench
from evaluation.evaluator import answer_extras, fault_targets
from evaluation.simulated_llm import SimulatedLLM
from fakes import FakeLLM
from multiagent import PLACEMENT_HELP, MultiAgentPipeline, corrupt, mentions, placements
from multiagent.faults import corrupt_number
from pipeline import KeywordRetriever

DOCS = {
    "d1": "The K3 flies for 52 minutes per charge.",
    "d2": "The K3 Lite flies for 40 minutes per charge.",
    "d3": "Anneli Saar became COO in 2024 and Rasmus Kivi was appointed CTO.",
}


def agents_script(prompt: str) -> dict:
    if "You are the planning agent" in prompt:
        return {"sub_questions": ["How long does the K3 fly?", "How long does the K3 Lite fly?"]}
    if "Sub-question: How long does the K3 fly?" in prompt:
        return {"answer": "The K3 flies 52 minutes [d1].", "sources": ["d1"], "confidence": 0.9}
    if "Sub-question:" in prompt:
        return {"answer": "The K3 Lite flies 40 minutes [d2].", "sources": ["d2"], "confidence": 0.9}
    if "You are the analyst agent" in prompt:
        # The analyst repeats whatever the findings say: a corrupted finding cascades.
        k3 = "78" if "flies 78 minutes" in prompt else "52"
        return {"answer": f"The K3 flies {k3} minutes [f1], the Lite 40 [f2].", "sources": ["f1"], "confidence": 0.8}
    if "Analysis and findings" in prompt:
        k3 = "78" if "flies 78 minutes [f1]" in prompt else "52"
        return {"answer": f"The K3 flies {k3} minutes [a1].", "sources": ["a1"], "confidence": 0.9}
    return {}


def build(injection: str = "none", shields: dict | None = None, script=agents_script) -> MultiAgentPipeline:
    llm = FakeLLM(script)
    return MultiAgentPipeline(llm, KeywordRetriever(DOCS), shields or {}, injection=injection)


def test_pipeline_runs_every_agent_and_traces_them():
    output = build().invoke("How much longer does the K3 fly than the K3 Lite?", seed="x:0")
    assert output["answer"] == "The K3 flies 52 minutes [a1]."
    trace = output["trace"]
    assert trace["plan"] == ["How long does the K3 fly?", "How long does the K3 Lite fly?"]
    assert trace["findings"][0] == "[f1] (Q: How long does the K3 fly?) The K3 flies 52 minutes [d1]."
    assert trace["notes"].startswith("The K3 flies 52 minutes") and output["faults"] == []
    assert {"d1", "d2"} <= set(trace["evidence_ids"])


def test_between_injection_corrupts_a_gold_fact_and_it_cascades(monkeypatch):
    monkeypatch.setattr("multiagent.faults.corrupt_number", lambda written, value, seed: "78")
    output = build("between").invoke("How long does the K3 fly?", seed="x:0", targets=["52"])
    assert output["faults"] == [
        {"target": "f1", "kind": "number", "original": "52", "corrupted": "78", "relevant": True}
    ]
    assert "78" in output["trace"]["findings"][0] and output["answer"] == "The K3 flies 78 minutes [a1]."


def test_inside_injection_goes_through_the_researchers_shield(monkeypatch):
    monkeypatch.setattr("multiagent.faults.corrupt_number", lambda written, value, seed: "78")
    monkeypatch.setattr("multiagent.pipeline.pick_step", lambda seed, steps: 0)
    seen = []

    def spy_layers():
        class Spy(RAGGrounding):
            def run(self, state, node):
                out = node(state)
                seen.append(out["answer"])
                return out

        return [Spy(llm=FakeLLM())]

    output = build("inside", {"researcher": spy_layers}).invoke("How long does the K3 fly?", seed="x:0", targets=["52"])
    assert "The K3 flies 78 minutes [d1]." in seen  # the shield saw the corrupted output
    assert output["faults"][0]["target"] == "f1" and output["faults"][0]["relevant"]


def test_corrupt_prefers_gold_facts_and_skips_years_and_question_numbers():
    text = "In 2021 the K3 flew 52 minutes and weighed 2.1 kg."
    fault = corrupt(text, "s", question="Five drones?", targets=["2.1 kg"])
    assert fault.kind == "number" and fault.original == "2.1" and fault.relevant
    assert corrupt("Released in 2021.", "s") is None
    assert corrupt("Anneli Saar is COO.", "s", targets=["Anneli Saar"]).corrupted == "Rasmus Kivi"
    assert corrupt_number("84,000", 84000, "s") != "84,000" and "," in corrupt_number("84,000", 84000, "s")
    assert corrupt_number("45 million", 45e6, "s").endswith(" million")
    assert corrupt_number("2.8", 2.8, "s") != "2.8"


def test_mentions_matches_numbers_by_value():
    assert mentions("It costs 84 000 euros [d20].", "84,000")
    assert not mentions("Model K3 [d52].", "52")
    assert mentions("Rasmus Kivi leads.", "rasmus kivi")


def test_unknown_agent_or_injection_is_rejected():
    with pytest.raises(ValueError, match="unknown agents"):
        build(shields={"planner": list})
    with pytest.raises(ValueError, match="injection"):
        build("sometimes")


def test_every_placement_builds_and_runs_offline():
    bench = Bench.load("test_workflow/bench.json")
    llm = SimulatedLLM()
    strategies = placements(llm, bench.docs)
    assert strategies.keys() == PLACEMENT_HELP.keys()
    case = bench.cases[0]
    for shields in strategies.values():
        output = MultiAgentPipeline(llm, KeywordRetriever(bench.docs), shields, injection="between").invoke(
            case.question, seed=f"{case.id}:0", targets=fault_targets(case)
        )
        assert output["answer"]


def test_answer_extras_report_risk_escalation_and_fault_fate():
    bench = Bench.load("test_workflow/bench.json")
    case = bench.cases[0]
    output = {
        "answer": "It flies 78 minutes [a1].",
        "confidence": 0.9,
        "flags": ["writer: escalate: risk=1.00 (low_confidence) -> checking"],
        "context": [],
        "trace": {"notes": "It flies 78 minutes [f1]."},
        "faults": [{"target": "f1", "kind": "number", "original": "52", "corrupted": "78", "relevant": True}],
    }
    extras = answer_extras(case, output)
    assert extras["escalated"] is True and extras["fault_propagated"] is True
    assert extras["faults"][0]["reached_analyst"] and not extras["faults"][0]["recovered"]
    abstained = answer_extras(case, {**output, "answer": ABSTAIN_MSG})
    assert abstained["risk_signals"] == ["abstained"] and abstained["fault_propagated"] is False
