"""guard(): protecting existing nodes with their own state keys."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from halshield import ABSTAIN_MSG, CalcCheck, SourceVerifier, guard

from evaluation.simulated_llm import SimulatedLLM
from fakes import FakeLLM
from workflow import TeamPipeline, build_team, run_steps


def verifier_script(prompt: str) -> dict:
    """Fix 60 minutes to 38, delete anything about prices."""
    draft = prompt.split("instead of documents):\n", 1)[1].split("\n\nYou are", 1)[0]
    fixed = draft.replace("60 minutes", "38 minutes")
    fixed = " ".join(sentence for sentence in fixed.split(". ") if "costs" not in sentence)
    return {"issues": [], "answer": fixed, "confidence": 0.8}


def test_guard_checks_a_plain_node_under_its_own_key(docs):
    calls = []

    def writer(state):
        calls.append(state)
        return {"reply": "The K2 flies 60 minutes."}

    guarded = guard(writer, layers=[SourceVerifier(docs, llm=FakeLLM(verifier_script))], answer="reply", question="ask")
    assert guarded({"ask": "How long does the K2 fly?"}) == {"reply": "The K2 flies 38 minutes."}
    assert calls == [{"ask": "How long does the K2 fly?"}]  # the node ran unchanged, once


def test_guard_checks_each_item_of_a_list_and_abstains_when_nothing_is_left(docs):
    def researcher(state):
        return {"notes": ["The K2 flies 60 minutes.", "It costs 9 euros.", ""]}

    guarded = guard(researcher, layers=[SourceVerifier(docs, llm=FakeLLM(verifier_script))], answer="notes")
    assert guarded({"question": "q"})["notes"] == ["The K2 flies 38 minutes.", ABSTAIN_MSG, ""]


def test_guard_leaves_outputs_without_the_key_alone_and_reports_flags(docs):
    llm = FakeLLM(verifier_script)
    untouched = guard(lambda state: {"docs": ["x"]}, sources=docs, llm=llm)
    assert untouched({"question": "q"}) == {"docs": ["x"]} and llm.prompts == []
    flagged = guard(lambda state: {"answer": "The K2 flies 60 minutes."}, layers=[SourceVerifier(docs, llm=llm)],
                    flags="review")  # fmt: skip
    assert flagged({"question": "q"})["review"] == ["verifier: answer revised"]


def test_guard_with_custom_layers_uses_the_context_key(docs):
    llm = FakeLLM(lambda prompt: {"checks": [{"value": "100", "quantity": "sum", "expression": "38 + 52"}]})
    node = guard(lambda state: {"analysis": "Together 100 minutes."}, layers=[CalcCheck(llm=llm)],
                 answer="analysis", context="notes")  # fmt: skip
    assert node({"question": "q", "notes": "K2 38 minutes; K3 52 minutes."})["analysis"] == "Together 90 minutes."


def test_guard_validates_its_arguments(docs):
    with pytest.raises(ValueError, match="sources"):
        guard(lambda state: state)
    with pytest.raises(TypeError):
        guard("not a node", sources=docs, llm=FakeLLM())
    with pytest.raises(TypeError):
        guard(lambda state: state, layers=[object()])


def test_guard_inside_a_langgraph_with_its_own_schema(docs):
    class State(TypedDict, total=False):
        question: str
        answer: str
        review: Annotated[list[str], operator.add]

    llm = FakeLLM(verifier_script)
    graph = StateGraph(State)
    writer = guard(
        lambda state: {"answer": "The K2 flies 60 minutes."}, layers=[SourceVerifier(docs, llm=llm)], flags="review"
    )
    graph.add_node("writer", writer)
    graph.add_edge(START, "writer")
    graph.add_edge("writer", END)
    state = graph.compile().invoke({"question": "How long does the K2 fly?", "review": []})
    assert state["answer"] == "The K2 flies 38 minutes." and state["review"] == ["verifier: answer revised"]


@pytest.mark.parametrize(
    "protection", ["none", "cheap", "writer", "all", "all+calc", "all+local", "all-rewrite", "opt", "opt+guardian"]
)
def test_team_app_runs_unprotected_and_protected(protection):
    from evaluation import Bench

    bench = Bench.load("test_workflow/bench_large.json")
    output = TeamPipeline(SimulatedLLM(), bench.docs, protection).invoke(bench.cases[0].question)
    assert output["answer"] and output["context"]
    with pytest.raises(ValueError):
        build_team(SimulatedLLM(), bench.docs, "everything")


def test_team_app_records_what_each_guard_changed():
    from evaluation import Bench
    from workflow import run_steps

    bench = Bench.load("test_workflow/bench_large.json")
    output = TeamPipeline(SimulatedLLM(), bench.docs, "all").invoke(bench.cases[0].question)
    assert {check["agent"] for check in output["trace"]["checks"]} == {"researcher", "analyst", "writer"}
    app = build_team(SimulatedLLM(), bench.docs, "all").compile()
    steps = list(run_steps(app, bench.cases[0].question))
    assert [agent for agent, _, _ in steps] == ["retrieve", "researcher", "analyst", "writer"]
    assert steps[3][2] and steps[3][2][0]["after"] == steps[3][1]["answer"]


def test_team_app_with_optimizer_starts_with_the_optimize_node():
    from evaluation import Bench

    bench = Bench.load("test_workflow/bench_large.json")
    app = build_team(SimulatedLLM(), bench.docs, "opt+guardian").compile()
    steps = [agent for agent, _, _ in run_steps(app, "Hello! " + bench.cases[0].question + " Thanks so much!")]
    assert steps[:2] == ["optimize", "retrieve"] and steps[-1] == "writer"
