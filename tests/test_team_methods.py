"""The core configs end to end with a scripted LLM: each method really runs and changes what it should."""

from __future__ import annotations

import re

import pytest

from fakes import FakeLLM
from workflow import CHECKS, build_team

DOCS = {
    "d1": "The K3 drone flies for 52 minutes on a full charge.",
    "d2": "The K3 Lite drone flies for 40 minutes on a full charge.",
    "d3": "Kestrel Robotics was founded in 2014 in Tallinn.",
}
NOTES = "Hello! Let's break this down. The K3 drone flies for 45 minutes on a full charge. I hope this helps!"
ANSWER = "The K3 drone flies for 45 minutes on a full charge."
ANALYST_PROMPTS: list[str] = []


def script(prompt: str):
    if prompt.startswith("Rewrite the text below"):
        return {"text": ""}  # the optimizer's model gives nothing usable: the rules' version stays
    if "You are the research agent" in prompt:
        return NOTES
    if "You are the analyst agent" in prompt:
        ANALYST_PROMPTS.append(prompt)
        return "The K3 flies 52 minutes per charge."
    if "Write the reply" in prompt:
        return ANSWER
    if prompt.startswith("Documents:") and "Sentences from the agent's output" in prompt:
        claims = prompt.split("Sentences from the agent's output to check:", 1)[1]
        numbered = re.findall(r"^\s*\[?(\d+)[\].:)]\s*(.*)$", claims, re.MULTILINE)
        verdicts = []
        for n, text in numbered:  # like a real verifier: a K3 flight time that is not 52 minutes is wrong
            if (match := re.search(r"K3 drone flies for (\d+) minutes", text)) and match.group(1) != "52":
                verdicts.append({"sentence": int(n), "verdict": "wrong", "wrong": match.group(1), "correct": "52"})
        return {"verdicts": verdicts}
    if prompt.startswith("Answer:") and "factual claims" in prompt:  # CoVe plan
        return {"checks": [{"claim": "flies 45 minutes", "question": "How long does the K3 fly?"}]}
    if prompt.startswith("Context:") and "Answer each question independently" in prompt:  # CoVe verify
        return {"answers": ["52 minutes."]}
    if prompt.startswith("Draft answer:"):  # CoVe revise
        draft = prompt.split("Draft answer:", 1)[1].split("Independent checks", 1)[0].strip()
        return {"answer": draft.replace("45", "52")}
    if "strict reviewer" in prompt:  # critic
        draft = prompt.split("Answer:", 1)[1].split("You are a strict reviewer", 1)[0].strip()
        return {"answer": draft.replace("45", "52"), "confidence": 0.8}
    return {}


def run(protection: str) -> tuple[dict, FakeLLM, list[dict]]:
    ANALYST_PROMPTS.clear()
    llm = FakeLLM(script)
    checks: list[dict] = []
    token = CHECKS.set(checks)
    try:
        state = (
            build_team(llm, DOCS, protection)
            .compile()
            .invoke({"question": "Hi! How long does the K3 fly? Thanks!", "review": []})
        )
    finally:
        CHECKS.reset(token)
    return state, llm, checks


def test_unprotected_app_passes_the_wrong_fact_through():
    state, _, _ = run("none")
    assert state["answer"] == ANSWER and state["notes"] == NOTES
    assert "Hello!" in ANALYST_PROMPTS[0]


def test_optimizer_only_shortens_without_checking():
    state, _, checks = run("opt")
    assert state["question"] == "How long does the K3 fly?"
    assert state["notes"] == NOTES  # the graph keeps the full text; the analyst read the short one
    assert "Hello!" not in ANALYST_PROMPTS[0] and "I hope this helps" not in ANALYST_PROMPTS[0]
    assert "45 minutes" in ANALYST_PROMPTS[0]
    assert state["answer"] == ANSWER  # no checks: the writer's wrong number stays
    assert {check["agent"] for check in checks} == {"optimize", "analyst"}


@pytest.mark.parametrize(
    "protection", ["opt+guardian", "opt+guardian+cove", "opt+guardian+critic", "opt+guardian+critic_rewrite"]
)
def test_guardian_fixes_the_researcher_and_the_writer(protection):
    state, llm, checks = run(protection)
    assert "45" not in state["notes"] and "52 minutes" in state["notes"]
    assert state["answer"] == "The K3 drone flies for 52 minutes on a full charge."
    assert {"researcher", "writer"} <= {check["agent"] for check in checks if check["before"] != check["after"]}
    labels = set(llm.labels())
    assert ("cove" in labels) == protection.endswith("cove")
    assert ("critic" in labels) == protection.endswith(("critic", "critic_rewrite"))
    if protection.endswith("+critic"):  # the critic replaces the claims check's model step: one call per agent
        assert "claim_check" not in labels and llm.labels().count("critic") == 2


def test_cove_and_critic_see_the_documents_not_the_previous_agent():
    for protection, marker in (("opt+guardian+cove", "Answer each question independently"),
                               ("opt+guardian+critic_rewrite", "strict reviewer")):  # fmt: skip
        _, llm, _ = run(protection)
        prompts = [prompt for _, prompt, _ in llm.prompts if marker in prompt]
        assert prompts and all("52 minutes on a full charge" in prompt for prompt in prompts)


def run_with_fault(protection: str, where: str) -> dict:
    llm = FakeLLM(script)
    app = build_team(llm, DOCS, protection, inject_fault=where).compile()
    notes = "The K3 drone flies for 52 minutes on a full charge."
    llm.respond = lambda prompt: notes if "You are the research agent" in prompt else script(prompt)
    return app.invoke({"question": "How long does the K3 fly?", "review": [], "seed": "s", "targets": ["52"]})


def test_a_fault_planted_in_the_researcher_is_caught_by_its_guardian():
    plain = run_with_fault("none", "researcher")
    assert plain["faults"] and plain["faults"][0]["original"] == "52"
    corrupted = plain["faults"][0]["corrupted"]
    assert corrupted in plain["notes"]
    guarded = run_with_fault("opt+guardian", "researcher")
    assert guarded["faults"][0]["corrupted"] == corrupted  # the same fault (deterministic per seed)
    assert corrupted not in guarded["notes"] and "52 minutes" in guarded["notes"]


def test_a_fault_between_agents_passes_the_researchers_guardian():
    state = run_with_fault("opt+guardian", "between")
    assert state["faults"][0]["corrupted"] in state["notes"]  # after the researcher's guard: not its job


def test_unknown_fault_mode_is_rejected():
    with pytest.raises(ValueError):
        build_team(FakeLLM(script), DOCS, "none", inject_fault="writer")


def test_a_name_inside_the_right_name_is_not_a_propagated_fault():
    from evaluation.evaluator import mentions_alone

    assert not mentions_alone("The K3 Lite flies 40 minutes.", "K3", "K3 Lite")
    assert mentions_alone("The K3 flies 40 minutes.", "K3", "K3 Lite")
    assert mentions_alone("The K3 Lite flies 40 minutes.", "K3 Lite", "K3")
    assert mentions_alone("It flies 68 minutes.", "68", "52") and not mentions_alone("It flies 52.", "68", "52")
