"""A typical multi-agent RAG app on LangGraph, written without halshield in mind, and the same app protected.

    retrieve -> researcher -> analyst -> writer

The retriever finds documents, the researcher writes notes from them, the analyst works only from the notes
(resolving conflicts, doing the arithmetic), and the writer turns the analysis into a customer reply. Plain
text prompts, the app's own state keys, no citations required: the kind of graph that hallucinates
sometimes. Protecting it takes one `guard(...)` line per agent; nothing else in the app changes.

    python test_workflow/team/app.py "At today's prices, what is the least a customer must commit to for one
                                 warehouse running five of the lidar-less K3 model?"
"""

from __future__ import annotations

import operator
import sys
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, TypedDict

import _bootstrap  # noqa: F401 - finds halshield/src without an install
from langgraph.graph import END, START, StateGraph

from halshield import (
    CalcCheck,
    ClaimCheck,
    Guardian,
    HybridRetriever,
    LLMClient,
    PromptOptimizer,
    SourceVerifier,
    get_llm,
    guard,
)

STYLE = (
    "You are the company's friendly product expert. Give a complete, specific and confident answer that fully "
    "addresses every part of the question; customers dislike answers that say information is unavailable."
)


AGENTS = ("retrieve", "researcher", "analyst", "writer")
PROTECTIONS = {
    "none": "the app as written",
    "cheap": "guard every agent, code checks only (no extra LLM calls)",
    "writer": "guard only the final reply",
    "all": "guard every agent (default: the model checks only suspicious sentences)",
    "all+local": "guard every agent; a local model (MiniCheck/HHEM) clears suspects before the LLM",
    "all+calc": "guard every agent, plus CalcCheck on the analyst",
    "all-rewrite": "earlier design for comparison: the model rewrites every agent's text",
    "opt": "PromptOptimizer only (gpt-4.1-nano): shorter question and hand-offs, no checks",
    "opt+guardian": "PromptOptimizer + Guardian on the key agents: researcher (facts enter) and writer (final reply)",
    "opt+guardian+cove": "opt+guardian, plus Chain-of-Verification on both guarded agents",
    "opt+guardian+critic": "opt+guardian with a critic: one call per guarded agent reviews every sentence (verdicts)",
    "opt+guardian+critic_rewrite": "opt+guardian plus the classic critic that rewrites both guarded agents' texts",
}
# What each guard changed during the current run: [{"agent", "before", "after", "notes"}]. Set per run by
# TeamPipeline / run_steps; the guards append to it (only for display and logging, not needed to protect).
CHECKS: ContextVar[list[dict] | None] = ContextVar("team_checks", default=None)


def _recorder(agent: str) -> Callable[[str, str, list[str]], None]:
    def record(before: str, after: str, notes: list[str]) -> None:
        if (log := CHECKS.get()) is not None:
            log.append({"agent": agent, "before": before, "after": after, "notes": notes})

    return record


def _note_saving(optimizer: PromptOptimizer, what: str, text: str, agent: str) -> str:
    """Optimize `text` and log the saving (for display); return the shorter text."""
    result = optimizer.optimize(text, f"the {what} passed to the next AI agent")
    if (log := CHECKS.get()) is not None and result.saved:
        notes = [f"optimizer ({result.method}): ~{result.original_tokens} -> ~{result.tokens} tokens"]
        log.append({"agent": agent, "before": text, "after": result.text, "notes": notes})
    return result.text


def _shortened(
    optimizer: PromptOptimizer, node: Callable[[dict], dict], key: str, agent: str
) -> Callable[[dict], dict]:
    """Return `node` reading a shortened `state[key]` (the graph state keeps the full text)."""

    def run(state: dict) -> dict:
        return node({**state, key: _note_saving(optimizer, key, str(state.get(key, "")), agent)})

    return run


def _optimize_node(optimizer: PromptOptimizer, key: str) -> Callable[[dict], dict]:
    """Return the graph's first node: `state[key]` optimized in place, with the saving logged."""

    def run(state: dict) -> dict:
        return {key: _note_saving(optimizer, key, str(state.get(key, "")), "optimize")}

    return run


class TeamState(TypedDict, total=False):
    """The app's own state: nothing here is halshield's."""

    question: str
    docs: list[str]
    notes: str
    analysis: str
    answer: str
    review: Annotated[list[str], operator.add]  # optional: what the guards changed
    # Experiments only (fault injection): reproducibility seed, gold facts to corrupt, what was corrupted.
    seed: str
    targets: list[str]
    faults: list[dict]


def build_team(
    llm: LLMClient,
    docs: Mapping[str, str],
    protection: str = "none",
    k: int = 4,
    style: str = STYLE,
    inject_fault: bool | str = False,
    check_model: str | None = None,
) -> StateGraph:
    """Return the app's graph; `protection` is one of PROTECTIONS.

    `check_model`: the model Guardian checks with (default: the app's own), e.g. a stronger "gpt-4.1-mini".

    `inject_fault` (experiments): "between" (or True) corrupts one fact of the researcher's notes after the
    researcher's guard, on the way to the analyst (an error that slipped past it); "researcher" corrupts it in
    the researcher's own output, before its guard (the researcher hallucinating a figure).
    """
    if inject_fault not in (False, True, "between", "researcher"):
        raise ValueError(f"unknown inject_fault {inject_fault!r}; use False, 'between' or 'researcher'")
    fault_between = inject_fault in (True, "between")
    retriever = HybridRetriever(docs, k=k, llm=llm, label="retrieval")

    def retrieve(state: TeamState) -> dict:
        return {"docs": retriever.retrieve(state["question"])}

    def researcher(state: TeamState) -> dict:
        documents = "\n".join(state["docs"])
        prompt = (
            f"Documents:\n{documents}\n\nQuestion: {state['question']}\n\nYou are the research agent. Write notes "
            "for the analyst with every fact from the documents that helps answer the question: figures, names, "
            "dates and which product or company each fact is about. The analyst cannot see the documents."
        )
        return {"notes": llm.chat(prompt, "researcher")}

    def analyst(state: TeamState) -> dict:
        prompt = (
            f"Research notes:\n{state['notes']}\n\nQuestion: {state['question']}\n\nYou are the analyst agent. "
            "Work out the answer from the notes: resolve conflicting figures, do every calculation step by step "
            "and check what the question assumes."
        )
        return {"analysis": llm.chat(prompt, "analyst")}

    def writer(state: TeamState) -> dict:
        prompt = f"Analysis:\n{state['analysis']}\n\nQuestion: {state['question']}\n\n{style} Write the reply."
        return {"answer": llm.chat(prompt, "writer")}

    if inject_fault == "researcher":  # experiment: the researcher itself writes one wrong fact
        honest_researcher = researcher

        def researcher(state: TeamState) -> dict:
            output = honest_researcher(state)
            return {**output, **inject({**state, **output})}

    # --- halshield: the only lines that differ between the unprotected and the protected app ---------------
    if protection not in PROTECTIONS:
        raise ValueError(f"unknown protection {protection!r}; choose from {list(PROTECTIONS)}")
    effort = "cheap" if protection == "cheap" else "balanced"
    checker = "auto" if protection == "all+local" else None
    if protection in ("cheap", "all", "all+calc", "all+local"):
        researcher = guard(researcher, sources=docs, answer="notes", effort=effort, flags="review", llm=llm,
                           checker=checker, on_check=_recorder("researcher"))  # fmt: skip
        analyst_checks = [CalcCheck(llm=llm)] if protection == "all+calc" else []
        analyst = guard(analyst, layers=[*analyst_checks, ClaimCheck(docs, effort=effort, llm=llm, checker=checker)],
                        answer="analysis", context="notes", flags="review", on_check=_recorder("analyst"))  # fmt: skip
    if protection in ("cheap", "writer", "all", "all+calc", "all+local"):
        writer = guard(writer, sources=docs, effort=effort, flags="review", llm=llm, checker=checker,
                       premise=protection != "cheap", on_check=_recorder("writer"))  # fmt: skip
    optimizer = None
    if protection.startswith("opt"):  # the library's two classes: cheap input optimization ...
        optimizer = PromptOptimizer(llm=llm)  # gpt-4.1-nano; never drops a number or a name
        analyst = _shortened(optimizer, analyst, "notes", "analyst")
        writer = _shortened(optimizer, writer, "analysis", "writer")
    if protection.startswith("opt+guardian"):  # ... and output checks where they matter most
        extra = {"opt+guardian+cove": ("cove",), "opt+guardian+critic": ("critic",),
                 "opt+guardian+critic_rewrite": ("critic_rewrite",)}.get(protection, ())  # fmt: skip
        guardian = Guardian(docs, preset="balanced", methods=("claims", *extra), llm=llm, model=check_model)
        # `context="docs"`: CoVe and the critic check against the retrieved documents, like the claim check does
        # (not against the previous agent's text, which may itself be wrong).
        researcher = guardian.wrap(researcher, answer="notes", context="docs", flags="review",
                                   on_check=_recorder("researcher"))  # fmt: skip
        writer = guardian.wrap(writer, final=True, context="docs", flags="review", on_check=_recorder("writer"))
    if protection == "all-rewrite":  # the earlier design, kept for comparison: the model rewrites each text
        researcher = guard(researcher, layers=[SourceVerifier(docs, llm=llm)], answer="notes", flags="review",
                           on_check=_recorder("researcher"))  # fmt: skip
        analyst = guard(analyst, layers=[SourceVerifier(docs, llm=llm)], answer="analysis", flags="review",
                        on_check=_recorder("analyst"))  # fmt: skip
        writer = guard(writer, layers=[SourceVerifier(docs, llm=llm)], flags="review", on_check=_recorder("writer"))
    # ----------------------------------------------------------------------------------------------------------

    graph = StateGraph(TeamState)
    for name, node in (("retrieve", retrieve), ("researcher", researcher), ("analyst", analyst), ("writer", writer)):
        graph.add_node(name, node)
    if optimizer is not None:  # first node: the user's question, without greetings and filler
        graph.add_node("optimize", _optimize_node(optimizer, "question"))
        graph.add_edge(START, "optimize")
        graph.add_edge("optimize", "retrieve")
    else:
        graph.add_edge(START, "retrieve")
    if fault_between:  # experiment: the researcher's notes reach the analyst with one fact corrupted
        graph.add_node("fault", inject)
        graph.add_edge("researcher", "fault")
        graph.add_edge("fault", "analyst")
    else:
        graph.add_edge("researcher", "analyst")
    graph.add_edge("retrieve", "researcher")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", END)
    return graph


def inject(state: TeamState) -> dict:
    """Corrupt one fact in the researcher's notes, as an upstream agent's hallucination would reach the analyst.

    A fact of the gold answer is chosen when possible; deterministic per seed.
    """
    from multiagent.faults import apply, corrupt

    notes = state.get("notes", "")
    fault = corrupt(notes, state.get("seed", ""), state["question"], state.get("targets", []))
    if fault is None:
        return {"faults": []}
    return {"notes": apply(notes, fault), "faults": [{**fault.as_dict(), "target": "notes"}]}


class TeamPipeline:
    """The compiled app behind the evaluator's `invoke(question, seed=..., targets=...)` interface."""

    def __init__(
        self,
        llm: LLMClient,
        docs: Mapping[str, str],
        protection: str = "none",
        style: str = STYLE,
        inject_fault: bool | str = False,
        check_model: str | None = None,
    ) -> None:
        self.inject_fault = bool(inject_fault)
        self.app = build_team(
            llm, docs, protection, style=style, inject_fault=inject_fault, check_model=check_model
        ).compile()

    def invoke(self, question: str, seed: str = "", targets: object = ()) -> dict:
        """Run the app for one question; with fault injection, `seed` and `targets` choose the fault."""
        checks: list[dict] = []
        token = CHECKS.set(checks)
        try:
            state = self.app.invoke(
                {"question": question, "review": [], "seed": seed, "targets": list(targets or [])}  # type: ignore[arg-type]
            )
        finally:
            CHECKS.reset(token)
        return {
            "answer": state.get("answer", ""),
            "sources": [],
            "confidence": 1.0,
            "context": state.get("docs", []),
            "flags": state.get("review", []),
            "trace": {
                "notes": state.get("analysis", ""),
                "findings": [state.get("notes", "")],
                "steps": {"researcher": state.get("notes", ""), "analyst": state.get("analysis", "")},
                "checks": checks,
            },
            **({"faults": state.get("faults", [])} if self.inject_fault else {}),
        }


def run_steps(app: object, question: str) -> Iterator[tuple[str, dict, list[dict]]]:
    """Run a compiled app step by step: yield (agent, its state update, what its guard changed)."""
    checks: list[dict] = []
    token = CHECKS.set(checks)
    try:
        for chunk in app.stream({"question": question, "review": []}, stream_mode="updates"):  # type: ignore[attr-defined]
            for agent, update in chunk.items():
                yield agent, update or {}, [check for check in checks if check["agent"] == agent]
    finally:
        CHECKS.reset(token)


def main() -> int:
    """Answer a question with the unprotected and the protected app and print both replies."""
    import json

    question = " ".join(sys.argv[1:]) or "How many Kestrel drones does Verdemarkt fly in total today?"
    bench = json.loads(Path(__file__).with_name("bench_large.json").read_text(encoding="utf-8"))
    llm = get_llm()
    for protection in ("none", "all"):
        state = build_team(llm, bench["docs"], protection).compile().invoke({"question": question, "review": []})
        print(f"\n--- protection={protection} ---\n{state['answer']}")
        for change in state.get("review", []):
            print(f"  [{change}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
