"""Four-agent LangGraph pipeline: planner -> researchers -> analyst -> writer, each agent optionally shielded.

The researchers' findings are the analyst's only evidence, and the analysis is the writer's: an error an
upstream agent makes becomes a "fact" for every agent after it. That is the cascade this pipeline measures.
"""

from __future__ import annotations

import contextvars
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from halshield import ABSTAIN_MSG, Layer, LLMClient, Node, Retriever, Shield, State
from halshield.utils import cited

from .agents import Analyst, FinalWriter, Planner, Researcher
from .faults import InsideFault, apply, corrupt, pick_step

Injection = Literal["none", "between", "inside"]
AGENTS = ("researcher", "analyst", "writer")
LayerFactory = Callable[[], Sequence[Layer]]
_FINDING_PREFIX = re.compile(r"^\[(f\d+)\]\s*")


class MASState(TypedDict, total=False):
    """Graph state of the multi-agent pipeline."""

    question: str
    seed: str
    targets: list[str]  # gold facts, so injected faults hit what the answer needs
    plan: list[str]
    findings: list[str]  # "[f1] (Q: sub-question) finding ..." entries: the analyst's context
    evidence: list[str]  # "[d03] ..." document chunks the researchers saw
    notes: str  # the analyst's answer: the writer's main context
    answer: str
    sources: list[str]
    confidence: float
    context: list[str]
    flags: Annotated[list[str], operator.add]
    trace: dict[str, Any]
    faults: list[dict[str, str]]


def finding_entry(index: int, sub_question: str, answer: str) -> str:
    """Return a researcher's finding as a citable "[f<n>] ..." context entry."""
    return f"[f{index + 1}] (Q: {sub_question}) {answer}"


class MultiAgentPipeline:
    """Compiles the four-agent graph. `shields` maps an agent name to a factory of its layers.

    A factory (not a list) because layers keep per-instance state such as retrievers: each agent gets
    its own. Agents without an entry run unprotected. `injection` corrupts one research finding per
    question: "between" in the message passed to the analyst (an error that escaped the researcher),
    "inside" in the researcher's own output (its shield sees the fault).
    """

    def __init__(
        self,
        llm: LLMClient,
        retriever: Retriever,
        shields: Mapping[str, LayerFactory] | None = None,
        injection: Injection = "none",
        writer_style: str = "helpful",
        max_steps: int = 4,
        workers: int = 4,
    ) -> None:
        shields = dict(shields or {})
        if unknown := set(shields) - set(AGENTS):
            raise ValueError(f"unknown agents {sorted(unknown)}; shieldable agents: {list(AGENTS)}")
        if injection not in ("none", "between", "inside"):
            raise ValueError(f"injection must be none, between or inside, got {injection!r}")
        self.llm, self.retriever, self.injection, self.workers = llm, retriever, injection, workers
        self.planner = Planner(llm, max_steps)
        researcher: Node = Researcher(llm)
        if injection == "inside":
            researcher = InsideFault(researcher)
        self.researcher = self._shield(shields, "researcher", researcher)
        self.analyst = self._shield(shields, "analyst", Analyst(llm))
        self.writer = self._shield(shields, "writer", FinalWriter(llm, writer_style))
        self.shielded = tuple(sorted(shields))

        graph = StateGraph(MASState)
        graph.add_node("planner", self._plan)
        graph.add_node("researchers", self._research)
        graph.add_node("analyst", self._analyse)
        graph.add_node("writer", self._write)
        graph.add_edge(START, "planner")
        graph.add_edge("planner", "researchers")
        graph.add_edge("researchers", "analyst")
        graph.add_edge("analyst", "writer")
        graph.add_edge("writer", END)
        self.app = graph.compile()

    @staticmethod
    def _shield(shields: Mapping[str, LayerFactory], agent: str, node: Node) -> Node:
        return Shield(list(shields[agent]())).wrap(node) if agent in shields else node

    # --- nodes -------------------------------------------------------------------------------------

    def _plan(self, state: MASState) -> dict:
        return {"plan": self.planner.plan(state["question"])}

    def _research_one(self, state: MASState, step: int, sub_question: str, fault_log: list) -> State:
        context = self.retriever.retrieve(sub_question)
        sub_state = {
            "question": sub_question,
            "context": context,
            "root_question": state["question"],
            "seed": state.get("seed", ""),
            "targets": state.get("targets", []),
            "step": step,
            "fault_step": pick_step(state.get("seed", ""), len(state["plan"])),
            "fault_log": fault_log if self.injection == "inside" else None,
        }
        output = self.researcher(sub_state)
        return {**output, "context": output.get("context") or context}

    def _research(self, state: MASState) -> dict:
        plan, fault_log = state["plan"], []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(plan)), thread_name_prefix="mas-research") as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, self._research_one, state, step, question, fault_log)
                for step, question in enumerate(plan)
            ]
            outputs = [future.result() for future in futures]
        findings = [finding_entry(step, plan[step], str(out.get("answer", ""))) for step, out in enumerate(outputs)]
        faults = [fault.as_dict() for fault in fault_log]
        if self.injection == "between":
            findings, faults = self._inject_between(state, findings)
        evidence = list(dict.fromkeys(entry for out in outputs for entry in out.get("context", [])))
        flags = [f"researcher {step + 1}: {flag}" for step, out in enumerate(outputs) for flag in out.get("flags", [])]
        return {"findings": findings, "evidence": evidence, "faults": faults, "flags": flags}

    def _inject_between(self, state: MASState, findings: list[str]) -> tuple[list[str], list[dict[str, str]]]:
        """Corrupt one finding: the first (from a seeded start) with a gold fact, else the first with any fact."""
        seed, targets = state.get("seed", ""), state.get("targets", [])
        order = [(pick_step(seed, len(findings)) + offset) % len(findings) for offset in range(len(findings))]
        candidates = []
        for step in order:
            body = _FINDING_PREFIX.sub("", findings[step])
            body = body.split(") ", 1)[1] if body.startswith("(Q:") and ") " in body else body
            if body.strip() != ABSTAIN_MSG and (fault := corrupt(body, seed, state["question"], targets)):
                candidates.append((step, body, fault))
        if not candidates:
            return findings, []
        step, body, fault = next((c for c in candidates if c[2].relevant), candidates[0])
        findings = list(findings)
        findings[step] = findings[step][: len(findings[step]) - len(body)] + apply(body, fault)
        return findings, [{**fault.as_dict(), "target": f"f{step + 1}"}]

    def _analyse(self, state: MASState) -> dict:
        output = self.analyst({"question": state["question"], "context": state["findings"]})
        flags = [f"analyst: {flag}" for flag in output.get("flags", [])]
        return {"notes": str(output.get("answer", "")), "flags": flags}

    def _write(self, state: MASState) -> dict:
        context = [f"[a1] {state.get('notes', '')}", *state["findings"]]
        output = self.writer({"question": state["question"], "context": context})
        return {
            "answer": str(output.get("answer", "")),
            "sources": list(output.get("sources", [])),
            "confidence": output.get("confidence", 0.0),
            "context": list(output.get("context") or context),
            "flags": [f"writer: {flag}" for flag in output.get("flags", [])],
        }

    # --- running -----------------------------------------------------------------------------------

    def invoke(self, question: str, seed: str = "", targets: Sequence[str] = ()) -> dict:
        """Run the graph for one question; the result has the final answer plus every agent's output.

        `seed` makes fault injection reproducible; `targets` are the gold facts faults should hit.
        """
        state = self.app.invoke({"question": question, "seed": seed, "targets": list(targets), "flags": []})
        evidence_ids = [
            match.group(1) for entry in state.get("evidence", []) if (match := re.match(r"^\[([^\]]+)\]", entry))
        ]
        document_context = [entry for entry in state.get("context", []) if not re.match(r"^\[(?:f\d+|a1)\]", entry)]
        return {
            "answer": state.get("answer", ""),
            "sources": state.get("sources", []),
            "confidence": state.get("confidence", 0.0),
            "flags": state.get("flags", []),
            # Retrieval recall is about the documents any agent saw, not the agents' messages.
            "context": list(dict.fromkeys([*state.get("evidence", []), *document_context])),
            "trace": {
                "plan": state.get("plan", []),
                "findings": state.get("findings", []),
                "notes": state.get("notes", ""),
                "evidence_ids": evidence_ids,
                "writer_cites": cited(state.get("answer", "")),
            },
            "faults": state.get("faults", []),
        }
