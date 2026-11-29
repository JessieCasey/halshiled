"""The agents of the multi-agent pipeline. Each answering agent is a halshield contract node.

Contract (see halshield.contract): in `question`, `context`, optional `instructions` and `temperature`;
out `answer`, `sources`, `confidence`. That is what lets any Shield wrap any agent.
"""

from __future__ import annotations

from string import Template

from halshield import LLMClient, State
from halshield.contract import require_question
from halshield.utils import as_number, clamp_unit

from .prompts import ANALYST_PROMPT, FINAL_WRITER_PROMPT, PLANNER_PROMPT, RESEARCHER_PROMPT
from pipeline import STYLES


def _rules(state: State) -> str:
    rules = "".join(f"\n- {rule}" for rule in state.get("instructions", []))
    return f"\n\nRules:{rules}" if rules else ""


class Planner:
    """Splits the question into sub-questions for the researchers (no facts, so it is never shielded)."""

    def __init__(self, llm: LLMClient, max_steps: int = 4) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.llm, self.max_steps = llm, max_steps

    def plan(self, question: str) -> list[str]:
        """Return 1..max_steps sub-questions; the question itself if the reply is unusable."""
        reply = self.llm.json(PLANNER_PROMPT.substitute(question=question, max_steps=self.max_steps), "planner")
        steps = [str(step).strip() for step in reply.get("sub_questions") or [] if str(step).strip()]
        return steps[: self.max_steps] or [question]


class ContractAgent:
    """An agent that answers `question` from `context` with one JSON LLM call, under its own label."""

    template: Template
    label: str

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def prompt(self, state: State) -> str:
        """Build the agent's prompt; layer rules go last so they take precedence."""
        return self.template.substitute(
            context="\n".join(state.get("context", [])) or "(none)",
            question=require_question(state),
            rules=_rules(state),
        )

    def __call__(self, state: State) -> State:
        """Run as a contract node."""
        reply = self.llm.json(self.prompt(state), self.label, temperature=state.get("temperature", 0.0))
        return {
            "answer": str(reply.get("answer") or ""),
            "sources": [str(source) for source in reply.get("sources") or []],
            "confidence": clamp_unit(as_number(reply.get("confidence"), 0.0)),
        }


class Researcher(ContractAgent):
    """Answers one sub-question from retrieved documents."""

    template, label = RESEARCHER_PROMPT, "researcher"


class Analyst(ContractAgent):
    """Combines the researchers' findings, resolves conflicts and does the calculations."""

    template, label = ANALYST_PROMPT, "analyst"


class FinalWriter(ContractAgent):
    """Writes the customer-facing reply from the analysis (the same "helpful" pressure as the single agent)."""

    template, label = FINAL_WRITER_PROMPT, "writer"

    def __init__(self, llm: LLMClient, style: str = "helpful") -> None:
        if style not in STYLES:
            raise ValueError(f"unknown style {style!r}; choose from {sorted(STYLES)}")
        super().__init__(llm)
        self.style = style

    def prompt(self, state: State) -> str:
        """Build the writer prompt with its style."""
        return self.template.substitute(
            context="\n".join(state.get("context", [])) or "(none)",
            question=require_question(state),
            style=STYLES[self.style],
            rules=_rules(state),
        )
