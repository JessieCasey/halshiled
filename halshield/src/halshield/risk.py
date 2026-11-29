"""Risk scoring: cheap, LLM-free signals that an answer may be wrong, used to decide when to escalate."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

from .contract import ABSTAIN_MSG, State
from .layers.calc_check import derived_numbers
from .utils import as_number, cited, is_missing_info, split_sentences

_PREMISE_QUESTION = re.compile(
    r"^\s*(?:why|how come|since|after|when did|what made|in what way did|what caused)\b", re.IGNORECASE
)
_AGGREGATE_QUESTION = re.compile(
    r"\b(?:how many|total|in all|altogether|combined|sum|difference|longer|shorter|more than|less than|"
    r"at least|minimum|maximum|per year|each year|annual|cost|price|budget|years? (?:from|between|after))\b",
    re.IGNORECASE,
)

DEFAULT_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "abstained": 1.0,  # the cheap pass found nothing: verification and rewriting may still find it
        "low_confidence": 1.0,  # the writer's own confidence below `confidence_floor`
        "dropped_sentences": 1.0,  # grounding deleted uncited or look-alike sentences: the writer strayed
        "derived_numbers": 1.0,  # the answer computes values: arithmetic and condition errors live here
        "aggregate_question": 0.5,  # counting, totals, differences, prices
        "premise_question": 0.5,  # "why did X ..." questions often carry a false premise
        "multi_source": 0.5,  # the answer combines two or more chunks (multi-hop)
        "partial_answer": 0.5,  # facts mixed with "not mentioned": the edge of what the context supports
    }
)


class RiskAssessment(NamedTuple):
    """The risk score of one answer and the signals that produced it."""

    score: float
    signals: tuple[str, ...]


@dataclass(frozen=True)
class RiskScorer:
    """Adds up weighted signals from the question, the answer and the layers' flags. No LLM calls.

    Every signal is cheap to compute after one grounded writer call, so an Escalate layer can route
    only risky answers to the expensive checks.
    """

    weights: Mapping[str, float] = field(default_factory=lambda: DEFAULT_WEIGHTS)
    confidence_floor: float = 0.8

    def __post_init__(self) -> None:
        if unknown := set(self.weights) - set(DEFAULT_WEIGHTS):
            raise ValueError(f"unknown risk signals {sorted(unknown)}; known: {sorted(DEFAULT_WEIGHTS)}")
        if any(weight < 0 for weight in self.weights.values()):
            raise ValueError("risk weights must be non-negative")

    def signals(self, state: State, output: State) -> list[str]:
        """Return the names of the signals that fire for this answer."""
        question = str(state.get("question", ""))
        answer = str(output.get("answer", ""))
        if not answer.strip() or answer == ABSTAIN_MSG:
            return ["abstained"]
        fired = []
        if as_number(output.get("confidence"), 1.0) < self.confidence_floor:
            fired.append("low_confidence")
        if any(str(flag).startswith("grounding: dropped") for flag in output.get("flags", [])):
            fired.append("dropped_sentences")
        context = "\n".join(str(entry) for entry in output.get("context", state.get("context", [])))
        if derived_numbers(answer, context, question):
            fired.append("derived_numbers")
        if _AGGREGATE_QUESTION.search(question):
            fired.append("aggregate_question")
        if _PREMISE_QUESTION.search(question):
            fired.append("premise_question")
        if len(set(cited(answer))) >= 2:
            fired.append("multi_source")
        sentences = split_sentences(answer)
        missing = sum(is_missing_info(sentence, question) for sentence in sentences)
        if 0 < missing < len(sentences):
            fired.append("partial_answer")
        return fired

    def assess(self, state: State, output: State) -> RiskAssessment:
        """Return the weighted score and the signals behind it."""
        fired = tuple(signal for signal in self.signals(state, output) if self.weights.get(signal, 0.0) > 0)
        return RiskAssessment(round(sum(self.weights[signal] for signal in fired), 3), fired)
