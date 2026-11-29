"""CalcCheck layer: recompute the numbers an answer derives, in code instead of in the model's head."""

from __future__ import annotations

import re
from typing import Any, NamedTuple

from ..arithmetic import ExpressionError, close, evaluate, format_like, literals, number_mentions, values_in
from ..interfaces.llm_client import LLMClient
from ..interfaces.revision_layer import RevisionLayer
from ..llm.default import get_llm
from ..prompts import CALC_RECOMPUTE
from ..utils import split_sentences

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "dozen": 12, "hundred": 100,
}  # fmt: skip
_YEAR = re.compile(r"^(?:19|20)\d\d$")
# Constants an expression may use without the context stating them: unit factors and calendar counts.
CONSTANTS = frozenset({
    0.621371, 1.60934, 0.3048, 3.28084, 2.20462, 0.453592, 2.54, 0.393701, 1.8, 32.0,
    7.0, 12.0, 24.0, 52.0, 60.0, 100.0, 365.0, 1000.0,
})  # fmt: skip


class Recomputation(NamedTuple):
    """One derived value: as written in the answer, the expression that recomputes it, and its result."""

    written: str
    stated: float
    expression: str
    computed: float

    @property
    def matches(self) -> bool:
        """Return True if the answer's value agrees with the recomputed one."""
        return close(self.stated, self.computed, self.written)


def known_values(*texts: str) -> set[float]:
    """Return the numbers written in `texts`, as digits or as number words ("three years")."""
    found: set[float] = set()
    for text in texts:
        found |= values_in(text)
        found |= {float(value) for word, value in _WORD_NUMBERS.items() if re.search(rf"\b{word}\b", text, re.I)}
    return found


def is_known_input(value: float, known: set[float]) -> bool:
    """Return True if an expression input is grounded: stated, a percentage of a stated one, or a constant."""
    candidates = {value, round(value * 100, 6), round(value / 100, 6)}
    return bool(candidates & known) or value in CONSTANTS or (float(value).is_integer() and 0 <= value <= 12)


def derived_numbers(answer: str, context: str, question: str = "") -> list[tuple[str, float]]:
    """Return the answer's numbers that neither the context nor the question states: computed values.

    Years are skipped (a year is looked up, not computed), and so is each value only once.
    """
    known = known_values(context, question)
    seen: set[float] = set()
    derived = []
    for written, value in number_mentions(answer):
        if value in known or value in seen or _YEAR.match(written.strip()):
            continue
        seen.add(value)
        derived.append((written, value))
    return derived


class CalcCheck(RevisionLayer):
    """Recomputes every number the answer derives (sums, products, differences, conversions).

    Numbers the context states verbatim are left alone, so answers without computed values cost no
    LLM call. For the others, the model writes one arithmetic expression per value from the context
    alone; the expression is evaluated by a safe AST evaluator (never `eval`), and only if all its
    inputs appear in the context or question. A value that disagrees with its recomputation is
    replaced by the computed one (`fix=True`) or its sentence is deleted (`fix=False`), and
    confidence is capped at `mismatch_confidence`. One LLM call when there is something to check.
    """

    name = "calc_check"

    def __init__(self, fix: bool = True, mismatch_confidence: float = 0.6, llm: LLMClient | None = None) -> None:
        if not 0.0 <= mismatch_confidence <= 1.0:
            raise ValueError(f"mismatch_confidence must be within [0, 1], got {mismatch_confidence}")
        self.fix, self.mismatch_confidence, self.llm = fix, mismatch_confidence, llm or get_llm()

    def recompute(self, question: str, answer: str, context: str) -> list[Recomputation]:
        """Return the recomputations of the answer's derived values that could be checked."""
        derived = derived_numbers(answer, context, question)
        if not derived:
            return []
        stated_by_text = {written.strip(): value for written, value in derived}
        reply = self.llm.json(
            CALC_RECOMPUTE.substitute(
                context=context, question=question, answer=answer, numbers=", ".join(stated_by_text)
            ),
            self.name,
        )
        known = known_values(context, question)
        checks: list[Recomputation] = []
        for item in reply.get("checks") or []:
            if not isinstance(item, dict) or not isinstance(item.get("expression"), str):
                continue
            written = str(item.get("value", "")).strip()
            if written not in stated_by_text:
                continue
            try:
                if not all(is_known_input(value, known) for value in literals(item["expression"])):
                    continue  # an input the model made up: nothing trustworthy to compare with
                computed = evaluate(item["expression"])
            except ExpressionError:
                continue
            checks.append(Recomputation(written, stated_by_text[written], item["expression"], computed))
        return checks

    def revise(self, question: str, answer: str, context: str) -> dict[str, Any]:
        """Replace (or drop the sentences of) derived values that do not survive recomputation."""
        mismatches = [check for check in self.recompute(question, answer, context) if not check.matches]
        if not mismatches:
            return {"answer": answer}
        revised = answer
        for check in mismatches:
            pattern = rf"(?<![\w.]){re.escape(check.written)}(?![\w])"
            if self.fix:
                revised = re.sub(pattern, format_like(check.computed, check.written), revised)
            else:
                revised = " ".join(s for s in split_sentences(revised) if not re.search(pattern, s))
        return {"answer": revised, "confidence": self.mismatch_confidence}
