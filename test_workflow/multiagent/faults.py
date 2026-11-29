"""Controlled fault injection: corrupt one agent output to measure how errors cascade downstream."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from halshield import ABSTAIN_MSG, Node, State
from halshield.arithmetic import number_mentions

# Default look-alike swaps for the Kestrel bench: each pair is a plausible confusion.
KESTREL_SWAPS: tuple[tuple[str, str], ...] = (
    ("K3 Lite", "K3"),
    ("Anneli Saar", "Rasmus Kivi"),
    ("Rasmus Kivi", "Jonas Leht"),
    ("Jonas Leht", "Anneli Saar"),
    ("Mira Okonkwo", "Anneli Saar"),
    ("Rotterdam", "Tallinn"),
    ("Tallinn", "Rotterdam"),
    ("Verdemarkt", "Baltic Freight Lines"),
    ("Gdańsk", "Hamburg"),
    ("Frankfurt", "Dublin"),
    ("K2", "K3"),
)
_YEAR = re.compile(r"^(?:19|20)\d\d$")


@dataclass(frozen=True, slots=True)
class Fault:
    """What was corrupted: in which finding, the original text span and its replacement."""

    target: str
    kind: str  # "number" | "entity"
    original: str
    corrupted: str
    relevant: bool = False  # the corrupted fact is part of the gold answer

    def as_dict(self) -> dict[str, str]:
        """Return the fault as a plain dict for the results file."""
        return asdict(self)


def _seeded(seed: str, salt: str) -> int:
    return int(hashlib.sha256(f"{seed}:{salt}".encode()).hexdigest(), 16)


def corrupt_number(written: str, value: float, seed: str) -> str:
    """Return a plausible wrong value for a number: off by 20-60%, same format (never equal).

    A scale word stays as written: "45 million" becomes "54 million", not "54000000".
    """
    if scaled := re.fullmatch(r"([\d.,\s]+?)(\s?(?:k|thousand|million|m|bn|billion))", written.strip(), re.I):
        digits = scaled.group(1).strip()
        return corrupt_number(digits, float(digits.replace(",", "").replace(" ", "")), seed) + scaled.group(2)
    factor = (1.2, 1.35, 1.5, 0.6, 0.75)[_seeded(seed, written) % 5]
    wrong = value * factor
    if float(value).is_integer():
        wrong = round(wrong) if abs(wrong - value) >= 1 else value + 1
        text = f"{int(wrong):,}" if "," in written else str(int(wrong))
        return text.replace(",", " ") if " " in written.strip() else text
    decimals = len(written.split(".")[1]) if "." in written else 1
    return f"{wrong:.{decimals}f}"


def corrupt(
    text: str,
    seed: str,
    question: str = "",
    targets: Sequence[str] = (),
    swaps: Sequence[tuple[str, str]] = KESTREL_SWAPS,
) -> Fault | None:
    """Corrupt one fact in `text`: a number the question does not state (not a year), else a look-alike name.

    Facts that are part of the gold answer (`targets`: its numbers and names) are corrupted first, so the
    fault is one the final answer needs. Deterministic for a given seed. None if there is nothing to corrupt.
    """
    asked = {value for _, value in number_mentions(question)}
    wanted_values = {value for target in targets for _, value in number_mentions(target)}
    numbers = [(w.strip(), v) for w, v in number_mentions(text) if v not in asked and not _YEAR.match(w.strip())]
    entities = [
        (original, replacement)
        for original, replacement in swaps
        if re.search(rf"(?<!\w){re.escape(original)}(?![\w-])", text) and original not in question
    ]
    relevant_numbers = [(w, v) for w, v in numbers if v in wanted_values]
    relevant_entities = [pair for pair in entities if any(mentions(target, pair[0]) for target in targets)]
    if relevant_numbers:
        written, value = relevant_numbers[_seeded(seed, "pick") % len(relevant_numbers)]
        return Fault("", "number", written, corrupt_number(written, value, seed), relevant=True)
    if relevant_entities:
        original, replacement = relevant_entities[0]
        return Fault("", "entity", original, replacement, relevant=True)
    if numbers:
        written, value = numbers[_seeded(seed, "pick") % len(numbers)]
        return Fault("", "number", written, corrupt_number(written, value, seed))
    if entities:
        return Fault("", "entity", *entities[0])
    return None


def apply(text: str, fault: Fault) -> str:
    """Replace the fault's first occurrence in `text`."""
    return re.sub(rf"(?<![\w.]){re.escape(fault.original)}(?![\w-])", fault.corrupted, text, count=1)


class InsideFault:
    """Wraps a researcher node: corrupts its answer inside the agent, so the agent's own shield sees it.

    Only the research step whose index is chosen by the seed is corrupted (one fault per question).
    The fault is recorded in `state["fault_log"]` (a shared list set by the pipeline).
    """

    def __init__(self, node: Node) -> None:
        self.node = node

    def __call__(self, state: State) -> State:
        """Run the node, then corrupt its answer if this is the step chosen for the fault."""
        output = self.node(state)
        log = state.get("fault_log")
        if log is None or state.get("step") != state.get("fault_step"):
            return output
        answer = str(output.get("answer", ""))
        if answer == ABSTAIN_MSG:
            return output
        fault = corrupt(
            answer, str(state.get("seed", "")), str(state.get("root_question", "")), state.get("targets", ())
        )
        if fault is None:
            return output
        log.append(Fault(f"f{state['step'] + 1}", fault.kind, fault.original, fault.corrupted, fault.relevant))
        return {**output, "answer": apply(answer, fault)}


def pick_step(seed: str, steps: int) -> int:
    """Return which research step to corrupt for this seed."""
    return _seeded(seed, "step") % max(steps, 1)


def mentions(text: str, phrase: str) -> bool:
    """Return True if `phrase` occurs in `text` as a whole word or number (citations ignored)."""
    clean = re.sub(r"\[[^\[\]]+\]", " ", text)
    if (value := _as_value(phrase)) is not None:
        return any(found == value for _, found in number_mentions(clean))
    return re.search(rf"(?<!\w){re.escape(phrase)}(?![\w-])", clean, re.IGNORECASE) is not None


def _as_value(phrase: str) -> float | None:
    found = number_mentions(phrase)
    return found[0][1] if len(found) == 1 and found[0][0].strip() == phrase.strip() else None
