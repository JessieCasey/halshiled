"""PremiseCheck layer: catch answers that go along with a false premise in the question."""

from __future__ import annotations

import contextvars
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..contract import ABSTAIN_MSG, Node, State
from ..interfaces.layer import Layer
from ..interfaces.llm_client import LLMClient
from ..llm.default import get_llm
from ..prompts import PREMISE_ACCEPTING, PREMISE_DETECT
from ..retrieval.hybrid_retriever import HybridRetriever
from ..utils import as_number
from .claim_check import split_spans

# Questions that presuppose something: "why did X ...", "after becoming CEO ...", "since the recall ...".
PREMISE_CUE = re.compile(
    r"\b(?:why|how come|what (?:made|caused|led)|reasons? (?:for|why)|after (?:becoming|it|the|its|being|their|his|"
    r"her)|since (?:the|it|its|becoming)|when did|how (?:did|has|have) .{0,40} (?:change|move|drop|fall|rise|grow))\b",
    re.IGNORECASE,
)


class PremiseCheck(Layer):
    """If the question's premise is false, remove the sentences that accept it and state the correction.

    Sentence checks cannot see this error: "the reasons for the recall were not disclosed" is true of every
    sentence and still wrong when there was no recall. Only questions with a presupposition cue (why, after
    becoming, since, ...) are checked unless `always=True`. The premise is checked from the question alone, in
    parallel with the node, so it adds no wait; only a false premise costs a second, short call to find the
    sentences that accept it. Any failure leaves the answer unchanged.
    """

    name = "premise_check"

    def __init__(
        self,
        sources: Mapping[str, str] | Sequence[str],
        k: int = 4,
        always: bool = False,
        llm: LLMClient | None = None,
    ) -> None:
        self.llm = llm or get_llm()
        self.retriever = HybridRetriever(sources, k=k, llm=self.llm, label=self.name, shared_index=True)
        self.always = always

    def applies(self, question: str) -> bool:
        """Return True if the question is checked at all."""
        return bool(question) and (self.always or bool(PREMISE_CUE.search(question)))

    def detect(self, question: str) -> str:
        """Return the correction if the question's premise is false, else "" (one LLM call)."""
        documents = "\n".join(self.retriever.retrieve(question))
        reply: dict[str, Any] = self.llm.json(
            PREMISE_DETECT.substitute(documents=documents, question=question), self.name
        )
        correction = str(reply.get("correction") or "").strip()
        return correction if reply.get("false_premise") and correction else ""

    def apply(self, question: str, answer: str, correction: str) -> tuple[str, list[str]]:
        """Remove the answer's sentences that accept the false premise and put the correction first."""
        if not correction or not answer.strip() or answer.strip() == ABSTAIN_MSG:
            return answer, []
        spans = split_spans(answer)
        numbered = "\n".join(f"{i}. {answer[a:b].strip()}" for i, (a, b) in enumerate(spans, 1))
        reply = self.llm.json(
            PREMISE_ACCEPTING.substitute(question=question, correction=correction, answer=numbered), self.name
        )
        drop = {int(as_number(i, 0)) - 1 for i in reply.get("accepting") or []}
        pieces, last = [], 0
        for i, (a, b) in enumerate(spans):
            pieces.append(answer[last:a])
            pieces.append("" if i in drop else answer[a:b])
            last = b
        pieces.append(answer[last:])
        kept = re.sub(r"[ \t]{2,}", " ", re.sub(r"\n{3,}", "\n\n", "".join(pieces))).strip()
        result = f"{correction} {kept}".strip() if kept else correction
        removed = len(drop & set(range(len(spans))))
        return result, [f"{self.name}: false premise corrected ({correction}); removed {removed} sentence(s)"]

    def check(self, question: str, answer: str) -> tuple[str, list[str]]:
        """Return the corrected answer and what changed (detection and correction one after the other)."""
        if not self.applies(question) or not answer.strip() or answer.strip() == ABSTAIN_MSG:
            return answer, []
        try:
            return self.apply(question, answer, self.detect(question))
        except Exception as exc:
            return answer, [f"{self.name}: check failed, answer kept ({type(exc).__name__})"]

    def run(self, state: State, node: Node) -> State:
        """Check the premise while the node runs, then correct the answer if the premise is false."""
        question = str(state.get("question", ""))
        if not self.applies(question):
            return node(state)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="premise") as pool:
            pending = pool.submit(contextvars.copy_context().run, self.detect, question)
            output = node(state)
            try:
                correction = pending.result()
                fixed, notes = self.apply(question, str(output.get("answer", "")), correction)
            except Exception as exc:
                return {**output, "flags": [*output.get("flags", []), f"{self.name}: check failed, answer kept "
                                            f"({type(exc).__name__})"]}  # fmt: skip
        if not notes:
            return output
        return {**output, "answer": fixed, "flags": [*output.get("flags", []), *notes]}
