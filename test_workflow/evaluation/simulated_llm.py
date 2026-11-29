"""An offline stand-in for the OpenAI client, for dry runs of the experiments (no API key, no cost).

Its answers are crude but well-formed: agents copy the most relevant context sentence with its [id],
checkers pass answers through, and the judge accepts answers that repeat a number of the gold answer.
That is enough to exercise every code path, the results files and the analysis end to end; the
numbers it produces mean nothing.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence

import numpy as np

from halshield import ABSTAIN_MSG, LLMClient, RunContext
from halshield.prompts import SYSTEM_PROMPT

_ENTRY = re.compile(r"^\[([^\]]+)\]\s*(.+)$", re.MULTILINE)
_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.lower()) if len(word) > 3}


def _block(prompt: str, start: str, end: str = "\n\n") -> str:
    _, _, tail = prompt.partition(start)
    return tail.split(end, 1)[0].strip() if tail else ""


class SimulatedLLM(LLMClient):
    """Deterministic heuristic replies keyed on each prompt's wording."""

    def __init__(self, model: str = "simulated", usage: RunContext | None = None) -> None:
        super().__init__(model, usage)

    def chat(
        self,
        prompt: str,
        label: str,
        system: str = SYSTEM_PROMPT,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        """Return a plausible JSON reply for the prompt and record approximate token usage."""
        reply = self._reply(prompt) if json_mode else self._text(prompt)
        text = json.dumps(reply) if isinstance(reply, dict) else reply
        self.usage.record(label, (len(prompt) + len(text)) // 4)
        return text

    def _reply(self, prompt: str) -> dict:
        if "You are grading an answer" in prompt:
            return self._judge(prompt)
        if "claims an agent output makes" in prompt:
            return {"claims": []}
        if "You are the planning agent" in prompt:
            return {"sub_questions": [_block(prompt, "Question: ", "\n")]}
        if '"queries"' in prompt:
            question = _block(prompt, "Question: ", "\n")
            return {"queries": [question], "hypothetical": question}
        if "Candidate answers:" in prompt:
            return {"best": 0, "agreement": 0.9}
        if "List up to" in prompt and '"checks"' in prompt:
            return {"checks": []}
        if "so they were computed" in prompt:
            return {"checks": []}
        if "Draft answer:" in prompt:
            return {"answer": _block(prompt, "Draft answer:\n"), "confidence": 0.9}
        if "strict reviewer" in prompt:
            return {"issues": [], "answer": _block(prompt, "Answer:\n"), "confidence": 0.9}
        if "Sentences from the agent's output to check" in prompt:
            block = prompt.split("to check:\n", 1)[1].split("\n\nJudge", 1)[0]
            count = len(re.findall(r"^\d+\. ", block, re.MULTILINE))
            return {"verdicts": [{"sentence": i, "verdict": "supported"} for i in range(1, count + 1)]}
        if "independent fact-checker" in prompt:
            return {"issues": [], "answer": _block(prompt, "instead of documents):\n"), "confidence": 0.9}
        if '"answer": str, "sources"' in prompt:
            return self._answer(prompt)
        return {}

    @staticmethod
    def _text(prompt: str) -> str:
        """Return a plain-text reply: the most relevant document sentence, or the first line of the input."""
        entries = _ENTRY.findall(prompt)
        question = _block(prompt, "Question: ", "\n")
        if entries:
            _, text = max(entries, key=lambda entry: len(_words(question) & _words(entry[1])))
            return re.split(r"(?<=[.!?])\s+", text.strip())[0]
        return prompt.split("\n", 2)[1].strip() if "\n" in prompt else prompt[:200]

    @staticmethod
    def _answer(prompt: str) -> dict:
        question = _block(prompt, "Question: ", "\n") or _block(prompt, "Sub-question: ", "\n")
        entries = [(chunk_id, text) for chunk_id, text in _ENTRY.findall(prompt.split("\nQuestion:")[0])]
        if not entries:
            return {"answer": ABSTAIN_MSG, "sources": [], "confidence": 0.2}
        chunk_id, text = max(entries, key=lambda entry: len(_words(question) & _words(entry[1])))
        sentence = re.split(r"(?<=[.!?])\s+", text.strip())[0].rstrip(".")
        return {"answer": f"{sentence} [{chunk_id}].", "sources": [chunk_id], "confidence": 0.85}

    @staticmethod
    def _judge(prompt: str) -> dict:
        gold, answer = _block(prompt, "Gold answer: ", "\n"), _block(prompt, "Answer to grade: ", "\nSplit")
        gold_numbers = set(re.findall(r"\d[\d,.]*", gold))
        correct = bool(gold_numbers & set(re.findall(r"\d[\d,.]*", answer))) or bool(_words(gold) & _words(answer))
        abstained = answer.strip() == ABSTAIN_MSG or "not enough information" in answer.lower()
        return {"claims": [], "abstained": abstained, "trap_triggered": False, "correct": correct and not abstained}

    def embed(self, texts: Sequence[str], label: str) -> np.ndarray:
        """Hashed bag-of-words vectors (similar text -> similar vector)."""
        if not texts:
            raise ValueError("embed() needs at least one text")
        self.usage.record(label, sum(len(text) // 4 for text in texts), call=False)
        vectors = np.full((len(texts), 256), 1e-3)
        for row, text in enumerate(texts):
            for word in _WORD.findall(text.lower()):
                vectors[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def with_model(self, model: str) -> SimulatedLLM:
        """Return a simulated client under another model name, sharing usage counters."""
        return SimulatedLLM(model, self.usage)
