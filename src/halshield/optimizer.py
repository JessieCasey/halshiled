"""PromptOptimizer: shorter prompts, same facts. Free rules first, then a very cheap model, then a fact check.

Agents pay for every token they read. User prompts carry greetings and filler; agent hand-offs (a researcher's
notes, an analyst's working) carry restated questions, step narration and sign-offs. The optimizer removes them:

1. Rules (no LLM): collapse whitespace, drop greetings, sign-offs, "I hope this helps", agents narrating their
   own steps, and repeated sentences.
2. A cheap model (default gpt-4.1-nano) compresses what is left, if it is long enough to be worth a call.
3. Code verifies the compression kept every number and every name of the original, and that it is actually
   shorter; otherwise the rule-cleaned text is used. So the optimizer can save tokens but cannot lose facts.

Use it as the first node of a graph (`optimizer.node("question")`) or in front of an agent to shrink what it
reads (`optimizer.wrap(analyst, keys=["notes"])`, the agent's state is not changed for the rest of the graph).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any

from .arithmetic import number_mentions
from .interfaces.llm_client import LLMClient
from .llm.default import get_llm
from .prompts import OPTIMIZE_PROMPT
from .shield import _as_state_dict
from .utils import split_sentences

_FILLER = re.compile(
    r"^(?:(?:hi|hello|hey|dear [\w ]+|greetings)[,!. ]*$"
    r"|thanks?(?: you)?(?: so much| very much)?(?: for [^.!?]{0,80})?[.!]"
    r"|i hope (?:this|that) helps[.!]?|hope (?:this|that) helps[.!]?|(?:please )?(?:let me know|feel free to "
    r"(?:ask|reach out|contact))[^.!?]{0,120}[.!]?|great question[.!]?|i'?m happy to help[^.!?]{0,60}[.!]?"
    r"|as an ai[^.!?]{0,120}[.!]?|best regards[^.!?]*|kind regards[^.!?]*|regards,?.*)$",
    re.IGNORECASE,
)
_NARRATION = re.compile(
    r"^(?:to (?:determine|answer|find|address|work out)[^.]{0,160}, (?:we|i|let'?s) (?:need to|will|must|can|should)"
    r"[^.]*\.|let'?s (?:break (?:this|it) down|analy[sz]e|look at|start)[^.]*\."
    r"|the question (?:asks|is asking)[^.]*\.)$",
    re.IGNORECASE,
)
_LEADING = {"the", "a", "an", "how", "what", "why", "when", "where", "which", "who", "does", "do", "did", "is",
            "are", "was", "can", "could", "should", "will", "would", "has", "have", "in", "on", "at", "for", "and",
            "but", "if", "since", "after", "before", "our", "my", "we", "i", "hello", "hi", "dear"}  # fmt: skip
_NEGATIONS = {"not", "no", "never", "none", "nor", "neither", "without", "n't"}
_LOGIC_WORD = re.compile(r"\b(?:not|no|never|none|nor|neither|without|only|except|unless|until)\b|n't\b")
# Only sentences this long count as a repeat: a short line ("- Price: 1,200 EUR") can repeat under two headings.
_MIN_REPEAT_WORDS = 8
_CACHE_SIZE = 2048
_NAME = re.compile(r"\b(?:[A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+)+|[A-Z]+\d[\w-]*|[A-Z]\d[\w-]*|[A-Z]{2,})\b")


@dataclass(frozen=True, slots=True)
class Optimized:
    """The optimized text and how it was obtained."""

    text: str
    original_tokens: int
    tokens: int
    method: str  # "unchanged" | "rules" | "model"

    @property
    def saved(self) -> int:
        """Return the estimated number of tokens saved."""
        return max(self.original_tokens - self.tokens, 0)


def estimate_tokens(text: str) -> int:
    """Return a rough token count (about 4 characters per token for English)."""
    return max(1, len(text) // 4) if text else 0


def clean(text: str) -> str:
    """Remove filler, step narration and repeated sentences, keeping line structure (no LLM).

    Code blocks (between ``` fences) are kept byte for byte, and every line keeps its indentation.
    """
    lines: list[str] = []
    seen: set[str] = set()
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```") or in_code:
            in_code ^= line.lstrip().startswith("```")
            lines.append(line)
            continue
        indent = line[: len(line) - len(line.lstrip())]
        sentences = []
        for sentence in split_sentences(line.strip()):
            bare = sentence.strip().strip("*_ ").strip()
            key = re.sub(r"\W+", " ", bare.lower()).strip()
            long_enough = len(key.split()) >= _MIN_REPEAT_WORDS
            if not bare or _FILLER.match(bare) or _NARRATION.match(bare) or (long_enough and key in seen):
                continue
            if long_enough:
                seen.add(key)
            sentences.append(sentence)
        cleaned = re.sub(r"[ \t]{2,}", " ", " ".join(sentences))
        prefix = re.match(r"^(?:[-*•]|\d+[.)])\s+", line.strip())
        if cleaned and prefix and not cleaned.startswith(prefix.group(0).strip()):
            cleaned = prefix.group(0) + cleaned
        if cleaned:
            lines.append(indent + cleaned)
        elif not line.strip() and lines and lines[-1].strip():  # keep the text's own blank lines (one at a time)
            lines.append("")
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines)


def _names(text: str) -> set[str]:
    """Return the names in `text`, without a sentence-initial word glued on ("The Kestrel K2" -> "Kestrel K2")."""
    names = set()
    for match in _NAME.findall(text):
        words = match.split()
        while len(words) > 1 and words[0].lower() in _LEADING:
            words = words[1:]
        names.add(" ".join(words))
    return names


def _logic_words(text: str) -> Counter[str]:
    """Return how many negations (not, no, never, n't, ... all counted as one kind) and conditions occur."""
    return Counter("not" if word in _NEGATIONS else word for word in _LOGIC_WORD.findall(text.lower()))


def facts_kept(original: str, optimized: str, counted: bool = False) -> bool:
    """Return True if `optimized` keeps every number, name, negation and condition of `original`.

    Negations and conditions ("not", "never", "only", "unless", ...) are counted: a compression that drops one
    could invert a fact while keeping every number and name, so it is rejected. With `counted`, every number
    must also occur as often as in `original` (a figure repeated under two products must stay twice).
    """
    values = Counter(value for _, value in number_mentions(optimized))
    needed = Counter(value for _, value in number_mentions(original))
    if any(values[value] < (count if counted else 1) for value, count in needed.items()):
        return False
    lowered = optimized.lower()
    if not all(name.lower() in lowered for name in _names(original)):
        return False
    kept = _logic_words(optimized)
    return all(kept[word] >= count for word, count in _logic_words(original).items())


class PromptOptimizer:
    """Shortens prompts and agent hand-offs with free rules and a very cheap model, never losing a fact.

    - `model`: the cheap model for compression (default "gpt-4.1-nano"); `llm`: the client to derive it from.
    - `min_tokens`: texts shorter than this after cleaning are not sent to the model (not worth a call).
    - `min_saving`: the model's version is used only if it is at least this much shorter (0.15 = 15%).
    - `use_model=False`: rules only, no LLM calls at all.
    Results are cached per text, so a repeated prompt costs nothing.
    """

    name = "optimizer"

    def __init__(
        self,
        model: str | None = "gpt-4.1-nano",
        llm: LLMClient | None = None,
        min_tokens: int = 120,
        min_saving: float = 0.15,
        use_model: bool = True,
    ) -> None:
        if not 0.0 <= min_saving < 1.0:
            raise ValueError(f"min_saving must be within [0, 1), got {min_saving}")
        base = llm or get_llm()
        self.llm = base.with_model(model) if model else base
        self.min_tokens, self.min_saving, self.use_model = min_tokens, min_saving, use_model
        self._cache: dict[str, Optimized] = {}
        self._lock = Lock()

    def optimize(self, text: str, purpose: str = "a prompt for an AI agent") -> Optimized:
        """Return the shortest version of `text` that keeps all its facts."""
        if not text or not text.strip():
            return Optimized(text, 0, 0, "unchanged")
        with self._lock:
            if text in self._cache:
                return self._cache[text]
        original_tokens = estimate_tokens(text)
        cleaned = clean(text)
        best = Optimized(
            cleaned, original_tokens, estimate_tokens(cleaned), "rules" if cleaned != text else "unchanged"
        )
        if not facts_kept(text, cleaned):  # rules must never drop a fact either
            best = Optimized(text, original_tokens, original_tokens, "unchanged")
        if self.use_model and best.tokens >= self.min_tokens:
            try:
                reply = self.llm.json(OPTIMIZE_PROMPT.substitute(purpose=purpose, text=best.text), self.name)
                candidate = str(reply.get("text") or "").strip()
            except Exception:
                candidate = ""
            tokens = estimate_tokens(candidate)
            shorter = tokens <= best.tokens * (1 - self.min_saving)
            if candidate and shorter and facts_kept(text, candidate) and facts_kept(best.text, candidate, counted=True):
                best = Optimized(candidate, original_tokens, tokens, "model")
        with self._lock:
            if len(self._cache) >= _CACHE_SIZE:  # a long-running app: keep memory bounded
                self._cache.clear()
            self._cache[text] = best
        return best

    def node(self, key: str = "question", keep_original: str | None = None) -> Callable[[Any], dict]:
        """Return a graph node that optimizes `state[key]` in place (optionally saving the original)."""

        def optimize_node(state: Any) -> dict:
            value = _as_state_dict(state).get(key, "")
            result = self.optimize(str(value), "a user's request to an AI assistant")
            update = {key: result.text}
            if keep_original:
                update[keep_original] = value
            return update

        optimize_node.__qualname__ = f"PromptOptimizer.node({key})"
        return optimize_node

    def wrap(self, node: Callable[[Any], Any], keys: Sequence[str]) -> Callable[[Any], Any]:
        """Return `node` reading shortened versions of `keys` (the graph state itself is not changed)."""

        def optimized(state: Any) -> Any:
            values = _as_state_dict(state)
            shortened = {
                key: self.optimize(values[key], "notes passed from one AI agent to the next").text
                for key in keys
                if isinstance(values.get(key), str)
            }
            return node({**values, **shortened})

        optimized.__qualname__ = f"PromptOptimizer.wrap({getattr(node, '__qualname__', type(node).__name__)})"
        return optimized
