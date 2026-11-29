"""Guardian: one object that protects every agent of a graph with well-known anti-hallucination methods.

`guard()` protects one node. A real graph has several agents that read the same documents, so Guardian keeps
what they share (the document index, the LLM client, the check model, the local checker) and picks the
methods for each agent from a preset:

    guardian = Guardian(docs, preset="balanced")
    graph.add_node("researcher", guardian.wrap(researcher, answer="notes"))
    graph.add_node("analyst", guardian.wrap(analyst, answer="analysis", context="notes"))
    graph.add_node("writer", guardian.wrap(writer, final=True))

Methods (each is a published technique, implemented so that code does most of the work):

- "claims": claim-level fact checking against the documents (ClaimCheck; FActScore / RARR-style
  attribution): code checks every sentence, the model sees only suspicious ones, code applies the fixes.
- "calc": recompute arithmetic with code instead of trusting the model (CalcCheck; program-aided checking).
- "premise": detect and correct a false premise in the question (PremiseCheck; FreshQA / false-premise QA).
- "cove": Chain-of-Verification, answer check questions independently of the draft (CoVe).
- "critic": a reviewer model reads every sentence of the text at once, with the documents, and lists the wrong
  or unsupported ones in a single call (LLM-as-critic); code applies its verdicts, as for "claims", so the reply
  is a few numbers, not a rewritten text: cheaper and faster than a rewriting critic. It replaces the claims
  check's model step on that agent (the code checks still run first).
- "critic_rewrite": the classic critic that rewrites the whole text (Critic layer), for comparison.

Presets: "fast" = claims with code checks only (no extra LLM calls); "balanced" (default) = claims on every
agent, premise on the final one; "thorough" = calc + claims (every sentence) on every agent, premise + CoVe
on the final one. `calc`, `cove` and `critic_rewrite` check against the agent's input, so they run only when
`context` is given in `wrap`. Like guard(), a failed check never breaks the graph: the text passes through.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from .contract import Node
from .guard import guard
from .interfaces.layer import Layer
from .interfaces.llm_client import LLMClient
from .layers.calc_check import CalcCheck
from .layers.claim_check import ClaimCheck
from .layers.cove import CoVe
from .layers.critic import Critic
from .layers.premise_check import PremiseCheck
from .llm.default import get_llm

__all__ = ["METHODS", "PRESETS", "Guardian"]

METHODS = ("claims", "calc", "premise", "cove", "critic", "critic_rewrite")
# preset -> (methods on every agent, extra methods on the final agent, ClaimCheck effort)
PRESETS: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    "fast": (("claims",), (), "cheap"),
    "balanced": (("claims",), ("premise",), "balanced"),
    "thorough": (("calc", "claims"), ("premise", "cove"), "thorough"),
}
_CONTEXT_METHODS = {"calc", "cove", "critic_rewrite"}
_CRITIC_BATCH = 60  # sentences per critic call: a whole agent text in one call
_CRITIC_DOCS = 16  # documents shown to the critic (the evidence of every sentence together)


class Guardian:
    """Protects the agents of one graph against the same documents.

    - `sources`: the documents ({id: text} or a list); `retriever`: alternatively, a retriever over them.
    - `preset`: "fast" | "balanced" | "thorough" (see the module docstring).
    - `methods` / `final_methods`: override the preset's methods for every agent / for the final agent.
    - `llm`: the client (default: halshield's); `model`: a different model for the checks, e.g. "gpt-4.1-mini".
    - `checker`: a local support model for ClaimCheck ("minicheck", "hhem", "auto"), clears suspects for free.
    - `k`: documents retrieved per checked sentence.
    """

    def __init__(
        self,
        sources: Mapping[str, str] | Sequence[str] | None = None,
        *,
        retriever: Any = None,
        preset: Literal["fast", "balanced", "thorough"] = "balanced",
        methods: Sequence[str] | None = None,
        final_methods: Sequence[str] | None = None,
        llm: LLMClient | None = None,
        model: str | None = None,
        checker: Any = None,
        k: int = 3,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
        if sources is None and retriever is None:
            raise ValueError("Guardian needs `sources` or a `retriever`")
        every, final, effort = PRESETS[preset]
        if sources is None:  # a retriever only: the preset's premise check needs the documents themselves
            every, final = tuple(m for m in every if m != "premise"), tuple(m for m in final if m != "premise")
        self.methods = tuple(methods if methods is not None else every)
        self.final_methods = tuple(final_methods if final_methods is not None else final)
        if unknown := sorted(set(self.methods + self.final_methods) - set(METHODS)):
            raise ValueError(f"unknown methods {unknown}; choose from {list(METHODS)}")
        if "premise" in self.methods + self.final_methods and sources is None:
            raise ValueError("the 'premise' method needs `sources` (documents), not only a retriever")
        base = llm or get_llm()
        self.llm = base.with_model(model) if model else base  # the check model; shares usage counters
        self.sources, self.preset, self.effort = sources, preset, effort
        # One ClaimCheck for all agents: the document index is built once and shared.
        self.claims = ClaimCheck(
            sources=sources, retriever=retriever, effort=effort, k=k, llm=base, checker=checker, model=model
        )
        # The critic: the same checks, but the model sees every sentence in one call, with more documents.
        self.critic = ClaimCheck(
            sources=sources,
            retriever=retriever,
            effort="thorough",
            k=k,
            llm=base,
            model=model,
            batch_size=_CRITIC_BATCH,
            max_docs=_CRITIC_DOCS,
        )
        self.critic.name = "critic"  # its own label in usage and in the change notes

    def layers(self, final: bool = False, with_context: bool = True) -> list[Layer]:
        """Return the checks for one agent, in the order they run (arithmetic first, premise last)."""
        chosen = set(self.methods) | (set(self.final_methods) if final else set())
        if not with_context:
            chosen -= _CONTEXT_METHODS
        if "critic" in chosen:  # the critic does the claims check's model step itself, over every sentence
            chosen.discard("claims")
        factories: dict[str, Callable[[], Layer]] = {
            "calc": lambda: CalcCheck(llm=self.llm),
            "claims": lambda: self.claims,
            "critic": lambda: self.critic,
            "cove": lambda: CoVe(llm=self.llm),
            "critic_rewrite": lambda: Critic(llm=self.llm),
            "premise": lambda: PremiseCheck(self.sources, llm=self.llm),
        }
        order = ("calc", "claims", "critic", "cove", "critic_rewrite", "premise")
        return [factories[name]() for name in order if name in chosen]

    def wrap(
        self,
        node: Callable[[Any], Any],
        *,
        answer: str = "answer",
        question: str = "question",
        context: str | None = None,
        final: bool = False,
        flags: str | None = None,
        on_check: Callable[[str, str, list[str]], None] | None = None,
    ) -> Node:
        """Return `node` with its text under `answer` checked by this guardian's methods.

        `final=True` marks the agent whose text the user reads (adds the final-only methods such as premise).
        `context`: the state key of what the agent read (enables calc / cove / critic). `flags`: a list key
        that receives what the checks changed. `on_check(before, after, notes)`: called for every checked text.
        """
        stack = self.layers(final=final, with_context=context is not None)
        if not stack:
            return node
        return guard(
            node, layers=stack, question=question, answer=answer, context=context, flags=flags, on_check=on_check
        )
