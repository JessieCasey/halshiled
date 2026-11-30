"""guard(): protect any existing LangGraph node in one line, without changing the node.

Shield needs nodes that follow the halshield contract (question/context in, answer/sources/confidence out,
and a prompt that honours `instructions`). Most graphs already exist and do not. `guard` adapts instead:
it runs the node unchanged, takes the text it wrote under your own state key, checks it with layers that
need no help from the node (by default ClaimCheck against your documents: code checks every sentence, the
model sees only the suspicious ones), and writes the checked text back under the same key. The node, its
prompt and the state schema stay as they are. Sync and async nodes both work. If a check fails (API down,
garbled reply), the node's text passes through unchanged: the guard never breaks the graph.

    graph.add_node("writer", guard(writer, sources=docs))                      # state["answer"]
    graph.add_node("researcher", guard(researcher, sources=docs, answer="notes"))
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping, Sequence
from functools import reduce
from typing import Any, Literal

from .contract import ABSTAIN_MSG, Node, State
from .interfaces.layer import Layer
from .interfaces.llm_client import LLMClient
from .layers.claim_check import ClaimCheck, Effort
from .layers.premise_check import PremiseCheck
from .llm.default import get_llm
from .shield import _as_state_dict
from .utils import cited

__all__ = ["guard"]


def _as_entries(value: Any) -> list[str]:
    """Return a context value as a list of strings ("[id] text" stays citable)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence):
        return [item if isinstance(item, str) else str(getattr(item, "page_content", item)) for item in value]
    return [str(value)]


def guard(
    node: Callable[[Any], Any],
    *,
    sources: Mapping[str, str] | Sequence[str] | None = None,
    retriever: Any = None,
    layers: Sequence[Layer] | None = None,
    question: str = "question",
    answer: str = "answer",
    context: str | None = None,
    flags: str | None = None,
    llm: LLMClient | None = None,
    k: int = 3,
    effort: Effort | str = Effort.BALANCED,
    mode: Literal["fix", "flag"] = "fix",
    on_error: Literal["pass", "raise"] = "pass",
    checker: Any = None,
    premise: bool = False,
    model: str | None = None,
    on_check: Callable[[str, str, list[str]], None] | None = None,
) -> Node:
    """Return `node` with its output under `answer` checked before it reaches the rest of the graph.

    - `sources` / `retriever`: the primary documents to check against (for the default ClaimCheck).
      `sources` is a `{id: text}` dict, a list of strings or a list of LangChain `Document`s. `retriever` is a
      halshield Retriever or anything LangChain can search (a retriever, a vector store such as Chroma or FAISS,
      a Runnable that returns Documents); the text is then checked against the passages it retrieves for each
      sentence, so what the passages do not show is reported (or sent to the model), not removed outright.
    - `effort`: an `Effort` level (or its name as a string). CHEAP: no LLM calls, code checks only. BALANCED
      (default): the model checks only the sentences code finds suspicious. THOROUGH: the model checks every
      factual sentence.
    - `mode`: "fix" (default) edits the text; "flag" leaves it and only reports (needs `flags`).
    - `premise`: also correct answers that go along with a false premise in the question (one LLM call, only
      for questions with a cue such as "why" or "after becoming"); for the agent that writes the final answer.
    - `model`: a different (faster or stronger) model for the checks, e.g. "gpt-4.1-nano"; default: `llm`'s.
    - `checker`: a local support model for ClaimCheck ("minicheck", "hhem", "auto" or a SupportChecker) that
      clears suspicious sentences for free before any LLM call (see halshield.checkers).
    - `on_error`: "pass" (default) lets the text through unchanged when a check fails; "raise" re-raises.
    - `layers`: the checks to run instead, in Shield order, e.g. `[CalcCheck(), ClaimCheck(docs)]`.
      They must not need the node's cooperation: revision layers (SourceVerifier, CalcCheck, CoVe, Critic)
      and Abstain do; RAGGrounding and SelfConsistency do not (use Shield for contract nodes).
    - `question`, `answer`, `context`: the state keys of the task, of the text to check (a string or a
      list of strings, each checked on its own) and, optionally, of the documents the node used (CoVe,
      Critic and CalcCheck check against them).
    - `flags`: a list-valued state key that receives what this node's checks changed (omit if the schema
      has none; give it an `operator.add` reducer to collect the reports of several guarded nodes).
    - `on_check(before, after, notes)`: called for every text checked, e.g. to log or display the changes.

    A text the checks remove entirely becomes ABSTAIN_MSG. If the node does not write `answer`, nothing
    is checked.
    """
    if not callable(node):
        raise TypeError(f"node must be callable, got {type(node).__name__}")
    if layers is None:
        if sources is None and retriever is None:
            raise ValueError("guard needs `sources` or a `retriever` (or explicit `layers`)")
        layers = [
            ClaimCheck(
                sources=sources,
                retriever=retriever,
                effort=effort,
                mode=mode,
                k=k,
                llm=llm,
                checker=checker,
                model=model,
            )
        ]
        if premise and sources is not None:
            check_llm = (llm or get_llm()).with_model(model) if model else llm
            layers.append(PremiseCheck(sources, llm=check_llm))
    stack = tuple(layers)
    if not stack or (invalid := [type(layer).__name__ for layer in stack if not isinstance(layer, Layer)]):
        raise TypeError(f"guard layers must be Layer instances, got {invalid if stack else 'none'}")

    def check(task: str, text: str, documents: list[str]) -> tuple[str, list[str]]:
        def replay(state: State) -> State:
            return {"answer": text, "sources": cited(text), "confidence": 1.0, "context": documents}

        checked = reduce(lambda wrapped, layer: layer.wrap(wrapped), stack, replay)(
            {"question": task, "context": documents}
        )
        result = str(checked.get("answer", "")).strip() or ABSTAIN_MSG
        notes = list(checked.get("flags", []))
        if on_check is not None:
            on_check(text, result, notes)
        return result, notes

    def finish(state: Any, output: Any) -> Any:
        if not isinstance(output, Mapping) or answer not in output:
            return output
        try:
            return review(state, output)
        except Exception as exc:
            if on_error == "raise":
                raise
            if flags:
                return {**output, flags: [f"guard: check failed, text kept ({type(exc).__name__}: {exc})"[:300]]}
            return output

    def review(state: Any, output: Mapping[str, Any]) -> Any:
        values = _as_state_dict(state)
        task = str(values.get(question, "")) or "(task not given)"
        documents = _as_entries(output.get(context) if context and context in output else values.get(context or ""))
        written = output[answer]
        notes: list[str] = []
        if isinstance(written, str):
            if not written.strip() or written == ABSTAIN_MSG:
                return output
            checked, notes = check(task, written, documents)
        elif isinstance(written, list) and all(isinstance(item, str) for item in written):
            checked = []
            for item in written:
                text, item_notes = check(task, item, documents) if item.strip() else (item, [])
                checked.append(text)
                notes += item_notes
        else:
            return output
        update = {**output, answer: checked}
        if flags:
            update[flags] = notes
        return update

    if inspect.iscoroutinefunction(node) or inspect.iscoroutinefunction(type(node).__call__):

        async def guarded_async(state: Any) -> Any:
            output = await node(state)
            return await asyncio.to_thread(finish, state, output)

        guarded_async.__qualname__ = f"guard({getattr(node, '__qualname__', type(node).__name__)})"
        return guarded_async

    def guarded(state: Any) -> Any:
        return finish(state, node(state))

    guarded.__qualname__ = f"guard({getattr(node, '__qualname__', type(node).__name__)})"
    return guarded
