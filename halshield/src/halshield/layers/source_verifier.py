"""SourceVerifier layer: check an agent's output against the primary documents, not its own context."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..interfaces.llm_client import LLMClient
from ..interfaces.retriever import Retriever
from ..interfaces.revision_layer import RevisionLayer
from ..llm.default import get_llm
from ..prompts import SOURCE_VERIFY
from ..retrieval.hybrid_retriever import HybridRetriever
from ..retrieval.langchain_retriever import LangChainRetriever
from ..utils import strip_citations


class SourceVerifier(RevisionLayer):
    """Fact-checks a node's output against primary documents it retrieves itself.

    Meant for the hand-offs of a multi-agent graph. Downstream agents usually see only upstream agents'
    messages, so a citation filter or a critic working from the node's own context accepts a
    hallucination that an upstream agent wrote and "cited": the error is laundered through the notes.
    This layer ignores the node's context, retrieves documents for the task plus the output's claims,
    and rewrites the output without the claims those documents do not support (or with the right number
    or name when the documents give it). One embedding call and one LLM call per output.

    Pass `sources` ({id: text} or texts, searched by the built-in HybridRetriever) or a `retriever`.
    """

    name = "verifier"
    cited_context_only = False

    def __init__(
        self,
        sources: Mapping[str, str] | Sequence[str] | None = None,
        retriever: Retriever | Any | None = None,
        k: int = 5,
        llm: LLMClient | None = None,
        model: str | None = None,
    ) -> None:
        if (sources is None) == (retriever is None):
            raise ValueError("pass exactly one of `sources` or `retriever`")
        base_llm = llm or get_llm()
        self.llm = base_llm.with_model(model) if model else base_llm
        if retriever is None:
            retriever = HybridRetriever(sources, k=k, llm=base_llm, label=self.name)
        elif not isinstance(retriever, Retriever):
            retriever = LangChainRetriever(retriever, k=k)
        self.retriever: Retriever = retriever

    def documents_for(self, question: str, answer: str) -> list[str]:
        """Return the primary documents relevant to the task and to what the output claims."""
        return self.retriever.retrieve(f"{question}\n{strip_citations(answer)}")

    def revise(self, question: str, answer: str, context: str) -> dict[str, Any]:
        """Rewrite the output without claims the primary documents do not support."""
        documents = "\n".join(self.documents_for(question, answer)) or "(none)"
        return self.llm.json(SOURCE_VERIFY.substitute(documents=documents, question=question, answer=answer), self.name)
