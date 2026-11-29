"""Where to put the protection in a multi-agent graph: the placement strategies compared in the experiment."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from halshield import Layer, LLMClient, Protection, RAGGrounding, SourceVerifier

LayerFactory = Callable[[], Sequence[Layer]]
Placement = dict[str, LayerFactory]

PLACEMENT_HELP: Mapping[str, str] = {
    "none": "no protection on any agent",
    "exit": "MINIMAL (retrieval + citation filter) on the final writer only",
    "exit_max": "MAXIMUM on the final writer only: the usual 'guard the output' design",
    "entry": "MINIMAL on the researchers only: ground the facts where they enter the graph",
    "all": "MINIMAL on every agent",
    "handoff": "SourceVerifier on the researcher and analyst outputs: check every message against documents",
    "entry_handoff": "MINIMAL on the researchers + SourceVerifier on researcher and analyst outputs",
    "adaptive_all": "ADAPTIVE (risk-based escalation) on every agent",
    "full": "entry_handoff + MINIMAL on the writer: defence in depth",
}


def placements(llm: LLMClient, docs: Mapping[str, str], k: int = 4) -> dict[str, Placement]:
    """Return {name: {agent: layer factory}} for every strategy in PLACEMENT_HELP."""

    def minimal() -> list[Layer]:
        return Protection.MINIMAL.layers(docs, k=k, llm=llm)

    def maximum() -> list[Layer]:
        return Protection.MAXIMUM.layers(docs, k=k, llm=llm)

    def adaptive() -> list[Layer]:
        return Protection.ADAPTIVE.layers(docs, k=k, llm=llm)

    def verifier() -> list[Layer]:
        return [SourceVerifier(docs, k=k + 1, llm=llm)]

    def grounded_and_verified() -> list[Layer]:
        return [RAGGrounding(docs, k=k, llm=llm), SourceVerifier(docs, k=k + 1, llm=llm)]

    return {
        "none": {},
        "exit": {"writer": minimal},
        "exit_max": {"writer": maximum},
        "entry": {"researcher": minimal},
        "all": {"researcher": minimal, "analyst": minimal, "writer": minimal},
        "handoff": {"researcher": verifier, "analyst": verifier},
        "entry_handoff": {"researcher": grounded_and_verified, "analyst": verifier},
        "adaptive_all": {"researcher": adaptive, "analyst": adaptive, "writer": adaptive},
        "full": {"researcher": grounded_and_verified, "analyst": verifier, "writer": minimal},
    }
