"""Judge for the intermediate messages of a multi-agent run, to find where hallucinations start."""

from __future__ import annotations

from collections.abc import Mapping

from halshield import ABSTAIN_MSG, LLMClient

from .prompts import STAGE_JUDGE_PROMPT


class StageJudge:
    """Lists the unsupported claims of the researchers' findings and of the analyst's notes."""

    def __init__(self, llm: LLMClient, docs: Mapping[str, str]) -> None:
        if not docs:
            raise ValueError("the stage judge needs at least one document")
        self.llm = llm
        self.documents = "\n".join(f"[{doc_id}] {text}" for doc_id, text in docs.items())

    def unsupported(self, question: str, stage: str, text: str, documents: str | None = None) -> list[str]:
        """Return the claims of one message that the documents (all, unless `documents` is given) do not support."""
        if not text.strip() or text.strip() == ABSTAIN_MSG:
            return []
        reply = self.llm.json(
            STAGE_JUDGE_PROMPT.substitute(
                documents=documents or self.documents, question=question, stage=stage, text=text
            ),
            "stage_judge",
        )
        return [
            str(claim.get("claim"))
            for claim in reply.get("claims") or []
            if isinstance(claim, dict) and not claim.get("supported", False)
        ]

    def grade_trace(
        self, question: str, trace: Mapping[str, object], documents: str | None = None
    ) -> dict[str, list[str]]:
        """Return {"researcher": [...], "analyst": [...]} unsupported claims for one multi-agent run."""
        findings = "\n".join(str(entry) for entry in trace.get("findings", []) or [])  # type: ignore[union-attr]
        return {
            "researcher": self.unsupported(question, "research", findings, documents),
            "analyst": self.unsupported(question, "analyst", str(trace.get("notes", "")), documents),
        }
