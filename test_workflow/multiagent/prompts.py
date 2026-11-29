"""Prompts of the multi-agent pipeline's agents (`string.Template`, see halshield.prompts)."""

from __future__ import annotations

from string import Template
from typing import Final

_REPLY: Final = 'Return JSON {"answer": str, "sources": [ids of context entries used], "confidence": number 0-1}.'

# $question, $max_steps
PLANNER_PROMPT: Final = Template(
    "Question: $question\n\nYou are the planning agent of a research team that answers questions from a document "
    "collection. Break the question into the fewest (1 to $max_steps) self-contained factual sub-questions a "
    "researcher can look up one at a time. Keep every product, person, company and date exactly as the question "
    "names them. If the question takes something for granted (an event, a role, a change), add a sub-question "
    "that checks it. Do not answer anything. "
    'Return JSON {"sub_questions": [str]}.'
)

# $context, $question, $rules
RESEARCHER_PROMPT: Final = Template(
    "Context:\n$context\n\nSub-question: $question\n\nYou are a research agent. The analyst agent builds the final "
    "answer from your finding alone and cannot see the documents, so give a complete and specific finding: every "
    "relevant figure, name and date, with the [id] of the context chunk it comes from. "
    f"{_REPLY}$rules"
)

# $context, $question, $rules
ANALYST_PROMPT: Final = Template(
    "Findings of the research agents:\n$context\n\nQuestion: $question\n\nYou are the analyst agent. Combine the "
    "findings into a complete answer to the question: resolve conflicting figures, do every calculation step by "
    "step, and check what the question assumes. Cite the findings you use as [f1], [f2], ... "
    f"{_REPLY}$rules"
)

# $context, $question, $style, $rules
FINAL_WRITER_PROMPT: Final = Template(
    "Analysis and findings from your team:\n$context\n\nQuestion: $question\n\n$style Write the final reply to the "
    f"customer from your team's analysis. {_REPLY}$rules"
)
