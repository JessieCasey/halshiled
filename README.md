# halshield

Hallucination guards for [LangGraph](https://langchain-ai.github.io/langgraph/) multi-agent apps.
Add one line per agent: `halshield` checks what the agent wrote against your documents, removes claims the
documents do not support, corrects wrong figures and names, and passes the checked text on.
Your nodes, prompts and state schema stay as they are.

- **Code first, model second.** Numbers, names and look-alike entities are checked by code; only suspicious
  sentences go to the model, in one short call.
- **The model judges, code edits.** The model returns verdicts, not rewritten text, so everything that is not
  fixed stays byte for byte.
- **Never breaks your graph.** If an API call fails or the reply is garbled, the original text passes through
  (reported in `flags`).
- Sync and async nodes, three effort levels, an optional local checker (MiniCheck, HHEM), token and cost tracking.

## Install

```bash
pip install halshield
```

Python 3.10+. Set `OPENAI_API_KEY` in the environment or in a `.env` file (the default model is `gpt-4o-mini`,
override with `HALSHIELD_MODEL`; embeddings: `HALSHIELD_EMBED_MODEL`). `halshield` does not depend on LangGraph
itself: `guard` wraps any callable node. Optional extras: `pip install "halshield[langchain]"` (LangChain
retrievers), `pip install "halshield[local]"` (local HHEM checker).

## Quick start

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from halshield import guard

DOCS = {
    "d1": "The K2 drone flies for up to 38 minutes on a single charge.",
    "d2": "The K3 drone adds a lidar sensor for obstacle avoidance.",
}


class State(TypedDict, total=False):
    question: str
    answer: str


def writer(state: State) -> dict:  # your existing agent (an LLM call in real life)
    return {"answer": "The K2 flies for up to 52 minutes on a single charge."}


graph = StateGraph(State)
graph.add_node("writer", guard(writer, sources=DOCS, on_check=lambda before, after, notes: print(notes)))
graph.add_edge(START, "writer")
graph.add_edge("writer", END)

app = graph.compile()
print(app.invoke({"question": "How long does the K2 fly?"})["answer"])
```

`guard` runs `writer` unchanged, then checks `state["answer"]` against `DOCS`. The `52` is not in the documents,
so the checked answer carries the documented figure instead; `on_check` receives the text before and after and
the list of changes.

Several agents that share the same documents:

```python
graph.add_node("researcher", guard(researcher, sources=DOCS, answer="notes"))   # checks state["notes"]
graph.add_node("analyst", guard(analyst, sources=DOCS, answer="analysis"))
graph.add_node("writer", guard(writer, sources=DOCS, effort="thorough"))        # checks state["answer"]
```

## Options

| argument | meaning |
|---|---|
| `sources` / `retriever` | the documents to check against: a `{id: text}` dict, a list of strings, or a retriever |
| `answer`, `question`, `context` | state keys: the text to check (default `"answer"`), the task (default `"question"`), optional input documents |
| `effort` | how much of the checking is done by the model: `"cheap"`, `"balanced"` (default) or `"thorough"` (see [Effort levels](#effort-levels)) |
| `mode` | `"fix"` (default) edits the text; `"flag"` leaves it and only reports into the state key given as `flags` |
| `premise` | `True` also corrects answers that accept a false premise in the question (final agent) |
| `checker` | local support model (`"minicheck"`, `"hhem"`, `"auto"`) that clears sentences for free before any LLM call |
| `model` | a different, cheaper model for the checks, e.g. `"gpt-4.1-nano"` |
| `on_error` | `"pass"` (default) keeps the text if a check fails; `"raise"` re-raises |

## Effort levels

Every sentence of the checked text is first matched to its passages in your documents and examined **by code**:
are its numbers and names in the passages, does it talk about the same subject (a "K3 Lite" given the "K3"'s
figure is a look-alike), does it share enough words with its passage, is it a computed value. Sentences that pass
are left alone. `effort` decides what happens to the rest and how many sentences the model sees.

| | `"cheap"` | `"balanced"` (default) | `"thorough"` |
|---|---|---|---|
| Who decides | code only | code finds suspects, the model judges them | the model judges every factual sentence |
| Model calls for checking | none | usually 0 or 1 short call per agent text, only if code found suspects | one call per batch of all factual sentences |
| Unsupported sentence | removed if it is about a look-alike subject or names things the documents never mention | removed on the model's verdict | removed on the model's verdict |
| Wrong number or name | only reported in `flags`, text unchanged | corrected, if the right value is in the documents | corrected, if the right value is in the documents |
| Catches | obvious errors: wrong subject, invented names | the above plus wrong figures and unsupported claims that code could spot | the above plus subtle errors code cannot see (wrong relation, wrong date, claims without numbers) |
| Cost and latency | lowest, no extra tokens | low: most sentences never reach the model | highest: every factual sentence is sent to the model |

Notes:

- The model never rewrites the text. It returns a verdict per sentence; code removes the sentence or substitutes
  a value taken from your documents. Everything else stays byte for byte, in all three levels.
- "Suspicious" means that code found a reason to doubt a sentence: a number or name missing from its passages, a
  look-alike subject, little overlap with its passage, or a value the agent computed itself.
- `"cheap"` makes no checking calls, but your documents are still embedded once to find the passages, unless you
  pass your own `retriever`. Add `checker="minicheck"` or `"hhem"` to let a local model also remove sentences it
  scores as unsupported.
- With a local `checker`, `"balanced"` sends to the model only the suspects the local model could not clear.
  `"thorough"` skips the local model and asks the LLM about everything.
- Start with `"balanced"`. Use `"cheap"` for high-volume or latency-critical agents, and `"thorough"` for the
  agent that writes the final answer to the user. `mode="flag"` works at every level when you want to measure
  before you let the library edit anything.
- `Guardian` presets map to the same levels: `"fast"` = `cheap`, `"balanced"` = `balanced`, `"thorough"` =
  `thorough` plus arithmetic recomputation on every agent and Chain-of-Verification on the final one.

## More building blocks

```python
from halshield import Guardian, PromptOptimizer

guardian = Guardian(DOCS, preset="balanced")               # shared index and checks for every agent
graph.add_node("researcher", guardian.wrap(researcher, answer="notes"))
graph.add_node("writer", guardian.wrap(writer, final=True))  # the final agent also gets the premise check

optimizer = PromptOptimizer()                               # shortens prompts, keeps every number, name, negation
short = optimizer.optimize(long_prompt).text
```

Other layers (`ClaimCheck`, `CalcCheck`, `PremiseCheck`, `CoVe`, `Critic`, `RAGGrounding`, `SelfConsistency`,
`Abstain`), retrievers (`HybridRetriever`, `LangChainRetriever`) and the `Shield` wrapper for nodes that follow
the halshield contract are exported from the top-level package.

## Results

On a 92-question benchmark of a fictional company with a three-agent LangGraph app (gpt-4o-mini agents),
the share of answers with hallucinations fell from 54.3 % to 37.0 %, and the share of first-agent errors that
reached the client from 64.6 % to 13.8 %, at about $1.25 per 1000 questions and 3.5 s per answer.
The code, the benchmark and the experiment protocol are in the project repository.

## Development

```bash
pip install -e .
```

The test suite (475 offline tests, no API key) and the experiment code live in the project repository,
next to this package.
