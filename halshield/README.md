# halshield

Hallucination guards for [LangGraph](https://langchain-ai.github.io/langgraph/) multi-agent apps.
Add one line per agent: `halshield` checks what the agent wrote against your documents, removes claims the
documents do not support, corrects wrong figures and names, and passes the checked text on.
Your nodes, prompts and state schema stay as they are.

- **Code first, model second.** Numbers, names and look-alike entities are checked by code; only suspicious
  sentences go to the model.
- **The model judges, code edits.** The model returns verdicts, not rewritten text, so everything that is not
  fixed stays byte for byte.
- **Never breaks your graph.** If an API call fails or the reply is garbled, the original text passes through
  (reported in `flags`).
- Sync and async nodes, three strength levels (`Effort`), an optional local checker (MiniCheck, HHEM).

## Install

```bash
pip install halshield
```

Python 3.10+. Set `OPENAI_API_KEY` in the environment or in a `.env` file (the default model is `gpt-4o-mini`,
override with `HALSHIELD_MODEL`; embeddings: `HALSHIELD_EMBED_MODEL`). `guard` wraps any callable node, so
LangGraph is not a dependency of `halshield` itself. Optional extras: `pip install "halshield[langchain]"`
(LangChain retrievers), `pip install "halshield[local]"` (local HHEM checker).

## Quick start

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from halshield import Effort, guard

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
graph.add_node("writer", guard(writer, sources=DOCS, effort=Effort.BALANCED))  # the only added line
graph.add_edge(START, "writer")
graph.add_edge("writer", END)

app = graph.compile()
print(app.invoke({"question": "How long does the K2 fly?"})["answer"])
```

`guard` runs `writer` unchanged, then checks `state["answer"]` against `DOCS`. The `52` is not in the documents,
so the checked answer carries the documented figure instead. `effort` is the strength of the check (see below);
it defaults to `Effort.BALANCED`.

Several agents that share the same documents, each with the strength it needs:

```python
graph.add_node("researcher", guard(researcher, sources=DOCS, answer="notes", effort=Effort.CHEAP))
graph.add_node("analyst", guard(analyst, sources=DOCS, answer="analysis"))                         # BALANCED
graph.add_node("writer", guard(writer, sources=DOCS, effort=Effort.THOROUGH))                      # state["answer"]
```

## Your documents

Give `guard` the documents the agents should answer from, in whatever form you already have them:

```python
from langchain_core.documents import Document

# 1. LangChain Documents (loaders, splitters): the common case
docs = [Document("The K2 flies for up to 38 minutes.", metadata={"source": "k2.pdf"}), ...]
guard(writer, sources=docs)

# 2. A LangChain retriever or vector store you already have (Chroma, FAISS, PGVector, Pinecone, BM25, ...)
guard(writer, retriever=vectorstore.as_retriever(search_kwargs={"k": 4}))
guard(writer, retriever=vectorstore)                    # a vector store itself works too

# 3. Plain text, no LangChain needed
guard(writer, sources=["The K2 flies for up to 38 minutes.", ...])
guard(writer, sources={"k2": "The K2 flies for up to 38 minutes."})
```

LangChain is optional: `pip install "halshield[langchain]"` only for the retriever forms. Citation ids come from
`metadata["id"]`, else the file name and page (`k2.pdf#p3`), else the document's own id.

**`sources` or `retriever`?** With `sources` halshield knows all your documents, so it can tell that a name or a figure
appears *nowhere* in them. With a `retriever` (a vector database) it cannot read the whole database: every sentence of
the checked text is searched for, and the text is checked against the passages found. What those passages do not show
is *reported* (`Effort.CHEAP`) or *judged by the model* (`BALANCED`, `THOROUGH`) instead of being removed outright,
because the passage might simply not have been retrieved. Use `sources` when the documents fit in memory.

## Options of `guard()`

| argument | meaning |
|---|---|
| `sources` | the documents to check against, in memory: a list of LangChain `Document`s, a list of strings or a `{id: text}` dict (see [Your documents](#your-documents)) |
| `retriever` | instead of `sources`: any LangChain retriever or vector store (Chroma, FAISS, PGVector, Pinecone...), or a halshield `Retriever` |
| `effort` | the strength of the check, an `Effort` member or its name: `Effort.CHEAP`, `Effort.BALANCED` (default), `Effort.THOROUGH` (see [Effort levels](#effort-levels)) |
| `answer`, `question`, `context` | state keys: the text to check (default `"answer"`), the task (default `"question"`), optional input documents |
| `mode` | `"fix"` (default) edits the text; `"flag"` leaves it and only reports into the state key given as `flags` |
| `premise` | `True` also corrects answers that accept a false premise in the question (use it on the agent that writes the final answer) |
| `checker` | local support model (`"minicheck"`, `"hhem"`, `"auto"`) that clears sentences for free before any LLM call |
| `model` | a different, cheaper model for the checks, e.g. `"gpt-4.1-nano"` |
| `on_error` | `"pass"` (default) keeps the text if a check fails; `"raise"` re-raises |
| `on_check` | `callable(before, after, notes)` called for every checked text, e.g. to log the changes |

## Effort levels

`Effort` is an enum: `Effort.CHEAP`, `Effort.BALANCED`, `Effort.THOROUGH`. Strings work as well:
`effort="cheap"` equals `effort=Effort.CHEAP`. The level decides **how much of the checking is done by the model**.

### What every level does first (code)

1. **Retrieval.** Your documents are split into paragraphs and indexed by a hybrid retriever (embeddings plus a
   keyword score). Every sentence of the checked text is matched to its best passages.
2. **Sentence analysis, in code, for every sentence that states a fact.** Are its numbers and names in the
   passages? Does it talk about the same subject (a "K3 Lite" given the "K3"'s figure is a look-alike)? Does it
   share enough words with its passage? Is it a value the agent computed itself? Is its subject mentioned in the
   documents at all?
3. **Optional local checker.** With `checker="minicheck"` or `"hhem"`, a local model scores the suspicious
   sentences against their passages first.

Sentences that pass are left alone at every level. The levels differ in what happens to the rest:

| | `Effort.CHEAP` | `Effort.BALANCED` (default) | `Effort.THOROUGH` |
|---|---|---|---|
| Who decides | code only | code finds suspects, the model judges them | the model judges every factual sentence |
| Tools used | embeddings, code rules, optional local checker | + the LLM for suspicious sentences only | + the LLM for every factual sentence |
| LLM calls for checking | none | none if nothing looks suspicious, otherwise usually 1 | one per batch of 6 factual sentences |
| Unsupported sentence | removed if it is about a look-alike subject or names things the documents never mention | removed on the model's verdict | removed on the model's verdict |
| Wrong number or name | only reported in `flags`, text unchanged | corrected if the right value is in the documents | corrected if the right value is in the documents |
| Cost and latency | lowest | low: most sentences never reach the model | highest |

### `Effort.CHEAP`: code only

**What it does.** Removes a sentence when code is sure it is wrong: it is about a look-alike subject (the
documents give that figure to another product), or it names a product, person or company that the documents never
mention. Everything else that looks doubtful, such as a number the documents do not contain, is **not changed**:
it is listed in `flags` as `unverified`.
**Tools.** Embeddings to find the passages, string and number rules. No model reads or judges the text. With a
local `checker`, sentences it scores as unsupported are removed too.
**Enabled:** look-alike subject filter, unknown-name filter, local checker (optional), reporting in `flags`.
**Not enabled:** model verdicts, corrections of figures.
**Catches** obvious, mechanical errors. **Misses** a wrong figure or claim that merely looks plausible.
**Use it** on high-volume or latency-critical agents, on intermediate agents in a long chain, or to measure how
much a stronger level adds.

### `Effort.BALANCED`: the model sees only what code doubts

**What it does.** Runs everything in `CHEAP`, and sends the sentences that code finds suspicious to the model in
one short call (usually one per agent text; if there are many suspects they go in batches of 6). The model sees
each suspicious sentence together with its own passages, and with any conflicting evidence found in the documents
(an outdated figure, an announcement). It returns a verdict per sentence: supported, unsupported, or wrong with
the correct value. **Code** then removes unsupported sentences and applies a correction **only if the correct
value really is in your documents**. Everything else stays byte for byte.
**Tools.** Everything in `CHEAP` plus the LLM (`gpt-4o-mini` by default, or `model=`).
**Enabled:** all of `CHEAP`, model verdicts for suspects, corrections of numbers and names, removal of unsupported
claims. With a local `checker`, only suspects the checker could not clear reach the model.
**Not enabled:** the model does not read sentences that code finds fine.
**Catches** wrong figures, wrong attributions and unsupported claims that code could spot. **Misses** subtle
errors in sentences that look fine to code.
**Use it** by default, on most agents.

### `Effort.THOROUGH`: the model checks every factual sentence

**What it does.** Does not trust the code gate. Every sentence that states a fact goes to the model with its
passages and conflicting evidence, in batches of 6 sentences, and the model's verdicts are applied exactly as in
`BALANCED`. The local `checker` is not used to clear sentences: the model asks about everything.
**Tools.** Everything in `CHEAP` plus the LLM for all factual sentences.
**Enabled:** all of `BALANCED`, model verdicts for every factual sentence.
**Not enabled:** nothing is skipped; cost grows with the number of factual sentences.
**Catches** subtle errors that code cannot see: a wrong relation, a wrong date, a claim without numbers.
**Use it** for the agent that writes the final answer to the user, or where a wrong sentence is expensive.

### Choosing and measuring

- Start with `Effort.BALANCED`; raise the strength of the last agent and lower it on busy intermediate ones.
- `mode="flag"` works at every level: nothing is edited and every finding goes to the state key given as `flags`,
  so you can measure what the library would change before you let it edit.
- Add `checker="minicheck"` to lower the cost of `BALANCED` and `CHEAP`: a local model clears most sentences for free.

## Results

On a 92-question benchmark of a fictional company with a three-agent LangGraph app (gpt-4o-mini agents),
the share of answers with hallucinations fell from 54.3 % to 37.0 %, and the share of first-agent errors that
reached the client from 64.6 % to 13.8 %, at about $1.25 per 1000 questions and 3.5 s per answer.
The code, the benchmark and the experiment protocol are in the project repository.

## Development

```bash
pip install -e .
```

The test suite (offline, no API key) and the experiment code live in the project repository, next to this package.
