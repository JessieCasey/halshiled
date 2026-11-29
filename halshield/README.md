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

## Two ways to use halshield

| | `Shield(Protection.MEDIUM, sources=docs)` | `guard(node, sources=docs)` |
|---|---|---|
| For | nodes written for halshield: they read `context`, `instructions`, `temperature` and return `answer`, `sources`, `confidence` | any existing node, unchanged |
| How it protects | retrieval with enforced citations, several samples, verification, abstention | checks the text the node wrote against your documents, sentence by sentence |
| You choose | a **protection level**: `MINIMAL`, `MEDIUM`, `MAXIMUM`, `ADAPTIVE` | an **effort level**: `cheap`, `balanced`, `thorough` |
| Section | [Protection levels](#protection-levels) | [guard()](#protecting-an-existing-node-guard) |

## Protection levels

```python
from halshield import Protection, Shield

shield = Shield(Protection.MEDIUM, sources=docs)      # docs: {"id": "text", ...} or a list of texts
graph.add_node("writer", shield.wrap(writer))          # the level's layers are stacked around your node
```

`Protection` is an enum; `Shield("medium", sources=docs)` works too. A level is a ready-made stack of layers, listed
here from the node outwards. Each level contains the one before it, except `ADAPTIVE`, which runs the strong checks
only when the answer looks risky.

| level | layers, closest to your node first | LLM calls per question | in one line |
|---|---|---|---|
| `MINIMAL` | `RAGGrounding(k=4)` | 1 | retrieval with enforced citations |
| `MEDIUM` | `SelfConsistency`, `RAGGrounding(k=4, rewrite_queries=3)` | 3 if the first two samples agree, else 5 | + query rewriting and a vote between samples |
| `MAXIMUM` | `SelfConsistency`, `RAGGrounding(k=4, rewrite_queries=3)`, `CoVe`, `Critic`, `Abstain(0.7)` | about 7 to 9 | + verification, critic and abstention |
| `ADAPTIVE` | `RAGGrounding(k=4, rewrite_queries=3)`, `Escalate([CalcCheck, CoVe, Critic, Abstain(0.7)])` | 2 for low-risk answers, up to about 7 for risky ones | `MAXIMUM`'s checks only where the answer looks risky |

What your node must do: read `state["question"]` and `state["context"]` (a list of `"[id] text"` strings),
follow `state["instructions"]` (the layers add the citation rule there), use `state["temperature"]` when it is set
(`MEDIUM` and above), and return `answer`, `sources` and `confidence` (0 to 1). A complete node is in
[docs/library.md](https://github.com/JessieCasey/halshiled/blob/main/docs/library.md#example).

### `Protection.MINIMAL`: grounded answer

**Layers:** `RAGGrounding(k=4)`. **Your node is called once.** Embeddings are used for retrieval; no other model calls.

What happens, in order:

1. **Retrieval.** Your documents are split into paragraphs and indexed by a hybrid retriever (embeddings plus a
   keyword score). The 4 chunks closest to the question are put into `state["context"]` as `"[id] text"`.
2. **Citation rule.** The instruction "use only the context; end every factual sentence with the `[id]` of its
   chunk" is appended to `state["instructions"]`.
3. **Your node answers.**
4. **Citation filter (code).** A sentence is removed if it cites no retrieved chunk. Kept without a citation:
   statements that something "is not mentioned", and "Therefore ..." conclusions (they inherit the citations
   before them).
5. **Look-alike filter (code).** A cited sentence is removed if its chunks only talk about a look-alike product,
   for example the answer says "K3 Lite" but the chunk is about the "K3".
6. `sources` is rebuilt from the surviving citations. If nothing survives, the answer becomes
   `"Not enough information to answer."`; every removal is listed in `flags`.

**Enabled:** retrieval, citation rule, citation filter, look-alike filter. **Not enabled:** query rewriting,
sampling, verification, abstention by confidence.
**Catches:** invented or uncited statements, facts carried over from a similar product.
**Misses:** a wrong figure that the node attributes to a real chunk, arithmetic and condition errors.
**Choose it when** calls must stay cheap and fast, or as the baseline to measure the other levels against.

### `Protection.MEDIUM`: grounded, rewritten queries, voted answer

**Layers:** `SelfConsistency(n=3, temperature=0.8)` inside `RAGGrounding(k=4, rewrite_queries=3)`.
Everything in `MINIMAL`, plus:

1. **Query rewriting (1 LLM call).** The question is rewritten into 3 document-style queries plus one hypothetical
   answer sentence (HyDE). Each is searched and the rankings are fused (reciprocal rank fusion), which adds up to 4
   more chunks. This fixes vocabulary mismatches ("head of technology" vs "CTO") and multi-step questions whose
   facts sit in different chunks. Retrieval and rewriting run once; all samples see the same context.
2. **Self-consistency (2 or 3 node calls, in parallel, temperature 0.8).** Two samples are drawn first. If they
   state the same numbers from the same chunks, the first is kept and the rest is skipped (3 LLM calls in total).
   Otherwise a third sample is drawn and one LLM call picks the answer most consistent with the others
   (5 calls in total). The confidence is capped by the agreement between samples.
3. The citation filter and the look-alike filter then run on the winning answer.

**Enabled:** all of `MINIMAL`, query rewriting with HyDE, three-sample vote with early stop.
**Not enabled:** verification questions, critic, abstention by confidence.
**Catches (in addition):** errors that do not repeat from sample to sample, and retrieval misses.
**Needs:** a node that honours `state["temperature"]`.
**Choose it when** you want the best accuracy for the cost: on the bench it matched `MAXIMUM`'s share of correct and
clean answers in about half the time, but `MAXIMUM` has far fewer hallucinations (8% against 23%) because it also
verifies and declines.

### `Protection.MAXIMUM`: fewest hallucinations

**Layers:** `SelfConsistency`, `RAGGrounding(k=4, rewrite_queries=3)`, `CoVe`, `Critic`, `Abstain(0.7)`.
Everything in `MEDIUM`, then three more checks on its answer:

1. **Chain-of-Verification, `CoVe` (3 LLM calls).** Each factual claim of the answer (up to 3) becomes a check
   question; all questions are answered from the context alone, **without seeing the draft**; only the claims that
   their own check refutes are deleted.
2. **`Critic` (1 LLM call).** A reviewer model reads the answer together with the chunks it cites and rewrites it
   without the claims the context does not support. Confidence is never raised, citations of kept sentences are
   restored.
3. **`Abstain(threshold=0.7)` (no model call).** If the confidence is below 0.7, or no answer or sources are left,
   the answer is replaced by `"Not enough information to answer."` and the reason is written to `flags`.

**Enabled:** everything above. **Not enabled:** CalcCheck (arithmetic), risk-based skipping.
**Catches (in addition):** claims that the cited chunk does not really support, and answers the system is not sure
about (they are declined, not guessed).
**Trade-off:** the highest cost and latency, and the most declined questions: it answers fewer questions but
hallucinates least.
**Choose it when** a wrong answer costs more than no answer.

### `Protection.ADAPTIVE`: strong checks only for risky answers

**Layers:** `RAGGrounding(k=4, rewrite_queries=3)`, then `Escalate([CalcCheck, CoVe, Critic, Abstain(0.7)])`.

1. **One grounded answer.** Query rewriting, retrieval, one call of your node, citation and look-alike filters
   (2 LLM calls in total).
2. **Risk score (code, no model calls).** Each signal adds its weight; the answer is escalated when the sum reaches
   `escalate_at` (default 1.0).

   | signal | weight | fires when |
   |---|---|---|
   | `abstained` | 1.0 | nothing grounded was left |
   | `low_confidence` | 1.0 | the node's confidence is below 0.8 |
   | `dropped_sentences` | 1.0 | grounding removed uncited or look-alike sentences |
   | `derived_numbers` | 1.0 | the answer states numbers that the context does not (it computed them) |
   | `aggregate_question` | 0.5 | "how many", totals, differences, prices, years between |
   | `premise_question` | 0.5 | "why did ...", "after ..." questions, which often carry a false premise |
   | `multi_source` | 0.5 | the answer combines two or more chunks |
   | `partial_answer` | 0.5 | facts mixed with "not mentioned" |

3. **Low risk:** the answer is accepted as it is (2 calls). **High risk:** the checks run on the answer already
   produced, so there is no second writer call: `CalcCheck` (recomputes the numbers the answer derives: the model
   writes the expression, code evaluates it and corrects mismatches), then `CoVe`, `Critic` and `Abstain(0.7)`
   (up to about 7 calls). The output carries `risk`, `escalated` and a flag with the signals that decided.

**Enabled:** retrieval and citation filters for everyone, arithmetic recomputation and verification for risky
answers. **Not enabled:** self-consistency voting.
**Choose it when** most questions are easy and you want `MAXIMUM`'s checks only where they pay off. Lower
`escalate_at` to check more answers.

### Options and customising a level

```python
Shield(Protection.MAXIMUM, sources=docs, k=6, threshold=0.6, llm=my_llm)
Shield(Protection.ADAPTIVE, sources=docs, escalate_at=0.5)
Shield(Protection.MAXIMUM)             # no sources: checks the context your own RAG node returns
```

| option | default | meaning |
|---|---|---|
| `sources` | none | documents to search: `{id: text}` or a list of texts |
| `retriever` | none | instead of `sources`: a halshield `Retriever` or any LangChain retriever / vector store |
| `k` | 4 | chunks to retrieve |
| `llm` | `get_llm()` | the client every layer uses |
| `threshold` | 0.7 | `MAXIMUM` and `ADAPTIVE`: the `Abstain` threshold. Lower answers more questions but lets more hallucinations through (at 0.5 about twice as many on the bench) |
| `escalate_at` | 1.0 | `ADAPTIVE` only: the risk score from which an answer is checked |

To change a level, take its layers and edit the list:

```python
from halshield import Abstain

layers = Protection.MEDIUM.layers(docs)               # [SelfConsistency, RAGGrounding]
shield = Shield([*layers, Abstain(threshold=0.6)])
```

### Measured on the bench

28 hard questions, 3 runs each, `gpt-4o-mini` writer, `gpt-4o` judge (run-to-run spread about ±3 to 4.5 points):

| | no protection | `MINIMAL` | `MEDIUM` | `MAXIMUM` |
|---|---|---|---|---|
| correct and clean answers | 48% | 57% | 60% | 60% |
| answers with a hallucination | 32% | 26% | 23% | 8% |
| declined to answer | 21% | 17% | 11% | 27% |
| seconds per question | 1.4 | 1.6 | 4.8 | 9.8 |
| tokens per question | 325 | 735 | 2,604 | 3,816 |

## Protecting an existing node: `guard()`

When the node is already written and you do not want to touch it, wrap it with `guard`. It needs no cooperation from the node.

### Quick start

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

### `guard()` options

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

### Effort levels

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
