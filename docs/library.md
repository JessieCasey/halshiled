# halshield

Your multi-agent LangGraph app answers from documents and sometimes makes things up. Add one line per agent:

```python
from halshield import guard

graph.add_node("researcher", guard(researcher, sources=docs, answer="notes"))
graph.add_node("analyst", guard(analyst, sources=docs, answer="analysis"))
graph.add_node("writer", guard(writer, sources=docs))  # checks state["answer"]
```

`guard` runs your node unchanged, checks the text it wrote under your own state key against your documents
(claims they do not support are removed, wrong figures and names corrected), and passes the checked text on.
Your nodes, prompts and state schema stay as they are.

It is built to be cheap and safe to leave on:

- **Code first, model second.** Every sentence is matched to its passages; numbers, names, look-alike products
  ("K3 Lite" given the "K3"'s figure), namesakes ("Kestrel" given "Kestrel Logistics GmbH"'s figure) and
  figures from announcements are checked in code. Only suspicious sentences go to the model, in one short call
  with just their passages. Typical cost: 0-1 small calls per agent.
- **The model judges, code edits.** The model returns verdicts, not text: unsupported sentences are removed, and a
  correction is applied only if the correct value is in your documents. Everything else stays byte for byte.
- **Never breaks your graph.** API errors or garbled replies leave the text unchanged (reported in `flags`).
- `effort="cheap"` (no LLM calls at all), `"balanced"` (default) or `"thorough"`; `mode="flag"` to only report;
  async nodes work too.
- **Optional local checker, free after download.** `guard(..., checker="minicheck")` scores suspicious sentences
  with MiniCheck-Flan-T5-Large (770M, GPT-4-level grounding accuracy on LLM-AggreFact; Tang et al., EMNLP 2024)
  on your machine first; only what it rejects or is unsure about reaches the LLM. `checker="hhem"` uses Vectara's
  HHEM-2.1-Open (110M), `"auto"` whichever is installed. With `effort="cheap"` the whole check is local.

```bash
pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"   # or: pip install -e "./halshield[local]" for HHEM
``` A complete before/after app is in
[test_workflow/workflow.py](../test_workflow/workflow.py) and its measured effect in [docs/experiments.md](experiments.md)
(experiment E0).

## Project layout

| path | content |
|---|---|
| `src/halshield/` | the library |
| `test_workflow/workflow.py` | a multi-agent RAG app on LangGraph (retrieve → researcher → analyst → writer), runnable without and with the library: the only difference is the `guard(...)` lines |
| `test_workflow/server.py` + `test_workflow/web/` | the web UI (React) and its API server: the app without and with halshield side by side, animated diagrams of how it works, and the experiment results (see [Web UI](#web-ui)) |
| `test_workflow/ui.py` | the earlier Streamlit version of the side-by-side demo: the workflow without the library in the left column, with it in the right, every agent's output, what the library changed, and the quality of both answers |
| `test_workflow/` (rest) | benches, evaluation, experiments and analysis (see [docs/experiments.md](experiments.md)) |
| `tests/` | offline tests (no API key) |

### Web UI

```bash
pip install -r requirements.txt
python test_workflow/server.py        # API on http://localhost:8000/api
cd test_workflow/web && npm ci && npm run dev   # UI on http://localhost:5173
```

Three tabs: **Асистент** asks the same question to the app without and with halshield and shows every agent's
step, what the library changed (as a diff) and the graded answers; **Як це працює** shows the agent graph, the
ClaimCheck funnel and PremiseCheck as animated diagrams; **Результати** summarises C1/C2/C3 from
`results/thesis/*.jsonl` (confidence intervals, paired tests, the fault cascade, examples). Modes: *saved*
(replays C1 answers, free, offline), *demo* (simulated LLM, no key, meaningless answers) and *live* (OpenAI
API, only when `OPENAI_API_KEY` is set). Results are read from `$HALSHIELD_RESULTS_DIR`, else
`<repo>/results/thesis` (outside the library folder; `$HALSHIELD_RESULTS` moves the whole results root). The UI is a separate Vite app (Node 18+),
run next to the API server (see [test_workflow/web/README.md](../test_workflow/web/README.md)).

The earlier Streamlit demo still works: `pip install streamlit`, then `streamlit run test_workflow/ui.py`.

For nodes you write for halshield (they read `instructions` and return citations and a confidence), `Shield`
gives deeper protection: retrieval with enforced citations, self-consistency, Chain-of-Verification, a critic
and abstention, as ready-made levels:

```python
shield = Shield(Protection.MEDIUM, sources=docs)
graph.add_node("writer", shield.wrap(writer))
```

## Install

```bash
pip install -e ./halshield        # core: numpy, openai, python-dotenv
pip install -e "./halshield[langchain]"  # reuse LangChain retrievers / vector stores
pip install -r requirements.txt   # langgraph, pandas, FastAPI, pytest... to run test_workflow/ and tests/
```

Put `OPENAI_API_KEY` in the environment or in `.env` (see `.env.example`). The default model is `gpt-4o-mini`.

## Example

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from halshield import Protection, Shield, get_llm

docs = {
    "k2": "The Kestrel K2 flies for up to 38 minutes on a single charge.",
    "k3": "The Kestrel K3, released in 2021, flies for 52 minutes per charge.",
}
llm = get_llm()


class QAState(TypedDict, total=False):
    question: str
    context: list[str]
    answer: str
    sources: list[str]
    confidence: float


def writer(state: dict) -> dict:
    """Your node: answer from `context`, honour `instructions` and `temperature` set by the layers."""
    rules = "\n".join(f"- {rule}" for rule in state.get("instructions", []))
    reply = llm.json(
        "Context:\n" + "\n".join(state.get("context", [])) + f"\n\nQuestion: {state['question']}\n{rules}\n"
        'Return JSON {"answer": str, "sources": [ids], "confidence": number 0-1}.',
        "writer",
        temperature=state.get("temperature", 0.0),
    )
    return {
        "answer": reply.get("answer", ""),
        "sources": reply.get("sources", []),
        "confidence": float(reply.get("confidence") or 0.0),
    }


shield = Shield(Protection.MEDIUM, sources=docs)

graph = StateGraph(QAState)
graph.add_node("writer", shield.wrap(writer))
graph.add_edge(START, "writer")
graph.add_edge("writer", END)
app = graph.compile()

print(app.invoke({"question": "How long does the K3 fly?"})["answer"])  # "The K3 flies for 52 minutes [k3]."
print(llm.usage.totals())  # tokens and calls, per layer in .tokens / .calls
```

A complete graph (retriever node → shielded writer) is in [test_workflow/demo.py](../test_workflow/demo.py).

## Protection levels

`Protection` is an enum. Give a level to `Shield` and it builds and connects that level's layers for you:

```python
from halshield import Protection, Shield

Shield(Protection.MINIMAL, sources=docs)  # cheapest
Shield(Protection.MEDIUM, sources=docs)  # best accuracy for the cost
Shield(Protection.MAXIMUM, sources=docs)  # fewest hallucinations
Shield(Protection.ADAPTIVE, sources=docs)  # MAXIMUM's checks, only for answers that look risky
Shield("medium", sources=docs)  # the level's name works too
Shield(Protection.MAXIMUM)  # no sources: checks your node's own RAG
```

| level | layers (closest to the node first) | LLM calls per question |
|---|---|---|
| `MINIMAL` | `RAGGrounding(k=4)` | 1 |
| `MEDIUM` | `SelfConsistency`, `RAGGrounding(k=4, rewrite_queries=3)` | 3 when the first two samples agree, else 5 |
| `MAXIMUM` | `MEDIUM` + `CoVe`, `Critic`, `Abstain(0.7)` | about 7 to 9 |
| `ADAPTIVE` | `RAGGrounding(k=4, rewrite_queries=3)`, then `Escalate([CalcCheck, CoVe, Critic, Abstain(0.7)])` | 2 for low-risk answers, up to about 7 for risky ones |

Options, passed after the level:

| option | default | meaning |
|---|---|---|
| `sources` | none | documents to search: `{id: text}` or a list of texts |
| `retriever` | none | instead of `sources`: a halshield `Retriever` or any LangChain retriever / vector store |
| `k` | 4 | chunks to retrieve |
| `llm` | `get_llm()` | the client every layer uses |
| `escalate_at` | 1.0 | `ADAPTIVE` only: the risk score from which an answer goes to the checks. Lower checks more answers |
| `threshold` | 0.7 | `MAXIMUM` and `ADAPTIVE`: the Abstain threshold. Lower answers more questions but lets more hallucinations through: at 0.5 the bench had about twice as many |

With neither `sources` nor `retriever`, nothing is retrieved: the level checks the context your node reports
(see [Wrap a node that already does RAG](#wrap-a-node-that-already-does-rag)).

To change a level, take its layers as a list and edit it:

```python
from halshield import Abstain

layers = Protection.MEDIUM.layers(docs)  # [SelfConsistency, RAGGrounding]
shield = Shield([*layers, Abstain(threshold=0.6)])
```

Measured on the bench (28 hard questions × 3 runs, `gpt-4o-mini` writer, `gpt-4o` judge):

| | no protection | `MINIMAL` | `MEDIUM` | `MAXIMUM` |
|---|---|---|---|---|
| correct and clean answers | 48% | 57% (+10) | 60% (+12) | 60% (+12) |
| answers with a hallucination | 32% | 26% (−6) | 23% (−10) | 8% (−24) |
| declined to answer | 21% | 17% | 11% | 27% |
| seconds per question | 1.4 | 1.6 (×1.1) | 4.8 (×3.5) | 9.8 (×7.1) |
| tokens per question | 325 | 735 (×2.3) | 2,604 (×8.0) | 3,816 (×11.7) |

Tokens per question by layer:

| | writer | retrieval | query rewriting | sample pick | CoVe | critic |
|---|---|---|---|---|---|---|
| `MINIMAL` | 718 | 17 | | | | |
| `MEDIUM` | 2,052 | 65 | 340 | 148 | | |
| `MAXIMUM` | 1,997 | 66 | 341 | 132 | 911 | 371 |

The run-to-run spread is about ±3 to 4.5 points. `MAXIMUM` is the level to pick when a wrong answer costs more
than no answer: it hallucinates a quarter as often as no protection but declines more questions. Re-measure
with `test_workflow/run_eval.py --levels` after you change a layer (see [Evaluate](#evaluate)).

## Your own layers

Pass a list instead of a level. Layers run in list order: `layers[0]` is closest to your node, the last layer
has the final say. Any subset works.

```python
from halshield import Abstain, CoVe, Critic, RAGGrounding, SelfConsistency, Shield

shield = Shield(
    [
        SelfConsistency(n=3),  # inside RAGGrounding: retrieval runs once, every sample sees the same context
        RAGGrounding(sources=docs, require_citations=True),
        CoVe(),
        Critic(model="gpt-4o-mini"),
        Abstain(threshold=0.7),
    ]
)
```

## Supported methods

| layer | method | extra LLM calls |
|---|---|---|
| `RAGGrounding(sources=None, retriever=None, require_citations=True, k=3, rewrite_queries=0, check_subjects=True)` | Retrieval-augmented grounding: finds the top-k chunks (embeddings + keyword overlap), injects them as `[id] text`, requires inline citations and drops uncited claims. With `check_subjects` it also drops claims about a model variant ("K3 Lite") whose cited chunks only describe the base model ("K3"). With `rewrite_queries=n` it also searches for n LLM-rewritten queries phrased like the documents ("CTO" for "head of technology", one query per step of a multi-part question) plus one hypothetical document-style answer sentence (HyDE), and merges the results with reciprocal rank fusion | 0, or 1 with rewriting (+ embeddings) |
| `SelfConsistency(n=3, temperature=0.8, early_stop=True)` | Self-consistency: samples n answers in parallel and keeps the one most consistent with the others; confidence is capped by agreement. With `early_stop`, if the first two samples state the same numbers from the same chunks, the rest is skipped | 1 run, or n − 1 runs + 1 |
| `CoVe(max_questions=3)` | Chain-of-Verification: one check question per claim, all answered in one call from the context only (never seeing the draft); refuted claims are removed | 3 |
| `Critic(model=None)` | LLM critic: a reviewer model (can differ from the writer) removes claims the context does not support | 1 |
| `Abstain(threshold=0.7)` | Abstention: replaces the answer with `"Not enough information to answer."` when confidence is low or no sourced answer is left | 0 |
| `CalcCheck(fix=True)` | Program-aided check of computed values: numbers the answer states but the context does not (sums, products, conversions) are recomputed from an arithmetic expression the model writes from the context alone, evaluated by a safe AST evaluator (never `eval`). A value that disagrees is replaced (or its sentence dropped with `fix=False`) | 0 if nothing is computed, else 1 |
| `Escalate(layers, threshold=1.0, scorer=RiskScorer())` | Risk-based routing: scores the answer with LLM-free signals (low confidence, sentences dropped by grounding, computed values, aggregate or premise-laden question, several sources, partial answer, abstention) and runs `layers` only when the score reaches `threshold`. The layers start from the answer already written, so no second writer call | 0, or the layers' calls |
| `ClaimCheck(sources=None, retriever=None, effort="balanced", mode="fix", k=3)` | `guard`'s default check: sentence-level verification against primary documents, deterministic gate first (numbers, names, look-alikes, namesakes, outdated figures, word overlap), the model only for suspects, edits applied by code | 0 or 1 (+ embeddings) |
| `SourceVerifier(sources=None, retriever=None, k=5)` | Hand-off check for multi-agent graphs: verifies an agent's output against primary documents it retrieves itself, never against the agent's own context, so an upstream agent's error "cited" as a note is not laundered downstream | 1 (+ embeddings) |

CoVe and Critic check the answer only against the chunks it cites (all chunks if it cites none): a claim must
hold in its own source, and their prompts are several times shorter. Set `cited_context_only = False` on
the layer to check against the whole context. Citations they drop from sentences they keep word for word
are put back, and a citation such as `[doc06]` that clearly means the context's `[d06]` is corrected.

### Multi-agent graphs

Wrap each agent that states facts; an agent whose context is other agents' messages needs a check against the
documents, not only against those messages:

```python
from halshield import Protection, RAGGrounding, Shield, SourceVerifier

graph.add_node("researcher", Shield([RAGGrounding(docs), SourceVerifier(docs)]).wrap(researcher))
graph.add_node("analyst", Shield([SourceVerifier(docs)]).wrap(analyst))  # its context: the researchers' notes
graph.add_node("writer", Shield(Protection.MINIMAL, sources=docs).wrap(writer))
```

`test_workflow/multiagent/` has a complete planner → researchers → analyst → writer graph, controlled fault
injection between agents and the placement strategies compared in the evaluation.

### Disk cache

`CachedLLM(llm, "cache.sqlite")` caches temperature-0 completions (sampled calls always go through). The
evaluation uses it for the judge, so re-running or re-grading identical answers costs nothing.

### Use your own retriever

Pass any LangChain retriever, vector store or Runnable that returns `Document`s. You don't need to maintain a
vector DB:

```python
RAGGrounding(retriever=chroma_store.as_retriever(search_kwargs={"k": 4}))
```

### Wrap a node that already does RAG

Your RAG node can still hallucinate. Wrap it as it is: `RAGGrounding()` with no `sources` or `retriever`
retrieves nothing and only enforces citations against the chunks your node used.

```python
def my_rag_node(state: dict) -> dict:
    documents = retriever.invoke(state["question"])  # your existing retrieval
    reply = my_chain.invoke(
        {"question": state["question"], "documents": documents, "rules": state.get("instructions", [])}
    )  # show the layers' rules to the model
    return {
        "answer": reply.answer,
        "sources": reply.sources,
        "confidence": reply.confidence,
        "context": documents,
    }  # what the answer was written from: "[id] text" strings or Documents


shield = Shield(Protection.MAXIMUM)  # or Shield([RAGGrounding(), CoVe(), Critic(), Abstain(threshold=0.7)])
graph.add_node("rag", shield.wrap(my_rag_node))
```

- **`context`:** return the chunks the answer was written from. CoVe and Critic check claims against them too.
- **Documents:** they get ids from `metadata["id"]`, else `"<file name>#p<page>"`.
- **Citations:** your prompt should show the chunks with those ids and include `state["instructions"]`, which
  holds the rule to cite them inline. Sentences that cite none of the chunks are dropped.
- **No `context` returned:** the answer is not filtered, and a flag says so.

### Node contract

- **in:** `question`, `context` (`"[id] text"` entries), plus `instructions` and `temperature` set by the layers
- **out:** `answer`, `sources`, `confidence`, optional `flags` (what each layer changed; declare it in
  your state schema to keep it)

### Errors

Errors raised at run time derive from `HalshieldError`: `InvalidStateError` (no question) and `LLMRequestError`
(the API failed). Bad constructor arguments raise `ValueError` / `TypeError`.

### Extending

Subclass an interface from `halshield.interfaces`:

| interface | implement | for |
|---|---|---|
| `Layer` | `run(state, node)` | a new layer |
| `RevisionLayer` | `revise(question, answer, context)` | a layer that rewrites the answer |
| `Retriever` | `retrieve(question)` | another search backend |
| `LLMClient` | `chat`, `embed`, `with_model` | another model provider (`set_llm(...)`) |

## Evaluate

```bash
pytest                                                        # offline, no API key
HALSHIELD_JUDGE_MODEL=gpt-4o python test_workflow/run_eval.py      # 28 hard cases x 10 configs
HALSHIELD_JUDGE_MODEL=gpt-4o python test_workflow/run_eval.py --levels --repeats 3  # no protection vs the 3 levels
python test_workflow/run_eval.py --configs baseline,maximum --repeats 3 --limit 5
python test_workflow/run_eval.py --out results/after.jsonl --compare results/before.jsonl  # what a fix changed
python test_workflow/show_results.py results/levels.jsonl          # print a saved run again, tokens by layer
```

28 hard cases about a fictional company. Each answer is graded by an LLM judge, a fact rubric and regex
checks for known traps. See [docs/evaluation.md](evaluation.md) for the bench, the scoring, how to
read the report and how to add cases.

The full experiment protocol (92-case bench, multi-agent placements with fault injection, HotpotQA, a second
model, statistics with confidence intervals and judge validation) is in
[docs/experiments.md](experiments.md):

```bash
python test_workflow/run_experiments.py --estimate        # cost of each run (each capped at 2 USD), nothing runs
python test_workflow/run_experiments.py --dry-run          # rehearse everything offline with a simulated LLM
python test_workflow/run_experiments.py --only E1 --limit 10   # a cheap pilot (about 0.15 USD)
python test_workflow/analyze.py results/thesis/e1_single.jsonl --adaptive minimal:maximum
```
