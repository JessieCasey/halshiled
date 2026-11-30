"""LangChainRetriever: reuse LangChain retrievers and vector stores without owning any infrastructure."""

from __future__ import annotations

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore

from halshield import LangChainRetriever, RAGGrounding
from halshield.retrieval import default_chunk_id

from fakes import RecordingNode


class FixedRetriever(BaseRetriever):
    """A LangChain retriever that always returns the same documents."""

    documents: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.documents


@pytest.mark.parametrize(
    ("document", "expected_id"),
    [
        (Document("t", metadata={"id": "kb-7", "source": "x.pdf"}), "kb-7"),
        (Document("t", metadata={"source": "/data/specs/K3 sheet.pdf", "page": 2}), "K3 sheet.pdf#p2"),
        (Document("t", metadata={"source": "https://kb.example.com/atlas"}), "atlas"),
        (Document("t", id="store-uuid"), "store-uuid"),
        (Document("same text"), default_chunk_id(Document("same text"))),  # stable content hash
    ],
    ids=["metadata-id", "source-and-page", "url-source", "store-id", "hash-fallback"],
)
def test_default_chunk_id(document, expected_id):
    assert default_chunk_id(document) == expected_id


def test_ids_are_citation_safe_and_unique():
    documents = [
        Document("First page.", metadata={"source": "K3 sheet.pdf", "page": 1}),
        Document("Same page again.", metadata={"source": "K3 sheet.pdf", "page": 1}),
        Document("Commas, brackets.", metadata={"id": "a,b [x]"}),
        Document("   "),  # empty chunks are skipped
    ]
    chunks = LangChainRetriever(FixedRetriever(documents=documents)).retrieve("q")
    assert chunks == [
        "[K3_sheet.pdf#p1] First page.",
        "[K3_sheet.pdf#p1~2] Same page again.",
        "[a_b_x] Commas, brackets.",
    ]


def test_vector_store_is_searched_through_langchain():
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    store.add_documents([Document(f"chunk {n}", metadata={"id": f"c{n}"}) for n in range(5)])
    chunks = LangChainRetriever(store, k=2).retrieve("chunk 3")
    assert len(chunks) == 2 and all(chunk.startswith("[c") for chunk in chunks)


def test_grounding_accepts_langchain_objects_directly():
    retriever = FixedRetriever(documents=[Document("The K2 flies 38 minutes.", metadata={"source": "k2.md"})])
    grounding = RAGGrounding(retriever=retriever)  # wrapped automatically
    node = RecordingNode(answer="It flies 38 minutes [k2.md]. It is popular.", sources=[], confidence=0.9)
    output = grounding.run({"question": "How long does the K2 fly?"}, node)
    assert node.calls[0]["context"] == ["[k2.md] The K2 flies 38 minutes."]
    assert output["answer"] == "It flies 38 minutes [k2.md]." and output["sources"] == ["k2.md"]


def test_any_runnable_returning_documents_works():
    chain = RunnableLambda(lambda question: [Document(f"About {question}.", metadata={"id": "r1"})])
    assert LangChainRetriever(chain).retrieve("drones") == ["[r1] About drones."]


@pytest.mark.parametrize(
    ("source", "error"),
    [("not a retriever", TypeError), (RunnableLambda(lambda question: "text"), TypeError)],
    ids=["not-runnable", "returns-non-list"],
)
def test_rejects_unusable_sources(source, error):
    with pytest.raises(error):
        LangChainRetriever(source).retrieve("q")


TEXTS = {
    "k2": "The K2 drone flies for up to 38 minutes on a single charge.",
    "k3": "The K3 drone adds a lidar sensor for obstacle avoidance.",
    "co": "Kestrel Robotics was founded in 2014 in Tallinn.",
}


def _documents() -> list[Document]:
    return [Document(text, id=doc_id, metadata={"id": doc_id}) for doc_id, text in TEXTS.items()]


def _check(answer: str, **source) -> tuple[str, list[str]]:
    from fakes import FakeLLM

    from halshield import guard

    notes: list[str] = []
    node = guard(
        lambda state: {"answer": answer},
        effort="cheap",
        llm=FakeLLM(),
        on_error="raise",
        on_check=lambda before, after, found: notes.extend(found),
        **source,
    )
    return node({"question": "q"})["answer"], notes


def test_guard_takes_langchain_documents_as_sources():
    answer, _ = _check("The K3 drone adds a lidar sensor for obstacle avoidance.", sources=_documents())
    assert answer == "The K3 drone adds a lidar sensor for obstacle avoidance."
    answer, notes = _check("The Falcon X9 drone adds a thermal camera.", sources=_documents())
    assert answer == "Not enough information to answer." and "X9" in notes[0]


@pytest.mark.parametrize("as_store", [False, True], ids=["retriever", "vector-store"])
def test_guard_takes_a_langchain_retriever_or_vector_store(as_store):
    store = InMemoryVectorStore.from_documents(_documents(), DeterministicFakeEmbedding(size=32))
    retriever = store if as_store else store.as_retriever(search_kwargs={"k": 3})
    for correct in ("The K3 drone adds a lidar sensor for obstacle avoidance.", TEXTS["co"]):
        assert _check(correct, retriever=retriever) == (correct, [])  # nothing removed or reported
    answer, notes = _check("The K2 flies for up to 52 minutes on a single charge.", retriever=retriever)
    assert answer.startswith("The K2 flies") and "52" in notes[0]  # reported, as with sources
    answer, notes = _check("The Falcon X9 drone adds a thermal camera.", retriever=retriever)
    assert answer.startswith("The Falcon") and "X9" in notes[0]  # not provable from the passages: reported only
