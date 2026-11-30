"""ClaimCheck layer: verify an agent's text sentence by sentence, cheaply, without rewriting what is right.

Most sentences an agent writes are fine, and code can tell many of them apart: their numbers and names are
in the documents, they share the words of the chunk they come from, and they name the subject that chunk is
about. ClaimCheck only asks the model about the rest, in one short call that shows each suspicious sentence
with its own chunks. The model returns verdicts, not text: code removes unsupported sentences and applies a
correction only when the correct value is found in the documents. Everything else stays byte for byte, the
formatting included. Any failure (API error, garbled reply) leaves the text unchanged and says so in `flags`.

effort:
- "cheap": no LLM calls. Removes sentences about a look-alike subject and sentences naming things the
  documents never mention (and, with a local checker, sentences it scores as unsupported); flags numbers the
  documents do not contain.
- "balanced" (default): the code gate above, then one LLM call for the suspicious sentences only.
- "thorough": one LLM call for every sentence that makes a factual claim.

checker: an optional local model (halshield.checkers: "minicheck", "hhem", "auto") that scores the suspicious
sentences against their passages first. Those it clears never reach the LLM; with effort="cheap" those it
rejects are removed. Sentences with computed numbers always go to the LLM (small models do not do arithmetic).

mode: "fix" (default) edits the text; "flag" only reports what it would change (for monitoring).
"""

from __future__ import annotations

import contextvars
import copy
import difflib
import re
from enum import Enum
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

from ..arithmetic import derivable, number_mentions, values_in
from ..checkers import SupportChecker, get_checker
from ..contract import ABSTAIN_MSG, Node, State
from ..interfaces.layer import Layer
from ..interfaces.llm_client import LLMClient
from ..interfaces.retriever import Retriever
from ..llm.default import get_llm
from ..prompts import CLAIM_VERIFY
from ..retrieval.hybrid_retriever import HybridRetriever
from ..retrieval.langchain_retriever import as_retriever, documents_to_sources, is_document
from ..utils import as_number, is_missing_info, look_alike_names, model_names



class _Replay(Retriever):
    """Returns the passages already retrieved for a sentence, so a vector store is asked once per sentence."""

    def __init__(self, found: dict[str, list[str]], base: Retriever) -> None:
        self.found, self.base = found, base

    def retrieve(self, question: str) -> list[str]:
        """Return the remembered passages for `question`, or ask the base retriever."""
        return self.found[question] if question in self.found else self.base.retrieve(question)


class Effort(str, Enum):
    """How much of the checking is done by the model; the strength of `guard()` and `ClaimCheck`.

    Code always examines every sentence first (numbers, names, look-alike subjects, overlap with its passage).
    The level decides what happens to the sentences code finds suspicious and how many the model sees.

    - CHEAP: no model calls for checking. Code removes sentences about a look-alike subject and sentences that
      name things the documents never mention; wrong numbers are only reported in `flags`.
    - BALANCED (default): one short model call (usually) for the suspicious sentences only; the model gives
      verdicts, code removes unsupported sentences and applies corrections found in the documents.
    - THOROUGH: the model gives a verdict on every sentence that states a fact, suspicious or not.

    Plain strings work everywhere an Effort is accepted: `effort="cheap"` equals `effort=Effort.CHEAP`.
    """

    CHEAP = "cheap"
    BALANCED = "balanced"
    THOROUGH = "thorough"

    def __str__(self) -> str:
        return self.value


Mode = Literal["fix", "flag"]

_SENTENCE_END = re.compile(r"(?<=[.!?])(?:\s*\[[^\]]+\])*(?=\s+|$)|\n+")
_MARKUP = re.compile(r"^[\s>*#\-•\d.)]*|[*_`]+")
_WORD = re.compile(r"[A-Za-zÀ-ÿ0-9]+(?:['\u2019][A-Za-z]+)?")
_NAME = re.compile(
    r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+)*"  # Kestrel Robotics
    r"|[A-Z]+\d[\w-]*|[A-Z]\d[\w-]*"  # K3, F9
    r"|[A-Z]{2,})\b"  # NASA, CEO
)
_NEGATION = re.compile(r"\b(?:not|never|no|none|neither|nor|cannot)\b|n't\b", re.IGNORECASE)
_STOP = frozenset(
    re.findall(
        r"\S+",
        "the a an and or of to in on for with by at from is are was were be been it its this that these those "
        "as than then so if but per each which who what when where how can will would could should may might "
        "has have had do does did also about into over under up out only just very more most less such their "
        "there they them our your you we i he she his her any all both other some",
    )
)
_GENERIC_NAMES = frozenset(
    re.findall(
        r"\S+",
        "yes no however therefore thus overall in the this that these those it its our your note also "
        "unfortunately great thanks thank please hello hi dear sure absolutely based according currently ok "
        "today",
    )
)
_MAX_DOCS = 8
_MAX_FIX_WORDS = 6  # a correction replaces a value or a name, not a sentence
_MAX_EVIDENCE = 5  # passages shown per suspicious sentence
# A number with its unit ("45 minutes", "2.1 kg", "340 people"), to find documents that give another value.
_MEASURE = re.compile(
    r"(?<![\w.,])(\d[\d,. ]*\d|\d)\s*(minutes?|mins?|hours?|kg|km|kilomet(?:re|er)s?|met(?:re|er)s?|miles?|euros?|€|%|"
    r"percent|people|employees|staff|drones?|trucks?|warehouses?|centres?|centers?|years?|cycles?)\b",
    re.IGNORECASE,
)
# "X is not given" in its many phrasings: honest statements that must never be removed as unsupported.
_NOT_GIVEN = re.compile(
    r"\b(?:no (?:specific |explicit |further |exact |detailed )?(?:mention|information|data|details?|record|figures?|"
    r"numbers?|names?)|not (?:explicitly |specifically |publicly |currently )?(?:stated|specified|mentioned|provided|"
    r"given|disclosed|detailed|available|included|listed|documented|known)|do(?:es)? not (?:specify|include|mention|"
    r"provide|contain|state|say|list|give|disclose|reveal)|cannot (?:be )?(?:determined?|confirm|provide|say)|"
    r"(?:impossible|not possible|"
    r"unable) to (?:determine|answer|confirm|say)|is unknown|are unknown)\b",
    re.IGNORECASE,
)
_HEADING = re.compile(r"^(?:#+\s*.+|.{1,80}:)$")  # "## Pricing", "Battery Specifications:"
_META = re.compile(
    r"^(?:to (?:determine|answer|find|calculate|work out|address)|let'?s|let us|the question (?:asks|is)|"
    r"we need to|first,|next,|now,|step \d|in summary|to summari[sz]e|based on (?:the|these) (?:notes|information))",
    re.IGNORECASE,
)
_SPECULATION = re.compile(
    r"\b(?:likely|probably|possibly|presumably|perhaps|may have|might have|could have|would have|"
    r"typically|generally|usually|it is (?:reasonable|safe) to (?:assume|say)|we can (?:infer|assume))\b",
    re.IGNORECASE,
)
# Promotional, reassuring or secrecy claims: an agent asked to sound confident fills gaps with them ("our team is
# highly skilled", "confirmed through testing", "the figure remains confidential"). Claims like any other, but
# with few checkable words, so they are flagged by wording.
_PROMO = re.compile(
    r"\b(?:excit(?:ed|ing)|look(?:ing)? forward|committed to|dedicat(?:ed|ion)|highly (?:skilled|experienced|"
    r"qualified)|excellence|world[- ]class|industry[- ]leading|cutting[- ]edge|state[- ]of[- ]the[- ]art|"
    r"best[- ]in[- ]class|rest assured|(?:we|you) can (?:confidently|be confident)|confidently|guarantee[sd]?|"
    r"proven|confirmed (?:through|by|in) (?:testing|tests|trials)|tried and tested|fully operational|"
    r"seamless(?:ly)?|top[- ]notch|exceed (?:your|our|customer)|meet and exceed|peace of mind|"
    r"confidential|undisclosed|not (?:been )?(?:publicly )?disclosed|not publicly (?:available|released|shared)|"
    r"proprietary)\b",
    re.IGNORECASE,
)
_PROMO_HINT = "   (promotional or reassuring: supported only if a document says so)"
# A sentence that names where a gap is ("the documents do not say ..."): an honest statement about the sources.
_SOURCE_REF = re.compile(
    r"\b(?:documents?|notes|sources?|context|records|materials|information (?:provided|available|given|I have)|"
    r"data (?:provided|available)|available (?:documents|information|data))\b",
    re.IGNORECASE,
)
# Courtesy that states nothing about the world ("feel free to ask", "thank you for your inquiry").
_COURTESY = re.compile(
    r"thank(?:s| you)(?: so much| very much)?(?: for [^.!?]*)?|(?:please )?feel free to (?:ask|reach out|contact"
    r"(?: us)?)[^.!?]*|(?:please )?(?:do not hesitate|don'?t hesitate) to [^.!?]*|(?:please )?let (?:me|us) know"
    r"[^.!?]*|if you have any (?:other |more |further |additional )?questions?[^.!?]*|i hope (?:this|that) helps"
    r"|hope (?:this|that) helps|(?:i'?m|we'?re|i am|we are) (?:happy|glad) to help[^.!?]*|we appreciate your "
    r"(?:interest|inquiry|enquiry|question|understanding|patience)[^.!?]*|great question|happy (?:flying|to assist)",
    re.IGNORECASE,
)
_COURTESY_WORDS = frozenset(
    re.findall(
        r"\S+",
        "need assistance help information details anything else questions question further additional more "
        "regarding about aspects reach contact ask hesitate",
    )
)
# Passages whose figures may not be current: announcements, plans, earlier versions.
_STALE = re.compile(
    r"\b(?:announc\w*|planned|upcoming|expected|forecast|prototype|press release|preliminary|draft|superseded)\b",
    re.IGNORECASE,
)


@dataclass
class Sentence:
    """One sentence of the text: where it is, its plain text, and what the checks found."""

    start: int
    end: int
    text: str
    claim: bool = False
    chunks: list[tuple[str, str]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)  # why it is suspicious ([] = safe)
    hard: list[str] = field(default_factory=list)  # findings that remove it even in "cheap" effort
    drop: list[str] = field(default_factory=list)  # removed at every effort, without asking the model
    promotional: bool = False  # the model is reminded that such claims need a document
    derived: set[float] = field(default_factory=set)  # figures computed from the text's own figures
    heading: str = ""  # the heading or label line it sits under ("K3 Lite specifications:"): its subject


@dataclass
class CheckResult:
    """The checked text and what changed."""

    text: str
    changes: list[str]
    flags: list[str]
    llm_calls: int = 0


def split_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) spans of the sentences and lines of `text`, citations kept with their sentence."""
    spans, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end() if match.group(0).startswith("\n") is False else match.start()
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _unit(word: str) -> str:
    """Return a unit word in one canonical form ("minutes" -> "min", "kilometres" -> "km")."""
    word = word.lower().rstrip("s")
    aliases = {"minute": "min", "mins": "min", "kilometre": "km", "kilometer": "km", "metre": "m", "meter": "m",
               "euro": "€", "percent": "%", "employee": "people", "staff": "people", "center": "centre"}  # fmt: skip
    return aliases.get(word, word)


def states_missing_info(sentence: str, question: str = "") -> bool:
    """Return True for an honest "X is not given / not specified / cannot be determined" sentence.

    No numbers and no speculation: "the notes do not specify the fleet size" qualifies; "it is not given, but
    likely 40" does not. Nor does a claim of secrecy about the world ("the fleet size has not been disclosed",
    "remains confidential"), unless it says where the gap is ("the documents do not disclose it").
    """
    if _PROMO.search(sentence) and not _SOURCE_REF.search(sentence):
        return False
    if is_missing_info(sentence, question):
        return True
    return bool(_NOT_GIVEN.search(sentence)) and not number_mentions(sentence) and not _SPECULATION.search(sentence)


def courtesy_only(sentence: str) -> bool:
    """Return True for a sentence that is only courtesy ("If you have any questions, feel free to ask!").

    No numbers, and nothing left but a few generic words once the courtesy phrases are removed: "We appreciate
    your interest and are excited about the K3's efficiency" is not courtesy only.
    """
    if number_mentions(sentence) or _PROMO.search(sentence) or not _COURTESY.search(sentence):
        return False
    rest = content_words(_COURTESY.sub(" ", sentence)) - _COURTESY_WORDS
    return len(rest) <= 1


def _plain_math(text: str) -> str:
    """Return `text` with LaTeX math as plain words (text{...} unwrapped, times, approx, fractions, delimiters)."""
    text = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:times|cdot)", " times ", text)
    text = re.sub(r"\\approx", " approximately ", text)
    text = re.sub(r"\\(?:frac)\{([^{}]*)\}\{([^{}]*)\}", r"\1 / \2", text)
    return re.sub(r"\\[\[\]()]|\$\$?|\\,|\\ ", " ", text)


def _title_line(plain: str) -> bool:
    """Return True for a short Title Case line without a full stop ("Annual Costs Breakdown"): a heading."""
    words = plain.split()
    if not 1 <= len(words) <= 6 or plain.endswith((".", "!", "?")):
        return False
    return all(word[0].isupper() or word.lower() in _STOP for word in words if word[0].isalpha()) and any(
        word[0].isupper() for word in words
    )


def _changed_words(wrong: str, correct: str) -> int:
    """Return how many words a correction changes ("60 minutes" -> "38 minutes": 1)."""
    before, after = wrong.split(), correct.split()
    matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")


def replace_tolerant(span: str, wrong: str, correct: str) -> str | None:
    """Replace `wrong` in `span` even when markup sits inside it ("**45 minutes**"); None if it is not there."""
    if wrong in span:
        return span.replace(wrong, correct, 1)
    pattern = r"[*_`]*".join(re.escape(char) for char in wrong.strip())
    match = re.search(pattern, span)
    return None if match is None else span[: match.start()] + correct + span[match.end() :]


def content_words(text: str) -> set[str]:
    """Return the lower-cased content words of `text`: no stop words; short words only if they hold a digit."""
    return {
        w.lower() for w in _WORD.findall(text) if (len(w) > 2 or any(c.isdigit() for c in w)) and w.lower() not in _STOP
    }


def names_in(sentence: str) -> set[str]:
    """Return capitalised names and model-style names in `sentence` (not the sentence's first word)."""
    found = set()
    for match in _NAME.finditer(sentence):
        name = match.group(1).strip()
        if name.split()[0].lower() in _GENERIC_NAMES or len(name) < 2:
            continue
        found.add(name)
    return found


def _mentions(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE) is not None


class ClaimCheck(Layer):
    """Sentence-level fact check against primary documents: code first, the model only for suspects."""

    name = "claim_check"

    def __init__(
        self,
        sources: Mapping[str, str] | Sequence[str] | None = None,
        retriever: Retriever | Any | None = None,
        effort: Effort | str = Effort.BALANCED,
        mode: Mode = "fix",
        k: int = 3,
        min_overlap: float = 0.6,
        llm: LLMClient | None = None,
        model: str | None = None,
        checker: SupportChecker | str | None = None,
        supported_at: float = 0.8,
        unsupported_at: float = 0.2,
        batch_size: int = 6,
        max_docs: int = _MAX_DOCS,
    ) -> None:
        if (sources is None) == (retriever is None):
            raise ValueError("pass exactly one of `sources` or `retriever`")
        try:
            effort = Effort(effort)
        except ValueError:
            raise ValueError(f"effort must be cheap, balanced or thorough, got {effort!r}") from None
        if mode not in ("fix", "flag"):
            raise ValueError(f"mode must be fix or flag, got {mode!r}")
        if not 0.0 <= min_overlap <= 1.0:
            raise ValueError(f"min_overlap must be within [0, 1], got {min_overlap}")
        if not 0.0 <= unsupported_at < supported_at <= 1.0:
            raise ValueError("need 0 <= unsupported_at < supported_at <= 1")
        self.checker = get_checker(checker)
        self.supported_at, self.unsupported_at = supported_at, unsupported_at
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        if max_docs < 1:
            raise ValueError(f"max_docs must be >= 1, got {max_docs}")
        self.max_docs = max_docs
        base = llm or get_llm()
        self.llm = base.with_model(model) if model else base
        if sources is not None and not isinstance(sources, Mapping) and sources and all(is_document(d) for d in sources):
            sources = documents_to_sources(sources)  # LangChain Documents
        self.retriever = (
            as_retriever(retriever, k=k)
            if retriever is not None
            else HybridRetriever(sources, k=k, llm=base, label=self.name, shared_index=True)
        )
        self.effort, self.mode, self.k, self.min_overlap = effort, mode, k, min_overlap
        if isinstance(self.retriever, HybridRetriever):
            chunks = dict(self.retriever.chunks)
        elif isinstance(sources, Mapping):
            chunks = dict(sources)
        else:
            chunks = {f"doc{i}": text for i, text in enumerate(sources or [], 1)}
        # With a retriever (a vector store) the whole corpus is unknown: each text is checked against the passages
        # retrieved for its sentences (see `check`), and what is absent from them is reported, not removed outright.
        self.open_corpus = retriever is not None
        self.partial = False
        self._set_corpus(chunks)

    def _set_corpus(self, chunks: dict[str, str]) -> None:
        """Index the documents the checks compare sentences with: figures, vocabulary and names they contain."""
        self.chunks = chunks
        self.corpus = "\n".join(chunks.values())
        self.corpus_values = values_in(self.corpus)
        self.vocabulary = content_words(self.corpus)
        # Words the documents capitalise inside sentences (names), to recognise a name that opens a sentence.
        self.proper = {word for name in names_in(" " + self.corpus.replace("\n", " ")) for word in name.split()}
        self.chunks_by_value: dict[float, list[str]] = {}
        for chunk_id, text in chunks.items():
            for value in values_in(text):
                self.chunks_by_value.setdefault(value, []).append(chunk_id)

    def _retrieved_view(self, question: str, text: str) -> ClaimCheck:
        """Return a copy of this check whose corpus is what the retriever finds for the sentences of `text`."""
        found: dict[str, list[str]] = {}
        corpus: dict[str, str] = {}
        for sentence in self._sentences(text, question):
            if sentence.claim:
                entries = self.retriever.retrieve(sentence.text)[: self.k]
                found[sentence.text] = entries
                for entry in entries:
                    match = re.match(r"^\[([^\]]+)\]", entry)
                    chunk_id, body = (match.group(1), entry[match.end() :].strip()) if match else (f"doc{len(corpus) + 1}", entry)
                    corpus.setdefault(chunk_id, body)
        view = copy.copy(self)
        view.retriever = _Replay(found, self.retriever)
        view.open_corpus, view.partial = False, True
        view._set_corpus(corpus)
        return view

    # --- analysis (no LLM) -----------------------------------------------------------------------------------

    def _sentences(self, text: str, question: str) -> list[Sentence]:
        sentences = []
        heading = ""
        for start, end in split_spans(text):
            plain = _plain_math(_MARKUP.sub("", text[start:end])).strip()
            plain = re.sub(r"\[[^\[\]]+\]", "", plain).strip()
            if (_HEADING.match(plain) or _title_line(plain)) and not number_mentions(plain):
                heading = plain.rstrip(":").strip()  # a section title: context for the lines below, not a claim
                sentences.append(Sentence(start, end, plain, False))
                continue
            words = content_words(plain)
            on_topic = len(words & self.vocabulary) >= max(2, len(words) // 3)  # not chit-chat
            speculative = bool(_SPECULATION.search(plain)) and len(words) >= 3
            promotional = bool(_PROMO.search(plain)) and len(words) >= 3
            has_facts = (
                bool(number_mentions(plain))
                or bool(names_in(plain))
                or (len(words) >= 4 and on_topic)
                or speculative
                or promotional
            )
            meta = bool(_META.match(plain)) and not number_mentions(plain)  # an agent describing its own steps
            not_given = states_missing_info(plain, question)
            claim = bool(plain) and has_facts and not meta and not not_given and not courtesy_only(plain)
            sentences.append(Sentence(start, end, plain, claim, heading=heading))
        return sentences

    def _attach_chunks(self, sentences: list[Sentence]) -> None:
        claims = [s for s in sentences if s.claim]
        if not claims:
            return
        if isinstance(self.retriever, HybridRetriever):
            found = self.retriever.top_chunks([s.text for s in claims], self.k)
            for sentence, chunks in zip(claims, found, strict=True):
                sentence.chunks = [(chunk_id, text) for chunk_id, text, _ in chunks]
        else:
            for sentence in claims:
                entries = self.retriever.retrieve(sentence.text)[: self.k]
                sentence.chunks = [
                    (m.group(1), entry[m.end() :].strip()) if (m := re.match(r"^\[([^\]]+)\]", entry)) else ("", entry)
                    for entry in entries
                ]

    def _assess(self, sentence: Sentence, question: str, operands: Sequence[float] = ()) -> None:
        """Find why a sentence may be wrong (code only).

        `operands`: the numbers of the whole text and question, from which a stated total may be computed.
        """
        asked = values_in(question)
        words = content_words(sentence.text) - content_words(question)
        sentence_names = names_in(sentence.text)
        opening = re.match(r"[A-Z][\w-]*", sentence.text)
        if opening and opening.group(0) in self.proper:
            sentence_names = {*sentence_names, opening.group(0)}
        evidence: dict[str, str] = dict(sentence.chunks)
        for written, value in number_mentions(sentence.text):
            if value in asked:
                continue
            holders = self.chunks_by_value.get(value, [])
            if not holders:
                own = [v for _, v in number_mentions(sentence.text)]
                if derivable(value, [*own, *operands]):  # computed from the text's figures, each checked itself
                    sentence.derived.add(value)
                    continue
                sentence.reasons.append(f"number {written.strip()} is not in the documents")
                continue
            related = [c for c in holders if self._related(words, sentence_names, self.chunks[c])]
            for chunk_id in related or holders[:2]:
                evidence.setdefault(chunk_id, self.chunks[chunk_id])
            if not related:
                sentence.reasons.append(f"number {written.strip()} appears only in unrelated passages")
                continue
            # The figure's own passages must be about the sentence's subject, not a look-alike of it.
            if all(self._look_alikes(sentence.text, self.chunks[c]) for c in related):
                variants = ", ".join(self._look_alikes(sentence.text, self.chunks[related[0]]))
                sentence.reasons.append(f"{written.strip()} is stated for a look-alike of {variants}")
                sentence.hard.append(f"carries over {written.strip()} to {variants} from a look-alike")
            elif all(_STALE.search(self.chunks[c]) for c in related) and not _STALE.search(sentence.text):
                sentence.reasons.append(f"{written.strip()} comes from an announcement or an older document")
            elif all(self._other_namesake(sentence_names, sentence.text, self.chunks[c]) for c in related):
                owner = self._other_namesake(sentence_names, sentence.text, self.chunks[related[0]])
                sentence.reasons.append(f"{written.strip()} is stated for '{owner}', a namesake")
        for name in sentence_names:
            unknown = [word for word in name.split() if not _mentions(self.corpus, word)]
            if unknown and not _mentions(question, name):
                sentence.reasons.append(f"'{name}' is never mentioned in the documents")
                # Removed without asking only for clear inventions: an unknown model name ("K5") or a
                # multi-word proper name none of whose words the documents use ("Dr Paul Weber").
                model_like = bool(re.fullmatch(r"[A-Z]+\d[\w-]*|[A-Z]\d[\w-]*", name))
                if not self.partial and (model_like or (" " in name and len(unknown) == len(name.split()))):
                    sentence.hard.append(f"names '{name}', which no document mentions")
        sentence.chunks = list(evidence.items())[:_MAX_EVIDENCE]
        local = "\n".join(evidence.values())
        if words:
            overlap = len(words & content_words(local)) / len(words)
            if overlap < self.min_overlap:
                sentence.reasons.append(f"only {overlap:.0%} of its words are in the matching passages")
        if sentence.derived and all(reason.startswith("only ") for reason in sentence.reasons):
            sentence.reasons = []  # a computed total in its own words ("together they run 246"): code checked it
        if _NEGATION.search(sentence.text):
            sentence.reasons.append("negation or correction: checked by the model")
        if _SPECULATION.search(sentence.text):
            sentence.reasons.append("speculation: checked by the model")
        if _PROMO.search(sentence.text):
            sentence.reasons.append("promotional or reassuring: checked by the model")
            sentence.promotional = True
            grounded = bool(words) and len(words & content_words(local)) / len(words) >= self.min_overlap
            if not grounded and not number_mentions(sentence.text):  # nothing in it any document states
                sentence.drop.append("a promotional or reassuring claim no document makes")
        # Another document gives the same subject another value in the same unit ("K3 ... 45 minutes" next to
        # "the K3 ... 52 minutes"): suspicious even when the figure itself is in an (older) document.
        if not any(reason.startswith("the documents also give") for reason in sentence.reasons) and self._conflicts(
            sentence.text, names_in(sentence.text) | names_in(" " + sentence.text)
        ):
            sentence.reasons.append("another document gives a different value: checked by the model")

    def _add_conflicting_evidence(self, sentence: Sentence) -> None:
        """Show the model, first, any passage giving the sentence's subject another value in the same unit.

        Only for sentences already suspicious (it adds evidence, not suspicion, so correct sentences cost nothing):
        "the K3 flies 45 minutes" is then judged next to "the K3 ... flight time to 52 minutes".
        """
        conflicts = self._conflicts(sentence.text, names_in(sentence.text) | names_in(" " + sentence.text))
        if not conflicts:
            return
        evidence = dict(sentence.chunks)
        for written, other, chunk_id in conflicts:
            evidence = {chunk_id: self.chunks[chunk_id], **evidence}
            sentence.reasons.append(f"the documents also give {other} where it says {written}")
        sentence.chunks = list(evidence.items())[:_MAX_EVIDENCE]

    def _conflicts(self, sentence: str, names: set[str]) -> list[tuple[str, str, str]]:
        """Return (value as written, other value, chunk id) for documents giving the subject another value.

        Same unit, same subject (not a variant): "K3 ... 45 minutes" against "the K3 ... 52 minutes". At most two.
        """
        models = sorted(model_names(sentence), key=len, reverse=True)  # "K3 Lite" before "K3"
        subjects = models[:1] or [n for n in names if " " in n] or list(names)
        found: list[tuple[str, str, str]] = []
        for match in _MEASURE.finditer(sentence):
            value, unit = match.group(1), _unit(match.group(2))
            stated = number_mentions(value)
            if not stated:
                continue
            for chunk_id, text in self.chunks.items():
                # the subject itself, not a variant of it ("K3", not "K3 Lite")
                if not any(re.search(rf"(?<!\w){re.escape(s)}(?!\w)(?!\s+[A-Z][a-z])", text) for s in subjects):
                    continue
                for other in _MEASURE.finditer(text):
                    other_values = number_mentions(other.group(1))
                    if _unit(other.group(2)) == unit and other_values and other_values[0][1] != stated[0][1]:
                        found.append((match.group(0).strip(), other.group(0).strip(), chunk_id))
                        break
                if len(found) >= 2:
                    return found
        return found

    @staticmethod
    def _related(words: set[str], names: set[str], chunk: str) -> bool:
        """Return True if a passage is about what the sentence is about (shared words or names)."""
        shared = len(words & content_words(chunk))
        return shared >= 2 or (shared >= 1 and any(_mentions(chunk, name.split()[0]) for name in names))

    @staticmethod
    def _look_alikes(sentence: str, chunk: str) -> list[str]:
        """Return variants ("K3 Lite") the sentence names and the passage does not, though it names the base.

        Not when the sentence also speaks of the base model itself ("210 K3 and 60 K3 Lite").
        """
        found = []
        for variant in look_alike_names(sentence, [chunk]):
            base, rest = variant.split(" ", 1)
            if not re.search(rf"(?<!\w){re.escape(base)}(?!\s+{re.escape(rest)})(?!\w)", sentence):
                found.append(variant)
        return found

    @staticmethod
    def _other_namesake(names: set[str], sentence: str, chunk: str) -> str:
        """Return a longer name in `chunk` that extends a name of the sentence the sentence never uses.

        "Kestrel runs 90 trucks" against "Kestrel Logistics GmbH ... 90 trucks": the figure belongs to a
        namesake. Returns "" when there is none.
        """
        for longer in names_in(chunk) | names_in(" " + chunk):
            first = longer.split()[0]
            if " " in longer and any(name.split()[0] == first for name in names) and not _mentions(sentence, longer):
                return longer
        return ""

    # --- the model, for suspects only ------------------------------------------------------------------------

    def _verdicts(self, suspects: list[Sentence], question: str) -> dict[int, dict[str, Any]]:
        """Return {suspect index: verdict} for the suspects judged wrong or unsupported (absent = supported).

        Long texts are split into batches of `batch_size` sentences checked in parallel: the model's latency
        grows with what it writes, so several short replies come back sooner than one long one.
        """
        batches = [
            list(range(i, min(i + self.batch_size, len(suspects)))) for i in range(0, len(suspects), self.batch_size)
        ]
        if len(batches) == 1:
            return self._verdict_batch(suspects, batches[0], question)
        verdicts: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=len(batches), thread_name_prefix="claim-check") as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, self._verdict_batch, suspects, batch, question)
                for batch in batches
            ]
            for future in futures:
                verdicts.update(future.result())
        return verdicts

    def _verdict_batch(self, suspects: list[Sentence], batch: list[int], question: str) -> dict[int, dict[str, Any]]:
        documents: dict[str, str] = {}
        for index in batch:
            for chunk_id, text in suspects[index].chunks:
                documents.setdefault(chunk_id or f"p{len(documents) + 1}", text)
        shown = "\n".join(f"[{chunk_id}] {text}" for chunk_id, text in list(documents.items())[: self.max_docs])
        claims = "\n".join(
            f"{n}. {suspects[i].text}"
            + (f"   (under the heading: {suspects[i].heading})" if suspects[i].heading else "")
            + (
                "   (promotional or reassuring: supported only if a document says so)"
                if suspects[i].promotional
                else ""
            )
            for n, i in enumerate(batch, 1)
        )
        reply = self.llm.json(CLAIM_VERIFY.substitute(documents=shown, question=question, claims=claims), self.name)
        verdicts = {}
        for item in reply.get("verdicts") or []:
            if isinstance(item, dict) and 1 <= (n := int(as_number(item.get("sentence"), 0))) <= len(batch):
                verdicts[batch[n - 1]] = item
        return verdicts

    def _local(self, claims: list[Sentence]) -> tuple[list[Sentence], list[Sentence], list[str]]:
        """Score suspicious sentences with the local checker: (cleared, rejected, notes).

        Only sentences whose problems a support model can judge are scored: not those with a number the
        documents lack (a computation) and not those code already found to be inventions.
        """
        candidates = [
            s for s in claims
            if s.reasons and not s.hard and not any("is not in the documents" in r for r in s.reasons)
        ]  # fmt: skip
        if not candidates or self.checker is None:
            return [], [], []
        try:
            scores = self.checker.score([("\n".join(text for _, text in s.chunks), s.text) for s in candidates])
        except Exception as exc:
            return [], [], [f"{self.name}: local checker unavailable ({type(exc).__name__}), using the LLM"]
        cleared = [s for s, score in zip(candidates, scores, strict=True) if score >= self.supported_at]
        rejected = [s for s, score in zip(candidates, scores, strict=True) if score <= self.unsupported_at]
        return cleared, rejected, []

    def _grounded(self, correct: str) -> bool:
        """Return True if a correction is backed by the documents (its text, or all its numbers)."""
        if _mentions(self.corpus, correct.strip()):
            return True
        values = number_mentions(correct)
        return bool(values) and all(value in self.corpus_values for _, value in values)

    # --- the check -------------------------------------------------------------------------------------------

    def check(self, question: str, text: str) -> CheckResult:
        """Return `text` checked against the documents (against the retrieved passages when a retriever is used)."""
        if not text.strip() or text.strip() == ABSTAIN_MSG:
            return CheckResult(text, [], [])
        if self.open_corpus:
            return self._retrieved_view(question, text)._check(question, text)
        return self._check(question, text)

    def _check(self, question: str, text: str) -> CheckResult:
        """Return the checked text, the changes made (or that would be made, in "flag" mode) and notes."""
        if not text.strip() or text.strip() == ABSTAIN_MSG:
            return CheckResult(text, [], [])
        sentences = self._sentences(text, question)
        self._attach_chunks(sentences)
        claims = [s for s in sentences if s.claim]
        operands = [value for _, value in number_mentions(_plain_math(text) + "\n" + question)]
        for sentence in claims:
            self._assess(sentence, question, operands)
        edits: list[tuple[Sentence, str | None, str]] = []  # (sentence, replacement or None to drop, why)
        pending: dict[int, tuple[str, str]] = {}  # corrections to apply inside the original spans
        flags: list[str] = []
        calls = 0
        rejected: list[Sentence] = []
        if self.checker is not None and self.effort != "thorough":
            cleared, rejected, note = self._local(claims)
            flags += note
            for sentence in cleared:
                sentence.reasons = []
        edits += [(s, None, "; ".join(s.drop)) for s in claims if s.drop]
        dropped_first = {id(s) for s, _, _ in edits}
        if self.effort == "cheap":
            edits += [(s, None, "; ".join(s.hard)) for s in claims if s.hard and id(s) not in dropped_first]
            edits += [(s, None, f"{self.checker.name} found no support") for s in rejected
                      if not s.hard and id(s) not in dropped_first]  # fmt: skip
            dropped = {id(s) for s, _, _ in edits}
            flags += [f"{self.name}: unverified: '{s.text}' ({'; '.join(s.reasons)})" for s in claims
                      if s.reasons and id(s) not in dropped]  # fmt: skip
        else:
            pool = [s for s in claims if id(s) not in dropped_first]
            suspects = pool if self.effort == "thorough" else [s for s in pool if s.reasons]
            for sentence in suspects:
                self._add_conflicting_evidence(sentence)
            if suspects:
                try:
                    verdicts = self._verdicts(suspects, question)
                    calls = -(-len(suspects) // self.batch_size)
                except Exception as exc:
                    return CheckResult(text, [], [f"{self.name}: check failed, text kept: {type(exc).__name__}"])
                for index, sentence in enumerate(suspects):
                    verdict = verdicts.get(index)
                    if verdict is None:  # not listed: the model found it supported
                        continue
                    edit = self._edit(sentence, verdict, pending)
                    if edit is not None:
                        edits.append(edit)
        changes = [
            f"{self.name}: {'removed' if replacement is None else 'fixed'} '{s.text}'"
            + ("" if replacement is None else f" -> '{replacement}'")
            + f" ({why})"
            for s, replacement, why in edits
        ]
        if self.mode == "flag" or not edits:
            return CheckResult(text, changes, flags, calls)
        result = text
        for sentence, replacement, _ in sorted(edits, key=lambda edit: edit[0].start, reverse=True):
            span = text[sentence.start : sentence.end]
            if replacement is None:
                new = ""
            else:  # apply the correction inside the original span: citations and formatting stay
                wrong, correct = pending[id(sentence)]
                new = replace_tolerant(span, wrong, correct)
                if new is None:  # could not locate it: never keep a sentence known to be wrong
                    new = ""
            result = result[: sentence.start] + new + result[sentence.end :]
        result = re.sub(r"[ \t]{2,}", " ", re.sub(r"\n{3,}", "\n\n", result)).strip()
        survivors = [s for s in claims if not any(e[0] is s and e[1] is None for e in edits)]
        if claims and not survivors:
            result = ABSTAIN_MSG
        return CheckResult(result, changes, flags, calls)

    def _edit(
        self, sentence: Sentence, verdict: Mapping[str, Any], pending: dict[int, tuple[str, str]]
    ) -> tuple[Sentence, str | None, str] | None:
        kind = str(verdict.get("verdict", "")).lower()
        if kind == "supported":
            return None
        wrong, correct = str(verdict.get("wrong") or ""), str(verdict.get("correct") or "")
        original = sentence.text
        if sentence.derived and (values_in(wrong) & sentence.derived or not wrong):
            # The model objects to a figure computed from the text's own (checked) figures: a weaker model often
            # calls a correct total "not in the documents". Code verified the arithmetic, so the sentence stays.
            return None
        if kind == "wrong" and _changed_words(wrong, correct) > _MAX_FIX_WORDS:  # a rewrite, not a fix
            return sentence, None, "not supported by the documents"
        if kind == "wrong" and wrong and correct and wrong in original and self._grounded(correct):
            pending[id(sentence)] = (wrong, correct)
            return sentence, original.replace(wrong, correct, 1), f"documents say {correct}"
        if kind in ("wrong", "unsupported"):
            return sentence, None, "not supported by the documents"
        return None

    def run(self, state: State, node: Node) -> State:
        """Run the node and check its answer."""
        output = node(state)
        answer = str(output.get("answer", ""))
        result = self.check(str(state.get("question", "")), answer)
        if result.text == answer and not result.changes and not result.flags:
            return output
        confidence = as_number(output.get("confidence"), 1.0)
        if result.changes and self.mode == "fix":
            confidence = min(confidence, 0.7)
        return {
            **output,
            "answer": result.text,
            "confidence": confidence,
            "flags": [*output.get("flags", []), *result.changes, *result.flags],
        }
