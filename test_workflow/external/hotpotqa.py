"""Convert HotpotQA (distractor setting) into a bench file, to test the methods on public multi-hop data.

python test_workflow/external/hotpotqa.py --n 100 --out test_workflow/bench_hotpot.json  # downloads dev set
python test_workflow/external/hotpotqa.py --input hotpot_dev_distractor_v1.json --n 100 --level hard

Each HotpotQA question comes with 10 Wikipedia paragraphs: 2 it needs and 8 distractors. All paragraphs of
the sampled questions form one shared corpus (so retrieval must find the right 2 among ~1,000), while the
judge checks each answer only against its own question's 10 paragraphs (the case's `docs`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

DEV_URL = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
SHORT_ANSWER_WORDS = 5


def slug(title: str) -> str:
    """Return a citation-friendly id for a Wikipedia title ("Ed Wood (film)" -> "ed_wood_film")."""
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:60] or "doc"


def load_raw(path: Path | None) -> list[dict[str, Any]]:
    """Read the HotpotQA JSON from `path`, or via the `datasets` library, or download the dev set."""
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        rows = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        return [from_hf(row) for row in rows]
    except Exception as exc:
        print(f"datasets unavailable ({type(exc).__name__}); downloading {DEV_URL}", file=sys.stderr)
    with urllib.request.urlopen(DEV_URL, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def from_hf(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return a Hugging Face `datasets` row in the original HotpotQA JSON layout."""
    context = list(zip(row["context"]["title"], row["context"]["sentences"], strict=True))
    facts = list(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"], strict=True))
    return {
        "_id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row["type"],
        "level": row["level"],
        "context": context,
        "supporting_facts": facts,
    }


def convert(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return a version-3 bench dict for the given HotpotQA items."""
    docs: dict[str, str] = {}
    by_text: dict[str, str] = {}
    cases = []
    for index, item in enumerate(items, 1):
        ids_of_title: dict[str, str] = {}
        for title, sentences in item["context"]:
            text = f"{title}. " + " ".join(sentence.strip() for sentence in sentences)
            if text in by_text:
                ids_of_title[title] = by_text[text]
                continue
            doc_id, n = slug(title), 2
            while doc_id in docs:
                doc_id, n = f"{slug(title)}_{n}", n + 1
            docs[doc_id] = text
            by_text[text] = ids_of_title[title] = doc_id
        support_titles = list(dict.fromkeys(title for title, _ in item["supporting_facts"]))
        sentences_of = dict(item["context"])
        facts = [
            sentences_of[title][sent_id].strip()
            for title, sent_id in item["supporting_facts"]
            if title in sentences_of and sent_id < len(sentences_of[title])
        ]
        answer = str(item["answer"]).strip()
        short = len(answer.split()) <= SHORT_ANSWER_WORDS
        cases.append({
            "id": f"h{index:03d}",
            "category": f"hotpot_{item.get('type', 'unknown')}",
            "question": item["question"],
            "answerable": True,
            "gold": f"{answer}. Supporting facts: {' '.join(facts)}",
            "must_include": [[answer]] if short and answer.lower() not in {"yes", "no"} else [],
            "forbidden": [],
            "traps": ["uses a fact from a distractor paragraph"],
            "evidence": [ids_of_title[title] for title in support_titles if title in ids_of_title],
            "docs": list(dict.fromkeys(ids_of_title.values())),
            "why_hard": f"HotpotQA {item.get('type', '?')} question, level {item.get('level', '?')}; "
            f"8 distractor paragraphs. Source id {item.get('_id', '?')}.",
        })  # fmt: skip
    return {
        "version": 3,
        "description": f"HotpotQA (distractor dev set) sample of {len(cases)} multi-hop questions; "
        "the judge sees each question's own 10 paragraphs.",
        "docs": docs,
        "cases": cases,
    }


def sample(raw: Sequence[Mapping[str, Any]], n: int, level: str | None, seed: int) -> list[Mapping[str, Any]]:
    """Return n items (optionally only one difficulty level), sampled reproducibly."""
    pool = [item for item in raw if level is None or item.get("level") == level]
    if not pool:
        raise ValueError(f"no HotpotQA items with level {level!r}")
    return random.Random(seed).sample(pool, min(n, len(pool)))


def main(argv: list[str] | None = None) -> int:
    """Write the converted bench."""
    parser = argparse.ArgumentParser(description="Convert a HotpotQA sample into a halshield bench file.")
    parser.add_argument("--input", type=Path, default=None, help="local hotpot_dev_distractor_v1.json")
    parser.add_argument("--n", type=int, default=100, help="questions to sample")
    parser.add_argument("--level", choices=("easy", "medium", "hard"), default="hard")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "bench_hotpot.json")
    args = parser.parse_args(argv)
    bench = convert(sample(load_raw(args.input), args.n, args.level, args.seed))
    args.out.write_text(json.dumps(bench, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(bench['cases'])} cases, {len(bench['docs'])} paragraphs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
