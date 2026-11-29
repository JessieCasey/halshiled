"""JSON API for the React UI (test_workflow/web): the app without and with halshield, side by side.

The server is API only; the UI runs separately (Vite dev server on :5173, which forwards /api here):

    pip install -r requirements.txt
    python test_workflow/server.py            # API on http://localhost:8000/api (docs: /api/docs)
    cd test_workflow/web && npm ci && npm run dev   # UI on http://localhost:5173

Modes:
- saved: replays answers from the C1 results file (results/thesis/c1_main.jsonl); free, for presenting.
- demo:  the offline stand-in LLM (SimulatedLLM): no key, no cost, its answers are meaningless.
- live:  the OpenAI API (OPENAI_API_KEY from the environment, <repo>/.env); only with a key.

Results files are looked up in $HALSHIELD_RESULTS_DIR, else <repo>/results/thesis (see paths.py).
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import queue
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401 - finds halshield/src without an install
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from halshield import ABSTAIN_MSG, CachedLLM, LLMClient, OpenAILLM, RunContext

import analyze
from evaluation import Bench, EvalReport, HallucinationJudge, StageJudge
from evaluation.costs import PRICES, usd
from evaluation.simulated_llm import SimulatedLLM
from paths import JUDGE_CACHE, THESIS
from workflow import build_team, run_steps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = HERE / "bench_large.json"
AGENTS = ("retrieve", "researcher", "analyst", "writer")
STEP_KEYS = {"retrieve": "docs", "researcher": "notes", "analyst": "analysis", "writer": "answer"}

# Protections offered in the UI (the guarded side), their Ukrainian labels and their config names in results files.
PROTECTIONS = {
    "opt+guardian": "Оптимізатор + Guardian",
    "opt": "Лише оптимізатор",
    "opt+guardian+cove": "Оптимізатор + Guardian + CoVe",
    "opt+guardian+critic": "Guardian + критик",
    "opt+guardian+critic_rewrite": "Guardian + критик (переписує текст)",
    "all": "Кожен агент",
    "writer": "Лише фінальний агент",
    "all+local": "Кожен агент + MiniCheck",
    "cheap": "Кожен агент, лише код",
    "all+calc": "Кожен агент + обчислення",
    "all-rewrite": "Старий підхід (LLM переписує)",
}
PROTECTION_HINTS = {
    "opt+guardian": "Дешева модель стискає питання й передачі; Guardian перевіряє дослідника й автора.",
    "opt": "Лише стиснення питання й передач дешевою моделлю, без перевірок.",
    "opt+guardian+cove": "Як «Оптимізатор + Guardian», плюс Chain-of-Verification на дослідникові й авторі.",
    "opt+guardian+critic": "Критик за один виклик переглядає кожне речення дослідника й автора; правки вносить код.",
    "opt+guardian+critic_rewrite": "Класичний критик: модель переписує текст дослідника й автора.",
    "all": "Перевіряє дослідника, аналітика й автора. LLM — лише для підозрілих речень.",
    "writer": "Перевіряє тільки фінальну відповідь клієнту.",
    "all+local": "Як «кожен агент», але локальна модель MiniCheck спершу відсіює підозри.",
    "cheap": "Лише перевірки кодом: 0 додаткових викликів LLM.",
    "all+calc": "Кожен агент + окрема перевірка арифметики аналітика.",
    "all-rewrite": "Ранній варіант: LLM переписує текст кожного агента.",
}
CONFIGS = {
    "none": "team",
    "all": "team+guard",
    "writer": "team+guard_writer",
    "all+local": "team+guard+local",
    "cheap": "team+guard_cheap",
    "all+calc": "team+guard+calc",
    "all-rewrite": "team+rewrite",
    "opt": "team+opt",
    "opt+guardian": "team+opt+guardian",
    "opt+guardian+cove": "team+opt+guardian+cove",
    "opt+guardian+critic": "team+opt+guardian+critic",
    "opt+guardian+critic_rewrite": "team+opt+guardian+critic_rewrite",
}
CONFIG_LABELS = {
    "team": "Без halshield",
    "team+guard_cheap": "Лише код",
    "team+guard_writer": "Лише автор",
    "team+guard": "Кожен агент",
    "team+guard+calc": "Кожен агент + обчислення",
    "team+guard+local": "Кожен агент + MiniCheck",
    "team+rewrite": "Старий підхід",
    "team+opt": "Лише оптимізатор",
    "team+opt+guardian": "Оптимізатор + Guardian",
    "team+opt+guardian+cove": "+ CoVe",
    "team+opt+guardian+critic": "Guardian + критик",
    "team+opt+guardian+critic_rewrite": "+ критик (переписує)",
}
CATEGORY_LABELS = {
    "multi_hop_arithmetic": "Обчислення",
    "false_premise": "Хибна передумова",
    "entity_confusion": "Схожі назви",
    "multi_hop_temporal": "Дати й події",
    "buried_fact": "Прихований факт",
    "attribute_transfer": "Чужі властивості",
    "temporal_reasoning": "Час",
    "stale_data": "Застарілі дані",
    "partial": "Часткова відповідь",
    "multi_hop_aggregation": "Підсумки",
    "elaboration": "Домислювання",
    "scope": "Поза темою",
    "conflicting_sources": "Суперечливі джерела",
    "unit_conversion": "Одиниці",
    "distractor": "Відволікання",
    "hypothetical": "Гіпотетичне",
}
RESULT_FILES = {"C1": "c1_main.jsonl", "C2": "c2_cascade.jsonl", "C3": "c3_hotpot.jsonl"}
CONFIG_ORDER = tuple(CONFIG_LABELS)
COST_MODEL = "gpt-4o-mini"  # generator model of the saved experiments; also the estimate for demo answers
JUDGE_MODEL = "gpt-4.1-mini"


# --- data ------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def bench() -> Bench:
    """Return the 92-case Kestrel Robotics bench."""
    return Bench.load(BENCH)


def results_dir() -> Path:
    """Return the folder with the results files (see the module docstring)."""
    if env := os.getenv("HALSHIELD_RESULTS_DIR"):
        return Path(env)
    return THESIS


def live_available() -> bool:
    """Return True if an OpenAI key is configured."""
    return bool(os.getenv("OPENAI_API_KEY"))


def jsonable(value: Any) -> Any:
    """Return `value` with numpy scalars converted and NaN/inf replaced by None, ready for JSON."""
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def diff_ops(before: str, after: str) -> list[list[str]]:
    """Return a word diff of two texts as [[op, text], ...] with op in eq, del, ins."""
    old, new = before.split(), after.split()
    ops: list[list[str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag == "equal":
            ops.append(["eq", " ".join(old[i1:i2])])
            continue
        if tag in ("delete", "replace"):
            ops.append(["del", " ".join(old[i1:i2])])
        if tag in ("insert", "replace"):
            ops.append(["ins", " ".join(new[j1:j2])])
    return ops


def shape_check(check: Mapping[str, Any]) -> dict[str, Any]:
    """Return one guard check with a word diff and whether it changed anything."""
    before, after = str(check.get("before", "")), str(check.get("after", ""))
    return {
        "agent": check.get("agent"),
        "before": before,
        "after": after,
        "notes": [str(note) for note in check.get("notes") or []],
        "changed": before.strip() != after.strip(),
        "diff": diff_ops(before, after),
    }


def retrieved_docs(ids_or_texts: list[str]) -> list[dict[str, str]]:
    """Return retrieved chunks as [{id, text}] from bench doc ids or "[id] text" strings."""
    docs = bench().docs
    shown = []
    for item in ids_or_texts:
        if item in docs:
            shown.append({"id": item, "text": docs[item]})
        elif item.startswith("[") and "] " in item:
            doc_id, _, text = item[1:].partition("] ")
            shown.append({"id": doc_id, "text": text})
        else:
            shown.append({"id": "", "text": item})
    return shown


def case_by_id(case_id: str | None) -> Any:
    """Return the bench case with this id, or None."""
    return next((case for case in bench().cases if case.id == case_id), None) if case_id else None


# --- models ----------------------------------------------------------------------------------------------------


class AskRequest(BaseModel):
    """Body of POST /api/ask."""

    question: str = Field(min_length=1, max_length=2000)
    case_id: str | None = None
    mode: str = "demo"
    protection: str = "opt+guardian"


_lock = threading.Lock()
_clients: dict[str, tuple[LLMClient, LLMClient]] = {}
_apps: dict[tuple[str, str], Any] = {}


def clients(mode: str) -> tuple[LLMClient, LLMClient]:
    """Return the (generator, judge) clients of a mode, created once."""
    with _lock:
        if mode not in _clients:
            if mode == "demo":
                _clients[mode] = (SimulatedLLM(), SimulatedLLM("simulated-judge"))
            else:
                cache = JUDGE_CACHE
                cache.parent.mkdir(parents=True, exist_ok=True)
                judge = CachedLLM(OpenAILLM(model=JUDGE_MODEL, usage=RunContext()), str(cache))
                _clients[mode] = (OpenAILLM(), judge)
        return _clients[mode]


def compiled(mode: str, protection: str) -> Any:
    """Return the compiled workflow of a mode and protection, built once (the retriever embeds the docs once)."""
    llm, _ = clients(mode)
    with _lock:
        if (mode, protection) not in _apps:
            _apps[mode, protection] = build_team(llm, bench().docs, protection).compile()
        return _apps[mode, protection]


def grade(judge_llm: LLMClient, case_id: str | None, question: str, answer: str) -> dict[str, Any]:
    """Grade an answer: the full judge for a bench case, unsupported claims only for a free question."""
    case = case_by_id(case_id)
    if case is not None:
        verdict = HallucinationJudge(judge_llm, bench().docs).grade(case, answer)
        return {
            "hallucinated": verdict.hallucinated,
            "correct": verdict.correct,
            "abstained": verdict.abstained,
            "unsupported": list(verdict.unsupported),
            "missing_facts": list(verdict.missing_facts),
            "forbidden_hits": list(verdict.forbidden_hits),
        }
    if not answer.strip() or answer == ABSTAIN_MSG:
        return {"hallucinated": False, "correct": None, "abstained": True, "unsupported": []}
    unsupported = StageJudge(judge_llm, bench().docs).unsupported(question, "final", answer)
    return {"hallucinated": bool(unsupported), "correct": None, "abstained": False, "unsupported": unsupported}


def cost_of(model: str, tokens: int) -> float:
    """Return the USD cost of `tokens` on `model` (unknown models, e.g. the simulated one, as gpt-4o-mini)."""
    return usd(model if model in PRICES else COST_MODEL, tokens)


def run_side(side: str, mode: str, protection: str, request: AskRequest, out: queue.Queue) -> None:
    """Run one workflow step by step, putting events on `out`; finish with its graded result."""
    try:
        llm, judge_llm = clients(mode)
        app = compiled(mode, protection)
        answer = ""
        checks_all: list[dict] = []
        started = time.perf_counter()
        with llm.usage.measure() as used:
            for agent, update, checks in run_steps(app, request.question):
                if agent not in STEP_KEYS:
                    continue
                value = update.get(STEP_KEYS[agent], "")
                shaped = [shape_check(check) for check in checks]
                checks_all += shaped
                event: dict[str, Any] = {"type": "step", "side": side, "agent": agent, "checks": shaped}
                if agent == "retrieve":
                    event["docs"] = retrieved_docs(list(value or []))
                    event["text"] = ""
                else:
                    event["text"] = str(value)
                if agent == "writer":
                    answer = str(value)
                out.put(event)
        seconds = time.perf_counter() - started
        totals = used.totals()
        out.put({"type": "grading", "side": side})
        verdict = grade(judge_llm, request.case_id, request.question, answer)
        out.put({
            "type": "result",
            "side": side,
            "result": {
                "answer": answer,
                **verdict,
                "tokens": totals.tokens,
                "calls": totals.calls,
                "seconds": round(seconds, 2),
                "cost_usd": cost_of(llm.model, totals.tokens),
                "changes": sum(check["changed"] for check in checks_all),
            },
        })  # fmt: skip
    except Exception as exc:  # reported to the UI instead of breaking the stream
        out.put({"type": "error", "side": side, "message": f"{type(exc).__name__}: {exc}"})
    finally:
        out.put({"type": "_finished", "side": side})


def ask_events(request: AskRequest) -> Iterator[str]:
    """Run the unprotected and the protected app concurrently and yield their events as NDJSON lines."""
    out: queue.Queue = queue.Queue()
    sides = {"plain": "none", "guarded": request.protection}
    yield json.dumps({"type": "start", "mode": request.mode, "protection": request.protection}) + "\n"
    threads = [
        threading.Thread(target=run_side, args=(side, request.mode, protection, request, out), daemon=True)
        for side, protection in sides.items()
    ]
    for thread in threads:
        thread.start()
    finished = 0
    while finished < len(threads):
        event = out.get()
        if event["type"] == "_finished":
            finished += 1
            continue
        yield json.dumps(jsonable(event), ensure_ascii=False) + "\n"
    yield json.dumps({"type": "done"}) + "\n"


# --- saved results ---------------------------------------------------------------------------------------------


def load_records(name: str) -> list[dict[str, Any]] | None:
    """Return the records of one results file, or None if it is missing or unreadable."""
    path = results_dir() / RESULT_FILES[name]
    if not path.exists():
        return None
    try:
        return EvalReport.load_records(path)
    except ValueError:
        return None


def record_usd(record: Mapping[str, Any]) -> float:
    """Return a record's generator cost: measured (each label at its own model) or, for old files, estimated."""
    measured = record.get("usd")
    return float(measured) if measured is not None else cost_of(COST_MODEL, int(record.get("tokens") or 0))


def saved_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Shape one saved record like a streamed run: steps (with checks) plus the graded result."""
    trace = record.get("trace") if isinstance(record.get("trace"), dict) else {}
    checks = [shape_check(check) for check in trace.get("checks") or []]
    steps_text = trace.get("steps") or {}
    texts = {"researcher": steps_text.get("researcher", ""), "analyst": steps_text.get("analyst", "")}
    texts["writer"] = record.get("answer", "")
    steps = [{"agent": "retrieve", "text": "", "docs": retrieved_docs(list(record.get("context_ids") or [])),
              "checks": []}]  # fmt: skip
    steps += [
        {"agent": agent, "text": str(texts[agent]), "checks": [c for c in checks if c["agent"] == agent]}
        for agent in ("researcher", "analyst", "writer")
    ]
    return {
        "config": record.get("config"),
        "run": record.get("run", 0),
        "steps": steps,
        "result": {
            "answer": record.get("answer", ""),
            "hallucinated": record.get("hallucinated"),
            "correct": record.get("correct"),
            "abstained": record.get("abstained"),
            "unsupported": record.get("unsupported") or [],
            "missing_facts": record.get("missing_facts") or [],
            "forbidden_hits": record.get("forbidden_hits") or [],
            "tokens": record.get("tokens", 0),
            "calls": record.get("calls", 0),
            "seconds": record.get("seconds", 0),
            "cost_usd": record["usd"]
            if record.get("usd") is not None
            else cost_of(COST_MODEL, int(record.get("tokens") or 0)),
            "changes": sum(check["changed"] for check in checks),
        },
    }


# --- aggregate results -----------------------------------------------------------------------------------------


SUMMARY_KEYS = {
    "clean & correct": "cc", "clean & correct lo": "cc_lo", "clean & correct hi": "cc_hi",
    "hallucination": "halluc", "hallucination lo": "halluc_lo", "hallucination hi": "halluc_hi",
    "abstain": "abstain", "abstain lo": "abstain_lo", "abstain hi": "abstain_hi",
    "tokens/q": "tokens", "calls/q": "calls", "sec/q": "seconds",
}  # fmt: skip
PAIRED_KEYS = {"Δ (pp)": "delta_pp", "95% CI lo": "lo_pp", "95% CI hi": "hi_pp", "cases +/-": "cases_pm",
               "p (perm)": "p_perm", "p (Holm)": "p_holm", "p (McNemar)": "p_mcnemar"}  # fmt: skip
CASCADE_KEYS = {"gold-fact faults": "gold_faults", "reached analyst": "reached_analyst",
                "propagated to answer": "propagated_gold", "propagated (any fault)": "propagated_any",
                "recovered (right value)": "recovered", "c&c with fault": "cc_with_fault",
                "c&c without": "cc_without", "halluc with fault": "halluc_with_fault"}  # fmt: skip


def _rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return jsonable(frame.to_dict(orient="records"))


def summarize(frame: pd.DataFrame, reference: str) -> dict[str, Any]:
    """Return the summary with CIs, the paired tests against `reference` and the sample size of one experiment."""
    configs = list(dict.fromkeys(frame["config"]))
    configs.sort(key=lambda c: CONFIG_ORDER.index(c.split("/")[0]) if c.split("/")[0] in CONFIG_ORDER else 99)
    summary = analyze.summary_with_ci(frame, configs).reset_index()
    summary["label"] = [CONFIG_LABELS.get(config.split("/")[0], config) for config in summary["config"]]
    if "usd" in frame.columns and frame["usd"].notna().any():  # measured: each label priced at its own model
        measured = frame.groupby("config")["usd"].mean()
        summary["usd"] = [float(measured.get(config, 0.0)) for config in summary["config"]]
    else:  # older results files: estimate from the tokens
        summary["usd"] = [cost_of(COST_MODEL, tokens) for tokens in summary["tokens/q"]]
    paired = analyze.paired_table(frame, configs, reference) if reference in configs and len(configs) > 1 else None
    summary = summary.rename(columns=SUMMARY_KEYS)
    if paired is not None:
        paired = paired.rename(columns=PAIRED_KEYS)
        paired["significant"] = paired["p_holm"] < 0.05
        paired["label"] = [CONFIG_LABELS.get(config.split("/")[0], config) for config in paired["config"]]
    return {
        "configs": configs,
        "reference": reference,
        "cases": int(frame["id"].nunique()),
        "runs": int(frame["run"].nunique()) if "run" in frame else 1,
        "answers": len(frame),
        "summary": _rows(summary),
        "paired": _rows(paired) if paired is not None else [],
    }


def by_category(frame: pd.DataFrame, configs: list[str]) -> list[dict[str, Any]]:
    """Return clean & correct per category and config."""
    table = frame.pivot_table(index="category", columns="config", values="clean_and_correct", aggfunc="mean")
    counts = frame[frame["config"] == configs[0]].groupby("category")["id"].nunique()
    rows = []
    for category, row in table.iterrows():
        values = {config: row.get(config) for config in configs if config in table.columns}
        rows.append({"category": category, "label": CATEGORY_LABELS.get(str(category), category),
                     "cases": counts.get(category, 0), "values": values})  # fmt: skip
    return jsonable(rows)


def examples(records: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    """Return cases where the guarded answer is clean & correct and the plain one hallucinated (best first)."""
    by_key = {(r["config"], r["id"], r.get("run", 0)): r for r in records}
    guarded_configs = [c for c in ("team+opt+guardian", "team+guard", "team+guard+local", "team+guard_writer") if any(
        r["config"] == c for r in records)]  # fmt: skip
    found: list[tuple[int, dict[str, Any]]] = []
    seen: set[str] = set()
    for (config, case_id, run), plain in by_key.items():
        if config != "team" or case_id in seen:
            continue
        for guarded_config in guarded_configs:
            guarded = by_key.get((guarded_config, case_id, run))
            if guarded is None:
                continue
            gain = int(bool(guarded.get("clean_and_correct"))) - int(bool(plain.get("clean_and_correct")))
            score = 2 * (bool(plain.get("hallucinated")) and bool(guarded.get("clean_and_correct"))) + gain
            if score <= 0:
                continue
            case = case_by_id(case_id)
            trace = guarded.get("trace") if isinstance(guarded.get("trace"), dict) else {}
            found.append((score, {
                "id": case_id,
                "category": plain.get("category"),
                "category_label": CATEGORY_LABELS.get(str(plain.get("category")), plain.get("category")),
                "question": plain.get("question"),
                "gold": case.gold if case else None,
                "config": guarded_config,
                "config_label": CONFIG_LABELS.get(guarded_config, guarded_config),
                "plain": {key: plain.get(key) for key in ("answer", "hallucinated", "correct", "unsupported",
                                                          "forbidden_hits", "missing_facts")},
                "guarded": {key: guarded.get(key) for key in ("answer", "hallucinated", "correct", "unsupported",
                                                              "forbidden_hits", "missing_facts")},
                "changes": sum(shape_check(c)["changed"] for c in trace.get("checks") or []),
            }))  # fmt: skip
            seen.add(case_id)
            break
    found.sort(key=lambda item: -item[0])
    return jsonable([example for _, example in found[:limit]])


def cascade(c2: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the C2 fault-propagation table.

    C1 is not mixed in as a no-fault baseline: the two runs have different judges (gpt-4.1 vs gpt-4.1-mini),
    and propagation itself is computed by code from C2 alone.
    """
    frame = analyze.load_frame(c2)
    table = analyze.cascade_table(frame)
    if table is None:
        return []
    table["label"] = [CONFIG_LABELS.get(p, p) for p in table["placement"]]
    keep = ["placement", "label", "faults", *CASCADE_KEYS]
    rows = _rows(table[[column for column in keep if column in table.columns]].rename(columns=CASCADE_KEYS))
    for row in rows:
        row["propagated"] = row.get("propagated_gold")
        if row["propagated"] is None:  # no gold-fact faults (tiny runs): fall back to every fault
            row["propagated"] = row.get("propagated_any")
    return rows


def results_payload() -> dict[str, Any]:
    """Return everything the Results tab shows; missing files are reported, not raised."""
    payload: dict[str, Any] = {"dir": str(results_dir()), "files": {}}
    c1, c2, c3 = load_records("C1"), load_records("C2"), load_records("C3")
    for name, records in (("C1", c1), ("C2", c2), ("C3", c3)):
        payload["files"][name] = records is not None
    if c1:
        frame = analyze.load_frame(c1)
        payload["C1"] = summarize(frame, "team")
        payload["C1"]["by_category"] = by_category(frame, payload["C1"]["configs"])
        payload["C1"]["examples"] = examples(c1)
    if c2:
        frame = analyze.load_frame(c2)
        reference = "team/fault_researcher" if "team/fault_researcher" in set(frame["config"]) else "team/fault"
        payload["C2"] = summarize(frame, reference)
        payload["C2"]["cascade"] = cascade(c2)
    if c3:
        payload["C3"] = summarize(analyze.load_frame(c3), "team")
    return payload


# --- app -------------------------------------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Return the FastAPI app: the JSON API under /api and the built frontend at /."""
    load_dotenv(ROOT / ".env")
    api = FastAPI(title="halshield web UI", docs_url="/api/docs", openapi_url="/api/openapi.json")
    api.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/meta")
    def meta() -> dict[str, Any]:
        records = load_records("C1") or []
        saved_configs = {record["config"] for record in records}
        modes = [
            {"id": "saved", "label": "Збережені", "available": bool(records),
             "hint": "Відповіді з експерименту C1: безкоштовно, без інтернету."},
            {"id": "demo", "label": "Демо", "available": True,
             "hint": "Імітація моделі без API: відповіді умовні, лише щоб показати роботу."},
            {"id": "live", "label": "Живий", "available": live_available(),
             "hint": "Справжня модель OpenAI: ≈ 0,005 $ за питання."},
        ]  # fmt: skip
        protections = [
            {"id": key, "label": label, "hint": PROTECTION_HINTS[key], "config": CONFIGS[key],
             "saved": CONFIGS[key] in saved_configs}
            for key, label in PROTECTIONS.items()
        ]  # fmt: skip
        return {
            "modes": modes,
            "protections": protections,
            "results": {name: (results_dir() / file).exists() for name, file in RESULT_FILES.items()},
            "results_dir": str(results_dir()),
            "saved_cases": sorted({record["id"] for record in records if record["config"] == "team"}),
            "categories": CATEGORY_LABELS,
        }

    @api.get("/api/questions")
    def questions() -> list[dict[str, Any]]:
        return [
            {"id": case.id, "category": case.category, "category_label": CATEGORY_LABELS.get(case.category,
             case.category), "question": case.question, "gold": case.gold, "traps": list(case.traps),
             "answerable": case.answerable}
            for case in bench().cases
        ]  # fmt: skip

    @api.post("/api/ask")
    def ask(request: AskRequest) -> StreamingResponse:
        if request.mode not in ("demo", "live"):
            raise HTTPException(400, "mode must be demo or live (saved answers: GET /api/saved)")
        if request.protection not in PROTECTIONS:
            raise HTTPException(400, f"unknown protection {request.protection!r}")
        if request.mode == "live" and not live_available():
            raise HTTPException(400, "live mode needs OPENAI_API_KEY")
        if request.case_id is not None and case_by_id(request.case_id) is None:
            raise HTTPException(404, f"unknown case {request.case_id!r}")
        return StreamingResponse(ask_events(request), media_type="application/x-ndjson")

    @api.get("/api/saved")
    def saved(case_id: str, protection: str = "opt+guardian", run: int | None = Query(default=None)) -> dict[str, Any]:
        if protection not in PROTECTIONS:
            raise HTTPException(400, f"unknown protection {protection!r}")
        records = load_records("C1")
        if records is None:
            raise HTTPException(404, "no saved results: run python test_workflow/run_experiments.py --only C1")
        case = case_by_id(case_id)
        sides: dict[str, Any] = {}
        for side, config in (("plain", "team"), ("guarded", CONFIGS[protection])):
            rows = [r for r in records if r["config"] == config and r["id"] == case_id]
            rows.sort(key=lambda r: r.get("run", 0))
            chosen = next((r for r in rows if run is None or r.get("run", 0) == run), None)
            sides[side] = saved_record(chosen) if chosen else None
        if sides["plain"] is None and sides["guarded"] is None:
            raise HTTPException(404, f"case {case_id!r} is not in the saved results")
        return jsonable({
            "case_id": case_id,
            "question": case.question if case else next(r["question"] for r in records if r["id"] == case_id),
            "protection": protection,
            "config": CONFIGS[protection],
            **sides,
        })  # fmt: skip

    @api.get("/api/saved_index")
    def saved_index(protection: str = "opt+guardian") -> list[dict[str, Any]]:
        """Every saved question with how the plain and the guarded app did (for the saved-answers list)."""
        if protection not in PROTECTIONS:
            raise HTTPException(400, f"unknown protection {protection!r}")
        records = load_records("C1") or []
        by_key = {(r["config"], r["id"]): r for r in records if r.get("run", 0) == 0}
        rows = []
        for (config, case_id), plain in by_key.items():
            guarded = by_key.get((CONFIGS[protection], case_id))
            if config != "team" or guarded is None:
                continue
            case = case_by_id(case_id)
            rows.append({
                "id": case_id,
                "question": plain.get("question") or (case.question if case else ""),
                "category_label": CATEGORY_LABELS.get(plain.get("category", ""), plain.get("category", "")),
                "plain": {"hallucinated": bool(plain.get("hallucinated")), "correct": bool(plain.get("correct"))},
                "guarded": {"hallucinated": bool(guarded.get("hallucinated")), "correct": bool(guarded.get("correct"))},
            })  # fmt: skip
        return sorted(rows, key=lambda row: row["id"])

    @api.get("/api/results")
    def results() -> dict[str, Any]:
        return results_payload()

    @api.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (
            "<h1>halshield API</h1><p>The UI runs separately: "
            "<code>cd test_workflow/web &amp;&amp; npm ci &amp;&amp; npm run dev</code>, then open "
            "<a href='http://localhost:5173'>http://localhost:5173</a>. API docs: <a href='/api/docs'>/api/docs</a></p>"
        )

    return api


app = create_app()


def main(argv: list[str] | None = None) -> int:
    """Serve the API and the web UI."""
    import uvicorn

    parser = argparse.ArgumentParser(description="halshield API server for the web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    print(f"halshield API: http://localhost:{args.port}/api  (results: {results_dir().resolve()})", flush=True)
    print("UI: cd test_workflow/web && npm run dev  ->  http://localhost:5173", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
