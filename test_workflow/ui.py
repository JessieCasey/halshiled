"""Side-by-side demo: the same multi-agent RAG workflow without and with halshield.

    pip install -e ".[ui]"
    streamlit run test_workflow/ui.py

Three modes (sidebar):
- Live: runs both workflows on the OpenAI API (needs OPENAI_API_KEY), step by step, and grades both answers.
- Saved results: replays answers from the C1 results file (results/thesis/c1_main.jsonl): free, offline, for
  presenting.
- Simulated: the offline stand-in LLM, to try the interface without a key (its answers are meaningless).
"""

from __future__ import annotations

import difflib
import html
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "halshield" / "src")]

import pandas as pd
import streamlit as st

from halshield import ABSTAIN_MSG, CachedLLM, LLMClient, OpenAILLM, RunContext

from evaluation import Bench, EvalReport, HallucinationJudge, StageJudge
from evaluation.costs import usd
from evaluation.simulated_llm import SimulatedLLM
from paths import JUDGE_CACHE, THESIS
from workflow import build_team, run_steps

BENCH = HERE / "bench_large.json"
# The main experiment's results (C1; older runs were called E0).
RESULTS = next(
    (path for path in (THESIS / "c1_main.jsonl", THESIS / "e0_team.jsonl") if path.exists()),
    THESIS / "c1_main.jsonl",
)
LEFT, RIGHT = "team", "team+guard"
PROTECTIONS = {
    "opt+guardian": "оптимізатор + Guardian (дослідник і автор)",
    "opt": "лише оптимізатор",
    "all": "кожен агент",
    "cheap": "кожен агент, лише перевірки кодом (0 викликів LLM)",
    "writer": "лише фінальний агент",
    "all+calc": "кожен агент + перевірка обчислень",
    "all+local": "кожен агент + локальна модель MiniCheck (дешевше)",
    "all-rewrite": "кожен агент, старий підхід (LLM переписує текст)",
}
RIGHT_NAMES = {"opt+guardian": "team+opt+guardian", "opt": "team+opt", "all": "team+guard", "cheap": "team+guard_cheap", "writer": "team+guard_writer",
               "all+calc": "team+guard+calc", "all+local": "team+guard+local", "all-rewrite": "team+rewrite"}  # fmt: skip
STEP_TITLES = {
    "retrieve": "🔎 Пошук документів (RAG)",
    "researcher": "📚 Агент-дослідник",
    "analyst": "🧮 Агент-аналітик",
    "writer": "✍️ Агент-автор відповіді",
}
STEP_KEYS = {"retrieve": "docs", "researcher": "notes", "analyst": "analysis", "writer": "answer"}

st.set_page_config(page_title="halshield: до і після", layout="wide")
st.markdown(
    """<style>
    .del {background:#fde2e1;color:#9b1c1c;text-decoration:line-through;padding:0 2px;border-radius:3px}
    .ins {background:#dcfce7;color:#14532d;padding:0 2px;border-radius:3px}
    .answer {border:1px solid #d0d7de;border-radius:10px;padding:14px;background:#fafbfc;white-space:pre-wrap}
    .pill {display:inline-block;padding:3px 10px;border-radius:999px;margin:2px 4px 2px 0;font-size:0.85rem}
    .bad {background:#fde2e1;color:#9b1c1c} .good {background:#dcfce7;color:#14532d}
    .neutral {background:#eef2f7;color:#334155}
    </style>""",
    unsafe_allow_html=True,
)


# --- helpers -------------------------------------------------------------------------------------------------


def diff_html(before: str, after: str) -> str:
    """Return `after` with the words removed from `before` struck out and the added words highlighted."""
    old, new = before.split(), after.split()
    parts = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            parts.append(f'<span class="del">{html.escape(" ".join(old[i1:i2]))}</span>')
        if tag in ("insert", "replace"):
            parts.append(f'<span class="ins">{html.escape(" ".join(new[j1:j2]))}</span>')
        if tag == "equal":
            parts.append(html.escape(" ".join(old[i1:i2])))
    return " ".join(parts)


def pill(text: str, kind: str) -> str:
    """Return a coloured badge."""
    return f'<span class="pill {kind}">{html.escape(text)}</span>'


def verdict_html(record: dict) -> str:
    """Return the quality badges of one graded answer."""
    if record.get("hallucinated") is None:
        return pill("не оцінено", "neutral")
    badges = [
        pill("галюцинація", "bad") if record["hallucinated"] else pill("без галюцинацій", "good"),
        pill("правильно", "good") if record.get("correct") else pill("неправильно / неповно", "bad"),
    ]
    if record.get("abstained"):
        badges.append(pill("відмова відповідати", "neutral"))
    return "".join(badges)


def render_quality(record: dict) -> None:
    """Show verdict, the reasons and the cost of one answer."""
    st.markdown(verdict_html(record), unsafe_allow_html=True)
    reasons = [
        *(f"Непідтверджене твердження: {claim}" for claim in record.get("unsupported") or []),
        *(f"Пастка: {label}" for label in record.get("forbidden_hits") or []),
        *(f"Бракує факту: {fact.replace('|', ' / ')}" for fact in record.get("missing_facts") or []),
    ]
    for reason in reasons:
        st.caption("• " + reason)
    cost = st.columns(3)
    cost[0].metric("Токени", f"{record.get('tokens', 0):,}")
    cost[1].metric("Виклики LLM", record.get("calls", 0))
    cost[2].metric("Час, с", f"{record.get('seconds', 0):.1f}")


def render_step(agent: str, text: str, checks: list[dict]) -> None:
    """Show one agent's output, with what its guard changed."""
    changed = [check for check in checks if check["before"].strip() != check["after"].strip()]
    label = STEP_TITLES[agent] + (" — виправлено бібліотекою" if changed else (" — перевірено" if checks else ""))
    with st.expander(label, expanded=bool(changed)):
        if changed:
            for check in changed:
                st.markdown(f"<div>{diff_html(check['before'], check['after'])}</div>", unsafe_allow_html=True)
        else:
            st.write(text if text else "—")


def render_answer(record: dict) -> None:
    """Show the final answer and its quality."""
    answer = record.get("answer") or ""
    shown = "Недостатньо інформації для відповіді." if answer == ABSTAIN_MSG else answer
    st.markdown(f'<div class="answer">{html.escape(shown)}</div>', unsafe_allow_html=True)
    st.write("")
    render_quality(record)


@st.cache_resource(show_spinner="Індексую документи…")
def compiled(_llm: LLMClient, mode: str, protection: str) -> object:
    """Build and compile one workflow (cached: the retriever embeds the documents once)."""
    return build_team(_llm, load_bench().docs, protection).compile()


@st.cache_resource
def load_bench() -> Bench:
    """Load the 92-case bench."""
    return Bench.load(BENCH)


@st.cache_resource
def clients(mode: str) -> tuple[LLMClient, LLMClient]:
    """Return the generator and judge clients for a mode."""
    if mode == "simulated":
        return SimulatedLLM(), SimulatedLLM("simulated-judge")
    judge = CachedLLM(OpenAILLM(model="gpt-4.1-mini", usage=RunContext()), str(JUDGE_CACHE))
    return OpenAILLM(), judge


def grade(judge_llm: LLMClient, case_id: str | None, question: str, answer: str) -> dict:
    """Grade an answer: the full judge for a bench case, unsupported claims only for a free question."""
    bench = load_bench()
    case = next((c for c in bench.cases if c.id == case_id), None)
    if case is not None:
        verdict = HallucinationJudge(judge_llm, bench.docs).grade(case, answer)
        return {
            "hallucinated": verdict.hallucinated,
            "correct": verdict.correct,
            "abstained": verdict.abstained,
            "unsupported": list(verdict.unsupported),
            "missing_facts": list(verdict.missing_facts),
            "forbidden_hits": list(verdict.forbidden_hits),
        }
    if not answer.strip() or answer == ABSTAIN_MSG:
        return {"hallucinated": False, "correct": None, "abstained": True}
    unsupported = StageJudge(judge_llm, bench.docs).unsupported(question, "final", answer)
    return {"hallucinated": bool(unsupported), "correct": None, "unsupported": unsupported}


def run_live(column: st.delta_generator.DeltaGenerator, llm: LLMClient, mode: str, protection: str,
             question: str) -> dict:  # fmt: skip
    """Run one workflow step by step inside a column; return its record (answer, steps, usage)."""
    app = compiled(llm, mode, protection)
    record: dict = {"steps": {}, "checks": []}
    with column, llm.usage.measure() as used:
        started = time.perf_counter()
        for agent, update, checks in run_steps(app, question):
            if agent not in STEP_TITLES:
                continue
            value = update.get(STEP_KEYS[agent], "")
            text = f"Знайдено документів: {len(value)}\n\n" + "\n\n".join(value) if agent == "retrieve" else value
            render_step(agent, str(text), checks)
            record["steps"][agent] = text
            record["checks"] += checks
            if agent == "writer":
                record["answer"] = value
        record["seconds"] = time.perf_counter() - started
    totals = used.totals()
    record["tokens"], record["calls"] = totals.tokens, totals.calls
    return record


# --- sidebar -------------------------------------------------------------------------------------------------

bench = load_bench()
st.sidebar.title("Налаштування")
mode_label = st.sidebar.radio(
    "Режим",
    ["Збережені результати", "Живий запуск (OpenAI API)", "Симуляція (без API)"],
    help="Збережені результати безкоштовні; живий запуск коштує приблизно 0,005 $ за питання.",
)
mode = {"Збережені результати": "saved", "Живий запуск (OpenAI API)": "live", "Симуляція (без API)": "simulated"}[
    mode_label
]
protection = st.sidebar.selectbox(
    "Що захищає бібліотека (права колонка)", list(PROTECTIONS), format_func=PROTECTIONS.get
)
cases = {f"{case.id} · {case.category} · {case.question[:60]}": case for case in bench.cases}

records: pd.DataFrame | None = None
if mode == "saved":
    path = Path(st.sidebar.text_input("Файл результатів", str(RESULTS)))
    if path.exists():
        records = pd.DataFrame(EvalReport.load_records(path))
        cases = {label: case for label, case in cases.items() if case.id in set(records["id"])}
    else:
        st.sidebar.warning("Файл не знайдено. Запустіть: python test_workflow/run_experiments.py --only C1")
    free_question = ""
else:
    free_question = st.sidebar.text_area("Власне питання (необов'язково)", "")
label = st.sidebar.selectbox("Питання з бенчмарку", list(cases)) if cases else None
case = cases[label] if label else None
question = free_question.strip() or (case.question if case else "")

# --- header --------------------------------------------------------------------------------------------------

st.title("Мультиагентна RAG-система: без бібліотеки і з halshield")
st.caption(
    "Той самий граф LangGraph (пошук → дослідник → аналітик → автор). Праворуч на агентів додано по одному рядку "
    "`guard(...)`: їхній текст перевіряється за документами, непідтверджене прибирається, хибні числа й назви "
    "виправляються."
)
if question:
    st.markdown(f"**Питання:** {html.escape(question)}")
    if case and not free_question.strip():
        st.markdown(f"**Еталон:** {html.escape(case.gold)}")
        if case.traps:
            st.caption("Пастки: " + "; ".join(case.traps))

left, right = st.columns(2, gap="large")
left.subheader("Без бібліотеки")
right.subheader(f"З halshield ({PROTECTIONS[protection]})")

# --- saved mode ----------------------------------------------------------------------------------------------

if mode == "saved" and records is not None and case is not None:
    for column, config in ((left, LEFT), (right, RIGHT_NAMES[protection])):
        rows = records[(records["config"] == config) & (records["id"] == case.id)]
        with column:
            if rows.empty:
                st.info(f"У файлі нема відповідей конфігурації {config}.")
                continue
            if len(rows) > 1:
                run = st.selectbox("Прогін", sorted(rows["run"]), key=f"run-{config}")
                rows = rows[rows["run"] == run]
            record = rows.iloc[0].to_dict()
            trace = record.get("trace") if isinstance(record.get("trace"), dict) else {}
            checks = trace.get("checks", []) or []
            steps = trace.get("steps", {}) or {}
            for agent in ("researcher", "analyst"):
                render_step(agent, steps.get(agent, ""), [c for c in checks if c["agent"] == agent])
            render_step("writer", record.get("answer", ""), [c for c in checks if c["agent"] == "writer"])
            st.markdown("**Фінальна відповідь**")
            render_answer(record)

# --- live / simulated mode -----------------------------------------------------------------------------------

if mode != "saved":
    run_clicked = st.sidebar.button("▶ Запустити обидва", type="primary", disabled=not question)
    if run_clicked:
        try:
            llm, judge_llm = clients(mode)
        except Exception as exc:
            st.error(f"Не вдалося створити клієнт OpenAI: {exc}")
            st.stop()
        case_id = case.id if case and not free_question.strip() else None
        results = {}
        for column, protection_name, key in ((left, "none", "left"), (right, protection, "right")):
            record = run_live(column, llm, mode, protection_name, question)
            with column, st.spinner("Оцінюю відповідь…"):
                record.update(grade(judge_llm, case_id, question, record.get("answer", "")))
                st.markdown("**Фінальна відповідь**")
                render_answer(record)
            results[key] = record
        spent = sum(usd(llm.model, r["tokens"]) for r in results.values())
        if mode == "live":
            st.sidebar.caption(f"Витрачено на відповіді ≈ {spent:.4f} $ (без судді)")

# --- aggregate quality ---------------------------------------------------------------------------------------

st.divider()
st.subheader("Загальна якість на бенчмарку (основний експеримент C1)")
if RESULTS.exists():
    import analyze

    frame = analyze.load([RESULTS])
    order = (
        "team",
        "team+guard_cheap",
        "team+guard_writer",
        "team+guard",
        "team+guard+calc",
        "team+guard+local",
        "team+rewrite",
    )
    configs = [c for c in order if c in set(frame["config"])]
    summary = analyze.summary_with_ci(frame, configs)
    names = {"team": "без бібліотеки", "team+guard_cheap": "guard: без LLM", "team+guard_writer": "guard: автор",
             "team+guard": "guard: усі агенти", "team+guard+calc": "guard: усі + обчислення",
             "team+guard+local": "guard: усі + MiniCheck",
             "team+rewrite": "старий підхід"}  # fmt: skip
    table = pd.DataFrame({
        "Чисті й правильні": summary["clean & correct"],
        "Галюцинації": summary["hallucination"],
        "Відмови": summary["abstain"],
        "Токенів на питання": summary["tokens/q"].round(0),
    }).rename(index=names)  # fmt: skip
    metric_columns = st.columns(len(configs))
    for column, config in zip(metric_columns, configs, strict=True):
        delta = None
        if config != "team":
            delta = f"{(summary.at[config, 'clean & correct'] - summary.at['team', 'clean & correct']) * 100:+.0f} в.п."
        column.metric(names[config], f"{summary.at[config, 'clean & correct']:.0%}", delta, help="чисті й правильні")
    st.bar_chart(table[["Чисті й правильні", "Галюцинації"]])
    st.dataframe(table.style.format({"Чисті й правильні": "{:.0%}", "Галюцинації": "{:.0%}", "Відмови": "{:.0%}"}))
    st.caption(f"{frame['id'].nunique()} питань; 95% довірчі інтервали та тести значущості: {RESULTS.with_suffix('')}/")
else:
    st.info("Ще нема результатів. Запустіть експеримент: `python test_workflow/run_experiments.py --only C1`")
