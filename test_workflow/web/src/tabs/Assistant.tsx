import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowUp, Check, Clock3, X } from "lucide-react";
import { ask, fetchSaved, fetchSavedIndex } from "../api";
import type { Graded, Meta, SavedIndexRow, SavedPair, Side, Step, StreamEvent } from "../types";
import { Diff } from "../components/Diff";
import { Steps } from "../components/Steps";
import { plainText, plural, shownAnswer } from "../util";

const PROTECTIONS = [
  { id: "opt+guardian", label: "Guardian" },
  { id: "opt+guardian+critic", label: "Guardian + критик" },
];

type Source = "saved" | "live" | "demo";

interface SideView {
  steps: Step[];
  result: Graded | null;
  error: string | null;
}

interface Shown {
  question: string;
  source: Source;
  plain: SideView;
  guarded: SideView;
}

const emptySide = (): SideView => ({ steps: [], result: null, error: null });

const helped = (row: SavedIndexRow) =>
  (row.plain.hallucinated && !row.guarded.hallucinated) || (!row.plain.correct && row.guarded.correct);

/** The writer's own text before the guard changed it (null if the guard changed nothing). */
function writerBefore(steps: Step[]): string | null {
  const writer = steps.find((step) => step.agent === "writer");
  const check = writer?.checks.find((c) => c.changed && !c.notes.every((note) => note.startsWith("optimizer")));
  return check ? check.before : null;
}

function fixes(steps: Step[]): number {
  return steps.reduce(
    (sum, step) => sum + step.checks.filter((c) => c.changed && !c.notes.every((n) => n.startsWith("optimizer"))).length,
    0,
  );
}

function fromSaved(pair: SavedPair): Shown {
  const side = (saved: SavedPair["plain"]): SideView =>
    saved ? { steps: saved.steps, result: saved.result, error: null } : { ...emptySide(), error: "Немає цієї відповіді у файлі." };
  return { question: pair.question, source: "saved", plain: side(pair.plain), guarded: side(pair.guarded) };
}

function Verdict({ result, guarded, changes }: { result: Graded; guarded: boolean; changes: number }) {
  const invented = result.unsupported?.length ?? 0;
  return (
    <div className="verdict">
      {result.hallucinated == null ? (
        <span className="mark">не оцінено</span>
      ) : result.hallucinated ? (
        <span className="mark bad">
          <X size={14} strokeWidth={2.6} /> {invented > 1 ? `${invented} ${plural(invented, ["вигадка", "вигадки", "вигадок"])}` : "є вигадка"}
        </span>
      ) : (
        <span className="mark good">
          <Check size={14} strokeWidth={2.6} /> без вигадок
        </span>
      )}
      {result.correct != null && (
        <span className={`mark ${result.correct ? "good" : "bad"}`}>{result.correct ? "відповідь правильна" : "відповідь неповна"}</span>
      )}
      {guarded && changes > 0 && <span className="mark">{`${changes} ${plural(changes, ["правка", "правки", "правок"])}`}</span>}
      <span className="mark quiet">
        <Clock3 size={13} /> {result.seconds.toFixed(1).replace(".", ",")} с
      </span>
    </div>
  );
}

function AnswerColumn({ view, guarded, pending }: { view: SideView; guarded: boolean; pending: boolean }) {
  const before = guarded ? writerBefore(view.steps) : null;
  const answer = view.result?.answer ?? "";
  return (
    <section className={`answer ${guarded ? "guarded" : "plain"}`} aria-busy={pending}>
      <h2 className="answer-title">{guarded ? "З halshield" : "Без захисту"}</h2>
      <Steps steps={view.steps} guarded={guarded} working={pending && !view.result} />
      {view.error ? (
        <p className="answer-empty">{view.error}</p>
      ) : view.result ? (
        <>
          <h3 className="answer-sub">Відповідь клієнту</h3>
          <div className="answer-text">{before && answer ? <Diff before={plainText(before)} after={plainText(answer)} /> : shownAnswer(answer)}</div>
          <Verdict result={view.result} guarded={guarded} changes={fixes(view.steps)} />
          {!guarded && (view.result.unsupported?.length ?? 0) > 0 && (
            <details className="more">
              <summary>Що вигадано</summary>
              <ul>
                {view.result.unsupported!.map((claim) => (
                  <li key={claim}>{claim}</li>
                ))}
              </ul>
            </details>
          )}
        </>
      ) : (
        pending && (
          <div className="answer-wait">
            <i />
            <i />
            <i />
          </div>
        )
      )}
    </section>
  );
}

function SavedDrawer({
  open,
  protection,
  onClose,
  onPick,
}: {
  open: boolean;
  protection: string;
  onClose: () => void;
  onPick: (row: SavedIndexRow) => void;
}) {
  const [rows, setRows] = useState<SavedIndexRow[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [onlyHelped, setOnlyHelped] = useState(true);
  const [query, setQuery] = useState("");

  useEffect(() => {
    setRows(null);
    setFailed(false);
    fetchSavedIndex(protection).then(setRows, () => {
      setRows([]);
      setFailed(true);
    });
  }, [protection]);

  useEffect(() => {
    if (!open) return;
    const close = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [open, onClose]);

  const shown = (rows ?? []).filter(
    (row) => (!onlyHelped || helped(row)) && row.question.toLowerCase().includes(query.trim().toLowerCase()),
  );
  const helpedCount = (rows ?? []).filter(helped).length;

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div className="scrim" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
          <motion.aside
            className="drawer"
            role="dialog"
            aria-label="Збережені відповіді"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 380, damping: 40 }}
          >
            <div className="drawer-head">
              <h2>Збережені відповіді</h2>
              <button className="icon" onClick={onClose} aria-label="Закрити">
                <X size={18} />
              </button>
            </div>
            <p className="drawer-sub">Справжні відповіді з останнього експерименту, оцінені суддею.</p>
            <div className="segmented small">
              <button aria-pressed={onlyHelped} onClick={() => setOnlyHelped(true)}>
                Де допоміг ({helpedCount})
              </button>
              <button aria-pressed={!onlyHelped} onClick={() => setOnlyHelped(false)}>
                Усі ({rows?.length ?? 0})
              </button>
            </div>
            <input className="search" placeholder="Пошук питання" value={query} onChange={(e) => setQuery(e.target.value)} />
            <ul className="saved-list">
              {rows === null && <li className="answer-empty">Завантаження…</li>}
              {failed && (
                <li className="answer-empty">
                  Сервер не віддає збережені відповіді. Перезапустіть python test_workflow/server.py, щоб він підхопив
                  нову версію.
                </li>
              )}
              {!failed && rows !== null && rows.length === 0 && (
                <li className="answer-empty">У results/thesis немає результатів C1. Запустіть експерименти.</li>
              )}
              {rows !== null && rows.length > 0 && shown.length === 0 && <li className="answer-empty">Нічого не знайдено.</li>}
              {shown.map((row) => (
                <li key={row.id}>
                  <button onClick={() => onPick(row)}>
                    <span className="saved-q">{row.question}</span>
                    <span className="saved-meta">
                      <span className={`dot ${row.plain.hallucinated ? "bad" : "good"}`} title={row.plain.hallucinated ? "Без захисту: вигадка" : "Без захисту: без вигадок"} />
                      <span className="arrow" aria-hidden>
                        ›
                      </span>
                      <span className={`dot ${row.guarded.hallucinated ? "bad" : "good"}`} title={row.guarded.hallucinated ? "З halshield: вигадка" : "З halshield: без вигадок"} />
                      {row.category_label}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}

export default function Assistant({ meta }: { meta: Meta | null }) {
  const [protection, setProtection] = useState(PROTECTIONS[0].id);
  const [text, setText] = useState("");
  const [shown, setShown] = useState<Shown | null>(null);
  const [pending, setPending] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [index, setIndex] = useState<SavedIndexRow[]>([]);
  const abort = useRef<AbortController | null>(null);
  const live = Boolean(meta?.modes.find((mode) => mode.id === "live")?.available);

  useEffect(() => {
    fetchSavedIndex(protection).then(setIndex, () => setIndex([]));
  }, [protection]);

  const suggestions = useMemo(() => index.filter(helped).slice(0, 3), [index]);
  const savedId = useRef<string | null>(null);

  // Switching Guardian / Guardian + критик re-opens the saved answer for the other variant.
  useEffect(() => {
    if (savedId.current) void openSaved(savedId.current);
  }, [protection]);

  async function openSaved(id: string) {
    abort.current?.abort();
    setDrawer(false);
    setError(null);
    setPending(false);
    try {
      const pair = await fetchSaved(id, protection);
      savedId.current = id;
      setText(pair.question);
      setShown(fromSaved(pair));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function submit(question: string) {
    const trimmed = question.trim();
    if (!trimmed || pending) return;
    // With a key every typed question goes to the model; without one, a known question opens its saved answer.
    const saved = index.find((row) => row.question.trim().toLowerCase() === trimmed.toLowerCase());
    if (saved && !live) return openSaved(saved.id);
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    savedId.current = null;
    const source: Source = live ? "live" : "demo";
    setError(null);
    setPending(true);
    setShown({ question: trimmed, source, plain: emptySide(), guarded: emptySide() });
    const update = (side: Side, change: (view: SideView) => SideView) =>
      setShown((current) => (current ? { ...current, [side]: change(current[side]) } : current));
    try {
      await ask(
        { question: trimmed, mode: source, protection, case_id: null },
        (event: StreamEvent) => {
          if (event.type === "step") {
            const { type: _t, side, ...step } = event;
            update(side, (view) => ({ ...view, steps: [...view.steps.filter((s) => s.agent !== step.agent), step as Step] }));
          } else if (event.type === "result") update(event.side, (view) => ({ ...view, result: event.result }));
          else if (event.type === "error") update(event.side, (view) => ({ ...view, error: event.message }));
        },
        controller.signal,
      );
    } catch (e) {
      if ((e as Error).name !== "AbortError") setError((e as Error).message);
    } finally {
      if (abort.current === controller) setPending(false);
    }
  }

  return (
    <div className="assistant">
      <div className="ask-head">
        <h1>Запитайте про Kestrel Robotics</h1>
        <button className="ghost" onClick={() => setDrawer(true)}>
          Збережені відповіді
        </button>
      </div>

      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault();
          void submit(text);
        }}
      >
        <textarea
          rows={2}
          value={text}
          placeholder="Наприклад: скільки летить K3 на одному заряді?"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void submit(text);
            }
          }}
          aria-label="Питання"
        />
        <div className="composer-row">
          <div className="segmented" role="group" aria-label="Захист">
            {PROTECTIONS.map((option) => (
              <button type="button" key={option.id} aria-pressed={protection === option.id} onClick={() => setProtection(option.id)}>
                {option.label}
              </button>
            ))}
          </div>
          <button className="send" type="submit" disabled={!text.trim() || pending} aria-label="Запитати">
            <ArrowUp size={19} strokeWidth={2.4} />
          </button>
        </div>
      </form>

      {!shown && suggestions.length > 0 && (
        <div className="suggestions">
          {suggestions.map((row) => (
            <button key={row.id} onClick={() => openSaved(row.id)}>
              {row.question}
            </button>
          ))}
        </div>
      )}

      {error && <p className="notice">{error}</p>}

      {shown && (
        <>
          <p className="source">
            {shown.source === "saved"
              ? "Збережена відповідь з останнього експерименту."
              : shown.source === "live"
                ? "Відповідь наживо, модель OpenAI."
                : "Демо: сервер не знайшов OPENAI_API_KEY (.env у halshield/ або поруч), відповіді імітовані."}
          </p>
          <div className="answers">
            <AnswerColumn view={shown.plain} guarded={false} pending={pending} />
            <AnswerColumn view={shown.guarded} guarded pending={pending} />
          </div>
        </>
      )}

      <SavedDrawer open={drawer} protection={protection} onClose={() => setDrawer(false)} onPick={(row) => openSaved(row.id)} />
    </div>
  );
}
