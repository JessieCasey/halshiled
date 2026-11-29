import { useEffect, useState } from "react";
import { fetchResults } from "../api";
import type { Results, SummaryRow } from "../types";

const GUARDS = [
  { config: "team+opt+guardian", label: "Guardian" },
  { config: "team+opt+guardian+critic", label: "Guardian + критик" },
];

const pct = (value: number | null | undefined) => (value == null ? "—" : `${Math.round(value * 100)}%`);

function row(rows: SummaryRow[] | undefined, config: string) {
  return rows?.find((r) => r.config.split("/")[0] === config);
}

function Bars({ rows, guard, metric }: { rows: SummaryRow[]; guard: string; metric: "halluc" | "cc" }) {
  const shown = ["team", ...GUARDS.map((g) => g.config)]
    .map((config) => row(rows, config))
    .filter((r): r is SummaryRow => Boolean(r));
  return (
    <div className="bars">
      {shown.map((r) => {
        const value = r[metric];
        const name = r.config === "team" ? "Без захисту" : GUARDS.find((g) => g.config === r.config)?.label;
        const tone = r.config === "team" ? "base" : r.config === guard ? "on" : "off";
        return (
          <div className="bar-row" key={r.config}>
            <span className="bar-name">{name}</span>
            <div className="bar-track">
              <div className={`bar-fill ${tone}`} style={{ width: `${value * 100}%` }} />
            </div>
            <span className="bar-value">{pct(value)}</span>
          </div>
        );
      })}
    </div>
  );
}

export default function ResultsTab() {
  const [data, setData] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [guard, setGuard] = useState(GUARDS[0].config);

  useEffect(() => {
    fetchResults().then(setData, (e: Error) => setError(e.message));
  }, []);

  if (error) return <p className="notice">Не вдалося завантажити результати: {error}</p>;
  if (!data) return <p className="answer-empty">Завантаження…</p>;
  if (!data.C1) return <p className="notice">Результатів ще немає. Запустіть python test_workflow/run_experiments.py</p>;

  const c1 = data.C1;
  const base = row(c1.summary, "team");
  const ours = row(c1.summary, guard);
  const significant = c1.paired.find((p) => p.metric === "halluc" && p.config === guard)?.significant;
  const cascade = data.C2?.cascade ?? [];
  const reach = (config: string) => cascade.find((r) => r.placement === config)?.propagated;
  const hotBase = row(data.C3?.summary, "team");
  const hotOurs = row(data.C3?.summary, guard);
  const extraUsd = base && ours ? (ours.usd - base.usd) * 1000 : null;
  const extraSec = base && ours && base.seconds != null && ours.seconds != null ? ours.seconds - base.seconds : null;

  return (
    <div className="results">
      <div className="results-head">
        <h1>Що змінює halshield</h1>
        <div className="segmented" role="group" aria-label="Варіант захисту">
          {GUARDS.map((g) => (
            <button key={g.config} aria-pressed={guard === g.config} onClick={() => setGuard(g.config)}>
              {g.label}
            </button>
          ))}
        </div>
      </div>

      <div className="figures">
        <figure>
          <div className="figure-value">
            <s>{pct(base?.halluc)}</s> {pct(ours?.halluc)}
          </div>
          <figcaption>відповідей із вигадкою{significant ? ", різниця статистично значуща" : ""}</figcaption>
        </figure>
        <figure>
          <div className="figure-value">
            <s>{pct(reach("team"))}</s> {pct(reach(guard))}
          </div>
          <figcaption>помилок агента доходять до клієнта</figcaption>
        </figure>
        <figure>
          <div className="figure-value plain">
            +{extraUsd == null ? "—" : `$${extraUsd.toFixed(2).replace(".", ",")}`}
          </div>
          <figcaption>
            на 1 000 питань{extraSec != null ? ` і +${extraSec.toFixed(1).replace(".", ",")} с на відповідь` : ""}
          </figcaption>
        </figure>
      </div>

      <section className="chart">
        <h2>Відповіді з вигадкою</h2>
        <Bars rows={c1.summary} guard={guard} metric="halluc" />
        <h2>Правильні й без вигадок</h2>
        <Bars rows={c1.summary} guard={guard} metric="cc" />
      </section>

      {hotBase && hotOurs && (
        <p className="aside-note">
          На відкритих даних HotpotQA ({data.C3?.cases} питань з Вікіпедії) вигадок {pct(hotBase.halluc)} без захисту і{" "}
          {pct(hotOurs.halluc)} з ним.
        </p>
      )}

      <p className="footnote">
        {c1.cases} питань про Kestrel Robotics, агенти на gpt-4o-mini, відповіді оцінює суддя gpt-4.1-mini. Значущість:
        парний перестановочний тест з поправкою Холма, p &lt; 0,05.
      </p>
    </div>
  );
}
