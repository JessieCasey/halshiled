import { useEffect, useState } from "react";
import { motion } from "framer-motion";

/* One fact travels through the app twice: as written, and with halshield. The K3 flies 52 minutes (2021 spec);
   an old 2019 press release says 45, and the researcher picks the old figure. */

const X = { q: 178, opt: 296, ret: 414, res: 532, s1: 626, ana: 720, wri: 838, s2: 932, cli: 1036 };
const LANE = { plain: 96, guarded: 226 };
const NODE_W = 104;
const NODE_H = 40;

type Tone = "neutral" | "bad" | "good";
type Key = keyof typeof X;

const NODES: { key: Key; label: string; lanes: ("plain" | "guarded")[] }[] = [
  { key: "q", label: "Питання", lanes: ["plain", "guarded"] },
  { key: "opt", label: "Оптимізатор", lanes: ["guarded"] },
  { key: "ret", label: "Пошук", lanes: ["plain", "guarded"] },
  { key: "res", label: "Дослідник", lanes: ["plain", "guarded"] },
  { key: "ana", label: "Аналітик", lanes: ["plain", "guarded"] },
  { key: "wri", label: "Автор", lanes: ["plain", "guarded"] },
  { key: "cli", label: "Клієнт", lanes: ["plain", "guarded"] },
];

const PATH: Record<"plain" | "guarded", { at: Key; label: string; tone: Tone }[]> = {
  plain: [
    { at: "q", label: "?", tone: "neutral" },
    { at: "ret", label: "52 і 45", tone: "neutral" },
    { at: "res", label: "45 хв", tone: "bad" },
    { at: "ana", label: "45 хв", tone: "bad" },
    { at: "wri", label: "45 хв", tone: "bad" },
    { at: "cli", label: "45 хв", tone: "bad" },
  ],
  guarded: [
    { at: "q", label: "?", tone: "neutral" },
    { at: "opt", label: "?", tone: "neutral" },
    { at: "ret", label: "52 і 45", tone: "neutral" },
    { at: "res", label: "45 хв", tone: "bad" },
    { at: "s1", label: "52 хв", tone: "good" },
    { at: "ana", label: "52 хв", tone: "good" },
    { at: "wri", label: "52 хв", tone: "good" },
    { at: "s2", label: "52 хв", tone: "good" },
    { at: "cli", label: "52 хв", tone: "good" },
  ],
};

const CAPTIONS = [
  "Клієнт питає, скільки летить K3 на одному заряді.",
  "Оптимізатор прибирає з питання зайве.",
  "Пошук знаходить специфікацію (52 хв, 2021) і старий прес-реліз (45 хв, 2019).",
  "Дослідник бере стару цифру. Без захисту аналітик їй довіряє.",
  "Guardian звіряє нотатки з документами й замінює 45 на 52.",
  "Аналітик працює вже з правильним фактом.",
  "Автор пише відповідь клієнту.",
  "Guardian перевіряє фінальну відповідь і хибні передумови в питанні.",
  "Без захисту клієнт чує 45 хвилин. З halshield — 52.",
];

const TONE: Record<Tone, { fill: string; text: string }> = {
  neutral: { fill: "#ffffff", text: "#1b2433" },
  bad: { fill: "#fbeae7", text: "#c8402f" },
  good: { fill: "#e3f2ec", text: "#1e7a5f" },
};

function Shield({ x, y, active }: { x: number; y: number; active: boolean }) {
  return (
    <g transform={`translate(${x - 13} ${y - 15})`}>
      <motion.path
        d="M13 1 25 5.4v8.2c0 6.9-4.9 12.1-12 14.9C5.9 25.7 1 20.5 1 13.6V5.4z"
        initial={false}
        animate={{ fill: active ? "#1e7a5f" : "#ffffff" }}
        stroke="#1e7a5f"
        strokeWidth={1.6}
      />
      <motion.path d="m8 14 3.6 3.6 6.8-7" fill="none" strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" initial={false} animate={{ stroke: active ? "#ffffff" : "#1e7a5f" }} />
    </g>
  );
}

function Token({ lane, tick }: { lane: "plain" | "guarded"; tick: number }) {
  const guardedAt = PATH.guarded[Math.min(tick, PATH.guarded.length - 1)].at;
  const path = PATH[lane];
  const current = lane === "guarded" ? path[Math.min(tick, path.length - 1)] : [...path].reverse().find((p) => X[p.at] <= X[guardedAt])!;
  const tone = TONE[current.tone];
  const y = LANE[lane] - NODE_H / 2 - 22;
  return (
    <motion.g initial={false} animate={{ x: X[current.at], y }} transition={{ type: "spring", stiffness: 90, damping: 17 }}>
      <motion.rect x={-34} y={-13} width={68} height={26} rx={13} initial={false} animate={{ fill: tone.fill }} stroke={current.tone === "neutral" ? "#c9cdd4" : "none"} />
      <text y={5} textAnchor="middle" className="token-text" fill={tone.text}>
        {current.label}
      </text>
    </motion.g>
  );
}

function Diagram() {
  const [tick, setTick] = useState(0);
  const last = PATH.guarded.length - 1;

  useEffect(() => {
    const timer = setTimeout(() => setTick(tick >= last ? 0 : tick + 1), tick >= last ? 4200 : 1700);
    return () => clearTimeout(timer);
  }, [tick, last]);

  const passed = (key: Key) => X[key] <= X[PATH.guarded[tick].at];

  return (
    <figure className="diagram">
      <div className="diagram-scroll">
      <svg viewBox="0 0 1100 290" role="img" aria-label="Як помилка проходить через агентів без halshield і з ним">
        {(["plain", "guarded"] as const).map((lane) => {
          const keys = NODES.filter((n) => n.lanes.includes(lane)).map((n) => n.key);
          const y = LANE[lane];
          return (
            <g key={lane}>
              <text x={12} y={y + 5} className={`lane-label ${lane}`}>
                {lane === "plain" ? "Без halshield" : "З halshield"}
              </text>
              {keys.slice(1).map((key, i) => (
                <line key={key} x1={X[keys[i]] + NODE_W / 2} x2={X[key] - NODE_W / 2} y1={y} y2={y} className="edge" />
              ))}
              {NODES.filter((n) => n.lanes.includes(lane)).map((n) => {
                const done = passed(n.key) && tick > 0;
                const outcome = n.key === "cli" && tick === last;
                const fill = outcome ? (lane === "plain" ? "#fbeae7" : "#e3f2ec") : "#ffffff";
                return (
                  <g key={n.key}>
                    <motion.rect
                      x={X[n.key] - NODE_W / 2}
                      y={y - NODE_H / 2}
                      width={NODE_W}
                      height={NODE_H}
                      rx={10}
                      initial={false}
                      animate={{ fill, stroke: done ? "#1b2433" : "#d5d9df" }}
                      strokeWidth={1.2}
                    />
                    <text x={X[n.key]} y={y + 5} textAnchor="middle" className="node-text">
                      {n.label}
                    </text>
                  </g>
                );
              })}
              {lane === "guarded" && (
                <>
                  <Shield x={X.s1} y={y} active={tick >= 4} />
                  <Shield x={X.s2} y={y} active={tick >= 7} />
                </>
              )}
              <Token lane={lane} tick={tick} />
            </g>
          );
        })}
      </svg>
      </div>
      <figcaption>
        <span className="step-count">
          {tick + 1}/{last + 1}
        </span>
        {CAPTIONS[tick]}
      </figcaption>
    </figure>
  );
}

const PARTS = [
  { name: "Оптимізатор", text: "Дешева модель прибирає з питання й передач між агентами зайве. Числа й назви код перевіряє: їх не втратити." },
  { name: "Перевірка тверджень", text: "Код звіряє кожне речення з документами: числа, назви, схожі продукти, застарілі дані. Модель дивиться лише на підозрілі." },
  { name: "Хибна передумова", text: "Якщо питання вже містить неправду («чому K3 зняли з продажу?»), відповідь її виправляє, а не підтримує." },
  { name: "Критик", text: "Модель за один виклик переглядає всі речення разом. Правки, як і всюди, вносить код, тож текст не переписується." },
];

const CODE = `optimizer = PromptOptimizer()
guardian = Guardian(docs)

graph.add_node("optimize", optimizer.node("question"))
researcher = guardian.wrap(researcher, answer="notes")
writer = guardian.wrap(writer, final=True)`;

export default function Flow() {
  return (
    <div className="flow">
      <h1>Як помилка проходить через агентів</h1>
      <Diagram />
      <div className="parts">
        {PARTS.map((part) => (
          <div key={part.name}>
            <h2>{part.name}</h2>
            <p>{part.text}</p>
          </div>
        ))}
      </div>
      <div className="code-block">
        <h2>Підключення до готового графа LangGraph</h2>
        <pre>{CODE}</pre>
      </div>
    </div>
  );
}
