import { useEffect, useState } from "react";
import { MotionConfig } from "framer-motion";
import { fetchMeta } from "./api";
import type { Meta } from "./types";
import { Logo } from "./components/Logo";
import Assistant from "./tabs/Assistant";
import ResultsTab from "./tabs/Results";
import Flow from "./tabs/Flow";

type Tab = "assistant" | "flow" | "results";

const TABS: { id: Tab; label: string }[] = [
  { id: "assistant", label: "Асистент" },
  { id: "flow", label: "Як це працює" },
  { id: "results", label: "Результати" },
];

function initialTab(): Tab {
  const hash = window.location.hash.replace("#", "");
  return TABS.find((tab) => tab.id === hash)?.id ?? "assistant";
}

export default function App() {
  const [tab, setTab] = useState<Tab>(initialTab);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    fetchMeta().then(setMeta, () => setOffline(true));
  }, []);

  useEffect(() => {
    window.location.hash = tab;
  }, [tab]);

  return (
    <MotionConfig reducedMotion="user">
      <header className="bar">
        <div className="brand">
          <Logo size={26} />
          halshield
        </div>
        <nav className="tabs" aria-label="Розділи">
          {TABS.map(({ id, label }) => (
            <button key={id} className="tab" aria-current={tab === id ? "page" : undefined} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>
      <main className="page">
        {offline && <p className="notice">Сервер не відповідає. Запустіть python test_workflow/server.py і оновіть сторінку.</p>}
        {tab === "assistant" && <Assistant meta={meta} />}
        {tab === "flow" && <Flow />}
        {tab === "results" && <ResultsTab />}
      </main>
    </MotionConfig>
  );
}
