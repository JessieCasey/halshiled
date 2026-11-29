import { useState } from "react";
import { ChevronDown } from "lucide-react";
import type { Check, Step } from "../types";
import { Diff } from "./Diff";
import { plainText } from "../util";

const ORDER = ["retrieve", "researcher", "analyst", "writer"] as const;
const NAMES: Record<string, string> = { retrieve: "Пошук", researcher: "Дослідник", analyst: "Аналітик", writer: "Автор" };

/** The guard's own changes (the optimizer only shortens what an agent reads, it never edits a text). */
export const guardChanges = (step: Step | undefined): Check[] =>
  (step?.checks ?? []).filter((c) => c.changed && !c.notes.every((note) => note.startsWith("optimizer")));

/** A guard note in plain Ukrainian: "claim_check: removed 'X' (not supported by the documents)" -> "Прибрано: X". */
export function readableNote(note: string): string {
  const body = note.replace(/^(claim_check|critic|premise_check|guard): /, "");
  const removed = body.match(/^removed '(.*)' \((.*)\)$/s);
  if (removed) return `Прибрано: «${removed[1]}»`;
  const fixed = body.match(/^fixed '(.*)' -> '(.*)' \((.*)\)$/s);
  if (fixed) return `Виправлено за документами: «${fixed[2]}»`;
  if (body.startsWith("false premise corrected")) return `Хибна передумова: ${body.replace(/^false premise corrected \(?/, "").replace(/\)$/, "")}`;
  return body;
}

function preview(step: Step): string {
  if (step.agent === "retrieve") return `${step.docs?.length ?? 0} документи`;
  return plainText(step.text).replace(/\s+/g, " ");
}

function Row({ name, step, open, onToggle, working }: { name: string; step?: Step; open: boolean; onToggle: () => void; working: boolean }) {
  const changes = guardChanges(step);
  const first = changes[0];
  const last = changes[changes.length - 1];
  return (
    <li className={`step ${changes.length ? "changed" : ""} ${step ? "" : "waiting"}`}>
      <button className="step-head" onClick={onToggle} disabled={!step} aria-expanded={open}>
        <span className="step-name">{name}</span>
        <span className="step-preview">{step ? preview(step) : working ? "працює…" : ""}</span>
        {changes.length > 0 && <span className="step-flag">виправлено</span>}
        {step && <ChevronDown size={15} className="step-chevron" />}
      </button>
      {open && step && (
        <div className="step-body">
          {step.agent === "retrieve" ? (
            <ul className="docs">
              {(step.docs ?? []).map((doc) => (
                <li key={doc.id + doc.text.slice(0, 20)}>
                  <b>{doc.id}</b> {doc.text}
                </li>
              ))}
            </ul>
          ) : (
            <>
              <p className="step-text">
                {first ? <Diff before={plainText(first.before)} after={plainText(last.after)} condense /> : plainText(step.text)}
              </p>
              {changes.flatMap((c) => c.notes).slice(0, 5).map((note) => (
                <p key={note} className="step-note">
                  {readableNote(note)}
                </p>
              ))}
            </>
          )}
        </div>
      )}
    </li>
  );
}

/** The agents' steps, one line each; in the protected app the steps the guard changed start open. */
export function Steps({ steps, guarded, working }: { steps: Step[]; guarded: boolean; working: boolean }) {
  const byAgent = new Map(steps.map((step) => [step.agent, step]));
  const [toggled, setToggled] = useState<Record<string, boolean>>({});
  const next = ORDER.find((agent) => !byAgent.has(agent));
  return (
    <ol className="steps">
      {ORDER.map((agent) => {
        const step = byAgent.get(agent);
        const open = toggled[agent] ?? (guarded && guardChanges(step).length > 0 && agent !== "writer");
        return (
          <Row
            key={agent}
            name={NAMES[agent]}
            step={step}
            open={open}
            working={working && next === agent}
            onToggle={() => setToggled({ ...toggled, [agent]: !open })}
          />
        );
      })}
    </ol>
  );
}
