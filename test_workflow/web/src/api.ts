import type { Meta, Question, Results, SavedIndexRow, SavedPair, StreamEvent } from "./types";

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

export const fetchMeta = () => getJson<Meta>("/api/meta");
export const fetchQuestions = () => getJson<Question[]>("/api/questions");
export const fetchResults = () => getJson<Results>("/api/results");
export const fetchSavedIndex = (protection: string) =>
  getJson<SavedIndexRow[]>(`/api/saved_index?protection=${encodeURIComponent(protection)}`);
export const fetchSaved = (caseId: string, protection: string) =>
  getJson<SavedPair>(`/api/saved?case_id=${encodeURIComponent(caseId)}&protection=${encodeURIComponent(protection)}`);

/** POST /api/ask and call `onEvent` for every NDJSON line as it arrives. */
export async function ask(
  body: { question: string; case_id?: string | null; mode: string; protection: string },
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail ?? `${response.status} ${response.statusText}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline: number;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line) onEvent(JSON.parse(line) as StreamEvent);
    }
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer) as StreamEvent);
}
