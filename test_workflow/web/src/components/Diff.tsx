/** Word-level diff of two texts, shown like a proofreader's edit: struck words in red, new words in green. */

type Op = ["eq" | "del" | "ins", string];

/** Words (with their inner digits, commas and apostrophes), spaces and single punctuation marks. */
const TOKEN = /\s+|[\p{L}\p{N}](?:[\p{L}\p{N}'’.,%-]*[\p{L}\p{N}%])?|[^\s\p{L}\p{N}]/gu;

function tokens(text: string): string[] {
  return text.match(TOKEN) ?? [];
}

/** Longest-common-subsequence diff over words (answers are a few hundred words: fast enough). */
export function wordDiff(before: string, after: string): Op[] {
  const a = tokens(before);
  const b = tokens(after);
  const n = a.length;
  const m = b.length;
  const lcs: Uint16Array[] = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  // Any run of spaces equals any other: a check that only re-spaced the text has changed nothing.
  const same = (x: string, y: string) => x === y || (/^\s+$/.test(x) && /^\s+$/.test(y));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--) lcs[i][j] = same(a[i], b[j]) ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
  const ops: Op[] = [];
  const push = (op: Op[0], text: string) => {
    const last = ops[ops.length - 1];
    if (last && last[0] === op) last[1] += text;
    else ops.push([op, text]);
  };
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (same(a[i], b[j])) {
      push("eq", b[j]);
      i++;
      j++;
    } else if (lcs[i + 1][j] >= lcs[i][j + 1]) push("del", a[i++]);
    else push("ins", b[j++]);
  }
  while (i < n) push("del", a[i++]);
  while (j < m) push("ins", b[j++]);
  return ops;
}

const CONTEXT = 90; // characters of unchanged text kept around a change when condensed

function condensed(text: string, first: boolean, last: boolean): string {
  if (text.length <= CONTEXT * 2 + 20) return text;
  const head = first ? "" : text.slice(0, CONTEXT).replace(/\s+\S*$/, "");
  const tail = last ? "" : text.slice(-CONTEXT).replace(/^\S*\s+/, "");
  return `${head}${head ? " " : ""}…${tail ? " " : ""}${tail}`;
}

/** `condense`: keep only the changes and a little text around them (for long agent notes). */
export function Diff({ before, after, condense = false }: { before: string; after: string; condense?: boolean }) {
  const ops = wordDiff(before, after);
  return (
    <>
      {ops.map(([op, text], index) => {
        if (op === "eq") return <span key={index}>{condense ? condensed(text, index === 0, index === ops.length - 1) : text}</span>;
        if (!text.trim()) return <span key={index}>{op === "ins" ? text : ""}</span>;
        return op === "del" ? (
          <del key={index} title="Прибрано halshield">
            {text}
          </del>
        ) : (
          <ins key={index} title="Виправлено halshield">
            {text}
          </ins>
        );
      })}
    </>
  );
}
