export const ABSTAIN_MSG = "Not enough information to answer.";

export function shownAnswer(answer: string | undefined): string {
  if (!answer) return "—";
  return answer.trim() === ABSTAIN_MSG ? "Недостатньо інформації для відповіді." : plainText(answer);
}

const intFormat = new Intl.NumberFormat("uk-UA");

export const fmtInt = (value: number | null | undefined) => (value == null ? "—" : intFormat.format(Math.round(value)));

export const fmtSeconds = (value: number | null | undefined) =>
  value == null ? "—" : `${value < 10 ? value.toFixed(1).replace(".", ",") : Math.round(value)} с`;

export function fmtUsd(value: number | null | undefined): string {
  if (value == null) return "—";
  if (value === 0) return "0 $";
  if (value < 0.01) return `${(value * 100).toFixed(2).replace(".", ",")} ¢`;
  return `${value.toFixed(3).replace(".", ",")} $`;
}

/** 0.4567 -> "46" (percent without the sign). */
export const pct = (value: number | null | undefined) => (value == null ? "—" : `${Math.round(value * 100)}`);

export const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** Plain text from the agents' light markdown: no **bold**, __bold__, `code` marks or heading hashes. */
export function plainText(text: string): string {
  return text
    .replace(/\*\*|__|`/g, "")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/** Ukrainian plural: plural(2, ["правка", "правки", "правок"]) -> "правки". */
export function plural(n: number, [one, few, many]: [string, string, string]): string {
  const tens = n % 100;
  const units = n % 10;
  if (tens >= 11 && tens <= 14) return many;
  if (units === 1) return one;
  if (units >= 2 && units <= 4) return few;
  return many;
}
