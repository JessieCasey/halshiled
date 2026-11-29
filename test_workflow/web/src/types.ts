export type Mode = "saved" | "demo" | "live";
export type Side = "plain" | "guarded";
export type Agent = "retrieve" | "researcher" | "analyst" | "writer";

export interface ModeInfo {
  id: Mode;
  label: string;
  available: boolean;
  hint: string;
}

export interface ProtectionInfo {
  id: string;
  label: string;
  hint: string;
  config: string;
  saved: boolean;
}

export interface Meta {
  modes: ModeInfo[];
  protections: ProtectionInfo[];
  results: Record<string, boolean>;
  results_dir: string;
  saved_cases: string[];
  categories: Record<string, string>;
}

export interface Question {
  id: string;
  category: string;
  category_label: string;
  question: string;
  gold: string;
  traps: string[];
  answerable: boolean;
}

export type DiffOp = ["eq" | "del" | "ins", string];

export interface Check {
  agent: string;
  before: string;
  after: string;
  notes: string[];
  changed: boolean;
  diff: DiffOp[];
}

export interface Doc {
  id: string;
  text: string;
}

export interface Step {
  agent: Agent;
  text: string;
  checks: Check[];
  docs?: Doc[];
}

export interface Graded {
  answer: string;
  hallucinated: boolean | null;
  correct: boolean | null;
  abstained?: boolean | null;
  unsupported?: string[];
  missing_facts?: string[];
  forbidden_hits?: string[];
  tokens: number;
  calls: number;
  seconds: number;
  cost_usd: number;
  changes?: number;
}

export interface SavedSide {
  config: string;
  run: number;
  steps: Step[];
  result: Graded;
}

export interface SavedPair {
  case_id: string;
  question: string;
  protection: string;
  config: string;
  plain: SavedSide | null;
  guarded: SavedSide | null;
}

export type StreamEvent =
  | { type: "start"; mode: string; protection: string }
  | ({ type: "step"; side: Side } & Step)
  | { type: "grading"; side: Side }
  | { type: "result"; side: Side; result: Graded }
  | { type: "error"; side: Side; message: string }
  | { type: "done" };

export interface SummaryRow {
  config: string;
  label: string;
  answers: number;
  cases: number;
  cc: number;
  cc_lo: number;
  cc_hi: number;
  halluc: number;
  halluc_lo: number;
  halluc_hi: number;
  abstain: number;
  tokens: number;
  calls: number;
  seconds?: number;
  usd: number;
}

export interface PairedRow {
  metric: "c&c" | "halluc";
  config: string;
  label: string;
  delta_pp: number;
  lo_pp: number;
  hi_pp: number;
  cases_pm: string;
  p_holm: number;
  significant: boolean;
}

export interface Experiment {
  configs: string[];
  reference: string;
  cases: number;
  runs: number;
  answers: number;
  summary: SummaryRow[];
  paired: PairedRow[];
}

export interface CategoryRow {
  category: string;
  label: string;
  cases: number;
  values: Record<string, number | null>;
}

export interface Example {
  id: string;
  category: string;
  category_label: string;
  question: string;
  gold: string | null;
  config: string;
  config_label: string;
  plain: Partial<Graded>;
  guarded: Partial<Graded>;
  changes: number;
}

export interface CascadeRow {
  placement: string;
  label: string;
  faults: number;
  gold_faults: number;
  propagated: number | null;
  recovered: number | null;
  reached_analyst: number | null;
  cc_with_fault: number | null;
  cc_without: number | null;
}

export interface Results {
  dir: string;
  files: Record<string, boolean>;
  C1?: Experiment & { by_category: CategoryRow[]; examples: Example[] };
  C2?: Experiment & { cascade: CascadeRow[] };
  C3?: Experiment;
}

export interface SavedIndexRow {
  id: string;
  question: string;
  category_label: string;
  plain: { hallucinated: boolean; correct: boolean };
  guarded: { hallucinated: boolean; correct: boolean };
}
