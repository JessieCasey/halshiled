# Experiment protocol

Six experiments answer one question each, split into small runs that each cost at most `--budget` USD
(default 2). All of them run through `test_workflow/run_eval.py` and are analysed by `test_workflow/analyze.py`;
`test_workflow/run_experiments.py` runs them in order.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...                                  # or .env
python test_workflow/run_experiments.py --estimate              # cost of each run (0.6-1.7 USD; about 9 USD for all)
python test_workflow/run_experiments.py --dry-run --limit 4     # offline rehearsal: every code path, no cost
python test_workflow/run_experiments.py --only E1 --limit 10    # pilot: about 0.15 USD
python test_workflow/run_experiments.py --only E1               # one full run, about 1.3 USD
python test_workflow/run_experiments.py --only E1 --tag r2      # a second repeat of it, when the budget allows
python test_workflow/analyze.py results/thesis/e1_single.jsonl results/thesis/e1_single_r2.jsonl --as-repeats
python test_workflow/analyze.py results/thesis/e2a_mas.jsonl results/thesis/e2b_mas.jsonl results/thesis/e2c_mas.jsonl \
    --reference none/none                                  # E2 analysed as one experiment
```

Cost control: the judge defaults to `gpt-4.1-mini` (about 6 times cheaper than `gpt-4o`; E6 checks it
against human labels), runs are estimated before they start and skipped if the estimate exceeds the budget
(`--force` overrides), and every run stops starting new answers once it has spent the budget
(`run_eval.py --max-usd`). A stopped run keeps only the cases every config finished, so comparisons stay
paired. Each run prints what it actually spent.

Each run writes `results/thesis/<run>.jsonl` (one record per answer) and `results/thesis/<run>/` with
`report.md`, CSV tables and PNG plots. Judge verdicts are cached in `results/thesis/judge_cache.sqlite`, so
re-running after a crash or re-analysing costs nothing for answers already graded.

## Questions, experiments, hypotheses

| id | question | design | hypothesis |
|---|---|---|---|
| **E0** | **Does adding the library to an existing multi-agent RAG app, with minimal code, improve it?** | `test_workflow/workflow.py`: retrieve → researcher → analyst → writer, written without halshield; the same app with `guard()`: on every agent with code checks only (`cheap`), on the writer only, on every agent (default `balanced`), plus CalcCheck on the analyst, and the earlier rewrite-everything design for comparison. 92 cases | **H0: guarding every agent lowers hallucination and raises clean & correct significantly, at the cost of one verification call per agent** |
| E1 | Which methods reduce hallucinations in one agent, and at what cost? Does risk-based escalation get most of the benefit cheaply? Does checking arithmetic in code help? | 92-case bench (`bench_large.json`), single agent, 7 configs (repeats via `--tag`) | H1: every level lowers hallucination vs no protection (paired, Holm-corrected). H2: `adaptive` reaches `maximum`'s hallucination rate within the CI at under half its tokens. H3: `CalcCheck` raises c&c on `multi_hop_arithmetic` cases |
| E2 | In a multi-agent graph, where should protection go? How far does an upstream error travel? | planner → researchers → analyst → writer; 7 placements x {no fault, one fault injected between researchers and analyst}, in three runs (E2a-c) | H4: without protection, most injected gold-fact faults reach the final answer. H5: guarding only the output (`exit`, even `exit_max`) contains fewer faults than checking hand-offs against documents (`handoff`, `full`) |
| E3 | Where do the final answers' hallucinations start? | E2's graph, placements none/full, 60 cases, a stage judge grades the findings and the analysis too | H6: a large share of final-answer hallucinations are inherited from upstream agents rather than made by the writer |
| E4 | Do the conclusions hold on public data? | 100 hard HotpotQA questions (distractor setting), single and multi-agent | H7: the ordering of methods from E1 holds (the absolute rates differ) |
| E5 | Do they hold for another generator model? | E1's main configs with `gpt-4.1-nano` | H8: the same ordering |
| E6 | Can the judge be trusted? | 80 stratified answers labelled by hand; the same answers graded by a second judge model | Cohen's kappa ≥ 0.6 between judge and human |

## Metrics

Per answer (see [evaluation.md](evaluation.md) for how each is graded): **hallucinated**, **correct**,
**clean & correct** (the headline metric), **abstained**, **trap hit**, tokens, LLM calls, seconds.

Multi-agent runs add:

- **faults**: the injected fault (`original` → `corrupted`, in which finding, whether it hit a fact of the gold
  answer), whether it **reached the analyst**, **propagated** to the final answer, or was **recovered** (the
  final answer states the right value instead).
- **stage_unsupported** (with `--stage-judge`): unsupported claims in the researchers' findings, the analyst's
  notes and the final answer. A final-answer hallucination **starts** at the first stage that has one; it is
  **inherited** when an upstream stage already had an unsupported claim.

Every answer also records **risk** and **risk_signals** (computed without LLM calls), whatever the config.
That allows an offline simulation of escalation: answer with a cheap config, and wherever its risk reached a
threshold use the expensive config's answer to the same case and run (`analyze.py --adaptive cheap:expensive`).
The real `adaptive` level is cheaper than the simulation because it revises the cheap answer instead of
re-running everything.

## Statistics

Answers to the same case are not independent (a hard case is hard in every run), so the unit of analysis is
the case: per-case means over runs.

- **Confidence intervals**: 95% percentile bootstrap over cases (10,000 resamples).
- **Paired comparison** with the reference config: the mean per-case difference with a bootstrap CI and a
  sign-flip permutation test; p-values are Holm-adjusted across the configs compared. The exact McNemar test
  over (case, run) pairs is reported alongside.
- **Propagation rates** get Wilson intervals (injected faults are independent events).
- **Judge agreement**: Cohen's kappa.

With 92 cases, one case is about 1.1 points: differences smaller than about 5 points will rarely be
significant, so report them as tendencies. One run per config already gives case-level CIs; extra repeats
(`--tag r2`) mainly measure run-to-run spread.

## Fault injection

`--inject between` corrupts one fact in one researcher's finding before the analyst sees it, the way an
upstream agent's hallucination would arrive. The fault is chosen deterministically from the case and run
(same fault for every placement, so placements are compared on identical faults):

1. prefer a fact of the gold answer (a number of it, or a name from the swap list), so the fault matters;
2. a number is moved by 20-60% in the same format (`84,000` → `100,800`; `45 million` → `54 million`);
   years and numbers the question itself states are never touched;
3. a name is swapped for a plausible look-alike (`K3 Lite` → `K3`, `Anneli Saar` → `Rasmus Kivi`).

`--inject inside` corrupts the researcher's own output before its shield sees it, which measures whether an
agent-level shield catches its own agent's error.

## Outputs to use in the thesis

| file | content |
|---|---|
| `<run>/summary_ci.csv` | rates with 95% CIs, tokens, calls, seconds per config |
| `<run>/paired_tests.csv` | differences vs the reference with CIs and corrected p-values |
| `<run>/pareto.png` | hallucination and c&c against tokens per question (log scale) |
| `<run>/adaptive_sweep.csv/.png` | the offline escalation curve |
| `<run>/cascade.csv/.png` | fault propagation by placement |
| `<run>/origins.csv` | where hallucinations start (E3) |
| `<run>/report.md` | all of the above as markdown tables, plus c&c by category and risk-signal AUROC |
| `judge_sample.csv` | E6 sample to label (`judge_validation.py score` then prints kappa) |

## Limits to state

- One judge model grades everything (E6 measures how much that matters).
- The Kestrel bench is synthetic; E4 checks the conclusions on public data, where the traps are natural
  distractor paragraphs rather than designed ones.
- Injected faults are simple (one number or name); real agent errors also include reasoning slips.
- Token prices change; tokens and calls per question are the durable cost measures.
