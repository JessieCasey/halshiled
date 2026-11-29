"""Statistics, plots and thesis-ready tables from one or more results files of run_eval.py.

python test_workflow/analyze.py results/levels.jsonl                         # CIs, paired tests, Pareto plot
python test_workflow/analyze.py results/levels.jsonl --reference baseline --out-dir results/analysis
python test_workflow/analyze.py results/levels.jsonl --adaptive minimal:maximum    # offline escalation sweep
python test_workflow/analyze.py results/mas.jsonl                            # + cascade / fault propagation tables

Several files are concatenated (e.g. two models): configs then get the file's stem as a prefix if they clash.
Writes report.md, the tables as CSV and PNG plots into --out-dir (default: next to the first file).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import _bootstrap  # noqa: F401 - finds halshield/src without an install
import numpy as np
import pandas as pd

from evaluation import EvalReport
from evaluation.stats import bootstrap_mean, holm, paired_test, wilson

METRICS = {"clean_and_correct": "clean & correct", "hallucinated": "hallucination", "abstained": "abstain"}
STAGES = ("researcher", "analyst", "writer")


def load(paths: Sequence[Path], as_repeats: bool = False) -> pd.DataFrame:
    """Load and concatenate results files.

    By default clashing config names get the file stem as a prefix (e.g. two models). With `as_repeats`,
    the files are repeats of the same run: their run numbers are shifted so they count as further runs.
    """
    frames = []
    seen: set[str] = set()
    next_run = 0
    for path in paths:
        frame = pd.DataFrame(EvalReport.load_records(path))
        if as_repeats:
            frame["run"] = frame["run"] + next_run
            next_run = int(frame["run"].max()) + 1
        elif set(frame["config"]) & seen:
            frame["config"] = path.stem + ":" + frame["config"]
        seen |= set(frame["config"])
        frames.append(frame)
    return _numeric(pd.concat(frames, ignore_index=True))


def load_frame(records: Sequence[dict]) -> pd.DataFrame:
    """Return a frame of already-loaded records (e.g. from EvalReport.load_records), typed like `load`."""
    return _numeric(pd.DataFrame(list(records)))


def _numeric(frame: pd.DataFrame) -> pd.DataFrame:
    for column in ("clean_and_correct", "hallucinated", "abstained", "correct", "trap_triggered"):
        if column in frame:
            frame[column] = frame[column].astype(float)
    return frame


def summary_with_ci(frame: pd.DataFrame, configs: Sequence[str]) -> pd.DataFrame:
    """Per config: each rate with a case-level bootstrap 95% CI, and mean tokens/calls per question."""
    rows = []
    for config in configs:
        rows_of = frame[frame["config"] == config]
        row: dict[str, object] = {"config": config, "answers": len(rows_of), "cases": rows_of["id"].nunique()}
        for metric, label in METRICS.items():
            per_case = rows_of.groupby("id")[metric].mean()
            interval = bootstrap_mean(per_case.to_numpy())
            row[label], row[f"{label} lo"], row[f"{label} hi"] = interval
        row["tokens/q"] = rows_of["tokens"].mean()
        row["calls/q"] = rows_of["calls"].mean()
        if "seconds" in rows_of:
            row["sec/q"] = rows_of["seconds"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("config")


def paired_table(frame: pd.DataFrame, configs: Sequence[str], reference: str) -> pd.DataFrame:
    """Each config against the reference on c&c and hallucination, with Holm-adjusted p-values."""
    rows = []
    for metric, label in (("clean_and_correct", "c&c"), ("hallucinated", "halluc")):
        tests = [paired_test(frame, metric, config, reference) for config in configs if config != reference]
        adjusted = holm([test.p_permutation for test in tests])
        for test, p_holm in zip(tests, adjusted, strict=True):
            rows.append({
                "metric": label,
                "config": test.config,
                "Δ (pp)": test.difference.estimate * 100,
                "95% CI lo": test.difference.low * 100,
                "95% CI hi": test.difference.high * 100,
                "cases +/-": f"{test.higher}/{test.lower}",
                "p (perm)": test.p_permutation,
                "p (Holm)": p_holm,
                "p (McNemar)": test.p_mcnemar,
                "significant": "yes" if p_holm < 0.05 else "",
            })  # fmt: skip
    return pd.DataFrame(rows)


def adaptive_sweep(frame: pd.DataFrame, cheap: str, expensive: str) -> pd.DataFrame:
    """Simulate "answer with `cheap`; when its risk >= t, use `expensive`'s answer instead" for every t.

    Pairs the two configs' answers by (case, run). Cost counts the cheap call plus, when escalated, the
    whole expensive answer (a re-run: an upper bound, since a real Escalate layer reuses the cheap answer).
    """
    columns = ["id", "run", "clean_and_correct", "hallucinated", "abstained", "tokens", "risk"]
    low = frame[frame["config"] == cheap][columns].set_index(["id", "run"])
    high = frame[frame["config"] == expensive][columns].set_index(["id", "run"])
    both = low.add_suffix("_cheap").join(high.add_suffix("_exp"), how="inner")
    if both.empty:
        raise ValueError(f"{cheap!r} and {expensive!r} have no (case, run) pairs in common")
    rows = []
    for threshold in [*sorted(both["risk_cheap"].unique()), float("inf")]:
        escalate = both["risk_cheap"] >= threshold
        row = {"threshold": threshold, "escalated": escalate.mean()}
        for metric in ("clean_and_correct", "hallucinated", "abstained"):
            row[metric] = np.where(escalate, both[f"{metric}_exp"], both[f"{metric}_cheap"]).mean()
        row["tokens/q"] = (both["tokens_cheap"] + np.where(escalate, both["tokens_exp"], 0)).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def risk_auroc(frame: pd.DataFrame, config: str) -> float:
    """AUROC of the risk score as a detector of answers that are not clean & correct (0.5 = chance)."""
    rows = frame[frame["config"] == config]
    bad = (rows["clean_and_correct"] < 1).to_numpy()
    scores = rows["risk"].to_numpy(dtype=float)
    positives, negatives = scores[bad], scores[~bad]
    if not len(positives) or not len(negatives):
        return float("nan")
    greater = (positives[:, None] > negatives[None, :]).sum()
    ties = (positives[:, None] == negatives[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(positives) * len(negatives)))


def signal_table(frame: pd.DataFrame, config: str) -> pd.DataFrame:
    """For each risk signal: how often it fires and the error rate with and without it."""
    rows = frame[frame["config"] == config]
    signals = sorted({signal for fired in rows["risk_signals"] for signal in fired})
    table = []
    for signal in signals:
        fires = rows["risk_signals"].apply(lambda fired, s=signal: s in fired)
        table.append({
            "signal": signal,
            "fires": fires.mean(),
            "error rate when fired": 1 - rows.loc[fires, "clean_and_correct"].mean(),
            "error rate otherwise": 1 - rows.loc[~fires, "clean_and_correct"].mean() if (~fires).any() else np.nan,
        })  # fmt: skip
    return pd.DataFrame(table)


def cascade_table(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Multi-agent runs: fault propagation per placement, and c&c with vs without injection."""
    if "faults" not in frame:
        return None
    mas = frame.copy()
    split = mas["config"].str.split("/", n=1)
    mas["placement"] = split.str[0]
    mas["injection"] = split.str[1].fillna("none")  # "team" (no suffix) is the same app without a fault
    if (mas["injection"] == "none").all():
        return None
    clean = mas[mas["injection"] == "none"].groupby("placement")["clean_and_correct"].mean()
    rows = []
    for (placement, injection), group in mas[mas["injection"] != "none"].groupby(
        ["placement", "injection"], sort=False
    ):
        faults = [fault for faults in group["faults"] if isinstance(faults, list) for fault in faults]
        relevant = [fault for fault in faults if fault.get("relevant")]
        injected = len(faults)
        propagated = sum(fault["propagated"] for fault in relevant)
        row = {
            "placement": placement,
            "injection": injection,
            "answers": len(group),
            "faults": injected,
            "gold-fact faults": len(relevant),
            "reached analyst": np.mean([f["reached_analyst"] for f in relevant]) if relevant else np.nan,
            "propagated to answer": propagated / len(relevant) if relevant else np.nan,
            "propagated (any fault)": np.mean([f["propagated"] for f in faults]) if faults else np.nan,
            "recovered (right value)": np.mean([f["recovered"] for f in relevant]) if relevant else np.nan,
            "c&c with fault": group["clean_and_correct"].mean(),
            "c&c without": clean.get(placement, np.nan),
            "halluc with fault": group["hallucinated"].mean(),
        }
        if relevant:
            row["propagation 95% CI"] = str(wilson(propagated, len(relevant)))
        row["Δ c&c from fault (pp)"] = (row["c&c with fault"] - row["c&c without"]) * 100
        rows.append(row)
    return pd.DataFrame(rows) if rows else None


def origin_table(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Return, for multi-agent runs judged with --stage-judge, the agent where final-answer hallucinations start."""
    if "stage_unsupported" not in frame:
        return None
    rows = []
    for config, group in frame[frame["stage_unsupported"].notna()].groupby("config", sort=False):
        origins = dict.fromkeys(STAGES, 0)
        laundered = halluc = 0
        stage_rates = dict.fromkeys(STAGES, 0)
        for stages in group["stage_unsupported"]:
            for stage in STAGES:
                stage_rates[stage] += bool(stages.get(stage))
            if stages.get("writer"):
                halluc += 1
                origin = next(stage for stage in STAGES if stages.get(stage))
                origins[origin] += 1
                laundered += bool(stages.get("researcher") or stages.get("analyst"))
        row = {"config": config, "answers": len(group)}
        row.update({f"unsupported in {stage}": stage_rates[stage] / len(group) for stage in STAGES})
        row.update(
            {f"final halluc. started at {stage}": origins[stage] / halluc if halluc else np.nan for stage in STAGES}
        )
        row["final halluc. inherited from upstream"] = laundered / halluc if halluc else np.nan
        rows.append(row)
    return pd.DataFrame(rows) if rows else None


def plot_pareto(summary: pd.DataFrame, path: Path) -> None:
    """Tokens per question (log x) against hallucination and c&c, one point per config."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for axis, label in zip(axes, ("hallucination", "clean & correct"), strict=True):
        error = [summary[label] - summary[f"{label} lo"], summary[f"{label} hi"] - summary[label]]
        axis.errorbar(summary["tokens/q"], summary[label], yerr=error, fmt="o", capsize=3, color="#3b6ea5")
        for config, row in summary.iterrows():
            axis.annotate(
                str(config), (row["tokens/q"], row[label]), textcoords="offset points", xytext=(5, 4), fontsize=8
            )
        axis.set_xscale("log")
        axis.set_xlabel("tokens per question (log)")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    axes[0].set_title("Hallucination vs cost (lower-left is better)")
    axes[1].set_title("Clean & correct vs cost (upper-left is better)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_sweep(sweep: pd.DataFrame, cheap: str, expensive: str, path: Path) -> None:
    """Plot the escalation sweep: hallucination and c&c against average tokens per question."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7, 4.8))
    axis.plot(sweep["tokens/q"], sweep["hallucinated"], "o-", label="hallucination", color="#c0504d")
    axis.plot(sweep["tokens/q"], sweep["clean_and_correct"], "s-", label="clean & correct", color="#3b6ea5")
    for _, row in sweep.iterrows():
        label = "never" if np.isinf(row["threshold"]) else f"≥{row['threshold']:g}"
        axis.annotate(
            label, (row["tokens/q"], row["hallucinated"]), textcoords="offset points", xytext=(3, -10), fontsize=7
        )
    axis.set_xlabel("tokens per question")
    axis.set_ylabel("rate")
    axis.set_title(f"Escalation from {cheap} to {expensive} by risk threshold")
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_cascade(cascade: pd.DataFrame, path: Path) -> None:
    """Share of injected gold-fact faults that reach the final answer, per placement."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4.5))
    labels = cascade["placement"] + " (" + cascade["injection"] + ")"
    axis.barh(labels, cascade["propagated to answer"], color="#c0504d", label="propagated to final answer")
    axis.barh(
        labels,
        cascade["recovered (right value)"],
        left=cascade["propagated to answer"],
        color="#9bbb59",
        label="recovered",
    )
    axis.set_xlim(0, 1)
    axis.set_xlabel("share of injected faults")
    axis.invert_yaxis()
    axis.legend(loc="lower right")
    axis.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _md(table: pd.DataFrame, index: bool = True) -> str:
    return table.to_markdown(index=index, floatfmt=".3f")


def main(argv: list[str] | None = None) -> int:
    """Write the analysis of the given results files."""
    parser = argparse.ArgumentParser(description="Statistics and plots for run_eval.py results.")
    parser.add_argument("results", type=Path, nargs="+", help="results .jsonl file(s)")
    parser.add_argument("--reference", default=None, help="config to compare against (default: the first)")
    parser.add_argument("--adaptive", default=None, help="CHEAP:EXPENSIVE configs for the escalation sweep")
    parser.add_argument("--as-repeats", action="store_true", help="the files are repeats of the same run")
    parser.add_argument("--out-dir", type=Path, default=None, help="where to write report.md, CSVs and plots")
    args = parser.parse_args(argv)
    try:
        frame = load(args.results, args.as_repeats)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out = args.out_dir or args.results[0].with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    configs = list(dict.fromkeys(frame["config"]))
    reference = args.reference or configs[0]
    if reference not in configs:
        print(f"error: unknown reference {reference!r}; configs: {configs}", file=sys.stderr)
        return 2

    sections: list[tuple[str, str]] = []
    summary = summary_with_ci(frame, configs)
    summary.to_csv(out / "summary_ci.csv")
    sections.append(("Summary with 95% bootstrap CIs (resampling cases)", _md(summary)))
    paired = paired_table(frame, configs, reference)
    paired.to_csv(out / "paired_tests.csv", index=False)
    sections.append((f"Paired comparison with {reference} (sign-flip permutation, Holm-adjusted)", _md(paired, False)))
    plot_pareto(summary, out / "pareto.png")

    if "risk" in frame:
        detection = pd.DataFrame({"config": configs, "risk AUROC": [risk_auroc(frame, config) for config in configs]})
        sections.append(("Risk score as an error detector (AUROC; 0.5 = chance)", _md(detection, False)))
        cheap = (
            args.adaptive.split(":")[0]
            if args.adaptive
            else next((c for c in ("minimal", "+grounding(rewrite)") if c in configs), None)
        )
        if cheap:
            sections.append((f"Risk signals on {cheap}", _md(signal_table(frame, cheap), False)))
    if args.adaptive:
        cheap, _, expensive = args.adaptive.partition(":")
        sweep = adaptive_sweep(frame, cheap, expensive)
        sweep.to_csv(out / "adaptive_sweep.csv", index=False)
        plot_sweep(sweep, cheap, expensive, out / "adaptive_sweep.png")
        sections.append((f"Offline escalation sweep: {cheap} -> {expensive}", _md(sweep, False)))

    if (cascade := cascade_table(frame)) is not None:
        cascade.to_csv(out / "cascade.csv", index=False)
        plot_cascade(cascade, out / "cascade.png")
        sections.append(("Fault injection: how far an upstream error travels", _md(cascade, False)))
    if (origins := origin_table(frame)) is not None:
        origins.to_csv(out / "origins.csv", index=False)
        sections.append(("Where final-answer hallucinations start (stage judge)", _md(origins, False)))

    by_category = frame.pivot_table(index="config", columns="category", values="clean_and_correct", aggfunc="mean")
    sections.append(("Clean & correct by category", _md(by_category.reindex(configs))))
    report = "\n\n".join(f"## {title}\n\n{body}" for title, body in sections)
    (out / "report.md").write_text(f"# Analysis of {', '.join(map(str, args.results))}\n\n{report}\n", encoding="utf-8")
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(summary.to_string())
        print()
        print(paired.to_string(index=False))
    print(f"\nWrote {out / 'report.md'} and plots/CSVs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
