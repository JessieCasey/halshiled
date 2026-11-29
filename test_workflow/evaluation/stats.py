"""Statistics for evaluation runs: case-level bootstrap intervals and paired tests between configurations.

Answers to the same case are not independent (a hard case is hard for every run), so every interval and
test resamples or permutes whole cases: per-case means over runs are the unit of analysis.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

DEFAULT_RESAMPLES = 10_000


class Interval(NamedTuple):
    """A point estimate and its confidence interval."""

    estimate: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.estimate:.2f} [{self.low:.2f}, {self.high:.2f}]"


class PairedTest(NamedTuple):
    """Difference `config - reference` over the cases both have, with its interval and p-values."""

    config: str
    reference: str
    cases: int
    difference: Interval
    p_permutation: float
    p_mcnemar: float
    higher: int  # cases where config scores higher than the reference
    lower: int  # cases where it scores lower


def case_means(frame: pd.DataFrame, metric: str, config: str) -> pd.Series:
    """Return the per-case mean of `metric` for one config (index: case id)."""
    rows = frame[frame["config"] == config]
    if rows.empty:
        raise ValueError(f"no records for config {config!r}")
    return rows.groupby("id", sort=False)[metric].mean().astype(float)


def bootstrap_mean(values: Sequence[float], resamples: int = DEFAULT_RESAMPLES, seed: int = 0) -> Interval:
    """Return the mean with a 95% percentile bootstrap interval (resampling the given units)."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("no values to bootstrap")
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, size=(resamples, data.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Interval(float(data.mean()), float(low), float(high))


def wilson(successes: int, total: int, z: float = 1.959964) -> Interval:
    """Return a proportion with its Wilson score interval (for independent answers)."""
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(better: int, worse: int) -> float:
    """Return the two-sided exact McNemar p-value from the discordant pair counts."""
    discordant = better + worse
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(better, worse) + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def sign_flip_p(differences: Sequence[float], resamples: int = DEFAULT_RESAMPLES, seed: int = 0) -> float:
    """Return the two-sided paired permutation p-value of the mean difference (random sign flips per case).

    Exact enumeration when there are at most 16 non-zero differences.
    """
    data = np.asarray([d for d in differences if d != 0], dtype=float)
    if data.size == 0:
        return 1.0
    observed = abs(data.mean())
    if data.size <= 16:
        signs = np.array(np.meshgrid(*[[-1, 1]] * data.size)).reshape(data.size, -1).T
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(resamples, data.size))
    flipped = np.abs((signs * data).mean(axis=1))
    return float(((flipped >= observed - 1e-12).sum()) / len(flipped))


def paired_test(
    frame: pd.DataFrame, metric: str, config: str, reference: str, resamples: int = DEFAULT_RESAMPLES
) -> PairedTest:
    """Compare `config` with `reference` on `metric`, pairing by case (and by run for McNemar)."""
    ours, theirs = case_means(frame, metric, config), case_means(frame, metric, reference)
    common = ours.index.intersection(theirs.index)
    if common.empty:
        raise ValueError(f"{config!r} and {reference!r} share no cases")
    differences = (ours[common] - theirs[common]).to_numpy()
    pairs = frame[frame["config"].isin([config, reference]) & frame["id"].isin(common)]
    wide = pairs.pivot_table(index=["id", "run"], columns="config", values=metric, aggfunc="first").dropna()
    above = int((wide[config] > wide[reference]).sum()) if len(wide) else 0
    below = int((wide[config] < wide[reference]).sum()) if len(wide) else 0
    return PairedTest(
        config=config,
        reference=reference,
        cases=len(common),
        difference=bootstrap_mean(differences, resamples),
        p_permutation=sign_flip_p(differences, resamples),
        p_mcnemar=mcnemar_exact(above, below),
        higher=int((differences > 0).sum()),
        lower=int((differences < 0).sum()),
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values (same order as given)."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def cohen_kappa(first: Sequence[bool], second: Sequence[bool]) -> float:
    """Return Cohen's kappa for two binary labelings of the same items."""
    a, b = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    if a.size == 0 or a.size != b.size:
        raise ValueError("need two equally long, non-empty labelings")
    observed = float((a == b).mean())
    expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 1.0 if expected == 1.0 else (observed - expected) / (1 - expected)
