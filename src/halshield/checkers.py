"""Local support checkers: small models that score whether a passage supports a sentence, for free.

ClaimCheck sends the sentences its code checks find suspicious to one of these first. A local model clears
most of them on the CPU, so the paid LLM only sees what the local model rejects or is unsure about.

- MiniCheckChecker: MiniCheck-Flan-T5-Large (770M; Tang, Laban & Durrett, EMNLP 2024), GPT-4-level accuracy
  on the LLM-AggreFact grounding benchmark at a fraction of the cost.
  pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"
- HHEMChecker: Vectara's HHEM-2.1-Open (110M, Apache-2.0), via `transformers`.
  pip install transformers torch

Models download on first use (about 0.5-3 GB) and are cached per process. `get_checker("auto")` returns
MiniCheck if installed, else HHEM if transformers is, else None (ClaimCheck then works as before).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from threading import Lock
from typing import Any

_MAX_PREMISE_CHARS = 6000
_LOADED: dict[str, Any] = {}
_LOAD_LOCK = Lock()


class SupportChecker(ABC):
    """Scores (premise, claim) pairs: the probability that the premise supports the claim, in [0, 1]."""

    name = "checker"

    @abstractmethod
    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return one support probability per (premise, claim) pair."""


def _device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class MiniCheckChecker(SupportChecker):
    """MiniCheck (`model_name`: flan-t5-large by default; roberta-large and deberta-v3-large are smaller)."""

    name = "minicheck"

    def __init__(self, model_name: str = "flan-t5-large", cache_dir: str | None = None) -> None:
        self.model_name, self.cache_dir = model_name, cache_dir
        self._lock = Lock()

    def _scorer(self) -> Any:
        key = f"minicheck:{self.model_name}"
        with _LOAD_LOCK:
            if key not in _LOADED:
                from minicheck.minicheck import MiniCheck  # type: ignore[import-not-found]

                _LOADED[key] = MiniCheck(model_name=self.model_name, cache_dir=self.cache_dir)
            return _LOADED[key]

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score all pairs in one batch."""
        if not pairs:
            return []
        scorer = self._scorer()
        with self._lock:
            _, probabilities, _, _ = scorer.score(
                docs=[premise[:_MAX_PREMISE_CHARS] for premise, _ in pairs], claims=[claim for _, claim in pairs]
            )
        return [float(p) for p in probabilities]


class HHEMChecker(SupportChecker):
    """Vectara HHEM-2.1-Open: a consistency score per (premise, hypothesis) pair."""

    name = "hhem"
    model_id = "vectara/hallucination_evaluation_model"

    def __init__(self) -> None:
        self._lock = Lock()

    def _model(self) -> Any:
        with _LOAD_LOCK:
            if "hhem" not in _LOADED:
                from transformers import AutoModelForSequenceClassification

                model = AutoModelForSequenceClassification.from_pretrained(self.model_id, trust_remote_code=True)
                _LOADED["hhem"] = model.to(_device()).eval()
            return _LOADED["hhem"]

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score all pairs in one batch."""
        if not pairs:
            return []
        model = self._model()
        with self._lock:
            scores = model.predict([(premise[:_MAX_PREMISE_CHARS], claim) for premise, claim in pairs])
        return [float(s) for s in scores]


def get_checker(name: str | SupportChecker | None = "auto") -> SupportChecker | None:
    """Return a checker by name ("minicheck", "hhem", "auto", None), or the instance given.

    "auto" picks the best one whose packages are installed, or None if there is none.
    """
    if name is None or isinstance(name, SupportChecker):
        return name
    if name == "minicheck":
        return MiniCheckChecker()
    if name == "hhem":
        return HHEMChecker()
    if name != "auto":
        raise ValueError(f"unknown checker {name!r}; choose minicheck, hhem, auto or None")
    import importlib.util

    if importlib.util.find_spec("minicheck") is not None:
        return MiniCheckChecker()
    if importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None:
        return HHEMChecker()
    return None
