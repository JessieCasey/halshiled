"""Escalate layer: run the expensive checks only for answers that look risky."""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from threading import Lock

from ..contract import Node, State
from ..interfaces.layer import Layer
from ..risk import RiskScorer


class _ReplayFirst:
    """A node that returns a recorded output on its first call and runs the real node afterwards.

    Lets the escalation layers start from the answer already produced (no second writer call), while
    layers that sample several answers (SelfConsistency) still get fresh ones after the first.
    """

    def __init__(self, recorded: State, node: Node) -> None:
        self.recorded, self.node = recorded, node
        self._used, self._lock = False, Lock()

    def __call__(self, state: State) -> State:
        with self._lock:
            first, self._used = not self._used, True
        return dict(self.recorded) if first else self.node(state)


class Escalate(Layer):
    """Run the node once; if its answer's risk score reaches `threshold`, pass it through `layers`.

    `layers` are given in Shield order (closest to the node first) and see the answer already produced
    as the node's first output, so a revision layer such as CoVe costs only its own calls. Low-risk
    answers are returned as they are, which is what makes the stack cheap on average. The decision and
    its signals are added to `flags`, and the output carries `risk` (score) and `escalated` (bool).
    """

    name = "escalate"

    def __init__(self, layers: Sequence[Layer], threshold: float = 1.0, scorer: RiskScorer | None = None) -> None:
        if not layers:
            raise ValueError("Escalate needs at least one layer to escalate to")
        if invalid := [type(layer).__name__ for layer in layers if not isinstance(layer, Layer)]:
            raise TypeError(f"Escalate layers must be Layer instances, got {invalid}")
        if threshold < 0:
            raise ValueError(f"threshold must be >= 0, got {threshold}")
        self.layers, self.threshold, self.scorer = tuple(layers), threshold, scorer or RiskScorer()

    def run(self, state: State, node: Node) -> State:
        """Answer once, score the risk and escalate if needed."""
        output = node(state)
        risk = self.scorer.assess(state, output)
        escalated = risk.score >= self.threshold
        flag = f"escalate: risk={risk.score:.2f} ({', '.join(risk.signals) or 'no signals'})" + (
            " -> checking" if escalated else " -> accepted"
        )
        if not escalated:
            return {**output, "risk": risk.score, "escalated": False, "flags": [*output.get("flags", []), flag]}
        stack = reduce(lambda wrapped, layer: layer.wrap(wrapped), self.layers, _ReplayFirst(output, node))
        checked = stack(state)
        flags = list(checked.get("flags", []))
        flags.insert(len(output.get("flags", [])), flag)  # keep the decision before the checks' own flags
        return {**checked, "risk": risk.score, "escalated": True, "flags": flags}
