"""Safe arithmetic: parse numbers as people write them and evaluate model-written expressions."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Iterable

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "sum": lambda *values: math.fsum(values),
}
_MAX_POWER = 100
_MAX_LENGTH = 300

# "84,000", "84 000", "2.8", "1.5k", "45 million"; not digits inside names ("K3") or ids ("[d03]").
_NUMBER_TEXT = re.compile(
    r"(?<![\w.])(\d{1,3}(?:[,\u00a0\u202f ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(k|thousand|million|m|bn|billion)\b)?(?![\w])",
    re.IGNORECASE,
)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}
_CITATION = re.compile(r"\[[^\[\]]+\]")


class ExpressionError(ValueError):
    """An expression that is not plain arithmetic, or cannot be evaluated."""


def parse_number(text: str) -> float | None:
    """Return the value of a number as written ("84,000", "84 000", "1.5k", "45 million"), or None."""
    match = _NUMBER_TEXT.fullmatch(text.strip())
    if not match:
        return None
    digits, scale = match.groups()
    value = float(re.sub(r"[,\u00a0\u202f ]", "", digits))
    return value * _SCALE[scale.lower()] if scale else value


def number_mentions(text: str) -> list[tuple[str, float]]:
    """Return every standalone number in `text` (citations ignored) as (as written, value), in order."""
    clean = _CITATION.sub(" ", text)
    found = []
    for match in _NUMBER_TEXT.finditer(clean):
        value = parse_number(match.group(0))
        if value is not None:
            found.append((match.group(0), value))
    return found


def values_in(text: str) -> set[float]:
    """Return the set of numeric values written in `text`."""
    return {value for _, value in number_mentions(text)}


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POWER:
            raise ExpressionError("exponent too large")
        try:
            return _BINARY[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ExpressionError("division by zero") from exc
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        return float(_FUNCTIONS[node.func.id](*(_evaluate(arg) for arg in node.args)))
    raise ExpressionError(f"not allowed in an arithmetic expression: {ast.dump(node)[:60]}")


def evaluate(expression: str) -> float:
    """Evaluate +, -, *, /, //, %, **, parentheses and min/max/abs/round/sum over number literals.

    Thousands separators inside literals ("84,000") are not allowed: write 84000. Raises ExpressionError
    for anything else (names, attributes, strings, huge powers), so model output can never run code.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ExpressionError("empty expression")
    if len(expression) > _MAX_LENGTH:
        raise ExpressionError("expression too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"invalid expression {expression!r}") from exc
    value = _evaluate(tree)
    if not math.isfinite(value):
        raise ExpressionError("result is not finite")
    return value


def literals(expression: str) -> list[float]:
    """Return the number literals of an expression (raises ExpressionError if it does not parse)."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"invalid expression {expression!r}") from exc
    return [
        float(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool)
    ]


def close(stated: float, computed: float, written: str = "") -> bool:
    """Return True if `computed` matches `stated` up to the precision it was written with (or 0.5%)."""
    decimals = len(written.split(".")[1]) if "." in written and not re.search(r"[a-z]", written, re.I) else 0
    if round(computed, decimals) == round(stated, decimals):
        return True
    return math.isclose(stated, computed, rel_tol=5e-3, abs_tol=0.5 * 10**-decimals)


def format_like(value: float, written: str) -> str:
    """Format `value` the way `written` was: same decimals, same thousands separator."""
    decimals = len(written.split(".")[1]) if "." in written else 0
    separator = next((char for char in (",", " ", "\u00a0", "\u202f") if char in written.split(".")[0]), "")
    text = f"{value:,.{decimals}f}"
    return text.replace(",", separator) if separator != "," else text


_MAX_PAIR_OPERANDS = 80  # a + b, a * b, ... over at most this many values
_MAX_TRIPLE_OPERANDS = 24  # a + b + c over at most this many (the sentence's own values first)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.005 * abs(b), 0.01)


def derivable(value: float, operands: Iterable[float]) -> bool:
    """Return True if `value` is a simple computation from `operands` (the other numbers of the same text).

    One step: a + b, a - b, a * b, a / b, a * b / 100 (a percentage), or a + b + c. "270" in "210 K3 and 60 K3 Lite,
    270 in all", or "126,000" next to "36 drones" and "3,500 euros". Lets a fact check tell a computed total
    (checkable from its inputs) from an invented figure, without trusting the model to redo the arithmetic.
    `operands` in order of relevance (the sentence's own numbers first): only the first ones are combined.
    """
    pool = list(dict.fromkeys(v for v in operands if v != 0 and not _close(v, value)))
    pairs = pool[:_MAX_PAIR_OPERANDS]
    for i, a in enumerate(pairs):
        for b in pairs[i:]:
            candidates = (a + b, abs(a - b), a * b, a / b, b / a, a * b / 100)
            if any(_close(candidate, value) for candidate in candidates):
                return True
    triples = pool[:_MAX_TRIPLE_OPERANDS]
    for i, a in enumerate(triples):
        for j in range(i + 1, len(triples)):
            for k in range(j + 1, len(triples)):
                if _close(a + triples[j] + triples[k], value):
                    return True
    return False
