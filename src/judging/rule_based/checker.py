"""Compare a model's final answer to the gold answer.

answer_parser.py does all the parsing. Parsed answers are compared structurally (intervals,
tuples, lists, equations), then by evaluating both sides numerically. Decimals are not
rounded, so "0.33" does not match "\\frac{1}{3}". The `numeric` label is not trusted to
mean a single number, because some gold answers labelled numeric are lists such as "2,6".
"""
import random

import sympy

from judging.rule_based.answer_parser import (
    Bracketed,
    Unordered,
    box_is_disowned,
    boxed_contents,
    is_text_answer,
    parse_answer,
    parse_choice,
    parse_words,
)

_ANSWER_TYPES = {"numeric", "expression", "multiple_choice"}
_TOLERANCE = 1e-12


def is_correct(predicted: str, gold: str, answer_type: str) -> bool:
    """Return whether `predicted` matches `gold`.

    `answer_type` is the dataset field: "numeric", "expression" or "multiple_choice".
    An ambiguous answer is never correct; see is_ambiguous.
    """
    answer = _committed_answer(predicted, gold, answer_type)
    return answer is not None and _matches(answer, gold, answer_type)


def is_ambiguous(predicted: str, gold: str, answer_type: str) -> bool:
    """Return whether `predicted` fails to commit to one answer.

    That means boxes with different answers, or text around a box that takes it back.
    Separate boxes that together match a gold list, such as \\boxed{2} and \\boxed{3}
    for "2,3", are not ambiguous.
    """
    return _committed_answer(predicted, gold, answer_type) is None


def _committed_answer(predicted, gold, answer_type):
    """Return the answer text to score, or None if `predicted` is ambiguous."""
    if answer_type not in _ANSWER_TYPES:
        raise ValueError(f"unknown answer_type: {answer_type!r}")
    if box_is_disowned(predicted):
        return None
    boxes = boxed_contents(predicted)
    if len(boxes) < 2:
        return predicted
    joined = ", ".join(boxes)
    if _matches(joined, gold, answer_type):
        return joined
    same = all(_matches(box, boxes[0], answer_type) for box in boxes[1:])
    return boxes[0] if same else None


def _matches(predicted, gold, answer_type):
    if answer_type == "multiple_choice":
        return parse_choice(predicted) == gold.strip().upper()
    if is_text_answer(gold):
        return parse_words(predicted) == parse_words(gold)
    return _same(parse_answer(predicted), parse_answer(gold))


def _same(a, b):
    if a.text == b.text:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, Unordered):
        return a.separator == b.separator and _same_unordered(a.parts, b.parts)
    if isinstance(a, Bracketed):
        return ((a.opening, a.closing) == (b.opening, b.closing)
                and len(a.parts) == len(b.parts)
                and all(_same(x, y) for x, y in zip(a.parts, b.parts)))
    return _same_value(a, b)


def _same_unordered(parts_a, parts_b):
    if len(parts_a) != len(parts_b):
        return False
    remaining = list(parts_b)
    for a in parts_a:
        match = next((b for b in remaining if _same(a, b)), None)
        if match is None:
            return False
        remaining.remove(match)
    return True


def _same_value(a, b):
    if a.has_equals and b.has_equals:
        return _same_equation(a.equation, b.equation)
    if a.bare == b.bare:
        return True
    if a.number is not None and b.number is not None:
        return a.number == b.number
    return _same_numerically(a.expression, b.expression)


def _sample_points(expressions):
    """Return fixed variable assignments for testing that expressions are equal."""
    symbols = sorted(set().union(*(e.free_symbols for e in expressions)), key=str)
    rng = random.Random(5300)
    return [{symbol: sympy.Float(rng.uniform(1.1, 2.9), 30) for symbol in symbols} for _ in range(3)]


def _evaluate(expression, point):
    """Return a finite number for `expression` at `point`, or None."""
    try:
        value = expression.evalf(30, subs=point)
    except Exception:  # e.g. overflow or functions outside their domain
        return None
    return value if value.is_number and value.is_finite else None


def _close(x, y):
    return abs(x - y) <= _TOLERANCE * max(1, abs(x), abs(y))


def _same_numerically(expr_a, expr_b):
    if expr_a is None or expr_b is None:
        return False
    for point in _sample_points([expr_a, expr_b]):
        x, y = _evaluate(expr_a, point), _evaluate(expr_b, point)
        if x is None or y is None or not _close(x, y):
            return False
    return True


def _same_equation(expr_a, expr_b):
    """Equations match if (left - right) of one is a constant nonzero multiple of the other."""
    if expr_a is None or expr_b is None:
        return False
    ratio = None
    for point in _sample_points([expr_a, expr_b]):
        x, y = _evaluate(expr_a, point), _evaluate(expr_b, point)
        if x is None or y is None or abs(x) < _TOLERANCE or abs(y) < _TOLERANCE:
            return False
        if ratio is not None and not _close(x / y, ratio):
            return False
        ratio = x / y
    return True
