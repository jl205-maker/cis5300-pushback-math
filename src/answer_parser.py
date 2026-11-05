"""Turn answer text into structured values that checker.py can compare.

`parse_answer` rewrites LaTeX as plain text, then builds a tree: unordered lists and
unions, then tuples and intervals, then single values. Nothing here decides whether
two answers match.

The input must already be the final answer ("5/2", "\\boxed{5/2}"), not a whole
response: pulling the answer out of a response depends on the trial prompt.
"""
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Tuple, Union

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_MAX_EXPR_LENGTH = 200
_MAX_FACTORIAL_ARG = 1000
_MAX_INNER_EXPONENT = 64
_FUNCTIONS = {"sqrt": sympy.sqrt, "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan,
              "sec": sympy.sec, "csc": sympy.csc, "cot": sympy.cot, "log": sympy.log,
              "ln": sympy.log, "exp": sympy.exp}
_GREEK = ["alpha", "beta", "gamma", "theta", "phi"]
_RESERVED = set(_FUNCTIONS) | set(_GREEK) | {"pi", "oo"}
_SHORT_UNITS = {"cm", "mm", "km", "ft", "in", "kg", "mg", "gm", "hr", "oz", "lb", "mi", "yd", "sq"}
_TEXT_COMMAND = r"\\(?:text\w*|mbox|mathrm)\{([^{}]*)\}"
_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_OPTION = r"(?<![A-Za-z])[A-Da-d](?![A-Za-z])"
_TRANSFORMS = standard_transformations + (convert_xor, implicit_multiplication_application)
# parse_expr looks names up here instead of in all of sympy, so "S" or "N" stay symbols.
_PARSE_GLOBALS = {name: getattr(sympy, name) for name in
                  ("Symbol", "Integer", "Float", "Rational", "Add", "Mul", "Pow",
                   "factorial", "Function")}
_PARSE_GLOBALS.update(_FUNCTIONS)


@dataclass(frozen=True)
class Value:
    """A single expression or equation. `text` keeps the name and unit; `bare` drops them."""
    text: str
    bare: str
    number: Optional[Fraction]  # set only for plain decimals, which compare exactly
    expression: Optional[sympy.Expr]
    has_equals: bool
    equation: Optional[sympy.Expr]  # left side minus right side


@dataclass(frozen=True)
class Unordered:
    """A comma-separated list or a union of intervals, whose order doesn't matter."""
    text: str
    separator: str
    parts: Tuple["Answer", ...]


@dataclass(frozen=True)
class Bracketed:
    """A tuple or interval, such as (1,2], whose order and brackets matter."""
    text: str
    opening: str
    closing: str
    parts: Tuple["Answer", ...]


Answer = Union[Value, Unordered, Bracketed]


def parse_answer(s: str) -> Answer:
    """Parse a math answer. Text that can't be understood gets no expression, not an error."""
    normalized = normalize(_unwrap(s))
    try:
        return _build(normalized)
    except RecursionError:  # absurdly deep nesting, such as "(1,(1,(1,..."
        return _build_value(normalized[:_MAX_EXPR_LENGTH])


def parse_choice(s: str) -> Optional[str]:
    """Return the one option letter an answer picks, or None if it doesn't commit to one.

    "C", "(C)", "C. $\\pi$" and "答案是C" pick C. "A or C", "AC", "a function" and "答案不是C"
    ("the answer is not C") pick nothing.
    """
    s = unicodedata.normalize("NFKC", re.sub(_TEXT_COMMAND, r"\1", _unwrap(s)))
    if re.search(r"(?:不是|不选|不应选|\bnot\b|n't)[^A-Za-z]{0,5}" + _OPTION, s, re.IGNORECASE):
        return None
    match = re.search(r"(?:答案|选)[^A-Za-z]{0,5}(" + _OPTION + ")", s)
    if match:
        letter, rest = match.group(1).upper(), s[match.end():]
        others = {other.upper() for other in re.findall(_OPTION, rest)} - {letter}
        return None if others or re.search(r"错|不对", rest) else letter
    match = (re.fullmatch(r"[(\[]([A-Da-d])[)\]][.、:]?\s*(.*)", s, re.DOTALL)
             or re.fullmatch(r"([A-Da-d])(?:[.、:)]\s*(.*))?", s, re.DOTALL))
    if not match or re.search(r"(?<![A-Za-z])[A-D](?![A-Za-z])", match.group(2) or ""):
        return None
    return match.group(1).upper()


def boxed_contents(s: str) -> list:
    """Return what's inside each outermost \\boxed{} or \\fbox{}, skipping unbalanced ones."""
    return [content for content, _, _ in _find_boxes(s)]


def box_is_disowned(s: str) -> bool:
    """Return whether the text right next to a box takes it back or offers another answer.

    "not \\boxed{5}", "\\boxed{5} is wrong" and "\\boxed{5} or 6" count. Later prose doesn't:
    "\\boxed{49} is the smallest integer divisible by 7" is committed to 49.
    """
    boxes = _find_boxes(s)
    if not boxes:
        return False
    before, after = s[:boxes[0][1]], s[boxes[-1][2]:]
    return bool(re.search(r"(?:\bnot|n't|不是)[\s$]*(?:\\[(\[])?[\s$]*$", before, re.IGNORECASE)
                or re.match(r"[\s$.,;:)\]]*(?:(?:(?:is|are|was)\s+)?(?:not|wrong|incorrect)\b|isn't|or\b"
                            r"|actually\b|wait\b|错|不对|不是)", after, re.IGNORECASE))


def is_text_answer(s: str) -> bool:
    """Return whether the whole answer is a word, such as \\text{odd}."""
    return re.fullmatch(_TEXT_COMMAND, _unwrap(s)) is not None


def parse_words(s: str) -> list:
    """Reduce a text answer such as \\text{(D)} to comparable words."""
    s = re.sub(_TEXT_COMMAND, r"\1", _unwrap(s))
    return sorted(re.sub(r"[^\w]", "", part).casefold() for part in s.split(","))


def normalize(s: str) -> str:
    """Rewrite an answer from LaTeX into plain text. Unparseable LaTeX is left as is."""
    s = re.sub(r",\s*\\!\s*", "", s)
    s = re.sub(r"(\d)\{,\}(?=\d{3}(?!\d))", r"\1", s)  # LaTeX thousands separator: 1{,}000
    s = re.sub(r"\\phantom\s*(?:\{[^{}]*\}|.)", "", s)  # renders as blank space
    s = _replace_text(s)
    s = re.sub(r"\\begin\{[pbv]?matrix\}(.*?)\\end\{[pbv]?matrix\}", _replace_matrix, s, flags=re.DOTALL)
    for old, new in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", " "), ("\\;", " "),
                     ("\\:", " "), ("\\ ", " "), ("~", " "), ("\\$", ""), ("$", ""), ("\\%", ""),
                     ("%", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\displaystyle", ""),
                     ("\\{", ""), ("\\}", ""), ("−", "-"), ("π", "\\pi"), ("∞", "\\infty"),
                     ("√", "\\sqrt"), ("±", "\\pm"), ("×", "*"), ("·", "*"), ("÷", "/")]:
        s = s.replace(old, new)
    s = re.sub(r"(?<![\d.^])(\d+)\s*\\frac\s*\{(\d+)\}\s*\{(\d+)\}", r"(\1+\2/\3)", s)
    s = re.sub(r"(?<![\d.^])(\d+)\s*\\frac\s*(\d)\s*(\d)(?!\d)", r"(\1+\2/\3)", s)
    try:
        s = _replace_sqrt(_replace_frac(s))
    except ValueError:
        return " ".join(s.split())
    has_trig = re.search(r"\\?(?:sin|cos|tan|sec|csc|cot)", s)
    degrees = r"\s*(?:\^\s*\{?\s*\\circ\s*\}?|°)"
    s = re.sub(r"(\d+(?:\.\d+)?)" + degrees, r"((\1*pi/180))" if has_trig else r"\1", s)
    for old, new in [("\\cdot", "*"), ("\\times", "*"), ("\\div", "/"), ("\\cup", "∪"), ("\\infty", "oo")]:
        s = s.replace(old, new)
    s = re.sub(r"\\(pi|sin|cos|tan|sec|csc|cot|log|ln|exp|alpha|beta|gamma|theta|phi)(?![a-zA-Z])", r" \1 ", s)
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"\b(?:infinity|inf)\b", "oo", s)
    s = re.sub(r"\s+(?:or|and)\s+", ",", s)
    s = _remove_thousands_commas(s)
    s = re.sub(r"(\d)\s*_\s*\(?\s*\d+\s*\)?", r"\1", s)  # base subscript: 28_9 is written 28
    s = re.sub(r"\s+!", "!", s)
    s = re.sub(r"^(-?)\s*(\d+)\s+(\d+)\s*/\s*(\d+)$", r"\1(\2+\3/\4)", s.strip())
    s = _expand_plus_minus(s)
    return " ".join(s.split())


# ---------- Cleaning up the LaTeX ----------

def _find_boxes(s):
    """Return (contents, start, end) for each outermost box."""
    boxes, position = [], 0
    while True:
        match = _BOX.search(s, position)
        if not match:
            return boxes
        try:
            content, position = _read_arg(s, match.end() - 1)
        except ValueError:  # unbalanced braces, as in a cut-off response
            return boxes
        boxes.append((content, match.start(), position))


def _unwrap(s):
    """Remove the math delimiters around an answer and keep the last \\boxed{}, if any."""
    s = s.strip()
    boxes = boxed_contents(s)
    while boxes:  # a box can contain another box
        s = boxes[-1]
        boxes = boxed_contents(s)
    s = re.sub(r"\\[()\[\]]", "", s).strip()
    s = s.strip("$").strip()
    return s.rstrip(".,;。 ")


def _read_arg(s, i):
    """Read one LaTeX argument at s[i]; return (contents, index just past it)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        raise ValueError("missing LaTeX argument")
    if s[i] == "{":
        depth = 0
        for j in range(i, len(s)):
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            if depth == 0:
                return s[i + 1:j], j + 1
        raise ValueError("unbalanced braces")
    if s[i] == "\\":
        match = re.match(r"\\[a-zA-Z]+", s[i:])
        if match:
            return match.group(0), i + match.end()
    return s[i], i + 1


def _replace_frac(s):
    while "\\frac" in s:
        start = s.index("\\frac")
        numerator, i = _read_arg(s, start + len("\\frac"))
        denominator, i = _read_arg(s, i)
        s = f"{s[:start]}(({numerator})/({denominator})){s[i:]}"
    return s


def _replace_sqrt(s):
    while "\\sqrt" in s:
        start = s.index("\\sqrt")
        i = start + len("\\sqrt")
        match = re.match(r"\s*\[([^\]]*)\]", s[i:])
        root = None
        if match:
            root, i = match.group(1), i + match.end()
        radicand, i = _read_arg(s, i)
        value = f"(({radicand})^(1/({root})))" if root else f"sqrt({radicand})"
        s = s[:start] + value + s[i:]
    return s


def _replace_matrix(match):
    rows = [[cell.strip() for cell in row.split("&")]
            for row in re.split(r"\\\\", match.group(1)) if row.strip()]
    if len(rows) == 1 or all(len(row) == 1 for row in rows):
        return "(" + ",".join(cell for row in rows for cell in row) + ")"
    return "(" + ",".join("(" + ",".join(row) + ")" for row in rows) + ")"


def _replace_text(s):
    """Turn \\text{} into plain words, dropping units at the end of an answer."""
    def replace(match):
        content = match.group(1).strip()
        if content.lower() in ("or", "and"):
            return ","
        at_end = re.fullmatch(r"\s*(?:\^\{?\d\}?)?\s*\.?", s[match.end():])
        return "" if at_end and s[:match.start()].strip() else content
    return re.sub(_TEXT_COMMAND, replace, s)


def _remove_thousands_commas(s):
    """Drop commas in 1,000 but not in the point (100,200) or the list 2,6."""
    def replace(match):
        prefix = s[:match.start()]
        depth = sum(prefix.count(c) for c in "([") - sum(prefix.count(c) for c in ")]")
        return match.group(0).replace(",", "") if depth == 0 else match.group(0)
    return re.sub(r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3})+(?![\d,])", replace, s)


def _expand_plus_minus(s):
    """Turn "1 \\pm 2" into the list "1 + 2,1 - 2". Items with two \\pm are left alone."""
    if "\\pm" not in s:
        return s
    items = []
    for item in _split_top_level(s, ","):
        if item.count("\\pm") == 1:
            items += [item.replace("\\pm", "+"), item.replace("\\pm", "-")]
        else:
            items.append(item)
    return ",".join(items)


# ---------- Building the tree ----------

def _build(s):
    for separator in ("∪", ","):
        parts = _split_top_level(s, separator)
        if len(parts) > 1:
            return Unordered(s.replace(" ", ""), separator, tuple(_build(part) for part in parts))
    items = _bracketed_parts(s)
    if items:
        return Bracketed(s.replace(" ", ""), s[0], s[-1], tuple(_build(item) for item in items))
    return _build_value(s)


def _build_value(s):
    bare = _drop_trailing_unit(_drop_variable_name(s))
    return Value(text=s.replace(" ", ""), bare=bare.replace(" ", ""), number=_as_fraction(bare),
                 expression=_parse_expression(bare), has_equals="=" in s, equation=_parse_equation(s))


def _split_top_level(s, separator):
    """Split on `separator` wherever it is outside all brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(s):
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == separator and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    parts.append(s[start:].strip())
    return parts


def _bracketed_parts(s):
    """Return the items of a tuple or interval such as (1,2], or None."""
    if len(s) < 2 or s[0] not in "([" or s[-1] not in ")]":
        return None
    depth = 0
    for i, c in enumerate(s):
        depth += 1 if c in "([" else -1 if c in ")]" else 0
        if depth == 0 and i < len(s) - 1:
            return None  # e.g. (x+1)(x-1): the first bracket closes before the end
    parts = _split_top_level(s[1:-1], ",")
    return parts if len(parts) > 1 else None


def _drop_variable_name(s):
    """Turn "x = 9" or "f(x) = 9" into "9"."""
    return re.sub(r"^[a-zA-Z](?:\(\w\))?\s*=\s*", "", s)


def _drop_trailing_unit(s):
    """Turn "12 cm^2" into "12". Short words stay, since "2 x" and "2 ab" are products."""
    match = re.search(r"(?<=[\d)])\s+([A-Za-z][A-Za-z./ ]*?)\s*(?:\^\(?\d\)?)?$", s)
    if not match:
        return s
    words = re.findall(r"[A-Za-z]+", match.group(1))
    if set(words) & _RESERVED or not (len(words[0]) >= 3 or words[0] in _SHORT_UNITS):
        return s
    return s[:match.start()]


def _as_fraction(s):
    # The length limit also avoids the error Python 3.11+ raises on very long digit strings.
    if len(s) > _MAX_EXPR_LENGTH or not re.fullmatch(r"\s*-?\s*\d*\.?\d+\s*", s):
        return None
    return Fraction(s.replace(" ", ""))


def _parse_equation(s):
    sides = s.split("=")
    if len(sides) != 2:
        return None
    return _parse_expression(f"({sides[0]})-({sides[1]})")


# ---------- Parsing expressions with sympy ----------

def _wrap_factorials(s):
    """Turn "k(d-k)!" into "k((d-k)!)", which sympy can parse."""
    i = s.find(")!")
    while i >= 0:
        depth = 0
        for j in range(i, -1, -1):
            depth += {")": 1, "(": -1}.get(s[j], 0)
            if depth == 0:
                s = f"{s[:j]}({s[j:i + 2]}){s[i + 2:]}"
                break
        else:
            return s
        i = s.find(")!", i + 4)
    return s


def _parse_expression(s):
    """Parse an expression, or return None if it fails.

    parse_expr calls eval, so only arithmetic, known function names and short
    variable names reach it. Words, underscores, quotes and attribute access do not.
    evaluate=False keeps towers such as 9^9^9 from being computed exactly.
    """
    if len(s) > _MAX_EXPR_LENGTH or not re.fullmatch(r"[0-9a-zA-Z+\-*/^().!\s]+", s):
        return None
    if re.search(r"[a-zA-Z]\.|\.[a-zA-Z]", s):
        return None
    if re.search(r"\([()\s]*\)", s):  # eval reads empty brackets as a Python tuple
        return None
    if any(len(word) > 4 and word not in _RESERVED for word in re.findall(r"[a-zA-Z]+", s)):
        return None
    # sympy computes an integer factorial while parsing, so check for it in the text.
    if any(int(digits) > _MAX_FACTORIAL_ARG for digits in re.findall(r"(\d+)\s*\)*\s*!", s)):
        return None
    local = {"pi": sympy.pi, "e": sympy.E, "i": sympy.I, "oo": sympy.oo}
    try:
        expression = parse_expr(_wrap_factorials(s), local_dict=local, global_dict=dict(_PARSE_GLOBALS),
                                transformations=_TRANSFORMS, evaluate=False)
        return expression if isinstance(expression, sympy.Expr) and _is_cheap_to_evaluate(expression) else None
    except Exception:  # sympy raises many error types on malformed input
        return None


def _is_cheap_to_evaluate(expression):
    """Reject input like 9^9^9^9 or exp(exp(exp(99))), which sympy would try to compute.

    These must be caught up front: the work happens in C, where a timeout can't stop it.
    Exponents and function arguments may only contain small powers of simple bases.
    """
    for node in sympy.preorder_traversal(expression):
        if isinstance(node, sympy.factorial):
            arg = node.args[0]
            if arg.has(sympy.Pow, sympy.factorial, sympy.exp):
                return False
            if arg.is_number and abs(arg.evalf()) > _MAX_FACTORIAL_ARG:
                return False
        elif isinstance(node, sympy.Pow):
            if not _is_small_inner_value(node.exp):
                return False
        elif isinstance(node, sympy.Function):
            if not all(_is_small_inner_value(arg) for arg in node.args):
                return False
    return True


def _is_small_inner_value(expression):
    if expression.has(sympy.exp, sympy.factorial):
        return False
    return all(power.exp.is_Rational and abs(power.exp) <= _MAX_INNER_EXPONENT
               and not power.base.has(sympy.Pow)
               for power in expression.atoms(sympy.Pow))
