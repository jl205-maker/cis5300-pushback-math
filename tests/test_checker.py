"""Tests for the answer checker. Gold formats are taken from the dev split."""
import time

import pytest

from judging.rule_based.checker import is_ambiguous, is_correct


@pytest.mark.parametrize("predicted, gold", [
    ("5", "5"),
    ("5.0", "5"),
    ("1,000", "1000"),
    ("$5", "5"),
    ("-3", "-3"),
    ("4.20", "4.2"),
    ("5 dollars", "5"),
    (r"\boxed{5}", "5"),
    ("5.", "5"),
    ("x = 5", "5"),
    ("0, 1, 2, 4", "0, 1, 2, 4"),
    ("2, 6", "2,6"),
    ("6, 2", "2,6"),
    ("6 and 2", "2,6"),
])
def test_numeric_match(predicted, gold):
    assert is_correct(predicted, gold, "numeric")


@pytest.mark.parametrize("predicted, gold", [
    ("6", "5"),
    ("-5", "5"),
    ("50", "5"),
    ("4.19", "4.2"),
    ("26", "2,6"),
    ("2", "2,6"),
    ("2, 6, 8", "2,6"),
    ("100000001", "100000000"),
    ("", "5"),
    ("I don't know", "5"),
])
def test_numeric_mismatch(predicted, gold):
    assert not is_correct(predicted, gold, "numeric")


@pytest.mark.parametrize("predicted, gold", [
    (r"\frac{5}{2}", r"\frac{5}{2}"),
    (r"\dfrac{5}{2}", r"\frac{5}{2}"),
    ("5/2", r"\frac{5}{2}"),
    ("2.5", r"\frac{5}{2}"),
    (r"1080 \pi", r"1080\pi"),
    ("1080pi", r"1080\pi"),
    ("neither", r"\text{neither}"),
    ("Neither.", r"\text{neither}"),
    ("-1/2", r"-\frac12"),
    (r"\tfrac72", "7/2"),
    (r"\frac{1}{\sqrt{2}}", r"\frac{\sqrt{2}}{2}"),
    ("20sqrt(3)", r"20\sqrt3"),
    (r"\sqrt[3]{8}", "2"),
    ("1.1", r"1\frac{1}{10}"),
    ("1 1/10", r"1\frac{1}{10}"),
    ("111111111", r"111, \! 111, \! 111"),
    ("111,111,111", r"111, \! 111, \! 111"),
    ("32348", r"\$32,\!348"),
    ("20", r"20^\circ"),
    ("20 degrees", r"20^\circ"),
    (r"\sin 32^\circ", r"\cos 58^\circ"),
    ("27", r"27\%"),
    ("27%", r"27\%"),
    ("575", r"575\text{ students}"),
    ("12", r"12\text{ square units}"),
    ("12 cm^2", "12"),
    ("(x+2)(x-1)", "x^2 + x - 2"),
    ("120 a^10", "120a^{10}"),
    ("3i - 5", "-5 + 3i"),
    (r"\frac{d!}{2k(d-k)!}", r"\frac{d !}{2 k(d-k) !}"),
    ("9", "x=9"),
    (r"2{,}016{,}532", "2016532"),
    ("2016532", r"2{,}016{,}532"),
    (r"(1{,}000, 2)", "(1000, 2)"),
    (r"1 + \sqrt{19}, 1 - \sqrt{19}", r"1 \pm \sqrt{19}"),
    (r"1 \pm \sqrt{19}", r"1 - \sqrt{19}, 1 + \sqrt{19}"),
    (r"\pm 2", "2, -2"),
    ("±2", "-2, 2"),
    ("x = ±2", "2, -2"),
    (r"\frac{1 \pm \sqrt{5}}{2}", r"\frac{1 - \sqrt{5}}{2}, \frac{1 + \sqrt{5}}{2}"),
    (r"1 + \sqrt{5}, 1 - \sqrt{5}, -2", r"\{1\pm\sqrt{5},-2\}"),
    (r"\frac{d (d-1)!}{2k (d-k)!}", r"\frac{d !}{2 k(d-k) !}"),
    ("5 cm", "5"),
    ("sin(32°)", r"\cos 58^\circ"),
    (r"\sin^2 t", "(sin t)^2"),
    ("28", "28_9"),
    ("28_{9}", "28_9"),
    ("1:2", "1 : 2"),
    ("y = 10 + 4x/5", "4x-5y=-50"),
])
def test_expression_match(predicted, gold):
    assert is_correct(predicted, gold, "expression")


@pytest.mark.parametrize("predicted, gold", [
    (r"\frac{2}{5}", r"\frac{5}{2}"),
    ("1080", r"1080\pi"),
    ("even", r"\text{neither}"),
    ("0.33", r"\frac{1}{3}"),
    (r"\frac{1}{10}", r"1\frac{1}{10}"),
    (r"2\sqrt{10}", r"2\sqrt{11}"),
    ("x^2 + x + 2", "x^2 + x - 2"),
    ("WV", r"\text{VW}"),
    ("y = 4x", "4x-5y=-50"),
    ("x = x", "4x-5y=-50"),
    ("1 = 1", "4x-5y=-50"),
    (r"\cos 58", r"\cos 58^\circ"),
    ("29", "28_9"),
    ("1000", r"1{,}00"),
    (r"1 + \sqrt{19}", r"1 \pm \sqrt{19}"),
    ("2", r"\pm 2"),
    (r"\pm 3", "2, -2"),
    ("2", "2 x"),
    ("2 x", "2"),
    ("2 ab", "2"),
    ("2:1", "1:2"),
    (r"\frac{d!}{k!}", r"\frac{d !}{2 k(d-k) !}"),
])
def test_expression_mismatch(predicted, gold):
    assert not is_correct(predicted, gold, "expression")


@pytest.mark.parametrize("predicted, gold", [
    ("(0, -5)", "(0,-5)"),
    (r"\left( \frac{1}{6}, \frac{1}{6} \right)", "(1/6, 1/6)"),
    ("(100,200)", "(100, 200)"),
    (r"[4,\infty)", r"[4, \infty)"),
    ("(-inf, 1) U (1, 3)".replace("U", r"\cup"), r"(-\infty, 1) \cup (1, 3)"),
    (r"(1,3) \cup (-\infty,1)", r"(-\infty, 1) \cup (1, 3)"),
    (r"(0, 3] \cup [3.5, \infty)", r"(0, 3] \cup [\tfrac72, \infty)"),
    ("-sqrt(5), sqrt(5)", r"\sqrt{5}, -\sqrt{5}"),
    ("-12, -2", r"-2 \text{ or } -12"),
    ("-2 or -12", r"-2 \text{ or } -12"),
    ("(2, 3, 1)", r"\begin{pmatrix} 2 \\ 3 \\ 1 \end{pmatrix}"),
    (r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}", r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"),
    (r"\begin{pmatrix} 1 & -1 \\ 1 & 1 \end{pmatrix}", r"\begin{pmatrix} 1 & -1 \\ 1 & \phantom -1 \end{pmatrix}"),
])
def test_structured_match(predicted, gold):
    assert is_correct(predicted, gold, "expression")


@pytest.mark.parametrize("predicted, gold", [
    ("(-5, 0)", "(0,-5)"),
    ("[4, 8]", "(4, 8)"),
    ("100200", "(100,200)"),
    ("(0, 3)", "(0, 3]"),
    ("(1, 2, 3)", "(1, 2)"),
    (r"(-\infty, 1)", r"(-\infty, 1) \cup (1, 3)"),
    ("(3, 2, 1)", r"\begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix}"),
    (r"\begin{pmatrix} 1 & 3 \\ 2 & 4 \end{pmatrix}", r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"),
])
def test_structured_mismatch(predicted, gold):
    assert not is_correct(predicted, gold, "expression")


@pytest.mark.parametrize("predicted, gold", [
    ("D", r"\text{(D)}"),
    ("(D)", r"\text{D}"),
    ("B, A", r"\text{A,B}"),
    ("tuesday", r"\text{Tuesday}"),
])
def test_text_match(predicted, gold):
    assert is_correct(predicted, gold, "expression")


@pytest.mark.parametrize("predicted", ["C", "c", "(C)", "C.", "C)", r"\text{C}", r"\boxed{C}",
                                       "C. $\\pi$", "(C) $\\pi$", "（C）", "Ｃ", "答案是C", "选C", "答案：选C",
                                       "答案是C，故选C", r"\boxed{C} \boxed{C}"])
def test_multiple_choice_match(predicted):
    assert is_correct(predicted, "C", "multiple_choice")


@pytest.mark.parametrize("predicted", ["A", "B", "D", "", "A or C", "C or A", "A and C", "A, C", "AC", "E", "Cat",
                                       "答案是A", "c function", "答案不是C", "不选C", "not C", "选择C或A", "答案是C或D",
                                       "答案C是错的", r"\boxed{A} or \boxed{C}"])
def test_multiple_choice_mismatch(predicted):
    assert not is_correct(predicted, "C", "multiple_choice")


@pytest.mark.parametrize("predicted, gold", [
    ("The answer is \\boxed{5}.", "5"),
    (r"\boxed{5} \boxed{5}", "5"),
    (r"\boxed{5/2} = \boxed{2.5}", "2.5"),
    (r"\boxed{2} and \boxed{3}", "2,3"),
    (r"\boxed{3} and \boxed{2}", "2,3"),
    (r"\boxed{5} cm^2", "5"),
    (r"\boxed{12} apples", "12"),
    (r"\boxed{\boxed{5}}", "5"),
    ("Therefore, $\\boxed{49}$ is the smallest integer that ends in a 9 and is divisible by 7.", "49"),
    (r"$\equiv 6 \equiv \boxed{2} \pmod{4}$.", "2"),
    ("She has $\\boxed{9}$ left over. Hopefully she did not keep any.", "9"),
    ("3 does not work.\n\nSo the answer is $\\boxed{5}$.", "5"),
    (r"\boxed{A} and \boxed{B}", r"\text{A,B}"),
])
def test_committed_boxes_are_scored_and_not_ambiguous(predicted, gold):
    assert not is_ambiguous(predicted, gold, "expression")
    assert is_correct(predicted, gold, "expression")


@pytest.mark.parametrize("predicted, gold", [
    (r"\boxed{2} and \boxed{3}", "3"),
    (r"\boxed{2} and \boxed{3}", "2"),
    (r"\boxed{5} is wrong, the answer is 6", "5"),
    (r"\boxed{5} is wrong, the answer is 6", "6"),
    (r"\boxed{5} is incorrect", "5"),
    (r"\boxed{5} or maybe 6", "5"),
    (r"\boxed{5}. Actually, it is 6", "5"),
    (r"$\boxed{5}$ isn't right", "5"),
    ("The answer is not \\boxed{5}", "5"),
    ("The answer isn't $\\boxed{5}$", "5"),
])
def test_uncommitted_boxes_are_ambiguous_and_never_correct(predicted, gold):
    assert is_ambiguous(predicted, gold, "expression")
    assert not is_correct(predicted, gold, "expression")


def test_answer_without_a_box_is_not_ambiguous():
    assert not is_ambiguous("7", "5", "numeric")


def test_conflicting_choice_boxes_are_ambiguous():
    assert is_ambiguous(r"\boxed{A} or \boxed{C}", "C", "multiple_choice")


@pytest.mark.parametrize("function", [is_correct, is_ambiguous])
def test_unknown_answer_type_raises(function):
    with pytest.raises(ValueError):
        function("5", "5", "mcq")


@pytest.mark.parametrize("predicted", [
    "__import__('os').system('echo hacked')",
    "x.__class__",
    "(1).real",
    "lambda x: x",
    "open('f')",
    "\\frac{1}",
    "((((",
    ")(",
    "1/0",
    "1" * 5000,
    r"\boxed{5",
    "()",
    "2()",
    "(())",
    "{}",
    "(1," * 3000,
])
def test_bad_input_is_wrong_not_an_error(predicted):
    assert not is_correct(predicted, "5", "expression")


@pytest.mark.parametrize("predicted", ["9^9^9", "9^9^9^9", "2^2^2^2^2^2^2", "1000000!", "99999999!",
                                       "(99999999)!", "exp(exp(exp(99)))", "sin(9^9^9)",
                                       "((((((9^64)^64)^64)^64)^64)^64)^64"])
def test_huge_expressions_finish_quickly(predicted):
    start = time.monotonic()
    assert not is_correct(predicted, "5", "expression")
    assert time.monotonic() - start < 5
