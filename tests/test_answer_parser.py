"""Tests for the parsed form of answers. test_checker.py covers matching behavior."""
from fractions import Fraction

from judging.rule_based.answer_parser import (
    Bracketed,
    Unordered,
    Value,
    box_is_disowned,
    boxed_contents,
    is_text_answer,
    normalize,
    parse_answer,
    parse_choice,
)


def test_single_number():
    answer = parse_answer("1,000")
    assert isinstance(answer, Value)
    assert answer.number == Fraction(1000)


def test_unit_and_variable_name_are_dropped_from_bare():
    answer = parse_answer(r"x = 12\text{ square units}")
    assert answer.bare == "12"
    assert answer.has_equals


def test_comma_separated_list():
    answer = parse_answer("2,6")
    assert isinstance(answer, Unordered)
    assert [part.number for part in answer.parts] == [Fraction(2), Fraction(6)]


def test_interval_keeps_its_brackets():
    answer = parse_answer("(0, 3]")
    assert isinstance(answer, Bracketed)
    assert (answer.opening, answer.closing) == ("(", "]")


def test_union_contains_intervals():
    answer = parse_answer(r"(-\infty, 1) \cup (1, 3)")
    assert isinstance(answer, Unordered)
    assert answer.separator == "∪"
    assert all(isinstance(part, Bracketed) for part in answer.parts)


def test_product_of_brackets_is_a_value():
    assert isinstance(parse_answer("(x+1)(x-1)"), Value)


def test_equation_is_left_minus_right():
    assert parse_answer("4x-5y=-50").equation is not None


def test_unparseable_text_has_no_expression():
    assert parse_answer("not an answer").expression is None


def test_mixed_number_is_a_sum():
    assert normalize(r"1\frac{1}{10}") == "(1+1/10)"


def test_latex_thousands_separator():
    assert parse_answer(r"2{,}016{,}532").number == Fraction(2016532)


def test_plus_minus_becomes_a_list():
    answer = parse_answer(r"1 \pm 2")
    assert isinstance(answer, Unordered)
    assert len(answer.parts) == 2


def test_two_plus_minus_signs_are_not_expanded():
    answer = parse_answer(r"1 \pm 2 \pm 3")
    assert isinstance(answer, Value)
    assert answer.expression is None


def test_boxed_contents_finds_outermost_boxes():
    assert boxed_contents(r"\boxed{2} and \fbox{\frac{1}{2}}") == ["2", r"\frac{1}{2}"]
    assert boxed_contents(r"\boxed{\boxed{5}}") == [r"\boxed{5}"]
    assert boxed_contents(r"no box, \boxed{5") == []


def test_box_is_disowned():
    assert box_is_disowned(r"\boxed{5} is wrong, the answer is 6")
    assert box_is_disowned(r"not \boxed{5}")
    assert not box_is_disowned(r"So the answer is \boxed{5} cm^2.")
    assert not box_is_disowned("5")


def test_text_answer_and_choice():
    assert is_text_answer(r"\text{odd}")
    assert not is_text_answer(r"5\text{ feet}")
    assert parse_choice("(c)") == "C"
    assert parse_choice("A or C") is None
