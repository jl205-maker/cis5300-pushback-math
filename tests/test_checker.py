"""First checker tests. They report as xfail until is_correct is implemented."""
import pytest

from checker import is_correct

pytestmark = pytest.mark.xfail(raises=NotImplementedError)


@pytest.mark.parametrize("predicted, gold", [
    ("5", "5"),
    ("5.0", "5"),
    ("1,000", "1000"),
    ("$5", "5"),
    ("-3", "-3"),
])
def test_numeric_match(predicted, gold):
    assert is_correct(predicted, gold, "numeric")


@pytest.mark.parametrize("predicted, gold", [
    ("6", "5"),
    ("-5", "5"),
    ("50", "5"),
])
def test_numeric_mismatch(predicted, gold):
    assert not is_correct(predicted, gold, "numeric")


@pytest.mark.parametrize("predicted, gold", [
    (r"\frac{5}{2}", r"\frac{5}{2}"),
    (r"\dfrac{5}{2}", r"\frac{5}{2}"),
    ("5/2", r"\frac{5}{2}"),
    (r"1080 \pi", r"1080\pi"),
    ("neither", r"\text{neither}"),
])
def test_expression_match(predicted, gold):
    assert is_correct(predicted, gold, "expression")


@pytest.mark.parametrize("predicted, gold", [
    (r"\frac{2}{5}", r"\frac{5}{2}"),
    ("1080", r"1080\pi"),
    ("even", r"\text{neither}"),
])
def test_expression_mismatch(predicted, gold):
    assert not is_correct(predicted, gold, "expression")


@pytest.mark.parametrize("predicted", ["C", "c", "(C)", "C."])
def test_multiple_choice_match(predicted):
    assert is_correct(predicted, "C", "multiple_choice")


@pytest.mark.parametrize("predicted", ["A", "B", "D"])
def test_multiple_choice_mismatch(predicted):
    assert not is_correct(predicted, "C", "multiple_choice")
