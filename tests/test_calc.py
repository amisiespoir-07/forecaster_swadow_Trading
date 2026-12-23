"""python_calc tool: arithmetic only, so it cannot reach files, the network or the interpreter."""

import pytest

from forecaster.agent.calc import CalcError, calc


@pytest.mark.parametrize(
    ("expr", "want"),
    [
        ("0.6 * 0.8 + 0.1", 0.58),
        ("(1 - 0.35) ** 3", 0.274625),
        ("sqrt(16) + log(1) + exp(0)", 5.0),
        ("max(0.2, 0.7) - min(3, 4) + abs(-1)", -1.3),
        ("round(2/3, 2)", 0.67),
        ("-7 // 2 + 7 % 3", -3.0),
    ],
)
def test_arithmetic(expr: str, want: float) -> None:
    assert calc(expr) == pytest.approx(want)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('dir')",
        "open('secrets.txt').read()",
        "(1).__class__",
        "[1, 2][0]",
        "x + 1",
        "print(1)",
        "sqrt(x=4)",
        "lambda: 1",
        "'a' * 3",
        "True + 1",
    ],
)
def test_anything_but_numbers_and_maths_is_refused(expr: str) -> None:
    with pytest.raises(CalcError):
        calc(expr)


@pytest.mark.parametrize(
    "expr", ["10 ** 1000", "9 ** 9 ** 9", "1" * 300, "1 / 0", "log(-1)", "1 +", "1e308 * 10"]
)
def test_huge_slow_or_invalid_input_is_refused(expr: str) -> None:
    with pytest.raises(CalcError):
        calc(expr)
