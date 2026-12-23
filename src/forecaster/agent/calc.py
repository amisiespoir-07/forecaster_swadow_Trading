"""python_calc tool: safe arithmetic for the agent (T4.2).

Nothing is executed: the expression is parsed and only numbers, + - * / // % **, unary
signs and a few maths functions are evaluated. Names, attributes, strings, calls to anything
else and imports are refused, so it cannot reach files, the network or the interpreter.
Length and exponent limits keep every evaluation instant. Review with a senior (brief T4.2).
"""

import ast
import math
import operator
from collections.abc import Callable
from typing import Any, cast

MAX_LEN = 200
MAX_EXP = 100
MAX_BASE = 1e6

BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
}


class CalcError(ValueError):
    pass


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):  # not bool or str
        return cast(float, node.value)  # ints stay ints, e.g. round(x, 2)
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_EXP or abs(left) > MAX_BASE):
            raise CalcError(f"power too large (base <= {MAX_BASE:g}, exponent <= {MAX_EXP})")
        return BINARY[type(node.op)](left, right)  # type: ignore[no-any-return]
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](_eval(node.operand))  # type: ignore[no-any-return]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCS
        and not node.keywords
    ):
        return FUNCS[node.func.id](*(_eval(a) for a in node.args))  # type: ignore[no-any-return]
    raise CalcError(f"not allowed in python_calc: {ast.dump(node)[:60]}")


def calc(expression: str) -> float:
    if len(expression) > MAX_LEN:
        raise CalcError(f"expression longer than {MAX_LEN} characters")
    try:
        result = float(_eval(ast.parse(expression, mode="eval").body))
    except CalcError:
        raise
    except (SyntaxError, ArithmeticError, ValueError, TypeError) as e:
        raise CalcError(f"cannot evaluate: {e}") from e
    if not math.isfinite(result):
        raise CalcError("result is not a finite number")
    return result
