"""Tier 1: Deterministic verification checks.

Pure functions — no I/O, no LLM calls. Checks:
  - JSON/Pydantic schema validity
  - Python syntax correctness
  - Mathematical assertion evaluation in a sandboxed namespace
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic import BaseModel


@dataclass
class DeterministicResult:
    """Outcome of all Tier 1 deterministic checks."""

    passed: bool
    issues: list[str]
    checks_run: list[str]


def check_json_schema(
    text: str,
    schema: type[BaseModel] | None = None,
) -> list[str]:
    """Validate text as JSON, and optionally against a Pydantic schema."""
    stripped = text.strip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return []

    issues: list[str] = []
    try:
        json.loads(stripped)
    except json.JSONDecodeError as exc:
        issues.append(f"Invalid JSON: {exc}")
        return issues  # no point checking schema if JSON is broken

    if schema is not None:
        try:
            schema.model_validate_json(stripped)
        except Exception as exc:  # noqa: BLE001
            issues.append(f"Schema validation error: {exc}")

    return issues


def check_python_syntax(text: str) -> list[str]:
    """Check Python syntax if the text looks like code."""
    if "def " not in text and "import " not in text and "class " not in text:
        return []
    try:
        ast.parse(text)
    except SyntaxError as exc:
        return [f"Python syntax error at line {exc.lineno}: {exc.msg}"]
    return []


# Minimal allowlist for math sandbox — no builtins that allow I/O or imports.
_MATH_NAMESPACE: dict[str, Any] = {
    "__builtins__": {},
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
    "min": min,
    "max": max,
    "pow": pow,
    "sum": sum,
    "len": len,
}


def check_math_assertion(text: str) -> list[str]:
    """Evaluate assert statements and simple equality expressions in a sandbox.

    Only triggers when the text contains 'assert' or standalone '==' checks.
    """
    if "assert " not in text:
        return []

    issues: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("assert "):
            continue
        try:
            code = compile(line, "<math_check>", "exec")
            exec(code, dict(_MATH_NAMESPACE))  # noqa: S102
        except AssertionError:
            issues.append(f"Math assertion failed: {line}")
        except Exception as exc:  # noqa: BLE001
            issues.append(f"Math check error ({type(exc).__name__}): {line}")

    return issues


def _safe_eval_expr(expr: str) -> float | None:
    """Safely evaluate a purely numeric arithmetic expression via AST."""
    import operator
    import re

    cleaned = re.sub(r"[₹$€£,]", "", expr).strip()
    if not cleaned or not re.fullmatch(r"[0-9\.\+\-\*/%\(\)\s]+", cleaned):
        return None
    ops: dict[type[ast.operator], Callable[[float, float], float]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    uops: dict[type[ast.unaryop], Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in uops:
            return float(uops[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return float(ops[type(node.op)](left, right))
        raise ValueError("Unsupported AST node")

    try:
        tree = ast.parse(cleaned, mode="eval")
        return _eval(tree)
    except Exception:
        return None


def check_math_equations(text: str) -> list[str]:
    """Verify numeric equations of the form `<expr> = <expr>` in prose or steps."""
    import re

    issues: list[str] = []
    eq_pattern = re.compile(
        r"([₹$€£]?\s*[-+]?\d[\d,\.]*(?:\s*[\+\-\*/]\s*[₹$€£]?\s*[-+]?\d[\d,\.]*)+)\s*=\s*([₹$€£]?\s*[-+]?\d[\d,\.]*(?:\s*[\+\-\*/]\s*[₹$€£]?\s*[-+]?\d[\d,\.]*)*)"
    )
    for match in eq_pattern.finditer(text):
        lhs_val = _safe_eval_expr(match.group(1))
        rhs_val = _safe_eval_expr(match.group(2))
        if lhs_val is not None and rhs_val is not None and abs(lhs_val - rhs_val) > 1e-4:
            issues.append(
                f"Equation mismatch: '{match.group(1).strip()} = {match.group(2).strip()}'"
            )
    return issues


def run_tier1(
    answer_text: str,
    schema: type[BaseModel] | None = None,
) -> DeterministicResult:
    """Run all Tier 1 checks and return a consolidated result."""
    if not answer_text.strip():
        return DeterministicResult(
            passed=False,
            issues=["Answer is empty."],
            checks_run=["empty_guard"],
        )

    checks_run = ["json_schema", "python_syntax", "math_assertion", "math_equations"]
    issues: list[str] = []

    issues.extend(check_json_schema(answer_text, schema))
    issues.extend(check_python_syntax(answer_text))
    issues.extend(check_math_assertion(answer_text))
    issues.extend(check_math_equations(answer_text))

    return DeterministicResult(
        passed=len(issues) == 0,
        issues=issues,
        checks_run=checks_run,
    )
