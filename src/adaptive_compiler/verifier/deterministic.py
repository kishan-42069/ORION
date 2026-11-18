"""Tier 1: Deterministic verification checks.

Pure functions — no I/O, no LLM calls. Checks:
  - JSON/Pydantic schema validity
  - Python syntax correctness
  - Mathematical assertion evaluation in a sandboxed namespace
"""

from __future__ import annotations

import ast
import json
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

    checks_run = ["json_schema", "python_syntax", "math_assertion"]
    issues: list[str] = []

    issues.extend(check_json_schema(answer_text, schema))
    issues.extend(check_python_syntax(answer_text))
    issues.extend(check_math_assertion(answer_text))

    return DeterministicResult(
        passed=len(issues) == 0,
        issues=issues,
        checks_run=checks_run,
    )
