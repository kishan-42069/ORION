"""VERIFY node executor.

Performs lightweight deterministic checks on upstream node outputs:
- Output presence check (node must have produced something)
- Minimum length guard (non-empty answer)
- JSON schema check for structured outputs
- Code syntax check for code answers

LLM-based grounding verification is deferred to Phase 7 (verifier/).
"""

from __future__ import annotations

import ast
import json

from adaptive_compiler.domain.models import ExecutionNode
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult


def _check_non_empty(text: str) -> str | None:
    """Return an issue string if text is effectively empty, else None."""
    stripped = text.strip()
    if not stripped:
        return "Output is empty."
    if len(stripped.split()) < 2:
        return f"Output suspiciously short ({len(stripped.split())} words)."
    return None


def _check_json_valid(text: str) -> str | None:
    """Return an issue string if text claims to be JSON but is invalid."""
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json.loads(stripped)
        except json.JSONDecodeError as e:
            return f"Invalid JSON: {e}"
    return None


def _check_python_syntax(text: str) -> str | None:
    """Return an issue string if text looks like Python but has syntax errors."""
    if "def " not in text and "import " not in text:
        return None
    try:
        ast.parse(text)
    except SyntaxError as e:
        return f"Python syntax error: {e}"
    return None


async def execute_verify(
    node: ExecutionNode,
    context: ExecutionContext,
    services: ExecutorServices,
) -> NodeResult:
    """Run deterministic verification checks on the most recent answer output."""
    # Find the most recent answer-like output.
    answer_text = ""
    for payload in context.all_outputs().values():
        if isinstance(payload, dict):
            # Prefer merged_answer (COMPARE) > answer (SOLVE).
            for key in ("merged_answer", "answer", "final_answer"):
                if key in payload and isinstance(payload[key], str):
                    answer_text = payload[key]

    issues: list[str] = []

    if not answer_text:
        issues.append("No answer output found in context from upstream nodes.")
    else:
        for checker in (_check_non_empty, _check_json_valid, _check_python_syntax):
            issue = checker(answer_text)
            if issue:
                issues.append(issue)

    passed = len(issues) == 0

    return NodeResult(
        output={
            "passed": passed,
            "issues": issues,
            "checks_run": ["non_empty", "json_valid", "python_syntax"],
        },
    )
