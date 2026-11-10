"""Fast rule-based heuristic classification for tasks.

Performs deterministic regex and structural matching in < 1ms without LLM calls.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from adaptive_compiler.domain.enums import RetrievalNeed, TaskType


class HeuristicResult(BaseModel):
    """Result emitted by the heuristic filter."""

    matched: bool = False
    task_type: TaskType | None = None
    complexity_score: float = 0.1
    uncertainty_score: float = 0.05
    knowledge_freshness_needed: bool = False
    retrieval_need: RetrievalNeed = RetrievalNeed.NONE
    reasons: list[str] = Field(default_factory=list)


# Pattern collections
_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|greetings|who\s+are\s+you)\b",
    re.IGNORECASE,
)

_ARITHMETIC_PATTERN = re.compile(
    r"^(\s*(what\s+is\s+|calculate\s+|evaluate\s+)?[-+]?\d+(\.\d+)?\s*[\+\-\*/\^%]\s*[-+]?\d+(\.\d+)?(\s*[\+\-\*/\^%]\s*[-+]?\d+(\.\d+)?)*\s*\??\s*)$",
    re.IGNORECASE,
)

_MATH_KEYWORDS = re.compile(
    r"\b(solve\s+for\s+[a-z]|factor\b|derivative\s+of|integral\s+of|quadratic\s+formula|pythagorean)\b",
    re.IGNORECASE,
)

_CODE_SYNTAX_PATTERN = re.compile(
    r"(```[a-zA-Z]*\n[\s\S]*?\n```|def\s+\w+\s*\(|class\s+\w+(\s*\(.*?\))?\s*:|import\s+[a-zA-Z_]\w*|from\s+[a-zA-Z_]\w*\s+import|function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=)",
)

_CODE_KEYWORDS = re.compile(
    r"\b(write\s+a\s+(python|javascript|typescript|bash|sql|rust|go|c\+\+)\s+(script|function|program)|debug\s+this\s+code|syntax\s+error|fix\s+the\s+bug)\b",
    re.IGNORECASE,
)

_FRESHNESS_PATTERN = re.compile(
    r"\b(latest|current|recent|today|yesterday|this\s+week|this\s+month|news|stock\s+price|breaking)\b",
    re.IGNORECASE,
)

_MULTIHOP_PATTERN = re.compile(
    r"\b(compare\b.*\b(with|to|and)\b|difference\s+between|both\b.*\band\b.*\?|which\s+is\s+(better|faster|larger)\b.*\band\s+why)\b",
    re.IGNORECASE,
)


def apply_heuristics(
    raw_task: str,
    attached_documents: list[str] | None = None,
) -> HeuristicResult:
    """Analyze raw task with deterministic rules and return classification if high confidence."""
    text = raw_task.strip()
    reasons: list[str] = []

    has_attachments = bool(attached_documents and len(attached_documents) > 0)
    freshness_needed = bool(_FRESHNESS_PATTERN.search(text))

    # 1. Greetings / Trivial Conversational
    if _GREETING_PATTERN.match(text) and len(text.split()) <= 6:
        reasons.append("Matched greeting/conversational pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.DIRECT_QA,
            complexity_score=0.05,
            uncertainty_score=0.01,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            reasons=reasons,
        )

    # 2. Pure Arithmetic or Symbolic Math
    if _ARITHMETIC_PATTERN.match(text) or _MATH_KEYWORDS.search(text):
        reasons.append("Matched arithmetic or math keyword pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.CODE_MATH,
            complexity_score=0.2 if _ARITHMETIC_PATTERN.match(text) else 0.4,
            uncertainty_score=0.05,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            reasons=reasons,
        )

    # 3. Explicit Code snippets or programming requests
    if _CODE_SYNTAX_PATTERN.search(text) or _CODE_KEYWORDS.search(text):
        reasons.append("Matched code syntax or programming request pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.CODE_MATH,
            complexity_score=0.5,
            uncertainty_score=0.1,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE if not has_attachments else RetrievalNeed.MANDATORY,
            reasons=reasons,
        )

    # 4. Explicit Document Attachments with queries
    if has_attachments:
        reasons.append("Task includes explicit document attachments")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.KNOWLEDGE_RETRIEVAL,
            complexity_score=0.5,
            uncertainty_score=0.3,
            knowledge_freshness_needed=freshness_needed,
            retrieval_need=RetrievalNeed.MANDATORY,
            reasons=reasons,
        )

    # 5. Multi-Hop Comparison
    if _MULTIHOP_PATTERN.search(text):
        reasons.append("Matched multi-hop comparison pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.MULTI_HOP,
            complexity_score=0.7,
            uncertainty_score=0.4,
            knowledge_freshness_needed=freshness_needed,
            retrieval_need=RetrievalNeed.OPTIONAL if not freshness_needed else RetrievalNeed.MANDATORY,
            reasons=reasons,
        )

    # If inconclusive, indicate no match
    return HeuristicResult(
        matched=False,
        knowledge_freshness_needed=freshness_needed,
        retrieval_need=RetrievalNeed.MANDATORY if freshness_needed else RetrievalNeed.NONE,
        reasons=["No deterministic heuristic match found; requires model classification"],
    )
