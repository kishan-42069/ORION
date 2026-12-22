"""Fast rule-based heuristic classification for tasks.

Performs deterministic regex and structural matching in < 1ms without LLM calls.
"""

from __future__ import annotations

import re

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
    route: str | None = None
    reasons: list[str] = Field(default_factory=list)


_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|greetings|who\s+are\s+you)\b",
    re.IGNORECASE,
)

_ARITHMETIC_PATTERN = re.compile(
    r"^(\s*(what\s+is\s+|calculate\s+|evaluate\s+)?[-+\d\(\)\s\.]+([\+\-\*/\%]|\*\*)[-+\d\(\)\s\.\+\-\*/\%]+\s*\??\s*)$",
    re.IGNORECASE,
)

_SIMPLE_FACT_PATTERN = re.compile(
    r"^\s*(what\s+is\s+(the\s+)?(capital|meaning|definition|formula|currency|population)\s+of\b|define\s+[a-z0-9_\-\s]+\??\s*$|who\s+(wrote|invented|discovered|founded)\s+)",
    re.IGNORECASE,
)

_MATH_KEYWORDS = re.compile(
    r"\b(solve\s+for\s+[a-z]|factor\b|derivative\s+of|integral\s+of|quadratic\s+formula|pythagorean)\b",
    re.IGNORECASE,
)

_WORD_MATH_PATTERN = re.compile(
    r"(?=.*\d)(?=.*\b(cost|costs|price|total|more\s+than|less\s+than|how\s+much|how\s+many|sum|difference|product|ratio|percent|percentage|age|years\s+old|speed|distance|time|minutes|hours|apples|balls|coins|bat|train|profit|loss|discount|verify\s+your\s+math)\b)",
    re.IGNORECASE | re.DOTALL,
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

_DOC_SECTION_PATTERN = re.compile(
    r"\b(section\s+[a-z0-9]+|chapter\s+[a-z0-9]+|appendix\s+[a-z0-9]+|(?:the\s+)?(?:ingested|uploaded|attached)\s+(?:doc|document|documents|spec|specification|pdf|file|files|report|paper)|the\s+(?:document|spec|specification|pdf|file|report|paper)|according\s+to\s+(?:the\s+)?(?:ingested\s+|uploaded\s+|attached\s+)?(?:doc|document|documents|spec|pdf|file))\b",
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
    token_count = len(text.split())
    reasons: list[str] = []

    has_attachments = bool(attached_documents and len(attached_documents) > 0)
    freshness_needed = bool(_FRESHNESS_PATTERN.search(text))
    is_multihop = bool(_MULTIHOP_PATTERN.search(text))

    # 1. Condition A: Greetings / Trivial Conversational (no attachments, short)
    if not has_attachments and _GREETING_PATTERN.match(text) and token_count <= 6:
        reasons.append("Matched greeting/conversational pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.DIRECT_QA,
            complexity_score=0.05,
            uncertainty_score=0.01,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            route="DIRECT",
            reasons=reasons,
        )

    # 2. Condition A: Pure Arithmetic (short, no attachments)
    if (
        not has_attachments
        and token_count < 15
        and not is_multihop
        and _ARITHMETIC_PATTERN.match(text)
    ):
        reasons.append("Matched trivial arithmetic pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.CODE_MATH,
            complexity_score=0.1,
            uncertainty_score=0.02,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            route="DIRECT",
            reasons=reasons,
        )

    # 3. Condition A: Straightforward short single-fact / definition queries
    if (
        not has_attachments
        and not freshness_needed
        and not is_multihop
        and token_count < 15
        and _SIMPLE_FACT_PATTERN.match(text)
    ):
        reasons.append("Matched trivial single-fact or definition pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.DIRECT_QA,
            complexity_score=0.15,
            uncertainty_score=0.1,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            route="DIRECT",
            reasons=reasons,
        )

    # 4. Condition B: Self-contained math/logic word problem (no docs, no freshness/multihop)
    if (
        not has_attachments
        and not freshness_needed
        and not is_multihop
        and _WORD_MATH_PATTERN.search(text)
    ):
        reasons.append("Matched self-contained math/logic word problem pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.REASONING,
            complexity_score=0.45,
            uncertainty_score=0.1,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            route="REASONING_FAST",
            reasons=reasons,
        )

    # 5. Symbolic Math Keywords
    if _MATH_KEYWORDS.search(text):
        reasons.append("Matched symbolic math keyword pattern")
        return HeuristicResult(
            matched=True,
            task_type=TaskType.CODE_MATH,
            complexity_score=0.4,
            uncertainty_score=0.05,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            reasons=reasons,
        )

    # 6. Explicit Code snippets or programming requests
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

    # 7. Explicit Document Attachments or Document/Section Lookups -> Streamlined 4-node RAG_FAST
    if has_attachments or _DOC_SECTION_PATTERN.search(text):
        reasons.append(
            "Task targets document sections or attached documents"
            if _DOC_SECTION_PATTERN.search(text)
            else "Task includes explicit document attachments"
        )
        return HeuristicResult(
            matched=True,
            task_type=TaskType.KNOWLEDGE_RETRIEVAL,
            complexity_score=0.5,
            uncertainty_score=0.3,
            knowledge_freshness_needed=freshness_needed,
            retrieval_need=RetrievalNeed.MANDATORY,
            route="RAG_FAST",
            reasons=reasons,
        )

    # 8. Multi-Hop Comparison
    if is_multihop:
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

    return HeuristicResult(
        matched=False,
        knowledge_freshness_needed=freshness_needed,
        retrieval_need=RetrievalNeed.MANDATORY if freshness_needed else RetrievalNeed.NONE,
        reasons=["No deterministic heuristic match found; requires model classification"],
    )
