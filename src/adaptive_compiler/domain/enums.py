"""Enumerations for the Adaptive Reasoning Compiler domain."""

from enum import StrEnum


class TaskType(StrEnum):
    """Classification of the incoming user task."""

    DIRECT_QA = "direct_qa"
    REASONING = "reasoning"
    KNOWLEDGE_RETRIEVAL = "knowledge_retrieval"
    MULTI_HOP = "multi_hop"
    CODE_MATH = "code_math"
    TOOL_ASSISTED = "tool_assisted"


class RetrievalNeed(StrEnum):
    """Whether external knowledge retrieval is required for a task."""

    NONE = "none"
    OPTIONAL = "optional"
    MANDATORY = "mandatory"


class NodeType(StrEnum):
    """Type of an execution node within a compiled DAG."""

    PROFILE = "profile"
    DECOMPOSE = "decompose"
    QUERY_REWRITE = "query_rewrite"
    RETRIEVE = "retrieve"
    RERANK = "rerank"
    SOLVE = "solve"
    COMPARE = "compare"
    CRITIQUE = "critique"
    VERIFY = "verify"
    REPLAN = "replan"
    SYNTHESIZE = "synthesize"


class NodeStatus(StrEnum):
    """Lifecycle state of an execution node."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class SufficiencyState(StrEnum):
    """Evidence sufficiency assessment outcome after a retrieval round."""

    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"
    INCONCLUSIVE = "inconclusive"


class RetrievalRoute(StrEnum):
    """Retrieval strategy selected by the adaptive RAG controller."""

    NO_RETRIEVAL = "no_retrieval"
    SINGLE_RETRIEVAL = "single_retrieval"
    MULTI_QUERY = "multi_query"
    DECOMPOSED_RETRIEVAL = "decomposed_retrieval"


class FailureClass(StrEnum):
    """Root-cause classification for a node execution failure."""

    SYNTAX_ERROR = "syntax_error"
    SCHEMA_VIOLATION = "schema_violation"
    EVIDENCE_MISSING = "evidence_missing"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    TIMEOUT = "timeout"
    LOGICAL_FALLACY = "logical_fallacy"
    UNKNOWN = "unknown"
