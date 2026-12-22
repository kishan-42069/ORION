"""Concrete DAG topology builders for all execution strategies.

Each strategy function accepts a TaskProfile and returns a fully-wired DAG with
correct node types, dependencies, and per-node budgets.
"""

from __future__ import annotations

from adaptive_compiler.domain.enums import NodeType
from adaptive_compiler.domain.models import Budget, TaskProfile
from adaptive_compiler.runtime.graph import DAG, make_node


def _node_budget(profile: TaskProfile, *, token_fraction: float = 1.0) -> Budget:
    """Derive a node-level budget from the task-level allocation."""
    base = profile.budget_allocation
    return Budget(
        max_tokens=max(256, int(base.max_tokens * token_fraction)),
        max_llm_calls=max(1, base.max_llm_calls),
        max_retrieval_rounds=base.max_retrieval_rounds,
        timeout_seconds=base.timeout_seconds,
    )


def _scaled_timeout(base_timeout: float, floor: float = 30.0) -> float:
    """Never clamp node timeouts below a safe floor or the task budget timeout."""
    return max(floor, base_timeout)


def build_direct_path(profile: TaskProfile) -> DAG:
    """Strategy 1 — Direct Path (1-node SOLVE)."""
    dag = DAG()
    solve_node = make_node(
        NodeType.SOLVE,
        {
            "max_tokens": profile.budget_allocation.max_tokens,
            "max_llm_calls": profile.budget_allocation.max_llm_calls,
            "max_retrieval_rounds": 0,
            "timeout_seconds": profile.budget_allocation.timeout_seconds,
        },
        input_payload={"direct": True},
    )
    dag.add_node(solve_node)
    return dag


def build_reasoning_fast_path(profile: TaskProfile) -> DAG:
    """Fast Reasoning Path — 2-node graph [SOLVE -> VERIFY]."""
    dag = DAG()
    budget = profile.budget_allocation

    solve_node = make_node(
        NodeType.SOLVE,
        {
            "max_tokens": min(budget.max_tokens, 512),
            "max_llm_calls": 1,
            "max_retrieval_rounds": 0,
            "timeout_seconds": _scaled_timeout(budget.timeout_seconds),
        },
        input_payload={"fast_reasoning": True},
    )
    verify_node = make_node(
        NodeType.VERIFY,
        {
            "max_tokens": 256,
            "max_llm_calls": 1,
            "max_retrieval_rounds": 0,
            "timeout_seconds": _scaled_timeout(budget.timeout_seconds),
        },
        input_payload={"deterministic_only": True, "max_retries": 1},
    )

    dag.add_node(solve_node)
    dag.add_node(verify_node)
    dag.add_edge(solve_node.node_id, verify_node.node_id)
    return dag


def build_reasoning_chain_path(profile: TaskProfile) -> DAG:
    """Strategy 2 — Reasoning-Only Path.

    Graph: PROFILE -> DECOMPOSE -> SOLVE (subtasks) -> COMPARE -> VERIFY -> SYNTHESIZE
    """
    dag = DAG()
    budget = profile.budget_allocation
    t = _scaled_timeout(budget.timeout_seconds)

    decompose_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.15)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    solve_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.25)), max_llm_calls=max(1, budget.max_llm_calls - 2), max_retrieval_rounds=0, timeout_seconds=t)
    compare_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    verify_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    synth_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.20)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)

    profile_node = make_node(NodeType.PROFILE, {"max_tokens": 256, "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": t})
    decompose_node = make_node(NodeType.DECOMPOSE, {"max_tokens": decompose_budget.max_tokens, "max_llm_calls": decompose_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": decompose_budget.timeout_seconds})
    solve_a = make_node(NodeType.SOLVE, {"max_tokens": solve_budget.max_tokens, "max_llm_calls": solve_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": solve_budget.timeout_seconds})
    solve_b = make_node(NodeType.SOLVE, {"max_tokens": solve_budget.max_tokens, "max_llm_calls": solve_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": solve_budget.timeout_seconds})
    compare_node = make_node(NodeType.COMPARE, {"max_tokens": compare_budget.max_tokens, "max_llm_calls": compare_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": compare_budget.timeout_seconds})
    verify_node = make_node(NodeType.VERIFY, {"max_tokens": verify_budget.max_tokens, "max_llm_calls": verify_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": verify_budget.timeout_seconds})
    synthesize_node = make_node(NodeType.SYNTHESIZE, {"max_tokens": synth_budget.max_tokens, "max_llm_calls": synth_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": synth_budget.timeout_seconds})

    for node in [profile_node, decompose_node, solve_a, solve_b, compare_node, verify_node, synthesize_node]:
        dag.add_node(node)

    dag.add_edge(profile_node.node_id, decompose_node.node_id)
    dag.add_edge(decompose_node.node_id, solve_a.node_id)
    dag.add_edge(decompose_node.node_id, solve_b.node_id)
    dag.add_edge(solve_a.node_id, compare_node.node_id)
    dag.add_edge(solve_b.node_id, compare_node.node_id)
    dag.add_edge(compare_node.node_id, verify_node.node_id)
    dag.add_edge(verify_node.node_id, synthesize_node.node_id)
    return dag


def build_rag_fast_path(profile: TaskProfile) -> DAG:
    """Streamlined 4-node Adaptive RAG Path [QUERY_REWRITE -> RETRIEVE -> VERIFY -> SYNTHESIZE]."""
    dag = DAG()
    budget = profile.budget_allocation
    retrieval_rounds = max(1, budget.max_retrieval_rounds)
    t = _scaled_timeout(budget.timeout_seconds)

    qr_node = make_node(
        NodeType.QUERY_REWRITE,
        {"max_tokens": 128, "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": t},
        input_payload={"contextualize_only": True},
    )
    retrieve_node = make_node(
        NodeType.RETRIEVE,
        {"max_tokens": 256, "max_llm_calls": 1, "max_retrieval_rounds": retrieval_rounds, "timeout_seconds": t},
        input_payload={"retrieval_route": "multi_query", "fast_rag": True, "max_injected_chunks": 3, "relative_score_ratio": 0.60, "max_context_words": 700},
    )
    verify_node = make_node(
        NodeType.VERIFY,
        {"max_tokens": 128, "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": t},
        input_payload={"relevance_gate": True},
    )
    synthesize_node = make_node(
        NodeType.SYNTHESIZE,
        {"max_tokens": max(512, budget.max_tokens), "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": t},
        input_payload={"strict_grounding": True},
    )

    for node in [qr_node, retrieve_node, verify_node, synthesize_node]:
        dag.add_node(node)

    dag.add_edge(qr_node.node_id, retrieve_node.node_id)
    dag.add_edge(retrieve_node.node_id, verify_node.node_id)
    dag.add_edge(verify_node.node_id, synthesize_node.node_id)
    return dag


def build_adaptive_rag_path(profile: TaskProfile) -> DAG:
    """Strategy 3 — Adaptive RAG Path (7 nodes)."""
    dag = DAG()
    budget = profile.budget_allocation
    retrieval_rounds = max(1, budget.max_retrieval_rounds)
    t = _scaled_timeout(budget.timeout_seconds)

    qr_budget = Budget(max_tokens=256, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    retrieve_budget = Budget(max_tokens=256, max_llm_calls=1, max_retrieval_rounds=retrieval_rounds, timeout_seconds=t)
    rerank_budget = Budget(max_tokens=128, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    verify_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    synth_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.50)), max_llm_calls=max(1, budget.max_llm_calls - 3), max_retrieval_rounds=0, timeout_seconds=t)
    critique_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)

    profile_node = make_node(NodeType.PROFILE, {"max_tokens": 256, "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": t})
    qr_node = make_node(NodeType.QUERY_REWRITE, {"max_tokens": qr_budget.max_tokens, "max_llm_calls": qr_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": qr_budget.timeout_seconds})
    retrieve_node = make_node(NodeType.RETRIEVE, {"max_tokens": retrieve_budget.max_tokens, "max_llm_calls": retrieve_budget.max_llm_calls, "max_retrieval_rounds": retrieve_budget.max_retrieval_rounds, "timeout_seconds": retrieve_budget.timeout_seconds})
    rerank_node = make_node(NodeType.RERANK, {"max_tokens": rerank_budget.max_tokens, "max_llm_calls": rerank_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": rerank_budget.timeout_seconds})
    verify_node = make_node(NodeType.VERIFY, {"max_tokens": verify_budget.max_tokens, "max_llm_calls": verify_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": verify_budget.timeout_seconds})
    synthesize_node = make_node(NodeType.SYNTHESIZE, {"max_tokens": synth_budget.max_tokens, "max_llm_calls": synth_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": synth_budget.timeout_seconds})
    critique_node = make_node(NodeType.CRITIQUE, {"max_tokens": critique_budget.max_tokens, "max_llm_calls": critique_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": critique_budget.timeout_seconds})

    for node in [profile_node, qr_node, retrieve_node, rerank_node, verify_node, synthesize_node, critique_node]:
        dag.add_node(node)

    dag.add_edge(profile_node.node_id, qr_node.node_id)
    dag.add_edge(qr_node.node_id, retrieve_node.node_id)
    dag.add_edge(retrieve_node.node_id, rerank_node.node_id)
    dag.add_edge(rerank_node.node_id, verify_node.node_id)
    dag.add_edge(verify_node.node_id, synthesize_node.node_id)
    dag.add_edge(synthesize_node.node_id, critique_node.node_id)
    return dag


def build_hybrid_decomposed_path(profile: TaskProfile) -> DAG:
    """Strategy 4 — Hybrid Decomposed Path (9 nodes)."""
    dag = DAG()
    budget = profile.budget_allocation
    retrieval_rounds = max(1, budget.max_retrieval_rounds)
    t = _scaled_timeout(budget.timeout_seconds)

    decompose_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    qr_budget = Budget(max_tokens=256, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    retrieve_budget = Budget(max_tokens=256, max_llm_calls=1, max_retrieval_rounds=retrieval_rounds, timeout_seconds=t)
    rerank_budget = Budget(max_tokens=128, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    verify_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.08)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    solve_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.25)), max_llm_calls=max(1, budget.max_llm_calls - 4), max_retrieval_rounds=0, timeout_seconds=t)
    synth_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.30)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)
    critique_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.08)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=t)

    profile_node = make_node(NodeType.PROFILE, {"max_tokens": 256, "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": t})
    decompose_node = make_node(NodeType.DECOMPOSE, {"max_tokens": decompose_budget.max_tokens, "max_llm_calls": decompose_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": decompose_budget.timeout_seconds})
    qr_node = make_node(NodeType.QUERY_REWRITE, {"max_tokens": qr_budget.max_tokens, "max_llm_calls": qr_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": qr_budget.timeout_seconds})
    retrieve_node = make_node(NodeType.RETRIEVE, {"max_tokens": retrieve_budget.max_tokens, "max_llm_calls": retrieve_budget.max_llm_calls, "max_retrieval_rounds": retrieve_budget.max_retrieval_rounds, "timeout_seconds": retrieve_budget.timeout_seconds})
    rerank_node = make_node(NodeType.RERANK, {"max_tokens": rerank_budget.max_tokens, "max_llm_calls": rerank_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": rerank_budget.timeout_seconds})
    verify_node = make_node(NodeType.VERIFY, {"max_tokens": verify_budget.max_tokens, "max_llm_calls": verify_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": verify_budget.timeout_seconds})
    solve_node = make_node(NodeType.SOLVE, {"max_tokens": solve_budget.max_tokens, "max_llm_calls": solve_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": solve_budget.timeout_seconds})
    synthesize_node = make_node(NodeType.SYNTHESIZE, {"max_tokens": synth_budget.max_tokens, "max_llm_calls": synth_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": synth_budget.timeout_seconds})
    critique_node = make_node(NodeType.CRITIQUE, {"max_tokens": critique_budget.max_tokens, "max_llm_calls": critique_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": critique_budget.timeout_seconds})

    for node in [profile_node, decompose_node, qr_node, retrieve_node, rerank_node, verify_node, solve_node, synthesize_node, critique_node]:
        dag.add_node(node)

    dag.add_edge(profile_node.node_id, decompose_node.node_id)
    dag.add_edge(decompose_node.node_id, qr_node.node_id)
    dag.add_edge(qr_node.node_id, retrieve_node.node_id)
    dag.add_edge(retrieve_node.node_id, rerank_node.node_id)
    dag.add_edge(rerank_node.node_id, verify_node.node_id)
    dag.add_edge(decompose_node.node_id, solve_node.node_id)
    dag.add_edge(verify_node.node_id, synthesize_node.node_id)
    dag.add_edge(solve_node.node_id, synthesize_node.node_id)
    dag.add_edge(synthesize_node.node_id, critique_node.node_id)
    return dag
