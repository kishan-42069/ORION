"""Ablation configuration and CLI feature toggles.

Controls which system components are active during evaluation to measure
the isolated contribution of each subsystem per PRD §14 ablation plan.
"""

from __future__ import annotations

import argparse
from typing import Any

from pydantic import BaseModel, Field


class AblationConfig(BaseModel):
    no_profiler: bool = Field(default=False, description="Bypass dynamic profiling; use static default profile.")
    no_adaptive_routing: bool = Field(default=False, description="Force fixed topology; skip dynamic compiler routing.")
    no_query_rewriting: bool = Field(default=False, description="Skip query rewriting/decomposition; use raw query.")
    no_reranking: bool = Field(default=False, description="Bypass reranker; use raw hybrid search rank.")
    no_sufficiency_check: bool = Field(default=False, description="Skip sufficiency checking; assume sufficient.")
    no_iterative_retrieval: bool = Field(default=False, description="Cap retrieval rounds to 1.")
    no_verification: bool = Field(default=False, description="Bypass multi-tier verification checks.")
    no_replanning: bool = Field(default=False, description="Disable failure recovery and selective replanning.")

    def is_default(self) -> bool:
        return not any([
            self.no_profiler, self.no_adaptive_routing, self.no_query_rewriting,
            self.no_reranking, self.no_sufficiency_check, self.no_iterative_retrieval,
            self.no_verification, self.no_replanning,
        ])

    def active_ablations(self) -> list[str]:
        return [name for name, value in self.model_dump().items() if value]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AblationConfig:
        return cls(**data)

    @classmethod
    def add_cli_arguments(cls, parser: argparse.ArgumentParser) -> None:
        group = parser.add_argument_group("Ablation Flags")
        group.add_argument("--no-profiler", action="store_true", help="Bypass task profiler.")
        group.add_argument("--no-adaptive-routing", action="store_true", help="Disable dynamic DAG compilation.")
        group.add_argument("--no-query-rewriting", action="store_true", help="Disable query reformulation.")
        group.add_argument("--no-reranking", action="store_true", help="Bypass neural reranker.")
        group.add_argument("--no-sufficiency-check", action="store_true", help="Skip evidence sufficiency check.")
        group.add_argument("--no-iterative-retrieval", action="store_true", help="Cap retrieval rounds to 1.")
        group.add_argument("--no-verification", action="store_true", help="Bypass verification checks.")
        group.add_argument("--no-replanning", action="store_true", help="Disable selective replanning.")

    @classmethod
    def from_parsed_args(cls, args: argparse.Namespace) -> AblationConfig:
        return cls(
            no_profiler=getattr(args, "no_profiler", False),
            no_adaptive_routing=getattr(args, "no_adaptive_routing", False),
            no_query_rewriting=getattr(args, "no_query_rewriting", False),
            no_reranking=getattr(args, "no_reranking", False),
            no_sufficiency_check=getattr(args, "no_sufficiency_check", False),
            no_iterative_retrieval=getattr(args, "no_iterative_retrieval", False),
            no_verification=getattr(args, "no_verification", False),
            no_replanning=getattr(args, "no_replanning", False),
        )
