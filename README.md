# Adaptive Reasoning Compiler with Adaptive RAG

A model-agnostic, local-first system that compiles tasks into Directed Acyclic Graphs (DAGs) with adaptive reasoning depth and policy-driven retrieval.

**Research Title:** *Compiling Problems into Reasoning Programs: Adaptive Test-Time Computation and Retrieval for Language Models*

## Stack
- Python 3.12+, uv, Pydantic v2
- PostgreSQL + pgvector, Redis
- LiteLLM (Ollama / vLLM / OpenAI / Anthropic)

## Setup
```bash
uv sync --extra dev
uv run pytest tests/unit -v
```
