# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- Python 3.11, managed with `uv`
- Dependencies: `langgraph`, `notebook` (Jupyter), `python-dotenv`

## Commands

```bash
# Install dependencies
uv sync

# Launch Jupyter notebook
uv run jupyter notebook

# Run a script directly
uv run python main.py
```

## Architecture

This is a LangGraph learning repository. Code lives in numbered Jupyter notebooks (e.g. `1_simplegraph.ipynb`) rather than Python modules.

### LangGraph pattern used here

Each notebook defines a typed state, node functions, and a compiled graph:

1. **State** — a `TypedDict` that holds all graph data (e.g. `PortfolioState`)
2. **Nodes** — plain Python functions that receive and mutate state
3. **Graph** — built with `StateGraph`, wired via `add_node` / `add_edge`, then compiled with `.compile()`
4. **Invocation** — `graph.invoke({...})` runs the graph from `START` to `END`

Nodes mutate the state dict in-place; they don't need to return a value. The graph visualisation uses `graph.get_graph().draw_mermaid_png()`.

Environment variables (e.g. API keys for LLM-backed nodes) are loaded via `python-dotenv`; put them in a `.env` file at the repo root.
