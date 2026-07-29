# LangGraph Learning Series

A step-by-step exploration of [LangGraph](https://github.com/langchain-ai/langgraph) — from bare-bones state graphs to agentic AI with tool calling, memory, observability, and human-in-the-loop control.

Each concept is introduced in a numbered notebook so you can follow along in order or jump to the topic you need.

---

## Concepts Covered

| # | File | Concept |
|---|------|---------|
| 1 | `1_simplegraph.ipynb` | Building a basic state graph |
| 2 | `2_graph_with_condition.ipynb` | Conditional edges and branching |
| 3 | `3_langchain_chat.ipynb` | LangChain LLM integration (chatbot) |
| 4 | `4.tool_call.ipynb` | Tool calling with `ToolNode` |
| 5 | `5.langsmith.ipynb` | Tracing with LangSmith |
| 6 | `6.memory_agent.ipynb` | Persistent memory across turns (`MemorySaver`) |
| 7 | `8_HITL.py` | Human-in-the-Loop with `interrupt()` |

---

## Notebook Walkthroughs

### 1 — Simple Graph (`1_simplegraph.ipynb`)

Introduces the core LangGraph primitives: `TypedDict` state, node functions, and `StateGraph`.

**Graph flow:**
```
START → calc_total_node → convert_inr_node → END
```

- `calc_total` — applies an 8% fee to the USD amount
- `convert_inr` — converts the result to INR (× 95)

```python
graph.invoke({"amount_usd": 1000})
# → {'amount_usd': 1000, 'total_usd': 1080.0, 'total_inr': 102600.0}
```

---

### 2 — Conditional Edges (`2_graph_with_condition.ipynb`)

Adds dynamic routing using `add_conditional_edges`. The graph branches to a different currency converter based on the `target_currency` field in state.

**Graph flow:**
```
START → calc_total_node → [INR] → convert_inr_node → END
                        → [EUR] → convert_eur_node → END
```

```python
graph.invoke({"amount_usd": 1000, "target_currency": "EUR"})
# → {'amount_usd': 1000, 'total_usd': 1080.0, 'target_currency': 'EUR', 'total': 1620.0}
```

---

### 3 — LangChain Chat Integration (`3_langchain_chat.ipynb`)

Wires a LangChain LLM (`gemini-2.5-flash-lite`) into a LangGraph node to build a stateful chatbot. The `add_messages` reducer automatically appends new messages to the conversation history.

**Graph flow:**
```
START → chatbot_node → END
```

Includes a multi-turn REPL loop (type `exit` / `quit` / `stop` to end).

---

### 4 — Tool Calling (`4.tool_call.ipynb`)

Extends the chatbot with a custom `@tool` and the prebuilt `ToolNode`. The LLM decides when to invoke `get_stock_price(symbol)` and the graph loops through the tool node until the answer is ready.

**Graph flow:**
```
START → chatbot ──(needs tool)──→ tools → chatbot → END
                └──(done)──────────────────────────→ END
```

**Tool:** `get_stock_price(symbol)` — returns a hardcoded price for `RIL`, `AMZN`, or `TSLA`.

```python
graph.invoke({"messages": [{"role": "user", "content": "What is the price of RIL?"}]})
# → "123.5"
```

---

### 5 — LangSmith Tracing (`5.langsmith.ipynb`)

Same agent as notebook 4, with LangSmith observability added via the `@traceable` decorator. Every graph invocation is recorded as a trace in your LangSmith project.

```python
@traceable
def call_graph(query: str):
    state = graph.invoke({"messages": [{"role": "user", "content": query}]})
    return state["messages"][-1].content
```

Requires `LANGCHAIN_API_KEY` and `LANGCHAIN_PROJECT` in your `.env` file.

---

### 6 — Memory Agent (`6.memory_agent.ipynb`)

Introduces `MemorySaver` as a checkpointer so the agent remembers conversation history across multiple `graph.invoke()` calls. Different `thread_id` values in the config give each user their own isolated conversation.

```python
config1 = {"configurable": {"thread_id": "1"}}
config2 = {"configurable": {"thread_id": "2"}}

graph.invoke({"messages": [...]}, config=config1)  # thread 1
graph.invoke({"messages": [...]}, config=config2)  # thread 2 — separate memory
```

---

### 7 — Human-in-the-Loop (`8_HITL.py`)

Demonstrates `interrupt()` — the graph pauses mid-execution and waits for a human decision before continuing. Uses two tools:

- `get_stock_price(symbol)` — look up price
- `buy_stocks(symbol, quantity, total_price)` — pauses and asks the user to approve or cancel before executing the purchase

**Flow:**
1. User asks for price → LLM calls `get_stock_price`
2. User asks to buy → LLM calls `buy_stocks` → graph **interrupts**
3. Terminal prompts `Approve (yes/no):`
4. `graph.invoke(Command(resume=decision))` resumes from the interrupt point

```bash
uv run python 8_HITL.py
```

---

## Setup

**Prerequisites:** Python 3.11+, [`uv`](https://github.com/astral-sh/uv)

```bash
# Clone and install
git clone <repo-url>
cd langraph
uv sync

# Create .env and fill in your API keys
touch .env
```

### Required environment variables

```env
GOOGLE_API_KEY=<your-google-ai-key>         # for Gemini models (all notebooks)
LANGCHAIN_API_KEY=<your-langsmith-key>      # notebook 5 only
LANGCHAIN_PROJECT=<your-project-name>       # notebook 5 only
LANGCHAIN_TRACING_V2=true                   # notebook 5 only
```

---

## Running

```bash
# Open all notebooks in Jupyter
uv run jupyter notebook

# Run the HITL script directly
uv run python 8_HITL.py
```

---

## Tech Stack

| Library | Role |
|---------|------|
| `langgraph` | Graph orchestration framework |
| `langchain` / `langchain-core` | LLM abstraction and tool primitives |
| `langchain-google-genai` | Gemini model provider |
| `langsmith` | Tracing and observability |
| `python-dotenv` | Environment variable loading |
| `notebook` | Jupyter notebook runtime |

---

## Key LangGraph Patterns

```
State (TypedDict)
   ↓
Nodes (plain Python functions)
   ↓
StateGraph — wired with add_edge / add_conditional_edges
   ↓
graph.compile()   ← optionally add checkpointer=MemorySaver()
   ↓
graph.invoke({...})
```

- **Reducers** — `Annotated[list, add_messages]` merges message lists instead of replacing them
- **`tools_condition`** — prebuilt router that checks whether the LLM returned a tool call
- **`ToolNode`** — prebuilt node that executes tool calls and returns results as messages
- **`MemorySaver`** — in-memory checkpointer that persists state between invocations per `thread_id`
- **`interrupt()`** — suspends graph execution and surfaces a value to the caller; resume with `Command(resume=value)`
