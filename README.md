# 🔬 Research Agent

A production-grade AI research agent built with **LangGraph**, **Cohere**, and a full suite of research tools. Features **Plan-and-Execute** planning, **ReAct** execution, **episodic + context memory**, **MongoDB checkpointing**, and a **Human-in-the-Loop (HITL)** approval gate before publishing.

---

## Screenshots

**Step 1 — Agent starts, generates a research plan:**

![Research Plan](1.png)

**Step 2 — HITL Review Gate: read the report, then approve, revise, or reject:**

![HITL Gate](2.png)

**Step 3 — Report approved and published to disk:**

![Published Report](3.png)

---

## Architecture

```
┌─────────────┐
│   planner   │  Plan-and-Execute: LLM creates a step-by-step plan
└──────┬──────┘
       │
┌──────▼──────┐
│  executor   │  ReAct loop: picks tool → runs it → observes → next step
└──────┬──────┘
       │
┌──────▼──────┐
│ synthesizer │  Combines all tool outputs → structured markdown report
└──────┬──────┘
       │
┌──────▼──────┐
│  hitl_gate  │  ⛔ Human reviews → Approve / Revise / Reject
└──────┬──────┘
       │ (if revise)
┌──────▼──────┐
│   reviser   │  LLM edits report based on human feedback → back to HITL
└──────┬──────┘
       │ (if approve)
┌──────▼──────┐
│  publisher  │  Saves report to ./reports/<topic>_<id>.md
└─────────────┘
```

### Research Tools

| Tool | Source | Purpose |
|------|--------|---------|
| `web_search` | DuckDuckGo (free) | General web search |
| `wikipedia_search` | Wikipedia API (free) | Background & definitions |
| `news_search` | NewsAPI / DDG News fallback | Recent news & events |
| `arxiv_search` | arXiv (free) | Academic papers |
| `synthesize_results` | Cohere LLM | Combine all outputs into report |

### Memory System

- **Context Memory** — in-session working memory (facts, entities, summaries) that travels with the graph state
- **Episodic Memory** — MongoDB-persisted past research sessions with text-similarity search, used to inform future plans

### Checkpointing

LangGraph checkpoints every node transition. By default it uses **MongoDB** (`langgraph-checkpoint-mongodb`). If MongoDB is unreachable at startup, it automatically falls back to **in-memory saving** (no persistence across restarts) with a warning:

```
[warn] MongoDB checkpointer unavailable, using in-memory saver
```

To enable persistent checkpointing, make sure MongoDB is running and `MONGODB_URI` is set correctly in your `.env`.

---

## Setup

### 1. Extract & enter the project

```bash
unzip research_agent.zip
cd research_agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
# Required
COHERE_API_KEY=your_cohere_api_key_here
COHERE_MODEL=command-r-plus

# Required for persistent checkpoints + episodic memory
MONGODB_URI=mongodb://localhost:27017
MONGODB_DB=research_agent

# Optional – falls back to DuckDuckGo news if not set
NEWS_API_KEY=

# Agent settings
MAX_SEARCH_RESULTS=5
MAX_ITERATIONS=10
LOG_LEVEL=INFO
```

> **Cohere API key:** https://dashboard.cohere.com/api-keys  
> **NewsAPI key (optional):** https://newsapi.org/register  
> **MongoDB:** Install locally via https://www.mongodb.com/try/download/community, or use a free [MongoDB Atlas](https://www.mongodb.com/atlas) cluster — paste the Atlas connection string into `MONGODB_URI`.

---

## Usage

### Interactive CLI

```bash
python main.py
```

### One-liner with auto-approve (skips HITL prompt)

```bash
python main.py --topic "quantum computing" --auto-approve
```

### List past research episodes

```bash
python main.py --list-episodes
```

### Resume a previous session

```bash
python main.py --resume <episode_id>
```

---

## Programmatic API

```python
from api import ResearchAgentAPI

agent = ResearchAgentAPI()

# Auto-approve – no HITL prompt
result = agent.research("climate change solutions", auto_approve=True)
print(result.report)
print(f"Status : {result.status}")
print(f"Plan   : {result.plan}")

# With a custom HITL callback
def my_reviewer(state):
    print("Preview:", state["final_report"][:500])
    return {"decision": "approve"}   # or "revise" / "reject"

result = agent.research("AI safety", hitl_callback=my_reviewer)

# Search past research
for ep in agent.search_past_research("machine learning"):
    print(ep.topic, ep.created_at)
```

---

## Project Structure

```
research_agent/
├── main.py                    # CLI entry point
├── api.py                     # Programmatic API
├── requirements.txt
├── .env.example               # Copy to .env and fill in keys
├── 1.png / 2.png / 3.png      # Screenshots (this README)
├── config/
│   ├── __init__.py
│   └── settings.py            # All settings loaded from .env
├── src/
│   ├── agents/
│   │   └── research_agent.py  # LangGraph graph (nodes + routing)
│   ├── tools/
│   │   └── research_tools.py  # All 5 research tools
│   └── memory/
│       └── memory_store.py    # Episodic (MongoDB) + Context memory
├── reports/                   # Auto-created: published reports (.md)
└── tests/
    └── test_agent.py
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `COHERE_API_KEY` | — | **Required.** Cohere API key |
| `COHERE_MODEL` | `command-r-plus` | Cohere model name |
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB connection string |
| `MONGODB_DB` | `research_agent` | Database name for checkpoints + memory |
| `NEWS_API_KEY` | — | Optional. Falls back to DuckDuckGo news |
| `MAX_SEARCH_RESULTS` | `5` | Results returned per tool call |
| `MAX_ITERATIONS` | `10` | Max executor loop iterations |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## HITL Gate Options

After the report is synthesized you are shown a preview and asked:

| Choice | Action |
|--------|--------|
| `a` — Approve | Publishes the report to `./reports/` |
| `r` — Revise | Enter feedback; the LLM rewrites the report; gate reopens |
| `x` — Reject | Discards the report |

Up to 3 revision rounds are supported before the gate auto-closes.

---

## MongoDB Notes

- **Checkpoints** (LangGraph node snapshots) and **episodic memory** (past research sessions) are both stored in the database specified by `MONGODB_DB`.
- Collections created automatically: `checkpoints`, `episodes`.
- If you use **MongoDB Atlas**, replace `MONGODB_URI` with your Atlas connection string, e.g.:
  ```
  MONGODB_URI=mongodb+srv://user:password@cluster.mongodb.net/?retryWrites=true&w=majority
  ```
- If MongoDB is not available, the agent still runs fully — checkpoints are kept in memory for the duration of the session only.

---

## Requirements

- Python 3.10+
- Cohere API key
- MongoDB (local or Atlas) — optional but recommended for persistence
- Internet connection for web / Wikipedia / arXiv search