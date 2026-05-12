"""
Core Research Agent built on LangGraph.
Checkpoints persisted via MongoDB (langgraph-checkpoint-mongodb).
"""
from __future__ import annotations
from pymongo import MongoClient
import json
import textwrap
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TypedDict

import cohere
from langgraph.graph import END, StateGraph


from config.settings import settings
from src.memory.memory_store import ContextMemory, Episode, EpisodicMemoryStore
from src.tools.research_tools import ALL_TOOLS, SynthesizerTool


# ──────────────────────────────────────────────
# State
# ──────────────────────────────────────────────

class AgentState(TypedDict):
    topic: str
    episode_id: str
    plan: List[str]
    current_step_index: int
    completed_steps: List[str]
    tool_outputs: List[Dict[str, Any]]
    iteration_count: int
    context_memory: Dict[str, Any]
    final_report: str
    hitl_decision: Literal["approve", "revise", "reject", "pending"]
    hitl_feedback: str
    revision_count: int
    status: str
    error: Optional[str]


# ──────────────────────────────────────────────
# Cohere helpers
# ──────────────────────────────────────────────

def _get_cohere_client() -> cohere.Client:
    return cohere.Client(api_key=settings.COHERE_API_KEY)


def _llm_chat(client: cohere.Client, prompt: str, max_tokens: int = 1500) -> str:
    resp = client.chat(model=settings.COHERE_MODEL, message=prompt, max_tokens=max_tokens)
    return resp.text.strip()


def _truncate_str(text: str, n: int) -> str:
    return text[:n] + "…" if len(text) > n else text


# ──────────────────────────────────────────────
# Node 1 – Planner
# ──────────────────────────────────────────────

def planner_node(state: AgentState) -> AgentState:
    topic = state["topic"]
    client = _get_cohere_client()

    mem_store = EpisodicMemoryStore(settings.MONGODB_URI, settings.MONGODB_DB)
    past_episodes = mem_store.search_similar_topics(topic, limit=2)
    past_context = ""
    if past_episodes:
        past_context = "Relevant past research sessions:\n" + "\n".join(
            f"  - Topic: {ep.topic} | Snippet: {ep.final_report[:200]}"
            for ep in past_episodes
        )

    prompt = textwrap.dedent(f"""
        You are a research planning expert. Create a step-by-step research plan for: "{topic}"

        {past_context}

        Available tools:
        - web_search: General web search
        - wikipedia_search: Background and definitions
        - news_search: Recent news
        - arxiv_search: Academic papers
        - synthesize_results: Combine findings into report

        Rules:
        1. Generate 4-8 concrete steps.
        2. Each step specifies WHICH TOOL and WHAT to search.
        3. LAST step MUST be "synthesize_results: compile comprehensive report".
        4. Return ONLY a JSON array of strings, no extra text.
           Example: ["web_search: X overview", "wikipedia_search: X", "synthesize_results: compile report"]
    """).strip()

    raw = _llm_chat(client, prompt, max_tokens=800)

    try:
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        plan: List[str] = json.loads(clean)
        if not isinstance(plan, list):
            raise ValueError("not a list")
    except Exception:
        plan = [
            f"web_search: {topic} overview",
            f"wikipedia_search: {topic}",
            f"news_search: {topic} latest news",
            f"arxiv_search: {topic} research papers",
            "synthesize_results: compile comprehensive report",
        ]

    ctx = ContextMemory(current_topic=topic)

    return {
        **state,
        "plan": plan,
        "current_step_index": 0,
        "completed_steps": [],
        "tool_outputs": [],
        "context_memory": ctx.model_dump(),
        "hitl_decision": "pending",
        "hitl_feedback": "",
        "revision_count": 0,
        "final_report": "",
        "iteration_count": 0,
        "status": "planned",
        "error": None,
    }


# ──────────────────────────────────────────────
# Node 2 – Executor (ReAct)
# ──────────────────────────────────────────────

def executor_node(state: AgentState) -> AgentState:
    plan = state["plan"]
    idx = state["current_step_index"]

    if idx >= len(plan):
        return {**state, "status": "execution_complete"}

    step = plan[idx]
    client = _get_cohere_client()
    ctx = ContextMemory(**state["context_memory"])
    tool_outputs = list(state["tool_outputs"])
    iteration_count = state["iteration_count"] + 1

    # REASON
    reason_prompt = textwrap.dedent(f"""
        You are executing research step {idx + 1} of {len(plan)}.
        Step: "{step}"

        Context:
        {ctx.to_prompt_string()}

        Available tools: web_search, wikipedia_search, news_search, arxiv_search, synthesize_results

        Respond ONLY as JSON: {{"tool": "<tool_name>", "query": "<search query>"}}
    """).strip()

    raw_reason = _llm_chat(client, reason_prompt, max_tokens=200)

    try:
        clean = raw_reason.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        action = json.loads(clean)
        tool_name = action.get("tool", "web_search")
        query = action.get("query", state["topic"])
    except Exception:
        tool_name = "web_search"
        query = step.split(":", 1)[-1].strip() if ":" in step else state["topic"]
        for t in ["web_search", "wikipedia_search", "news_search", "arxiv_search", "synthesize_results"]:
            if t in step.lower():
                tool_name = t
                break

    # ACT
    if tool_name == "synthesize_results":
        synth: SynthesizerTool = ALL_TOOLS["synthesize_results"]
        result = synth.run(
            topic=state["topic"],
            tool_outputs=tool_outputs,
            context_memory_str=ctx.to_prompt_string(),
            llm_client=client,
        )
    elif tool_name in ALL_TOOLS:
        result = ALL_TOOLS[tool_name].run(query)
    else:
        result = ALL_TOOLS["web_search"].run(query)

    # OBSERVE
    for r in result.get("results", []):
        snippet = r.get("snippet") or r.get("summary") or ""
        url = r.get("url", "")
        if snippet:
            ctx.add_fact(snippet[:200], source=url)

    tool_outputs.append(result)
    completed_steps = list(state["completed_steps"]) + [step]

    if result.get("results"):
        ctx.add_summary(f"Step '{step}': found {result.get('count', 0)} results via {tool_name}")

    return {
        **state,
        "current_step_index": idx + 1,
        "completed_steps": completed_steps,
        "tool_outputs": tool_outputs,
        "context_memory": ctx.model_dump(),
        "iteration_count": iteration_count,
        "status": "executing",
    }


# ──────────────────────────────────────────────
# Node 3 – Synthesizer
# ──────────────────────────────────────────────

def synthesizer_node(state: AgentState) -> AgentState:
    client = _get_cohere_client()
    ctx = ContextMemory(**state["context_memory"])

    synth: SynthesizerTool = ALL_TOOLS["synthesize_results"]
    result = synth.run(
        topic=state["topic"],
        tool_outputs=state["tool_outputs"],
        context_memory_str=ctx.to_prompt_string(),
        llm_client=client,
    )
    report = result.get("report", "No report generated.")

    mem_store = EpisodicMemoryStore(settings.MONGODB_URI, settings.MONGODB_DB)
    episode = Episode(
        episode_id=state["episode_id"],
        topic=state["topic"],
        plan=state["plan"],
        tool_outputs=state["tool_outputs"],
        final_report=report,
        metadata={"revision_count": state.get("revision_count", 0)},
    )
    mem_store.save_episode(episode)

    return {**state, "final_report": report, "status": "awaiting_approval"}


# ──────────────────────────────────────────────
# Node 4 – HITL Gate
# ──────────────────────────────────────────────

def hitl_gate_node(state: AgentState) -> AgentState:
    if state.get("hitl_decision") in ("approve", "reject"):
        return state

    print("\n" + "═" * 70)
    print("  🔍  HUMAN-IN-THE-LOOP REVIEW GATE")
    print("═" * 70)
    print(f"\nTopic: {state['topic']}\n")
    print("── GENERATED REPORT ──────────────────────────────────────────────")
    print(state["final_report"][:3000])
    if len(state["final_report"]) > 3000:
        print(f"\n... [truncated – {len(state['final_report'])} chars total] ...")
    print("\n──────────────────────────────────────────────────────────────────")
    print("  [a] Approve   [r] Revise   [x] Reject")
    choice = input("\nYour choice (a/r/x): ").strip().lower()

    if choice == "a":
        return {**state, "hitl_decision": "approve", "status": "approved"}
    elif choice == "r":
        feedback = input("Feedback for revision: ").strip()
        return {
            **state,
            "hitl_decision": "revise",
            "hitl_feedback": feedback,
            "revision_count": state.get("revision_count", 0) + 1,
            "status": "revision_requested",
        }
    else:
        return {**state, "hitl_decision": "reject", "status": "rejected"}


# ──────────────────────────────────────────────
# Node 5 – Reviser
# ──────────────────────────────────────────────

def reviser_node(state: AgentState) -> AgentState:
    client = _get_cohere_client()
    feedback = state.get("hitl_feedback", "")
    current_report = state.get("final_report", "")

    prompt = textwrap.dedent(f"""
        You are a research editor. Revise the report based on the feedback below.

        ORIGINAL REPORT:
        {_truncate_str(current_report, 4000)}

        FEEDBACK:
        {feedback}

        Write the full revised report in markdown (Executive Summary, Key Findings,
        Detailed Analysis, Sources, Conclusion). Address all feedback points.
    """).strip()

    revised = _llm_chat(client, prompt, max_tokens=2500)

    mem_store = EpisodicMemoryStore(settings.MONGODB_URI, settings.MONGODB_DB)
    episode = Episode(
        episode_id=state["episode_id"],
        topic=state["topic"],
        plan=state["plan"],
        tool_outputs=state["tool_outputs"],
        final_report=revised,
        metadata={"revision_count": state.get("revision_count", 0), "hitl_feedback": feedback},
    )
    mem_store.save_episode(episode)

    return {**state, "final_report": revised, "hitl_decision": "pending", "status": "awaiting_approval"}


# ──────────────────────────────────────────────
# Node 6 – Publisher
# ──────────────────────────────────────────────

def publisher_node(state: AgentState) -> AgentState:
    output_dir = Path("./reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_topic = "".join(c if c.isalnum() or c in " _-" else "_" for c in state["topic"])[:50]
    filename = output_dir / f"{safe_topic}_{state['episode_id'][:8]}.md"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(state["final_report"])

    print(f"\n✅  Report published → {filename}")
    return {**state, "status": "published"}


# ──────────────────────────────────────────────
# Routing
# ──────────────────────────────────────────────

def should_continue_executing(state: AgentState) -> Literal["executor", "synthesizer"]:
    if state["current_step_index"] >= len(state["plan"]):
        return "synthesizer"
    if state["iteration_count"] >= settings.MAX_ITERATIONS:
        return "synthesizer"
    return "executor"


def hitl_routing(state: AgentState) -> Literal["publisher", "reviser", "end"]:
    decision = state.get("hitl_decision", "pending")
    if decision == "approve":
        return "publisher"
    elif decision == "revise" and state.get("revision_count", 0) <= 3:
        return "reviser"
    elif decision == "reject":
        return "end"
    return "publisher"


# ──────────────────────────────────────────────
# Build graph with MongoDB checkpointer
# ──────────────────────────────────────────────

def build_graph():
    from langgraph.checkpoint.memory import MemorySaver
    
    try:
        from langgraph_checkpoint_mongodb import MongoDBSaver
        client = MongoClient(settings.MONGODB_URI)
        checkpointer = MongoDBSaver(client, db_name=settings.MONGODB_DB)
    except Exception:
        print("[warn] MongoDB checkpointer unavailable, using in-memory saver")
        checkpointer = MemorySaver()

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("hitl_gate", hitl_gate_node)
    graph.add_node("reviser", reviser_node)
    graph.add_node("publisher", publisher_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges(
        "executor", should_continue_executing,
        {"executor": "executor", "synthesizer": "synthesizer"},
    )
    graph.add_edge("synthesizer", "hitl_gate")
    graph.add_conditional_edges(
        "hitl_gate", hitl_routing,
        {"publisher": "publisher", "reviser": "reviser", "end": END},
    )
    graph.add_edge("reviser", "hitl_gate")
    graph.add_edge("publisher", END)

    return graph.compile(checkpointer=checkpointer)