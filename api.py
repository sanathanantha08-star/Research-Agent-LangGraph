"""
Programmatic API for the Research Agent.
Use this module to integrate the agent into other applications.

Example:
    from api import ResearchAgentAPI

    api = ResearchAgentAPI()
    result = api.research("quantum computing", auto_approve=True)
    print(result.report)
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.settings import settings
from src.agents.research_agent import build_graph, AgentState
from src.memory.memory_store import EpisodicMemoryStore


@dataclass
class ResearchResult:
    topic: str
    episode_id: str
    plan: List[str]
    report: str
    status: str
    tool_outputs: List[Dict[str, Any]]
    revision_count: int = 0


class ResearchAgentAPI:
    """
    High-level API wrapper around the LangGraph research agent.
    """

    def __init__(self, checkpoint_db: Optional[str] = None):
        self.checkpoint_db = checkpoint_db or (settings.CHECKPOINT_DIR + "/agent.db")
        self._graph = None

    def _get_graph(self):
        if self._graph is None:
            self._graph = build_graph(self.checkpoint_db)
        return self._graph

    def research(
        self,
        topic: str,
        auto_approve: bool = True,
        episode_id: Optional[str] = None,
        hitl_callback=None,
    ) -> ResearchResult:
        """
        Run a full research session.

        Args:
            topic: The research topic.
            auto_approve: If True, skip HITL gate.
            episode_id: Optional episode ID for resuming.
            hitl_callback: Optional callable(state) -> {"decision": "approve"|"revise"|"reject", "feedback": str}
                           If provided, overrides interactive HITL prompt.

        Returns:
            ResearchResult with the final report and metadata.
        """
        settings.validate()
        episode_id = episode_id or str(uuid.uuid4())
        graph = self._get_graph()
        config = {"configurable": {"thread_id": episode_id}}

        # Patch HITL decision for non-interactive use
        hitl_decision = "approve" if auto_approve else "pending"

        initial_state: AgentState = {
            "topic": topic,
            "episode_id": episode_id,
            "plan": [],
            "current_step_index": 0,
            "completed_steps": [],
            "tool_outputs": [],
            "iteration_count": 0,
            "context_memory": {},
            "final_report": "",
            "hitl_decision": hitl_decision,
            "hitl_feedback": "",
            "revision_count": 0,
            "status": "starting",
            "error": None,
        }

        final_state = None
        for event in graph.stream(initial_state, config=config, stream_mode="values"):
            final_state = event

            # Allow external HITL callback
            if (
                not auto_approve
                and hitl_callback
                and final_state.get("status") == "awaiting_approval"
                and final_state.get("hitl_decision") == "pending"
            ):
                cb_result = hitl_callback(final_state)
                decision = cb_result.get("decision", "approve")
                feedback = cb_result.get("feedback", "")
                # Inject decision back — requires resuming the graph
                resume_state = {**final_state, "hitl_decision": decision, "hitl_feedback": feedback}
                for ev2 in graph.stream(resume_state, config=config, stream_mode="values"):
                    final_state = ev2

        if final_state is None:
            raise RuntimeError("Agent produced no output.")

        return ResearchResult(
            topic=final_state["topic"],
            episode_id=final_state["episode_id"],
            plan=final_state.get("plan", []),
            report=final_state.get("final_report", ""),
            status=final_state.get("status", "unknown"),
            tool_outputs=final_state.get("tool_outputs", []),
            revision_count=final_state.get("revision_count", 0),
        )

    def get_episode(self, episode_id: str):
        """Retrieve a past research episode."""
        mem_store = EpisodicMemoryStore(settings.MEMORY_DB_PATH)
        return mem_store.load_episode(episode_id)

    def list_episodes(self, limit: int = 10):
        """List recent research episodes."""
        mem_store = EpisodicMemoryStore(settings.MEMORY_DB_PATH)
        return mem_store.list_episodes(limit=limit)

    def search_past_research(self, topic: str, limit: int = 3):
        """Search for similar past research sessions."""
        mem_store = EpisodicMemoryStore(settings.MEMORY_DB_PATH)
        return mem_store.search_similar_topics(topic, limit=limit)
