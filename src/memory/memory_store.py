"""
Memory system – fully MongoDB-backed (no SQLite).
- EpisodicMemoryStore: persists past research sessions to MongoDB
- ContextMemory:       in-session scratchpad (travels in graph state)
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from pymongo import MongoClient, TEXT


# ─────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────

class Episode(BaseModel):
    episode_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    topic: str
    plan: List[str] = Field(default_factory=list)
    tool_outputs: List[Dict[str, Any]] = Field(default_factory=list)
    final_report: str = ""
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ContextMemory(BaseModel):
    """In-session scratchpad that travels with the graph state."""
    current_topic: str = ""
    gathered_facts: List[str] = Field(default_factory=list)
    visited_sources: List[str] = Field(default_factory=list)
    key_entities: List[str] = Field(default_factory=list)
    intermediate_summaries: List[str] = Field(default_factory=list)
    notes: str = ""

    def add_fact(self, fact: str, source: str = ""):
        if fact not in self.gathered_facts:
            self.gathered_facts.append(fact)
        if source and source not in self.visited_sources:
            self.visited_sources.append(source)

    def add_summary(self, summary: str):
        self.intermediate_summaries.append(summary)

    def to_prompt_string(self) -> str:
        lines = [f"Topic: {self.current_topic}"]
        if self.gathered_facts:
            lines.append("Known facts:\n" + "\n".join(f"  • {f}" for f in self.gathered_facts[-20:]))
        if self.key_entities:
            lines.append("Key entities: " + ", ".join(self.key_entities))
        if self.intermediate_summaries:
            lines.append("Summaries:\n" + "\n".join(self.intermediate_summaries[-5:]))
        return "\n".join(lines)


# ─────────────────────────────────────────────
# Episodic Memory Store (MongoDB)
# ─────────────────────────────────────────────

class EpisodicMemoryStore:
    def __init__(self, mongo_uri: str, db_name: str = "research_agent"):
        self._client = MongoClient(mongo_uri)
        self._col = self._client[db_name]["episodes"]
        # text index for similarity search
        try:
            self._col.create_index([("topic", TEXT), ("final_report", TEXT)])
        except Exception:
            pass

    def save_episode(self, episode: Episode):
        doc = episode.model_dump()
        self._col.replace_one(
            {"episode_id": episode.episode_id},
            doc,
            upsert=True,
        )

    def load_episode(self, episode_id: str) -> Optional[Episode]:
        doc = self._col.find_one({"episode_id": episode_id}, {"_id": 0})
        return Episode(**doc) if doc else None

    def search_similar_topics(self, topic: str, limit: int = 3) -> List[Episode]:
        try:
            cursor = self._col.find(
                {"$text": {"$search": topic}},
                {"score": {"$meta": "textScore"}, "_id": 0},
            ).sort([("score", {"$meta": "textScore"})]).limit(limit)
            return [Episode(**d) for d in cursor]
        except Exception:
            # Fallback: regex search
            cursor = self._col.find(
                {"topic": {"$regex": topic.split()[0], "$options": "i"}},
                {"_id": 0},
            ).sort("created_at", -1).limit(limit)
            return [Episode(**d) for d in cursor]

    def list_episodes(self, limit: int = 10) -> List[Dict]:
        cursor = self._col.find(
            {}, {"episode_id": 1, "topic": 1, "created_at": 1, "_id": 0}
        ).sort("created_at", -1).limit(limit)
        return list(cursor)