"""
Unit tests for the Research Agent.
Run with: pytest tests/ -v
"""
import sys
import os
import json
import unittest
from unittest.mock import MagicMock, patch, ANY
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ.setdefault("COHERE_API_KEY", "test-key-12345")
os.environ.setdefault("NEWS_API_KEY", "")


class TestContextMemory(unittest.TestCase):
    def setUp(self):
        from src.memory.memory_store import ContextMemory
        self.ContextMemory = ContextMemory

    def test_add_fact(self):
        ctx = self.ContextMemory(current_topic="AI")
        ctx.add_fact("AI is advancing rapidly", "https://example.com")
        self.assertIn("AI is advancing rapidly", ctx.gathered_facts)
        self.assertIn("https://example.com", ctx.visited_sources)

    def test_no_duplicate_facts(self):
        ctx = self.ContextMemory(current_topic="AI")
        ctx.add_fact("Same fact")
        ctx.add_fact("Same fact")
        self.assertEqual(ctx.gathered_facts.count("Same fact"), 1)

    def test_to_prompt_string(self):
        ctx = self.ContextMemory(current_topic="Quantum Computing")
        ctx.add_fact("Qubits can be in superposition")
        s = ctx.to_prompt_string()
        self.assertIn("Quantum Computing", s)
        self.assertIn("Qubits", s)


class TestEpisodicMemory(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmpdir, "test_memory.db")
        from src.memory.memory_store import EpisodicMemoryStore, Episode
        self.store = EpisodicMemoryStore(db_path=self.db_path)
        self.Episode = Episode

    def test_save_and_load(self):
        ep = self.Episode(
            topic="Climate Change",
            plan=["web_search: climate change", "synthesize_results: report"],
            final_report="# Climate Change Report\n\nContent here.",
        )
        self.store.save_episode(ep)
        loaded = self.store.load_episode(ep.episode_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.topic, "Climate Change")
        self.assertEqual(len(loaded.plan), 2)

    def test_search_similar_topics(self):
        for topic in ["Machine Learning basics", "Deep Learning techniques", "Cooking recipes"]:
            ep = self.Episode(topic=topic, final_report="Report")
            self.store.save_episode(ep)
        results = self.store.search_similar_topics("Machine Learning")
        self.assertTrue(len(results) > 0)
        self.assertIn("Machine Learning", results[0].topic)

    def test_list_episodes(self):
        for i in range(3):
            self.store.save_episode(self.Episode(topic=f"Topic {i}", final_report="r"))
        episodes = self.store.list_episodes(limit=10)
        self.assertGreaterEqual(len(episodes), 3)


class TestWebSearchTool(unittest.TestCase):
    @patch("src.tools.research_tools.DDGS")
    def test_web_search_success(self, mock_ddgs_cls):
        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.text.return_value = [
            {"title": "Test", "href": "https://example.com", "body": "Test body content."}
        ]
        mock_ddgs_cls.return_value = mock_ddgs

        from src.tools.research_tools import WebSearchTool
        tool = WebSearchTool()
        result = tool.run("quantum computing")

        self.assertEqual(result["tool"], "web_search")
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["title"], "Test")

    @patch("src.tools.research_tools.DDGS")
    def test_web_search_error(self, mock_ddgs_cls):
        mock_ddgs_cls.side_effect = Exception("Network error")
        from src.tools.research_tools import WebSearchTool
        tool = WebSearchTool()
        result = tool.run("test")
        self.assertIn("error", result)


class TestSynthesizerTool(unittest.TestCase):
    def test_fallback_report(self):
        from src.tools.research_tools import SynthesizerTool
        tool = SynthesizerTool()
        tool_outputs = [
            {
                "tool": "web_search",
                "results": [{"title": "T1", "snippet": "Content 1", "url": "https://a.com"}],
            }
        ]
        result = tool.run("AI Safety", tool_outputs, llm_client=None)
        self.assertEqual(result["tool"], "synthesize_results")
        self.assertIn("AI Safety", result["report"])
        self.assertGreater(result["sources_count"], 0)

    def test_with_mock_llm(self):
        from src.tools.research_tools import SynthesizerTool
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "# AI Report\n\n## Executive Summary\nAI is important."
        mock_client.chat.return_value = mock_resp

        tool = SynthesizerTool()
        result = tool.run(
            "Artificial Intelligence",
            [{"tool": "web_search", "results": [{"title": "T", "snippet": "S", "url": "u"}]}],
            llm_client=mock_client,
        )
        self.assertIn("AI Report", result["report"])


class TestAgentNodes(unittest.TestCase):
    def _base_state(self, **kwargs):
        from src.agents.research_agent import AgentState
        base = {
            "topic": "Test Topic",
            "episode_id": "test-episode-1",
            "plan": ["web_search: test", "synthesize_results: compile"],
            "current_step_index": 0,
            "completed_steps": [],
            "tool_outputs": [],
            "iteration_count": 0,
            "context_memory": {},
            "final_report": "",
            "hitl_decision": "pending",
            "hitl_feedback": "",
            "revision_count": 0,
            "status": "starting",
            "error": None,
        }
        base.update(kwargs)
        return base

    def test_should_continue_executing_mid_plan(self):
        from src.agents.research_agent import should_continue_executing
        state = self._base_state(
            plan=["step1", "step2", "step3"],
            current_step_index=1,
            iteration_count=1,
        )
        result = should_continue_executing(state)
        self.assertEqual(result, "executor")

    def test_should_continue_executing_done(self):
        from src.agents.research_agent import should_continue_executing
        state = self._base_state(
            plan=["step1", "step2"],
            current_step_index=2,
            iteration_count=2,
        )
        result = should_continue_executing(state)
        self.assertEqual(result, "synthesizer")

    def test_hitl_routing_approve(self):
        from src.agents.research_agent import hitl_routing
        state = self._base_state(hitl_decision="approve")
        self.assertEqual(hitl_routing(state), "publisher")

    def test_hitl_routing_reject(self):
        from src.agents.research_agent import hitl_routing
        state = self._base_state(hitl_decision="reject")
        self.assertEqual(hitl_routing(state), "end")

    def test_hitl_routing_revise(self):
        from src.agents.research_agent import hitl_routing
        state = self._base_state(hitl_decision="revise", revision_count=1)
        self.assertEqual(hitl_routing(state), "reviser")


if __name__ == "__main__":
    unittest.main(verbosity=2)
