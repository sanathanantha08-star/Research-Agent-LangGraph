"""
Research tools for the agent:
  1. WebSearchTool      - DuckDuckGo web search
  2. WikipediaTool      - Wikipedia article lookup
  3. NewsSearchTool     - NewsAPI / fallback DuckDuckGo news
  4. ArxivTool          - Academic paper search (4th source)
  5. SynthesizerTool    - Combines & summarises all gathered results
"""
from __future__ import annotations

import json
import textwrap
import time
from typing import Any, Dict, List, Optional

import requests
import wikipedia
from duckduckgo_search import DDGS

from config.settings import settings


# ────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────

def _truncate(text: str, max_chars: int = 2000) -> str:
    return text[:max_chars] + "…" if len(text) > max_chars else text


# ────────────────────────────────────────────────────────────────
# 1. Web Search Tool  (DuckDuckGo – no API key required)
# ────────────────────────────────────────────────────────────────

class WebSearchTool:
    name = "web_search"
    description = (
        "Search the web for current information about a topic. "
        "Returns a list of results with title, URL, and snippet."
    )

    def run(self, query: str, max_results: int | None = None) -> Dict[str, Any]:
        max_results = max_results or settings.MAX_SEARCH_RESULTS
        try:
            with DDGS() as ddgs:
                raw = list(ddgs.text(query, max_results=max_results))
            results = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": _truncate(r.get("body", ""), 500),
                }
                for r in raw
            ]
            return {
                "tool": self.name,
                "query": query,
                "results": results,
                "count": len(results),
            }
        except Exception as exc:
            return {"tool": self.name, "query": query, "error": str(exc), "results": []}


# ────────────────────────────────────────────────────────────────
# 2. Wikipedia Tool
# ────────────────────────────────────────────────────────────────

class WikipediaTool:
    name = "wikipedia_search"
    description = (
        "Look up an encyclopaedic article on Wikipedia. "
        "Great for background knowledge, definitions, and historical context."
    )

    def run(self, query: str, sentences: int = 10) -> Dict[str, Any]:
        try:
            wikipedia.set_lang("en")
            search_results = wikipedia.search(query, results=3)
            if not search_results:
                return {"tool": self.name, "query": query, "results": [], "error": "No results found"}

            page = wikipedia.page(search_results[0], auto_suggest=False)
            summary = wikipedia.summary(search_results[0], sentences=sentences, auto_suggest=False)
            return {
                "tool": self.name,
                "query": query,
                "results": [
                    {
                        "title": page.title,
                        "url": page.url,
                        "summary": _truncate(summary, 3000),
                        "categories": page.categories[:10],
                    }
                ],
                "count": 1,
            }
        except wikipedia.exceptions.DisambiguationError as e:
            # Try first option
            try:
                page = wikipedia.page(e.options[0], auto_suggest=False)
                summary = wikipedia.summary(e.options[0], sentences=sentences, auto_suggest=False)
                return {
                    "tool": self.name,
                    "query": query,
                    "results": [{"title": page.title, "url": page.url, "summary": _truncate(summary, 3000)}],
                    "count": 1,
                }
            except Exception as inner:
                return {"tool": self.name, "query": query, "results": [], "error": str(inner)}
        except Exception as exc:
            return {"tool": self.name, "query": query, "results": [], "error": str(exc)}


# ────────────────────────────────────────────────────────────────
# 3. News Search Tool  (NewsAPI with DuckDuckGo news fallback)
# ────────────────────────────────────────────────────────────────

class NewsSearchTool:
    name = "news_search"
    description = (
        "Search for recent news articles about a topic. "
        "Uses NewsAPI when a key is available, otherwise DuckDuckGo news."
    )

    def run(self, query: str, max_results: int | None = None) -> Dict[str, Any]:
        max_results = max_results or settings.MAX_SEARCH_RESULTS
        if settings.NEWS_API_KEY:
            return self._newsapi(query, max_results)
        return self._ddg_news(query, max_results)

    def _newsapi(self, query: str, max_results: int) -> Dict[str, Any]:
        url = "https://newsapi.org/v2/everything"
        params = {
            "q": query,
            "sortBy": "relevancy",
            "pageSize": max_results,
            "apiKey": settings.NEWS_API_KEY,
            "language": "en",
        }
        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            articles = resp.json().get("articles", [])
            results = [
                {
                    "title": a.get("title", ""),
                    "url": a.get("url", ""),
                    "source": a.get("source", {}).get("name", ""),
                    "published_at": a.get("publishedAt", ""),
                    "snippet": _truncate(a.get("description") or a.get("content") or "", 500),
                }
                for a in articles
            ]
            return {"tool": self.name, "query": query, "results": results, "count": len(results)}
        except Exception as exc:
            return self._ddg_news(query, max_results)  # fallback

    def _ddg_news(self, query: str, max_results: int) -> Dict[str, Any]:
        try:
            with DDGS() as ddgs:
                raw = list(ddgs.news(query, max_results=max_results))
            results = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "source": r.get("source", ""),
                    "published_at": r.get("date", ""),
                    "snippet": _truncate(r.get("body", ""), 500),
                }
                for r in raw
            ]
            return {"tool": self.name, "query": query, "results": results, "count": len(results)}
        except Exception as exc:
            return {"tool": self.name, "query": query, "results": [], "error": str(exc)}


# ────────────────────────────────────────────────────────────────
# 4. Arxiv Academic Paper Tool  (4th source)
# ────────────────────────────────────────────────────────────────

class ArxivTool:
    name = "arxiv_search"
    description = (
        "Search for academic papers on arXiv. "
        "Ideal for scientific topics, research findings, and technical deep-dives."
    )

    def run(self, query: str, max_results: int | None = None) -> Dict[str, Any]:
        max_results = max_results or min(settings.MAX_SEARCH_RESULTS, 3)
        try:
            import arxiv
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            results = []
            for paper in search.results():
                results.append({
                    "title": paper.title,
                    "url": paper.entry_id,
                    "authors": [str(a) for a in paper.authors[:5]],
                    "published": str(paper.published.date()) if paper.published else "",
                    "summary": _truncate(paper.summary, 800),
                    "categories": paper.categories,
                })
            return {"tool": self.name, "query": query, "results": results, "count": len(results)}
        except ImportError:
            return {"tool": self.name, "query": query, "results": [], "error": "arxiv package not installed"}
        except Exception as exc:
            return {"tool": self.name, "query": query, "results": [], "error": str(exc)}


# ────────────────────────────────────────────────────────────────
# 5. Synthesizer Tool  (combines all results → structured report)
# ────────────────────────────────────────────────────────────────

class SynthesizerTool:
    name = "synthesize_results"
    description = (
        "Combine and synthesise all gathered research results into a "
        "comprehensive, well-structured final report."
    )

    def run(
        self,
        topic: str,
        tool_outputs: List[Dict[str, Any]],
        context_memory_str: str = "",
        llm_client=None,
    ) -> Dict[str, Any]:
        """
        Merge all tool outputs into a single report.
        If llm_client is provided (Cohere), it uses the LLM for synthesis.
        Otherwise falls back to a structured text merge.
        """
        all_snippets: List[str] = []
        for output in tool_outputs:
            tool_name = output.get("tool", "unknown")
            for r in output.get("results", []):
                title = r.get("title", "")
                snippet = r.get("snippet") or r.get("summary") or ""
                url = r.get("url", "")
                if snippet:
                    all_snippets.append(f"[{tool_name}] {title}\n{snippet}\nSource: {url}")

        combined_text = "\n\n---\n\n".join(all_snippets)

        if llm_client and combined_text:
            try:
                prompt = textwrap.dedent(f"""
                    You are a research analyst. Based on the gathered research snippets below,
                    write a comprehensive, well-structured report on the topic: "{topic}"

                    {f"Context notes: {context_memory_str}" if context_memory_str else ""}

                    === RESEARCH SNIPPETS ===
                    {_truncate(combined_text, 6000)}

                    Write the report in markdown with:
                    - Executive Summary
                    - Key Findings (with bullet points)
                    - Detailed Analysis
                    - Sources & References
                    - Conclusion

                    Be factual and cite sources where possible.
                """).strip()

                response = llm_client.chat(
                    model=settings.COHERE_MODEL,
                    message=prompt,
                    max_tokens=2000,
                )
                report = response.text
            except Exception as e:
                report = self._fallback_report(topic, all_snippets)
        else:
            report = self._fallback_report(topic, all_snippets)

        return {
            "tool": self.name,
            "topic": topic,
            "report": report,
            "sources_count": len(all_snippets),
        }

    def _fallback_report(self, topic: str, snippets: List[str]) -> str:
        header = f"# Research Report: {topic}\n\n"
        header += f"*Generated at {time.strftime('%Y-%m-%d %H:%M UTC')}*\n\n"
        header += "## Key Findings\n\n"
        body = "\n\n---\n\n".join(snippets[:15]) if snippets else "No results gathered."
        return header + body


# ────────────────────────────────────────────────────────────────
# Tool registry
# ────────────────────────────────────────────────────────────────

ALL_TOOLS = {
    WebSearchTool.name: WebSearchTool(),
    WikipediaTool.name: WikipediaTool(),
    NewsSearchTool.name: NewsSearchTool(),
    ArxivTool.name: ArxivTool(),
    SynthesizerTool.name: SynthesizerTool(),
}
