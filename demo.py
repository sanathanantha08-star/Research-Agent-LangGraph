#!/usr/bin/env python3
"""
Quick-start demo: runs the agent with auto-approve for a sample topic.
This is a good way to verify everything works before interactive use.

Usage:
    python demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import settings

def main():
    print("=" * 60)
    print("  Research Agent – Quick Demo")
    print("=" * 60)

    # Validate settings
    try:
        settings.validate()
    except ValueError as e:
        print(f"\n❌  {e}")
        print("\nSetup:")
        print("  1. cp .env.example .env")
        print("  2. Edit .env and set your COHERE_API_KEY")
        return

    print(f"\n✅  Cohere API key found (model: {settings.COHERE_MODEL})")
    print("Starting research on: 'Large Language Models overview'\n")

    from api import ResearchAgentAPI

    api = ResearchAgentAPI()

    result = api.research(
        topic="Large Language Models: a brief overview",
        auto_approve=True,
    )

    print("\n" + "=" * 60)
    print("  RESEARCH RESULT")
    print("=" * 60)
    print(f"Status : {result.status}")
    print(f"Episode: {result.episode_id}")
    print(f"Plan   : {len(result.plan)} steps")
    print(f"Sources: {len(result.tool_outputs)} tool calls")
    print("\n── Report Preview ──────────────────────────────────────────")
    print(result.report[:1500])
    if len(result.report) > 1500:
        print(f"\n... [+{len(result.report) - 1500} chars] ...")
    print("\n" + "=" * 60)

    if result.status == "published":
        print("✅  Report saved to ./reports/")
    else:
        print(f"ℹ️  Final status: {result.status}")


if __name__ == "__main__":
    main()
