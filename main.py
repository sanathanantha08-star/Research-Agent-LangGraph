#!/usr/bin/env python3
"""
Research Agent – CLI entry point.

Usage:
    python main.py                          # interactive mode
    python main.py --topic "quantum computing" --auto-approve
    python main.py --topic "AI safety" --resume <episode_id>
    python main.py --list-episodes
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

# ── Ensure project root is on the path ──
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from config.settings import settings
from src.agents.research_agent import build_graph, AgentState
from src.memory.memory_store import EpisodicMemoryStore

console = Console()


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def print_banner():
    console.print(Panel.fit(
        "[bold cyan]🔬 Research Agent[/bold cyan]\n"
        "[dim]LangGraph · Cohere · Plan-and-Execute · ReAct · HITL[/dim]",
        border_style="cyan",
    ))


def print_plan(plan: list[str]):
    console.print("\n[bold yellow]📋 Research Plan[/bold yellow]")
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("#", style="dim", width=4)
    table.add_column("Step", style="white")
    for i, step in enumerate(plan, 1):
        table.add_row(str(i), step)
    console.print(table)


def print_step_progress(step: str, idx: int, total: int):
    console.print(f"\n[cyan]▶ Step {idx}/{total}:[/cyan] {step}")


def list_episodes():
    mem_store = EpisodicMemoryStore(settings.MEMORY_DB_PATH)
    episodes = mem_store.list_episodes(limit=20)
    if not episodes:
        console.print("[dim]No past episodes found.[/dim]")
        return
    table = Table(title="Past Research Episodes", show_header=True, header_style="bold cyan")
    table.add_column("Episode ID", style="dim")
    table.add_column("Topic")
    table.add_column("Date")
    for ep in episodes:
        table.add_row(ep["episode_id"][:8] + "...", ep["topic"], ep["created_at"][:19])
    console.print(table)


# ──────────────────────────────────────────────
# Run agent
# ──────────────────────────────────────────────

def run_agent(
    topic: str,
    auto_approve: bool = False,
    episode_id: str | None = None,
    hitl_decision: str = "pending",
):
    settings.validate()

    episode_id = episode_id or str(uuid.uuid4())
    graph = build_graph()

    # Thread config for checkpointing
    config = {"configurable": {"thread_id": episode_id}}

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
        "hitl_decision": "approve" if auto_approve else "pending",
        "hitl_feedback": "",
        "revision_count": 0,
        "status": "starting",
        "error": None,
    }

    console.print(f"\n[bold]Topic:[/bold] {topic}")
    console.print(f"[dim]Episode ID: {episode_id}[/dim]\n")

    last_step_idx = -1

    with console.status("[bold green]Running research agent…[/bold green]") as status:
        for event in graph.stream(initial_state, config=config, stream_mode="values"):
            state = event

            # Show plan once
            if state.get("plan") and state.get("current_step_index", 0) == 0 and state.get("status") == "planned":
                status.stop()
                print_plan(state["plan"])
                status.start()

            # Show step progress
            idx = state.get("current_step_index", 0)
            plan = state.get("plan", [])
            if idx > last_step_idx and idx <= len(plan) and plan:
                step_label = plan[idx - 1] if idx > 0 else ""
                if step_label:
                    status.update(f"[cyan]Executing:[/cyan] {step_label}")
                last_step_idx = idx

            # Awaiting approval → pause status
            if state.get("status") == "awaiting_approval":
                status.stop()

    final_state = state

    if final_state.get("status") == "published":
        console.print("\n[bold green]✅ Research complete and published![/bold green]")
        console.print(Markdown(final_state.get("final_report", "")))
    elif final_state.get("status") == "rejected":
        console.print("\n[bold red]❌ Report rejected by reviewer.[/bold red]")
    else:
        console.print(f"\n[yellow]Status: {final_state.get('status')}[/yellow]")

    return final_state


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Research Agent powered by LangGraph + Cohere")
    parser.add_argument("--topic", type=str, help="Research topic")
    parser.add_argument("--auto-approve", action="store_true",
                        help="Skip HITL gate and auto-approve the report")
    parser.add_argument("--resume", type=str, metavar="EPISODE_ID",
                        help="Resume a previous episode by ID")
    parser.add_argument("--list-episodes", action="store_true",
                        help="List past research episodes")
    return parser.parse_args()


def main():
    print_banner()
    args = parse_args()

    if args.list_episodes:
        list_episodes()
        return

    topic = args.topic
    if not topic:
        console.print("[bold]Enter a research topic[/bold] (or press Ctrl+C to exit):")
        try:
            topic = input("  → ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            return

    if not topic:
        console.print("[red]No topic provided.[/red]")
        return

    try:
        run_agent(
            topic=topic,
            auto_approve=args.auto_approve,
            episode_id=args.resume,
        )
    except ValueError as e:
        console.print(f"[bold red]Configuration error:[/bold red] {e}")
        console.print("\n[dim]Tip: Copy .env.example to .env and set your COHERE_API_KEY.[/dim]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/yellow]")


if __name__ == "__main__":
    main()
