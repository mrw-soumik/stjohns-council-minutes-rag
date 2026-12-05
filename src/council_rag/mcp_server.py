"""MCP server: lets AI assistants and agents search the minutes and ask cited questions.

Run with ``council-rag mcp`` (stdio transport). The tools call the same handlers as the
FastAPI service, so validation, the 80-character excerpt limit, citations and the
disclaimer are identical. Needs the optional extra: ``pip install -e ".[mcp]"``.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable
from datetime import date
from typing import Literal, TypeVar

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from council_rag import __version__, api

T = TypeVar("T")
READ_ONLY = ToolAnnotations(read_only_hint=True)

server = MCPServer(
    name="stjohns-council-minutes",
    title="St. John's Council Minutes",
    instructions=(
        "Search and cited answers over City of St. John's Regular Council Meeting minutes. "
        "Use search_minutes to find decisions and ask_minutes for a short answer with "
        "citations, and pass the official links on to the user. " + api.DISCLAIMER
    ),
    version=__version__,
)


def _run(handler: Callable[[], T]) -> T:
    """Call an API handler and report its errors as tool errors."""
    # stdout carries the MCP protocol over stdio; keep stray library output off it.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            return handler()
        except HTTPException as exc:  # missing index (503) or answer model unavailable
            raise ToolError(str(exc.detail)) from exc
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ToolError(f"Invalid arguments: {problems}") from exc


@server.tool(annotations=READ_ONLY)
def minutes_coverage() -> api.Health:
    """Which meetings are indexed (count and date range) and which models are in use."""
    return _run(lambda: api.health(api.state.get_retriever()))


@server.tool(annotations=READ_ONLY)
def search_minutes(
    query: str,
    k: int = 5,
    date_from: date | None = None,
    date_to: date | None = None,
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid",
) -> api.SearchResponse:
    """Find passages in the council minutes (k from 1 to 20). No model calls.

    Each result names the meeting, date and agenda item, with a short verbatim excerpt,
    the recorded result and a link to the official minutes.
    """
    return _run(
        lambda: api.search(
            api.SearchRequest(query=query, k=k, date_from=date_from, date_to=date_to, mode=mode),
            api.state.get_retriever(),
        )
    )


@server.tool(annotations=READ_ONLY)
def ask_minutes(
    question: str,
    k: int = 8,
    date_from: date | None = None,
    date_to: date | None = None,
) -> api.AskResponse:
    """Answer a question from the minutes, citing the meeting and agenda item.

    Returns status "not_found" instead of guessing when the minutes don't cover it. Uses
    the configured answer model (a local open model by default, or Claude).
    """
    return _run(
        lambda: api.ask(
            api.AskRequest(question=question, k=k, date_from=date_from, date_to=date_to),
            api.state.get_retriever(),
        )
    )
