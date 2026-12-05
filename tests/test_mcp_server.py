"""The MCP tools reuse the API handlers: same excerpt limit, citations and error handling."""

from __future__ import annotations

import anyio
import pytest

# Optional extra: the unit-test CI job installs it; jobs without it skip this module.
pytest.importorskip("mcp", reason="needs the [mcp] extra")

from mcp.client.client import Client

from council_rag import api
from council_rag.chunking import EXCERPT_MAX_CHARS
from council_rag.generation import AnswerGenerator, GenerationError
from council_rag.mcp_server import server
from tests.test_api import client  # noqa: F401  (fixture: fake index installed as api.state)
from tests.test_generation import FakeClient


def call(name: str, arguments: dict | None = None):
    """Call a tool through a real MCP client session, as an AI assistant would."""

    async def go():
        async with Client(server) as session:
            return await session.call_tool(name, arguments or {})

    return anyio.run(go)


def list_tools():
    async def go():
        async with Client(server) as session:
            return (await session.list_tools()).tools

    return anyio.run(go)


def test_tools_are_listed_read_only_with_schemas() -> None:
    tools = {t.name: t for t in list_tools()}
    assert set(tools) == {"minutes_coverage", "search_minutes", "ask_minutes"}
    for tool in tools.values():
        assert tool.annotations.read_only_hint is True
        assert tool.output_schema is not None
    assert tools["search_minutes"].input_schema["required"] == ["query"]


def test_search_returns_cited_passages_within_the_excerpt_limit(client) -> None:  # noqa: F811
    result = call("search_minutes", {"query": "pottery studio", "k": 3})
    assert not result.is_error
    passages = result.structured_content["results"]
    assert 1 <= len(passages) <= 3
    for p in passages:
        assert len(p["excerpt"]) <= EXCERPT_MAX_CHARS
        assert p["meeting_date"]


def test_search_validates_arguments(client) -> None:  # noqa: F811
    result = call("search_minutes", {"query": "budget", "k": 50})
    assert result.is_error
    assert "k" in result.content[0].text
    result = call(
        "search_minutes", {"query": "budget", "date_from": "2024-02-01", "date_to": "2024-01-01"}
    )
    assert result.is_error
    assert "date_from must be on or before date_to" in result.content[0].text


def test_coverage_reports_meetings_and_disclaimer(client) -> None:  # noqa: F811
    body = call("minutes_coverage").structured_content
    assert body["meetings"] == 2
    assert body["coverage_from"] == "2023-03-06"
    assert "Not affiliated" in body["disclaimer"]


def test_ask_declines_without_matches(client) -> None:  # noqa: F811
    _, state, _ = client
    state.generator = AnswerGenerator(client=FakeClient(RuntimeError("must not be called")))
    result = call("ask_minutes", {"question": "anything at all", "date_from": "2030-01-01"})
    assert not result.is_error
    assert result.structured_content["status"] == "not_found"


def test_ask_reports_missing_credentials_as_a_tool_error(client) -> None:  # noqa: F811
    _, state, _ = client

    class Broken:
        def answer(self, *a, **k):
            raise GenerationError("Claude API credentials are missing or invalid", 401)

    state.generator = Broken()
    result = call("ask_minutes", {"question": "Was the agenda adopted?"})
    assert result.is_error
    assert "credentials" in result.content[0].text


def test_missing_index_is_a_clear_tool_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COUNCIL_RAG_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(api, "state", api.AppState())
    result = call("search_minutes", {"query": "budget"})
    assert result.is_error
    assert result.content[0].text  # names the missing index files


@pytest.mark.parametrize("tool", ["search_minutes", "ask_minutes"])
def test_stdout_stays_clean_for_the_stdio_transport(client, capsys, tool) -> None:  # noqa: F811
    _, state, _ = client
    state.generator = AnswerGenerator(client=FakeClient(RuntimeError("must not be called")))
    args = (
        {"query": "pottery"}
        if tool == "search_minutes"
        else {"question": "x", "date_from": "2030-01-01"}
    )
    call(tool, args)
    assert capsys.readouterr().out == ""
