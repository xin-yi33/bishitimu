"""Tests for JSONL TraceLogger and live console sink."""

from __future__ import annotations

from mini_agent.runtime import AgentRuntime
from mini_agent.trace import TraceLogger
from tests.conftest import MockLLMClient, make_text_message, make_tool_call_message


def test_trace_jsonl_and_console_sink(tmp_agent_env, default_registry) -> None:
    config, store = tmp_agent_env
    emitted_types: list[str] = []

    client = MockLLMClient(
        [
            make_tool_call_message([("calculator", {"expression": "10+20"})], reasoning_content="先算加法"),
            make_text_message("答案是 30。"),
        ]
    )
    runtime = AgentRuntime(
        config,
        client,
        default_registry,
        store=store,
        console_trace_sink=lambda ev: emitted_types.append(ev.event_type),
    )

    runtime.run_turn("win-trace", "10+20 等于多少")

    events = TraceLogger(store.trace_path("win-trace")).read_events()
    event_types = [e["event_type"] for e in events]
    assert event_types == [
        "turn_start",
        "llm_request",
        "llm_response",
        "tool_start",
        "tool_end",
        "llm_request",
        "llm_response",
        "turn_end",
    ]
    assert emitted_types == event_types
    assert events[2]["payload"]["thought"] == "先算加法"
    assert events[4]["payload"]["ok"] is True
