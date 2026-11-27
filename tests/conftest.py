"""Shared test fixtures and deterministic MockLLMBackend using LangChain AIMessage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest
from langchain_core.messages import AIMessage, BaseMessage, messages_to_dict

from mini_agent.config import AgentConfig
from mini_agent.memory import SessionStore
from mini_agent.tools.builtins import create_default_registry


def make_text_message(content: str, reasoning_content: str | None = None) -> AIMessage:
    extra = {"reasoning_content": reasoning_content} if reasoning_content else {}
    return AIMessage(content=content, additional_kwargs=extra)


def make_tool_call_message(
    calls: list[tuple[str, dict[str, Any]]],
    content: str = "",
    reasoning_content: str | None = None,
    invalid_calls: list[tuple[str, str, str]] | None = None,
) -> AIMessage:
    tool_calls = [
        {"id": f"call_{idx}", "name": name, "args": args}
        for idx, (name, args) in enumerate(calls, start=1)
    ]
    invalid_tool_calls = [
        {"id": f"bad_{idx}", "name": name, "args": raw_args, "error": err}
        for idx, (name, raw_args, err) in enumerate(invalid_calls or [], start=1)
    ]
    extra = {"reasoning_content": reasoning_content} if reasoning_content else {}
    return AIMessage(
        content=content,
        tool_calls=tool_calls,
        invalid_tool_calls=invalid_tool_calls,
        additional_kwargs=extra,
    )


class MockLLMClient:
    """Deterministic scripted or callback-driven mock LLM backend for offline testing."""

    def __init__(
        self,
        responder: Callable[[list[BaseMessage], Any, int], Any] | list[Any],
    ) -> None:
        self._responder = responder
        self.recorded_calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[BaseMessage],
        tools: Any = None,
    ) -> AIMessage:
        call_index = len(self.recorded_calls)
        self.recorded_calls.append(
            {
                "messages": list(messages),
                "messages_dict": messages_to_dict(messages),
                "tools": tools,
            }
        )
        if callable(self._responder):
            return self._responder(messages, tools, call_index)
        if call_index >= len(self._responder):
            raise AssertionError(f"MockLLMClient exhausted after {call_index} calls.")
        outcome = self._responder[call_index]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def tmp_agent_env(tmp_path: Path) -> tuple[AgentConfig, SessionStore]:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "sample_handbook.md").write_text(
        "# 规范\n聚餐人均 150 元，一线城市住宿 550 元/晚。\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    config = AgentConfig(
        api_key="test-key-not-real",
        base_url="https://mock.local",
        model="mock-model",
        max_steps=6,
        max_context_turns=10,
        keep_recent_turns=4,
        max_context_chars=12000,
        data_dir=data_dir,
        docs_dir=docs_dir,
    )
    store = SessionStore(data_dir)
    return config, store


@pytest.fixture
def default_registry():
    return create_default_registry()
