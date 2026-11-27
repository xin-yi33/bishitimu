"""Tests for handwritten AgentRuntime loop, self-correction, max_steps, and error handling."""

from __future__ import annotations

from dataclasses import replace

from langchain_core.messages import ToolMessage

from mini_agent.llm import LLMError
from mini_agent.runtime import AgentRuntime
from tests.conftest import MockLLMClient, make_text_message, make_tool_call_message


def test_direct_reply_no_tool(tmp_agent_env, default_registry) -> None:
    config, store = tmp_agent_env
    client = MockLLMClient(
        [make_text_message("<thought>直接回答即可</thought>你好，我是 Mini Agent。")]
    )
    runtime = AgentRuntime(config, client, default_registry, store=store)

    res = runtime.run_turn("win-1", "你好")
    assert res.error is None
    assert res.steps_taken == 1
    assert res.tools_used == []
    assert res.thoughts == ["直接回答即可"]
    assert res.final_answer == "你好，我是 Mini Agent。"


def test_multi_step_chained_tool_calls(tmp_agent_env, default_registry) -> None:
    config, store = tmp_agent_env
    client = MockLLMClient(
        [
            make_tool_call_message(
                [("weather", {"city": "北京", "day": "tomorrow"})],
                reasoning_content="先查北京明天天气",
            ),
            make_tool_call_message(
                [("todo", {"action": "add", "title": "明天带伞并添衣", "priority": "high"})],
                reasoning_content="明天小雨，记一条待办",
            ),
            make_text_message("明天北京小雨，已为你添加待办：明天带伞并添衣。"),
        ]
    )
    runtime = AgentRuntime(config, client, default_registry, store=store)
    res = runtime.run_turn("win-1", "帮我查一下北京明天天气，需要的话记一条待办")

    assert res.steps_taken == 3
    assert res.tools_used == ["weather", "todo"]
    assert len(res.thoughts) == 2
    assert "明天带伞并添衣" in res.final_answer


def test_self_correction_on_malformed_tool_call(tmp_agent_env, default_registry) -> None:
    config, store = tmp_agent_env
    client = MockLLMClient(
        [
            make_tool_call_message(
                calls=[],
                invalid_calls=[("calculator", "{broken", "Invalid syntax")],
            ),
            make_tool_call_message([("calculator", {"expression": "12 * 12"})]),
            make_text_message("计算结果是 144。"),
        ]
    )
    runtime = AgentRuntime(config, client, default_registry, store=store)
    res = runtime.run_turn("win-1", "12 乘以 12 等于多少？")

    assert res.final_answer == "计算结果是 144。"
    assert res.tools_used == ["calculator"]
    second_call_msgs = client.recorded_calls[1]["messages"]
    assert any(isinstance(m, ToolMessage) and "Invalid JSON" in str(m.content) for m in second_call_msgs)


def test_max_steps_guard_stops_infinite_loop(tmp_agent_env, default_registry) -> None:
    config, store = tmp_agent_env
    tight_config = replace(config, max_steps=2)

    def always_call_tool(_msgs, tools, _idx):
        if tools:
            return make_tool_call_message([("calculator", {"expression": "1+1"})])
        return make_text_message("总结：计算结果为 2。")

    client = MockLLMClient(always_call_tool)
    runtime = AgentRuntime(tight_config, client, default_registry, store=store)
    res = runtime.run_turn("win-1", "一直算下去")

    assert res.hit_max_steps is True
    assert res.steps_taken == 2
    assert "已达最大工具步数 2" in res.final_answer
    assert len(client.recorded_calls) == 3


def test_llm_error_does_not_corrupt_session_history(tmp_agent_env, default_registry) -> None:
    config, store = tmp_agent_env
    client = MockLLMClient([LLMError("LLM 请求超时，请稍后重试。")])
    runtime = AgentRuntime(config, client, default_registry, store=store)

    res = runtime.run_turn("win-1", "你好")
    assert res.error is not None
    assert "超时" in res.final_answer
    assert store.load_active_messages("win-1") == []


def test_thoughts_are_excluded_from_subsequent_turn_context(tmp_agent_env, default_registry) -> None:
    config, store = tmp_agent_env
    client = MockLLMClient(
        [
            make_text_message("<thought>PRIVATE_COT_MARKER</thought>第一轮回复。"),
            make_text_message("第二轮回复。"),
        ]
    )
    runtime = AgentRuntime(config, client, default_registry, store=store)
    runtime.run_turn("win-1", "第一句")
    runtime.run_turn("win-1", "第二句")

    second_turn_messages = client.recorded_calls[1]["messages_dict"]
    serialized = str(second_turn_messages)
    assert "PRIVATE_COT_MARKER" not in serialized
    assert "第一轮回复。" in serialized
