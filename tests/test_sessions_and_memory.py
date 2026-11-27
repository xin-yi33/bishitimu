"""Tests for multi-session isolation, follow-ups, memory.md recall, and compression."""

from __future__ import annotations

import json
from dataclasses import replace

from langchain_core.messages import HumanMessage, ToolMessage

from mini_agent.runtime import AgentRuntime
from tests.conftest import MockLLMClient, make_text_message, make_tool_call_message


def test_two_windows_isolated_sessions_and_followups(tmp_agent_env, default_registry) -> None:
    """Verify Window 1 (weather+todo) and Window 2 (weekly report+todo) stay isolated across follow-ups."""
    config, store = tmp_agent_env

    def smart_mock(messages, _tools, _idx):
        system_text = str(messages[0].content)
        last_msg = messages[-1]

        if isinstance(last_msg, ToolMessage):
            tool_name = last_msg.name
            if tool_name == "weather":
                return make_tool_call_message(
                    [("todo", {"action": "add", "title": "北京明日有小雨，记得带伞"})]
                )
            if tool_name == "search":
                return make_tool_call_message(
                    [("todo", {"action": "add", "title": "周五前提交技术周报"})]
                )
            if tool_name == "todo":
                return make_text_message(f"已完成操作：{last_msg.content}")

        user_text = str(last_msg.content)
        if "window-1" in system_text:
            if "明天" in user_text and "天气" in user_text:
                return make_tool_call_message([("weather", {"city": "北京", "day": "tomorrow"})])
            if "待办" in user_text and "加" in user_text:
                return make_tool_call_message(
                    [("todo", {"action": "add", "title": "顺便买把折叠伞"})]
                )
            if "刚才" in user_text:
                return make_text_message("刚才查了北京明天小雨，并已记录带伞待办。")

        if "window-2" in system_text:
            if "精简" in user_text:
                assert any("周报" in str(m.content) for m in messages)
                assert not any("北京" in str(m.content) for m in messages)
                return make_text_message("精简版周报：1. 本周上线核心功能；2. 无阻塞；3. 下周完成压测。")
            if "周报" in user_text:
                return make_tool_call_message([("search", {"query": "周报 模板"})])

        return make_text_message("已收到。")

    client = MockLLMClient(smart_mock)
    runtime = AgentRuntime(config, client, default_registry, store=store)

    r1 = runtime.run_turn("window-1", "查北京明天天气并记待办")
    assert "weather" in r1.tools_used and "todo" in r1.tools_used

    r2 = runtime.run_turn("window-2", "帮我参考模板写周报并记待办")
    assert "search" in r2.tools_used and "todo" in r2.tools_used

    r1_chat = runtime.run_turn("window-1", "刚才查了什么？")
    assert "北京" in r1_chat.final_answer
    r1_tool = runtime.run_turn("window-1", "那再加一条买折叠伞的待办")
    assert "todo" in r1_tool.tools_used

    r2_chat = runtime.run_turn("window-2", "把刚才的周报精简成三句话")
    assert "精简版周报" in r2_chat.final_answer

    sessions = {s.session_id: s for s in store.list_sessions()}
    assert set(sessions.keys()) == {"window-1", "window-2"}
    assert sessions["window-1"].turn_count == 3
    assert sessions["window-2"].turn_count == 2

    mem1 = store.read_memory_markdown("window-1")
    mem2 = store.read_memory_markdown("window-2")
    assert "北京" in mem1 and "周报" not in mem1
    assert "周报" in mem2 and "北京" not in mem2
    assert "- （暂无）" not in mem1

    todos1 = json.loads((config.data_dir / "sessions" / "window-1" / "todos.json").read_text(encoding="utf-8"))
    todos2 = json.loads((config.data_dir / "sessions" / "window-2" / "todos.json").read_text(encoding="utf-8"))
    assert len(todos1) == 2
    assert len(todos2) == 1
    assert "周报" in todos2[0]["title"]


def test_context_compression_and_memory_recall(tmp_agent_env, default_registry) -> None:
    config, store = tmp_agent_env
    small_window_cfg = replace(config, max_context_turns=3, keep_recent_turns=2)

    def responder(messages, tools, _idx):
        if tools is None:
            return make_text_message("- 用户讨论了预算与上海天气，最终决定预算 600 元。")
        user_text = str(messages[-1].content)
        return make_text_message(f"收到：{user_text}")

    client = MockLLMClient(responder)
    runtime = AgentRuntime(small_window_cfg, client, default_registry, store=store)

    runtime.run_turn("win-comp", "第1轮：预算初步定在 600 元")
    runtime.run_turn("win-comp", "第2轮：查一下上海天气")
    runtime.run_turn("win-comp", "第3轮：确认出行人数为 4 人")
    r4 = runtime.run_turn("win-comp", "第4轮：记住我们要订会议室")

    assert r4.compressed_info is not None
    assert r4.compressed_info["evicted_turns"] == 2
    assert r4.compressed_info["kept_turns"] == 2

    mem_md = store.read_memory_markdown("win-comp")
    assert "预算 600 元" in mem_md

    runtime.run_turn("win-comp", "第5轮：我最早定的预算是多少？")
    last_call_msgs = client.recorded_calls[-1]["messages"]
    system_prompt = str(last_call_msgs[0].content)
    assert "<session_memory>" in system_prompt
    assert "预算 600 元" in system_prompt
    raw_user_contents = [str(m.content) for m in last_call_msgs if isinstance(m, HumanMessage)]
    assert "第1轮：预算初步定在 600 元" not in raw_user_contents
    assert "第5轮：我最早定的预算是多少？" in raw_user_contents
