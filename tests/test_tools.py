"""Tests for ToolRegistry and all 5 @tool built-in tools."""

from __future__ import annotations

import json

from mini_agent.tools.registry import ToolContext


def test_registry_exports_schemas_and_validates_args(tmp_agent_env, default_registry) -> None:
    config, _ = tmp_agent_env
    schemas = default_registry.to_openai_tools()
    names = {s["function"]["name"] for s in schemas}
    assert {"calculator", "search", "weather", "todo", "read_docs"} <= names

    ctx = ToolContext(session_id="s1", data_dir=config.data_dir, docs_dir=config.docs_dir)
    unknown = default_registry.execute("nonexistent", {}, ctx)
    assert not unknown.ok
    assert "未知工具" in (unknown.error or "")

    missing = default_registry.execute("calculator", {}, ctx)
    assert not missing.ok


def test_calculator_safe_eval_and_security(tmp_agent_env, default_registry) -> None:
    config, _ = tmp_agent_env
    ctx = ToolContext(session_id="s1", data_dir=config.data_dir, docs_dir=config.docs_dir)

    res = default_registry.execute("calculator", {"expression": "(150 * 4) + sqrt(144)"}, ctx)
    assert res.ok
    assert json.loads(res.output)["result"] == 612.0

    bad = default_registry.execute("calculator", {"expression": "__import__('os').system('dir')"}, ctx)
    assert not bad.ok


def test_search_and_weather_tools(tmp_agent_env, default_registry) -> None:
    config, _ = tmp_agent_env
    ctx = ToolContext(session_id="s1", data_dir=config.data_dir, docs_dir=config.docs_dir)

    s_res = default_registry.execute("search", {"query": "周报 模板"}, ctx)
    assert s_res.ok
    assert "周报" in s_res.output

    w_res = default_registry.execute("weather", {"city": "北京", "day": "tomorrow"}, ctx)
    assert w_res.ok
    w_data = json.loads(w_res.output)
    assert w_data["city"] == "北京"
    assert w_data["day"] == "tomorrow"
    assert "小雨" in w_data["condition"]


def test_todo_session_isolation(tmp_agent_env, default_registry) -> None:
    config, _ = tmp_agent_env
    ctx1 = ToolContext(session_id="win-1", data_dir=config.data_dir, docs_dir=config.docs_dir)
    ctx2 = ToolContext(session_id="win-2", data_dir=config.data_dir, docs_dir=config.docs_dir)

    assert default_registry.execute("todo", {"action": "add", "title": "带雨伞"}, ctx1).ok
    assert default_registry.execute("todo", {"action": "add", "title": "提交周报"}, ctx2).ok

    list1 = json.loads(default_registry.execute("todo", {"action": "list"}, ctx1).output)
    list2 = json.loads(default_registry.execute("todo", {"action": "list"}, ctx2).output)

    assert [t["title"] for t in list1["todos"]] == ["带雨伞"]
    assert [t["title"] for t in list2["todos"]] == ["提交周报"]

    assert default_registry.execute("todo", {"action": "complete", "todo_id": 1}, ctx1).ok
    list1_after = json.loads(default_registry.execute("todo", {"action": "list"}, ctx1).output)
    list2_after = json.loads(default_registry.execute("todo", {"action": "list"}, ctx2).output)
    assert list1_after["todos"][0]["done"] is True
    assert list2_after["todos"][0]["done"] is False


def test_read_docs_and_path_traversal_guard(tmp_agent_env, default_registry) -> None:
    config, _ = tmp_agent_env
    ctx = ToolContext(session_id="s1", data_dir=config.data_dir, docs_dir=config.docs_dir)

    listed = json.loads(default_registry.execute("read_docs", {"filename": "list"}, ctx).output)
    assert "sample_handbook.md" in listed["files"]

    doc = json.loads(default_registry.execute("read_docs", {"filename": "sample_handbook.md"}, ctx).output)
    assert "150 元" in doc["content"]

    traversal = default_registry.execute("read_docs", {"filename": "../.env"}, ctx)
    assert not traversal.ok
    assert "拒绝访问" in (traversal.error or "")
