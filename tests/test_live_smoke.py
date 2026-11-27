"""Optional live smoke test against DeepSeek API (skipped unless DEEPSEEK_API_KEY is set)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mini_agent.config import AgentConfig
from mini_agent.llm import OpenAIChatBackend
from mini_agent.memory import SessionStore
from mini_agent.runtime import AgentRuntime
from mini_agent.tools.builtins import create_default_registry


def _has_real_api_key() -> bool:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    return bool(key) and key != "your_deepseek_api_key_here"


@pytest.mark.skipif(not _has_real_api_key(), reason="DEEPSEEK_API_KEY not configured")
def test_live_deepseek_tool_call_smoke(tmp_path: Path) -> None:
    config = AgentConfig(
        api_key=os.environ["DEEPSEEK_API_KEY"].strip(),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip(),
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        data_dir=tmp_path / "data",
        docs_dir=Path("docs"),
    )
    runtime = AgentRuntime(
        config=config,
        llm_backend=OpenAIChatBackend(config),
        registry=create_default_registry(),
        store=SessionStore(config.data_dir),
    )
    res = runtime.run_turn("smoke-1", "请用计算器帮我计算 37 * 43 等于多少。")
    assert res.error is None
    assert "calculator" in res.tools_used
    assert "1591" in res.final_answer
