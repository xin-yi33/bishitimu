"""Unit tests for LLM OutputParser."""

from mini_agent.llm import OutputParser
from tests.conftest import make_text_message, make_tool_call_message


def test_parse_direct_reply_with_thought_tag() -> None:
    msg = make_text_message("<thought>用户只是打招呼，不需要调用工具。</thought>\n你好！有什么我可以帮你的？")
    parsed = OutputParser.parse(msg)
    assert parsed.thought == "用户只是打招呼，不需要调用工具。"
    assert not parsed.has_tool_calls
    assert parsed.final_answer == "你好！有什么我可以帮你的？"


def test_parse_reasoning_content_and_native_tool_calls() -> None:
    msg = make_tool_call_message(
        calls=[("weather", {"city": "北京", "day": "tomorrow"})],
        reasoning_content="需要先查询北京明天的天气再做建议。",
    )
    parsed = OutputParser.parse(msg)
    assert parsed.thought == "需要先查询北京明天的天气再做建议。"
    assert parsed.has_tool_calls
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "weather"
    assert parsed.tool_calls[0].arguments == {"city": "北京", "day": "tomorrow"}
    assert parsed.tool_calls[0].parse_error is None
    assert parsed.final_answer is None


def test_parse_inline_tool_call_fallback() -> None:
    msg = make_text_message(
        '<thought>用计算器算一下</thought><tool_call>{"name": "calculator", "arguments": {"expression": "2+3*4"}}</tool_call>'
    )
    parsed = OutputParser.parse(msg)
    assert parsed.thought == "用计算器算一下"
    assert parsed.has_tool_calls
    assert parsed.tool_calls[0].name == "calculator"
    assert parsed.tool_calls[0].arguments == {"expression": "2+3*4"}


def test_parse_malformed_json_arguments_gracefully() -> None:
    msg = make_tool_call_message(
        calls=[],
        invalid_calls=[("calculator", "{bad json", "Expecting property name")],
    )
    parsed = OutputParser.parse(msg)
    assert parsed.has_tool_calls
    assert parsed.tool_calls[0].parse_error is not None
    assert "Invalid JSON" in parsed.tool_calls[0].parse_error
