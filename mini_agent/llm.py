"""大模型客户端（仅使用 langchain_openai.ChatOpenAI）与自研输出解析器（OutputParser）。"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from mini_agent.config import AgentConfig

_THOUGHT_TAG_RE = re.compile(r"<(?:thought|thinking)>(.*?)</(?:thought|thinking)>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """统一的大模型调用异常。"""


@dataclass
class ToolCallRequest:
    """解析后的单个工具调用请求。"""

    id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None


@dataclass
class ParsedLLMOutput:
    """从大模型返回消息中提取出的结构化结果：思考过程、工具调用、最终答案。"""

    thought: str | None = None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    final_answer: str | None = None
    raw_content: str = ""

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class OpenAIChatBackend:
    """基于 langchain_openai.ChatOpenAI 的模型调用封装（不依赖任何 Agent 框架循环）。"""

    def __init__(self, config: AgentConfig) -> None:
        api_key = config.api_key or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise LLMError("未检测到 DEEPSEEK_API_KEY，请在环境变量或 `.env` 文件中配置。")
        self.model = config.model
        self.llm = ChatOpenAI(
            model=config.model,
            base_url=config.base_url,
            api_key=api_key,
            temperature=0.2,
            timeout=config.timeout_seconds,
        )

    def chat(
        self,
        messages: list[BaseMessage],
        tools: list[BaseTool] | None = None,
    ) -> AIMessage:
        """发送消息列表并可选绑定工具 Schema，返回单条 AIMessage。"""
        runnable = self.llm.bind_tools(tools) if tools else self.llm
        try:
            response = runnable.invoke(messages)
        except AuthenticationError as exc:
            raise LLMError("LLM 鉴权失败：请检查 DEEPSEEK_API_KEY 是否正确。") from exc
        except APITimeoutError as exc:
            raise LLMError("LLM 请求超时，请稍后重试。") from exc
        except RateLimitError as exc:
            raise LLMError("LLM 触发限流或额度不足。") from exc
        except APIConnectionError as exc:
            raise LLMError(f"无法连接到 LLM 接口: {exc}") from exc
        except APIError as exc:
            raise LLMError(f"LLM 服务返回错误: {exc}") from exc

        if not isinstance(response, AIMessage):
            return AIMessage(content=str(getattr(response, "content", response)))
        return response


def _extract_text_content(content: Any) -> str:
    """将 AIMessage.content（可能是字符串或分段 list）统一转为纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "".join(parts)
    return "" if content is None else str(content)


class OutputParser:
    """自研输出解析器：从 AIMessage 中提取思考过程、工具调用或最终答案。"""

    @staticmethod
    def parse(ai_message: AIMessage) -> ParsedLLMOutput:
        raw_content = _extract_text_content(ai_message.content)
        thoughts: list[str] = []

        # 1) 提取 DeepSeek 推理模型自带的 reasoning_content
        reasoning = ai_message.additional_kwargs.get("reasoning_content")
        if reasoning and str(reasoning).strip():
            thoughts.append(str(reasoning).strip())

        # 2) 提取文本中的 <thought>...</thought> 标签，并从展示正文中剥离
        for match in _THOUGHT_TAG_RE.finditer(raw_content):
            snippet = match.group(1).strip()
            if snippet:
                thoughts.append(snippet)
        cleaned_content = _THOUGHT_TAG_RE.sub("", raw_content).strip()

        # 3) 解析 LangChain 标准 tool_calls 与格式错误的 invalid_tool_calls
        tool_calls: list[ToolCallRequest] = []
        for tc in ai_message.tool_calls or []:
            args = tc.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            tool_calls.append(
                ToolCallRequest(
                    id=tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    name=str(tc.get("name", "")).strip(),
                    arguments=args,
                    parse_error=None,
                )
            )

        for bad_tc in getattr(ai_message, "invalid_tool_calls", None) or []:
            tool_calls.append(
                ToolCallRequest(
                    id=bad_tc.get("id") or f"bad_call_{uuid.uuid4().hex[:8]}",
                    name=str(bad_tc.get("name", "")).strip(),
                    arguments={},
                    parse_error=f"Invalid JSON arguments: {bad_tc.get('error') or bad_tc.get('args')}",
                )
            )

        # 4) 文本兜底：如果未走原生 tool_calls，尝试解析 <tool_call>{...}</tool_call>
        if not tool_calls and cleaned_content:
            inline_matches = list(_TOOL_CALL_TAG_RE.finditer(cleaned_content))
            for idx, match in enumerate(inline_matches, start=1):
                block = match.group(1)
                try:
                    payload = json.loads(block)
                    name = str(payload.get("name", "")).strip()
                    args = payload.get("arguments", {})
                    err = None if isinstance(args, dict) else "arguments 必须是 JSON 对象"
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError as exc:
                    name, args, err = "", {}, f"Invalid inline tool_call JSON: {exc.msg}"
                tool_calls.append(
                    ToolCallRequest(id=f"inline_call_{idx}", name=name, arguments=args, parse_error=err)
                )
            if inline_matches:
                cleaned_content = _TOOL_CALL_TAG_RE.sub("", cleaned_content).strip()

        return ParsedLLMOutput(
            thought="\n".join(thoughts) if thoughts else None,
            tool_calls=tool_calls,
            final_answer=None if tool_calls else cleaned_content,
            raw_content=raw_content,
        )
