"""工具注册表（ToolRegistry）：基于 langchain_core @tool 管理名称、描述、参数 Schema 与安全执行。"""

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool


@dataclass(frozen=True)
class ToolContext:
    """每次工具执行时注入的会话上下文，保证 todo 等状态工具按 Session 隔离。"""

    session_id: str
    data_dir: Path
    docs_dir: Path


# 使用 ContextVar 在执行工具期间安全传递当前 Session 上下文，避免全局变量串台
_CURRENT_TOOL_CTX: ContextVar[ToolContext | None] = ContextVar("mini_agent_tool_ctx", default=None)


def get_tool_context() -> ToolContext:
    """供 @tool 函数读取当前 Session 的数据目录与 session_id。"""
    ctx = _CURRENT_TOOL_CTX.get()
    if ctx is None:
        raise RuntimeError("ToolContext 未初始化，请通过 ToolRegistry.execute() 调用工具。")
    return ctx


@dataclass(frozen=True)
class ToolResult:
    """统一的工具执行结果封装。"""

    ok: bool
    output: str
    error: str | None = None

    def to_message_content(self, max_chars: int = 3000) -> str:
        """转成回传给大模型的 ToolMessage 文本，超长时自动截断保护上下文。"""
        if self.ok:
            text = self.output
        else:
            text = json.dumps({"error": self.error or "未知工具错误"}, ensure_ascii=False)
        if len(text) > max_chars:
            return text[:max_chars] + f"\n...[已截断剩余 {len(text) - max_chars} 字符]"
        return text


class ToolRegistry:
    """自研工具注册中心：登记 @tool 工具、导出 Schema 给大模型，并做异常隔离执行。"""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, lc_tool: BaseTool) -> None:
        """注册一个 @tool 装饰的 LangChain 工具对象。"""
        if not lc_tool.name or not lc_tool.name.strip():
            raise ValueError("工具名称不能为空。")
        self._tools[lc_tool.name] = lc_tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """导出所有工具的 OpenAI Function Calling Schema（含 name/description/parameters）。"""
        return [convert_to_openai_tool(t) for t in self._tools.values()]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolResult:
        """安全分发并执行指定工具，任何参数错误或运行时异常都会被捕获并转为 ToolResult。"""
        tool_obj = self._tools.get(name)
        if tool_obj is None:
            available = ", ".join(sorted(self._tools.keys()))
            return ToolResult(
                ok=False,
                output="",
                error=f"未知工具 '{name}'。当前可用工具: [{available}]。",
            )

        if not isinstance(arguments, dict):
            return ToolResult(
                ok=False,
                output="",
                error=f"工具参数必须是 JSON 对象，实际收到: {type(arguments).__name__}",
            )

        # 绑定当前 Session 的 ToolContext，执行完成后立即还原，保证多窗口互不干扰
        token = _CURRENT_TOOL_CTX.set(ctx)
        try:
            raw_output = tool_obj.invoke(arguments)
            return ToolResult(ok=True, output=str(raw_output))
        except Exception as exc:
            return ToolResult(
                ok=False,
                output="",
                error=f"工具 '{name}' 执行失败: {exc}",
            )
        finally:
            _CURRENT_TOOL_CTX.reset(token)
