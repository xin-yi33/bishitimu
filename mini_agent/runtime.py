"""核心 Agent Runtime：完全手写的 4 步循环（不依赖 LangGraph / AgentExecutor）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from mini_agent.config import AgentConfig
from mini_agent.llm import LLMError, OutputParser, ParsedLLMOutput
from mini_agent.memory import ContextManager, SessionStore
from mini_agent.tools.registry import ToolContext, ToolRegistry, ToolResult
from mini_agent.trace import TraceEvent, TraceLogger


@dataclass
class RunResult:
    """单轮对话执行完毕后的返回结构。"""

    session_id: str
    turn_id: int
    final_answer: str
    steps_taken: int
    tools_used: list[str] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)
    hit_max_steps: bool = False
    compressed_info: dict[str, Any] | None = None
    error: str | None = None


class AgentRuntime:
    """接收输入 -> LLM 决策 -> 工具执行 -> 判断继续或返回。"""

    def __init__(
        self,
        config: AgentConfig,
        llm_backend: Any,
        registry: ToolRegistry,
        store: SessionStore | None = None,
        console_trace_sink: Callable[[TraceEvent], None] | None = None,
    ) -> None:
        self.config = config
        self.llm_backend = llm_backend
        self.registry = registry
        self.store = store or SessionStore(config.data_dir)
        self.context_manager = ContextManager(self.store, config)
        self.console_trace_sink = console_trace_sink

    def run_turn(self, session_id: str, user_input: str) -> RunResult:
        """针对指定 Session 执行一轮完整的 Agent 循环。"""
        cleaned_input = user_input.strip()
        if not cleaned_input:
            return RunResult(
                session_id=session_id,
                turn_id=0,
                final_answer="请输入有效的问题或指令。",
                steps_taken=0,
                error="Empty input",
            )

        meta = self.store.get_or_create(session_id)
        turn_id = meta.turn_count + 1
        trace = TraceLogger(self.store.trace_path(meta.session_id), console_sink=self.console_trace_sink)
        tool_ctx = ToolContext(
            session_id=meta.session_id,
            data_dir=self.config.data_dir,
            docs_dir=self.config.docs_dir,
        )

        # ==================== Step 1: 接收用户输入并组装上下文 ====================
        # 上下文 = SystemMessage(含 memory.md 召回) + 活跃历史消息 + 当前 HumanMessage
        trace.emit(meta.session_id, turn_id, 0, "turn_start", user_input=cleaned_input)
        context_messages = self.context_manager.build_context_messages(meta.session_id)
        user_msg = HumanMessage(content=cleaned_input)
        turn_messages: list[BaseMessage] = [user_msg]
        working_messages: list[BaseMessage] = [*context_messages, user_msg]

        lc_tools = self.registry.list_tools()
        tools_used: list[str] = []
        thoughts: list[str] = []
        hit_max_steps = False
        final_answer = ""

        try:
            # 最多允许 max_steps 次“思考 + 工具调用”循环，防止无限死循环
            for step in range(1, self.config.max_steps + 1):
                # ==================== Step 2: 调用大模型并解析输出 ====================
                trace.emit(meta.session_id, turn_id, step, "llm_request", message_count=len(working_messages))
                ai_message = self.llm_backend.chat(working_messages, tools=lc_tools)
                parsed: ParsedLLMOutput = OutputParser.parse(ai_message)

                if parsed.thought:
                    thoughts.append(parsed.thought)

                trace.emit(
                    meta.session_id,
                    turn_id,
                    step,
                    "llm_response",
                    thought=parsed.thought,
                    tool_calls=[
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments, "parse_error": tc.parse_error}
                        for tc in parsed.tool_calls
                    ],
                    final_answer=parsed.final_answer,
                )

                # ==================== Step 4 (出口): 无需调工具 -> 直接返回给用户 ====================
                if not parsed.has_tool_calls:
                    final_answer = parsed.final_answer or "（模型未返回内容）"
                    # 仅保存干净回复正文，不把思考过程写入后续多轮历史
                    turn_messages.append(AIMessage(content=final_answer))
                    steps_taken = step
                    break

                # ==================== Step 3: 执行工具调用并收集结果 ====================
                # 构造干净的 AIMessage(tool_calls=...) 存入历史，保证后续能与 ToolMessage 正确配对
                clean_ai_tc = AIMessage(
                    content="",
                    tool_calls=[
                        {"id": tc.id, "name": tc.name, "args": tc.arguments}
                        for tc in parsed.tool_calls
                    ],
                )
                turn_messages.append(clean_ai_tc)
                working_messages.append(clean_ai_tc)

                for tc in parsed.tool_calls:
                    trace.emit(meta.session_id, turn_id, step, "tool_start", tool_name=tc.name, arguments=tc.arguments)
                    if tc.parse_error:
                        result = ToolResult(ok=False, output="", error=tc.parse_error)
                    else:
                        result = self.registry.execute(tc.name, tc.arguments, tool_ctx)
                        if result.ok:
                            tools_used.append(tc.name)

                    obs_content = result.to_message_content(self.config.max_tool_output_chars)
                    trace.emit(
                        meta.session_id,
                        turn_id,
                        step,
                        "tool_end",
                        tool_name=tc.name,
                        ok=result.ok,
                        output=obs_content,
                        error=result.error,
                    )
                    # ==================== Step 4 (循环): 将工具结果塞回工作上下文 ====================
                    tool_msg = ToolMessage(
                        content=obs_content,
                        tool_call_id=tc.id,
                        name=tc.name or "unknown",
                    )
                    turn_messages.append(tool_msg)
                    working_messages.append(tool_msg)
            else:
                # 达到最大工具调用步数上限：禁用工具并让模型基于现有结果做最终总结
                hit_max_steps = True
                steps_taken = self.config.max_steps
                final_answer = self._finalize_after_max_steps(working_messages, meta.session_id, turn_id, trace)
                turn_messages.append(AIMessage(content=final_answer))

        except LLMError as exc:
            trace.emit(meta.session_id, turn_id, 0, "error", error=str(exc))
            return RunResult(
                session_id=meta.session_id,
                turn_id=turn_id,
                final_answer=f"[LLM 调用异常] {exc}",
                steps_taken=0,
                tools_used=tools_used,
                thoughts=thoughts,
                error=str(exc),
            )
        except Exception as exc:
            trace.emit(meta.session_id, turn_id, 0, "error", error=str(exc))
            return RunResult(
                session_id=meta.session_id,
                turn_id=turn_id,
                final_answer=f"[运行时异常] {exc}",
                steps_taken=0,
                tools_used=tools_used,
                thoughts=thoughts,
                error=str(exc),
            )

        # 本轮成功后，持久化活跃消息、刷新 memory.md 并检查是否触发上下文压缩
        existing_active = self.store.load_active_messages(meta.session_id)
        self.store.save_active_messages(meta.session_id, existing_active + turn_messages)

        meta.turn_count = turn_id
        if meta.title == f"Session {meta.session_id}":
            meta.title = cleaned_input[:28] + ("..." if len(cleaned_input) > 28 else "")

        self.context_manager.record_turn_to_memory(
            session_id=meta.session_id,
            user_input=cleaned_input,
            tools_used=tools_used,
            final_answer=final_answer,
        )

        compressed_info = self.context_manager.maybe_compress(
            session_id=meta.session_id,
            llm_backend=self.llm_backend,
        )
        if compressed_info is not None:
            meta.compressed_turns += compressed_info["evicted_turns"]
            trace.emit(meta.session_id, turn_id, steps_taken, "context_compressed", **compressed_info)

        self.store.update_meta(meta)
        trace.emit(
            meta.session_id,
            turn_id,
            steps_taken,
            "turn_end",
            tools_used=tools_used,
            hit_max_steps=hit_max_steps,
        )

        return RunResult(
            session_id=meta.session_id,
            turn_id=turn_id,
            final_answer=final_answer,
            steps_taken=steps_taken,
            tools_used=tools_used,
            thoughts=thoughts,
            hit_max_steps=hit_max_steps,
            compressed_info=compressed_info,
        )

    def _finalize_after_max_steps(
        self,
        working_messages: list[BaseMessage],
        session_id: str,
        turn_id: int,
        trace: TraceLogger,
    ) -> str:
        """达到最大步数后，不传 tools 强制让模型输出总结。"""
        guard_msg = HumanMessage(
            content=(
                f"已达到单轮最大工具调用步数上限（{self.config.max_steps} 步）。"
                "请不要再调用工具，直接基于已有工具结果给出当前总结或下一步建议。"
            )
        )
        try:
            ai_msg = self.llm_backend.chat([*working_messages, guard_msg], tools=None)
            parsed = OutputParser.parse(ai_msg)
            if parsed.final_answer:
                return f"[已达最大工具步数 {self.config.max_steps}] {parsed.final_answer}"
        except LLMError as exc:
            trace.emit(session_id, turn_id, self.config.max_steps, "error", error=str(exc))

        return (
            f"[已达最大工具步数 {self.config.max_steps}] "
            "工具调用次数已达上限，请尝试拆分子问题或进一步说明需求。"
        )
