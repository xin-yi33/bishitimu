"""Session 管理（sessions.json）、本地 memory.md 持久化、记忆召回与上下文压缩。"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)

from mini_agent.config import AgentConfig
from mini_agent.llm import LLMError, OutputParser

_VALID_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

SYSTEM_PROMPT_TEMPLATE = """你是一个严谨、务实的最小可用 AI Agent，拥有独立工具调用与多轮上下文记忆能力。

工作原则：
1. 根据用户问题自主判断是否需要调用工具；如果无需工具即可直接准确回答，请直接回复。
2. 当任务需要实时/外部/计算/本地文档/待办操作时，优先使用提供的工具获取真实结果，不要编造数据。
3. 支持多步工具协作（如先查天气再记待办，或先读文档再算预算）。
4. 遇到工具报错时，根据错误信息修正参数重试，或向用户如实说明原因。
5. 如果你在内部需要梳理思路，可在回复中先用 `<thought>...</thought>` 简述推理，再给出最终答复或工具调用。

当前 Session ID: `{session_id}`
{memory_block}"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_session_id(session_id: str) -> str:
    sid = session_id.strip()
    if not _VALID_SESSION_RE.match(sid):
        raise ValueError(f"非法的 session_id {session_id!r}，请使用 1-64 位字母、数字、'-' 或 '_'。")
    return sid


@dataclass
class SessionMeta:
    """记录在 `data/sessions.json` 中的单个窗口元数据。"""

    session_id: str
    title: str
    created_at: str
    updated_at: str
    turn_count: int = 0
    compressed_turns: int = 0
    memory_file: str = ""
    messages_file: str = ""
    trace_file: str = ""


class SessionStore:
    """负责维护 `sessions.json` 索引，以及每个 Session 独立的 `memory.md` 与 `messages.json`。"""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.sessions_dir = self.data_dir / "sessions"
        self.index_path = self.data_dir / "sessions.json"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.is_file():
            return {}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save_index(self, index: dict[str, dict[str, Any]]) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def session_dir(self, session_id: str) -> Path:
        sid = validate_session_id(session_id)
        path = self.sessions_dir / sid
        path.mkdir(parents=True, exist_ok=True)
        return path

    def memory_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "memory.md"

    def messages_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "messages.json"

    def trace_path(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "trace.jsonl"

    def get_or_create(self, session_id: str | None = None, title: str | None = None) -> SessionMeta:
        """获取已有 Session，不存在则自动初始化目录与 memory.md。"""
        index = self._load_index()
        sid = validate_session_id(session_id) if session_id else f"win-{uuid.uuid4().hex[:6]}"
        if sid in index:
            meta = SessionMeta(**index[sid])
            self._ensure_memory_file(meta)
            return meta

        now = _utc_now()
        sdir = self.session_dir(sid)
        meta = SessionMeta(
            session_id=sid,
            title=title or f"Session {sid}",
            created_at=now,
            updated_at=now,
            memory_file=str((sdir / "memory.md").as_posix()),
            messages_file=str((sdir / "messages.json").as_posix()),
            trace_file=str((sdir / "trace.jsonl").as_posix()),
        )
        index[sid] = asdict(meta)
        self._save_index(index)
        self._ensure_memory_file(meta)
        return meta

    def list_sessions(self) -> list[SessionMeta]:
        index = self._load_index()
        sessions = [SessionMeta(**item) for item in index.values()]
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions

    def update_meta(self, meta: SessionMeta) -> None:
        index = self._load_index()
        meta.updated_at = _utc_now()
        index[meta.session_id] = asdict(meta)
        self._save_index(index)

    def clear_session(self, session_id: str) -> SessionMeta:
        sid = validate_session_id(session_id)
        for path in (self.messages_path(sid), self.memory_path(sid)):
            if path.is_file():
                path.unlink()
        index = self._load_index()
        if sid in index:
            meta = SessionMeta(**index[sid])
            meta.turn_count = 0
            meta.compressed_turns = 0
            self.update_meta(meta)
        else:
            meta = self.get_or_create(sid)
        self._ensure_memory_file(meta)
        return meta

    def load_active_messages(self, session_id: str) -> list[BaseMessage]:
        """读取当前活跃窗口的 LangChain 消息列表（保留 tool_calls 与 tool_call_id）。"""
        path = self.messages_path(session_id)
        if not path.is_file():
            return []
        raw_list = json.loads(path.read_text(encoding="utf-8"))
        return messages_from_dict(raw_list)

    def save_active_messages(self, session_id: str, messages: list[BaseMessage]) -> None:
        path = self.messages_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(messages_to_dict(messages), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)

    def _ensure_memory_file(self, meta: SessionMeta) -> None:
        if not self.memory_path(meta.session_id).is_file():
            self.write_memory_sections(
                meta.session_id,
                compressed_summary="（暂无压缩摘要，当前对话均在活跃窗口中）",
                key_facts=[],
                recent_logs=[],
            )

    def read_memory_markdown(self, session_id: str) -> str:
        path = self.memory_path(session_id)
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def parse_memory_sections(self, session_id: str) -> tuple[str, list[str], list[str]]:
        """解析 memory.md 中的 3 个区域：(压缩摘要, 关键事实列表, 近期轮次日志)。"""
        raw = self.read_memory_markdown(session_id)
        if not raw:
            return "（暂无压缩摘要，当前对话均在活跃窗口中）", [], []

        summary = self._extract_section(raw, "## 1. Compressed History Summary")
        facts_raw = self._extract_section(raw, "## 2. Session State & Key Facts")
        logs_raw = self._extract_section(raw, "## 3. Recent Turn Log")

        facts = [
            line[2:].strip()
            for line in facts_raw.splitlines()
            if line.strip().startswith("- ") and line.strip() != "- （暂无）"
        ]
        logs = [
            line[2:].strip()
            for line in logs_raw.splitlines()
            if line.strip().startswith("- ") and line.strip() != "- （暂无）"
        ]
        return summary.strip() or "（暂无压缩摘要，当前对话均在活跃窗口中）", facts, logs

    @staticmethod
    def _extract_section(markdown: str, heading: str) -> str:
        idx = markdown.find(heading)
        if idx == -1:
            return ""
        after = markdown[idx + len(heading) :]
        next_heading = after.find("\n## ")
        body = after if next_heading == -1 else after[:next_heading]
        return body.strip()

    def write_memory_sections(
        self,
        session_id: str,
        compressed_summary: str,
        key_facts: list[str],
        recent_logs: list[str],
    ) -> None:
        path = self.memory_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        facts_block = "\n".join(f"- {item}" for item in key_facts) if key_facts else "- （暂无）"
        logs_block = "\n".join(f"- {item}" for item in recent_logs) if recent_logs else "- （暂无）"
        content = (
            f"# Session Memory: {session_id}\n\n"
            f"Updated At: {_utc_now()}\n\n"
            f"## 1. Compressed History Summary\n\n"
            f"{compressed_summary.strip()}\n\n"
            f"## 2. Session State & Key Facts\n\n"
            f"{facts_block}\n\n"
            f"## 3. Recent Turn Log\n\n"
            f"{logs_block}\n"
        )
        path.write_text(content, encoding="utf-8")


class ContextManager:
    """负责组装发送给 LLM 的上下文（含 memory.md 召回），并在超长时触发压缩。"""

    def __init__(self, store: SessionStore, config: AgentConfig) -> None:
        self.store = store
        self.config = config

    def build_context_messages(self, session_id: str) -> list[BaseMessage]:
        """组装：SystemMessage(含召回的 memory.md) + 活跃历史消息列表。"""
        active_messages = self.store.load_active_messages(session_id)
        summary, facts, logs = self.store.parse_memory_sections(session_id)

        memory_parts: list[str] = []
        if summary and "暂无压缩摘要" not in summary:
            memory_parts.append(f"### 早期对话摘要\n{summary}")
        if facts:
            memory_parts.append("### 关键状态与事实\n" + "\n".join(f"- {f}" for f in facts))
        # 当活跃窗口为空（例如冷启动只保留 memory.md 时），补充召回近期轮次记录
        if not active_messages and logs:
            memory_parts.append("### 近期轮次记录\n" + "\n".join(f"- {l}" for l in logs))

        memory_block = (
            "\n<session_memory>\n" + "\n\n".join(memory_parts) + "\n</session_memory>"
            if memory_parts
            else ""
        )
        system_msg = SystemMessage(
            content=SYSTEM_PROMPT_TEMPLATE.format(session_id=session_id, memory_block=memory_block)
        )
        return [system_msg, *active_messages]

    def record_turn_to_memory(
        self,
        session_id: str,
        user_input: str,
        tools_used: list[str],
        final_answer: str,
    ) -> None:
        """每轮对话结束后，将关键事实与精简轮次日志持久化进 memory.md。"""
        summary, facts, logs = self.store.parse_memory_sections(session_id)
        tools_str = f" [tools: {', '.join(tools_used)}]" if tools_used else ""
        short_answer = final_answer.replace("\n", " ").strip()
        if len(short_answer) > 120:
            short_answer = short_answer[:117] + "..."
        logs.append(f"User: {user_input.strip()}{tools_str} -> Agent: {short_answer}")
        logs = logs[-12:]

        # 更新最近请求与累计使用过的工具列表
        facts = [f for f in facts if not f.startswith("最新请求:")]
        facts.append(f"最新请求: {user_input.strip()[:80]}")
        if tools_used:
            existing_tools: set[str] = set()
            for f in facts:
                if f.startswith("累计使用工具: "):
                    existing_tools.update(t.strip() for t in f[len("累计使用工具: "):].split(",") if t.strip())
            existing_tools.update(tools_used)
            facts = [f for f in facts if not f.startswith("累计使用工具:")]
            facts.append(f"累计使用工具: {', '.join(sorted(existing_tools))}")

        self.store.write_memory_sections(
            session_id,
            compressed_summary=summary,
            key_facts=facts[-10:],
            recent_logs=logs,
        )

    def maybe_compress(self, session_id: str, llm_backend: Any | None = None) -> dict[str, Any] | None:
        """当活跃轮次或字符总数超限时，把早期轮次浓缩到 memory.md 并裁剪活跃窗口。"""
        messages = self.store.load_active_messages(session_id)
        turn_groups = _split_into_turn_groups(messages)
        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages_to_dict(messages))

        if len(turn_groups) <= self.config.max_context_turns and total_chars <= self.config.max_context_chars:
            return None

        keep_n = max(1, min(self.config.keep_recent_turns, len(turn_groups) - 1))
        if len(turn_groups) <= keep_n:
            return None

        evicted_messages = [msg for group in turn_groups[:-keep_n] for msg in group]
        kept_messages = [msg for group in turn_groups[-keep_n:] for msg in group]

        existing_summary, facts, logs = self.store.parse_memory_sections(session_id)
        prior_summary = "" if "暂无压缩摘要" in existing_summary else existing_summary

        new_summary, used_llm = _summarize_evicted_turns(evicted_messages, prior_summary, llm_backend)
        self.store.write_memory_sections(
            session_id,
            compressed_summary=new_summary,
            key_facts=facts,
            recent_logs=logs,
        )
        self.store.save_active_messages(session_id, kept_messages)

        return {
            "evicted_turns": len(turn_groups) - keep_n,
            "kept_turns": keep_n,
            "before_chars": total_chars,
            "after_chars": sum(len(json.dumps(m, ensure_ascii=False)) for m in messages_to_dict(kept_messages)),
            "summarizer": "llm" if used_llm else "fallback",
        }


def _split_into_turn_groups(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """严格按 HumanMessage 边界分组，保证 AIMessage(tool_calls) 与 ToolMessage 永不被拆散。"""
    groups: list[list[BaseMessage]] = []
    current: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, HumanMessage) and current:
            groups.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        groups.append(current)
    return groups


def _format_messages_for_summary(messages: list[BaseMessage]) -> str:
    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            if msg.tool_calls:
                names = ", ".join(tc.get("name", "?") for tc in msg.tool_calls)
                lines.append(f"Assistant called tools: [{names}]")
            if msg.content:
                lines.append(f"Assistant: {msg.content}")
        elif isinstance(msg, ToolMessage):
            lines.append(f"Tool({msg.name or 'tool'}): {str(msg.content)[:200]}")
    return "\n".join(lines)


def _summarize_evicted_turns(
    evicted_messages: list[BaseMessage],
    prior_summary: str,
    llm_backend: Any | None,
) -> tuple[str, bool]:
    transcript = _format_messages_for_summary(evicted_messages)
    if llm_backend is not None:
        prompt = (
            "请将以下早期对话历史与已有摘要合并压缩为简洁的中文要点（不超过 250 字），"
            "保留用户目标、关键事实、城市/待办/数字结论，去掉寒暄与冗余细节。\n\n"
            f"已有摘要：\n{prior_summary or '无'}\n\n"
            f"新增待压缩对话：\n{transcript}"
        )
        try:
            ai_msg = llm_backend.chat(
                messages=[
                    SystemMessage(content="你是对话记忆压缩助手，只输出精炼摘要。"),
                    HumanMessage(content=prompt),
                ],
                tools=None,
            )
            parsed = OutputParser.parse(ai_msg)
            if parsed.final_answer and parsed.final_answer.strip():
                return parsed.final_answer.strip(), True
        except LLMError:
            pass

    # 若大模型调用不可用或异常，降级为确定性规则摘要
    bullets: list[str] = [prior_summary.strip()] if prior_summary else []
    for msg in evicted_messages:
        if isinstance(msg, HumanMessage):
            bullets.append(f"- 用户曾询问/要求: {str(msg.content).strip()[:80]}")
        elif isinstance(msg, AIMessage) and msg.content:
            bullets.append(f"- 助手结论: {str(msg.content).strip()[:100]}")
    return "\n".join(bullets[-8:]), False
