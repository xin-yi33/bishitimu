"""PyCharm-friendly interactive CLI for Mini Agent with multi-session switching and live trace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mini_agent.config import AgentConfig
from mini_agent.llm import LLMError, OpenAIChatBackend
from mini_agent.memory import SessionStore, validate_session_id
from mini_agent.runtime import AgentRuntime
from mini_agent.tools.builtins import create_default_registry
from mini_agent.trace import TraceEvent


class TracePrinter:
    """Toggleable terminal trace printer."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def __call__(self, event: TraceEvent) -> None:
        if not self.enabled:
            return
        et = event.event_type
        p = event.payload
        if et == "llm_response":
            if p.get("thought"):
                snippet = str(p["thought"]).replace("\n", " ")[:120]
                print(f"  [Trace][step {event.step}] Thought: {snippet}")
            if p.get("tool_calls"):
                names = ", ".join(tc["name"] for tc in p["tool_calls"])
                print(f"  [Trace][step {event.step}] Decision: call tool(s) -> {names}")
            elif p.get("final_answer") is not None:
                print(f"  [Trace][step {event.step}] Decision: direct/final reply")
        elif et == "tool_start":
            print(f"  [Trace][step {event.step}] Tool -> {p.get('tool_name')}({p.get('arguments')})")
        elif et == "tool_end":
            status = "OK" if p.get("ok") else f"ERR: {p.get('error')}"
            print(f"  [Trace][step {event.step}] Result <- {p.get('tool_name')} [{status}]")
        elif et == "context_compressed":
            print(
                f"  [Trace] Context compressed: evicted {p.get('evicted_turns')} turns -> "
                f"memory.md ({p.get('summarizer')})"
            )
        elif et == "error":
            print(f"  [Trace][ERROR] {p.get('error')}")


def _print_help(registry_tools: list[str]) -> None:
    print(
        "\n可用命令:\n"
        "  /new [session_id]     新建并切换到独立 Session 窗口\n"
        "  /switch <session_id>  切换到已有 Session 窗口（无则创建）\n"
        "  /sessions             查看所有 Session 列表 (来自 sessions.json)\n"
        "  /memory               查看当前 Session 的 memory.md 内容\n"
        "  /trace on|off         开启/关闭终端实时 Trace 输出（JSONL 日志始终落盘）\n"
        "  /clear                清空当前 Session 对话与记忆\n"
        "  /help                 显示帮助\n"
        "  /exit                 退出程序\n"
        f"\n已注册工具: {', '.join(registry_tools)}\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini Agent CLI (From Scratch)")
    parser.add_argument(
        "--session",
        default="window-1",
        help="Initial session ID (default: window-1). Run two terminals with different --session to simulate two windows.",
    )
    parser.add_argument(
        "--no-trace",
        action="store_true",
        help="Disable live trace printing in terminal (JSONL trace logging remains active).",
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=None,
        help="Optional path to .env file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    args = build_parser().parse_args(argv)
    config = AgentConfig.from_env(env_path=args.env)
    registry = create_default_registry()
    store = SessionStore(config.data_dir)
    trace_printer = TracePrinter(enabled=not args.no_trace)

    try:
        llm_backend = OpenAIChatBackend(config)
    except LLMError as exc:
        print(f"初始化失败: {exc}")
        print("提示: 请复制 .env.example 为 .env 并填入 DEEPSEEK_API_KEY，或在环境变量中设置。")
        return 1

    runtime = AgentRuntime(
        config=config,
        llm_backend=llm_backend,
        registry=registry,
        store=store,
        console_trace_sink=trace_printer,
    )

    try:
        current_sid = validate_session_id(args.session)
    except ValueError as exc:
        print(f"参数错误: {exc}")
        return 1

    meta = store.get_or_create(current_sid)
    print("=" * 60)
    print("Mini Agent CLI (From Scratch, OpenAI/DeepSeek SDK)")
    print(f"当前窗口 Session: {meta.session_id} | 模型: {config.model}")
    print("输入 /help 查看多窗口切换、memory 查看与 Trace 控制命令。")
    print("=" * 60)

    while True:
        try:
            raw = input(f"\n[{current_sid}] You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not raw:
            continue

        if raw.startswith("/"):
            parts = raw.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in {"/exit", "/quit", "/q"}:
                print("再见！")
                break
            if cmd == "/help":
                _print_help([t.name for t in registry.list_tools()])
                continue
            if cmd == "/new":
                try:
                    meta = store.get_or_create(arg or None)
                    current_sid = meta.session_id
                    print(f"已创建并切换到新窗口 Session: {current_sid}")
                except ValueError as exc:
                    print(f"错误: {exc}")
                continue
            if cmd == "/switch":
                if not arg:
                    print("用法: /switch <session_id>")
                    continue
                try:
                    meta = store.get_or_create(arg)
                    current_sid = meta.session_id
                    print(f"已切换到 Session: {current_sid} (历史轮次: {meta.turn_count})")
                except ValueError as exc:
                    print(f"错误: {exc}")
                continue
            if cmd in {"/sessions", "/list"}:
                sessions = store.list_sessions()
                print("\nSession 列表:")
                for s in sessions:
                    marker = "*" if s.session_id == current_sid else " "
                    print(
                        f" {marker} {s.session_id} | turns={s.turn_count} | "
                        f"title={s.title} | updated={s.updated_at}"
                    )
                continue
            if cmd == "/memory":
                print("\n" + store.read_memory_markdown(current_sid))
                continue
            if cmd == "/trace":
                if arg.lower() == "on":
                    trace_printer.enabled = True
                    print("终端实时 Trace 已开启。")
                elif arg.lower() == "off":
                    trace_printer.enabled = False
                    print("终端实时 Trace 已关闭（仍会写入 JSONL 日志）。")
                else:
                    print(f"当前终端 Trace 状态: {'on' if trace_printer.enabled else 'off'} (用法: /trace on|off)")
                continue
            if cmd == "/clear":
                store.clear_session(current_sid)
                print(f"已清空 Session '{current_sid}' 的对话历史与 memory.md。")
                continue

            print(f"未知命令: {cmd}，输入 /help 查看可用命令。")
            continue

        result = runtime.run_turn(current_sid, raw)
        print(f"\n[{current_sid}] Agent > {result.final_answer}")


if __name__ == "__main__":
    raise SystemExit(main())
