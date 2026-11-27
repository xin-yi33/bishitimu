"""Structured JSONL trace logging for Agent execution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class TraceEvent:
    """Single trace event emitted during an Agent turn."""

    session_id: str
    turn_id: int
    step: int
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_utc_now_iso)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class TraceLogger:
    """Persists per-session execution traces as JSONL and optionally streams to a sink."""

    def __init__(
        self,
        log_path: Path,
        console_sink: Callable[[TraceEvent], None] | None = None,
    ) -> None:
        self.log_path = log_path
        self.console_sink = console_sink
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(
        self,
        session_id: str,
        turn_id: int,
        step: int,
        event_type: str,
        **payload: Any,
    ) -> TraceEvent:
        """Record an event to JSONL and forward to the optional console sink."""
        event = TraceEvent(
            session_id=session_id,
            turn_id=turn_id,
            step=step,
            event_type=event_type,
            payload=payload,
        )
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(event.to_json() + "\n")
        if self.console_sink is not None:
            self.console_sink(event)
        return event

    def read_events(self) -> list[dict[str, Any]]:
        """Read all recorded trace events for this session."""
        if not self.log_path.is_file():
            return []
        events: list[dict[str, Any]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
        return events
