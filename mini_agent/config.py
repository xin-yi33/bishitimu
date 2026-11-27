"""Configuration loader for Mini Agent.

Reads settings from environment variables (and optionally a local `.env` file)
without ever hardcoding secrets in source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from a `.env` file into `os.environ` if not already set."""
    target = env_path or (Path.cwd() / ".env")
    if not target.is_file():
        return

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class AgentConfig:
    """Runtime configuration for Mini Agent."""

    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    max_steps: int = 6
    max_context_turns: int = 10
    keep_recent_turns: int = 4
    max_context_chars: int = 12000
    max_tool_output_chars: int = 3000
    data_dir: Path = Path("data")
    docs_dir: Path = Path("docs")
    timeout_seconds: float = 60.0

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "AgentConfig":
        """Build configuration from environment variables (loading `.env` if present)."""
        load_dotenv_file(env_path)
        return cls(
            api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip(),
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip(),
            model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip(),
            max_steps=_env_int("MINI_AGENT_MAX_STEPS", 6),
            max_context_turns=_env_int("MINI_AGENT_MAX_CONTEXT_TURNS", 10),
            keep_recent_turns=_env_int("MINI_AGENT_KEEP_RECENT_TURNS", 4),
            max_context_chars=_env_int("MINI_AGENT_MAX_CONTEXT_CHARS", 12000),
            max_tool_output_chars=_env_int("MINI_AGENT_MAX_TOOL_OUTPUT_CHARS", 3000),
            data_dir=Path(os.environ.get("MINI_AGENT_DATA_DIR", "data")),
            docs_dir=Path(os.environ.get("MINI_AGENT_DOCS_DIR", "docs")),
        )
