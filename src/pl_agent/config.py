"""Settings. Precedence: environment variables > config file > defaults.

Config file: ~/.config/pl-agent/config.toml (or $PL_AGENT_CONFIG), e.g.

    base_url = "http://localhost:11434/v1"
    model = "nemotron-3-nano:4b"
    api_key = "ollama"
    escalate_model = ""          # optional stronger model for the review pass
    escalate_base_url = ""       # defaults to base_url
    escalate_api_key = ""        # defaults to api_key only at the same endpoint
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from urllib.parse import urlparse

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def _default_home() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(Path.home(), ".config")
    return Path(base) / "pl-agent"


def _default_cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache")
    return Path(base) / "pl-agent"


@dataclass
class Settings:
    model_configured = False
    base_url: str = "http://localhost:11434/v1"
    model: str = "nemotron-3-nano:4b"
    api_key: str = field(default="ollama", repr=False)
    azure_reasoning_effort: str = ""
    team_id: int = 0  # your FPL team id (pl-agent connect)
    escalate_model: str = ""
    escalate_base_url: str = ""
    escalate_api_key: str = field(default="", repr=False)
    max_steps: int = 8
    max_tool_chars: int = 0  # 0 = automatic: 4000 for small local models, 16000 for hosted ones
    num_ctx: int = 16384
    request_timeout: float = 900.0
    cache_dir: Path = field(default_factory=_default_cache)
    config_path: Path = field(default_factory=lambda: _default_home() / "config.toml")

    @property
    def reviewer_key(self) -> str:
        reviewer_url = self.escalate_base_url or self.base_url
        return self.escalate_api_key or (
            self.api_key if reviewer_url.rstrip("/") == self.base_url.rstrip("/") else ""
        )

    @property
    def tool_chars(self) -> int:
        """How much of each tool result the model sees. Small local models need short inputs;
        hosted models (and Ollama :cloud models) can take the full evidence."""
        if self.max_tool_chars > 0:
            return self.max_tool_chars
        host = (urlparse(self.base_url).hostname or "").lower()
        local = host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local")
        return 4000 if local and not self.model.lower().endswith("cloud") else 16000

    @classmethod
    def load(cls) -> Settings:
        s = cls()
        cfg_path = Path(os.environ.get("PL_AGENT_CONFIG", s.config_path))
        s.config_path = cfg_path
        if cfg_path.exists():
            with open(cfg_path, "rb") as f:
                data = tomllib.load(f)
            s._apply(data)
        env = {f.name: os.environ.get(f"PL_AGENT_{f.name.upper()}") for f in fields(cls)}
        s._apply({k: v for k, v in env.items() if v not in (None, "")})
        s.cache_dir = Path(s.cache_dir)
        return s

    def _apply(self, data: dict) -> None:
        if data.keys() & {"base_url", "model", "api_key"}:
            self.model_configured = True
        for f in fields(self):
            if f.name in data:
                cur = getattr(self, f.name)
                val = data[f.name]
                if isinstance(cur, int) and not isinstance(cur, bool):
                    val = int(val)
                elif isinstance(cur, float):
                    val = float(val)
                elif isinstance(cur, Path):
                    val = Path(os.path.expanduser(str(val)))
                setattr(self, f.name, val)

    def save(self, updates: dict[str, str | int | None]) -> None:
        """Update top-level settings together, preserving unrelated settings and comments."""
        path = self.config_path
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        for key, value in updates.items():
            if key not in self.__dataclass_fields__:
                raise ValueError(f"unknown setting {key!r}")
            lines = [line for line in lines if line.split("=", 1)[0].strip() != key]
            if value is not None:
                lines.insert(0, f"{key} = {json.dumps(value, ensure_ascii=False)}")
        path.parent.mkdir(parents=True, exist_ok=True)
        f = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        tmp = Path(f.name)
        try:
            with f:
                f.write("\n".join(lines) + "\n")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
