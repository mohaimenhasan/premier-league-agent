"""Settings. Precedence: environment variables > config file > defaults.

Config file: ~/.config/pl-agent/config.toml (or $PL_AGENT_CONFIG), e.g.

    base_url = "http://localhost:11434/v1"
    model = "nemotron-3-nano:4b"
    api_key = "ollama"
    escalate_model = ""          # optional stronger model for the review pass
    escalate_base_url = ""       # defaults to base_url
    escalate_api_key = ""        # defaults to api_key
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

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
    base_url: str = "http://localhost:11434/v1"
    model: str = "nemotron-3-nano:4b"
    api_key: str = "ollama"
    team_id: int = 0  # your FPL team id (pl-agent connect)
    escalate_model: str = ""
    escalate_base_url: str = ""
    escalate_api_key: str = ""
    max_steps: int = 8
    max_tool_chars: int = 4000
    num_ctx: int = 16384
    request_timeout: float = 900.0
    cache_dir: Path = field(default_factory=_default_cache)
    config_path: Path = field(default_factory=lambda: _default_home() / "config.toml")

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
