"""Tool registry.

Each tool is a plain function `fn(ctx, **kwargs) -> dict`. The registry turns
them into OpenAI-style function schemas (for the agent) and MCP tools.
Tools are grouped into skills so the router can show the model only the
handful it needs for a question (important for small local models).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from rapidfuzz import fuzz, process

from pl_agent.sources import Data


class ToolError(Exception):
    """Raised for user-facing problems (bad name, missing team id...)."""


@dataclass
class Ctx:
    data: Data


@dataclass
class Tool:
    name: str
    description: str
    skill: str
    params: dict[str, dict]
    required: list[str]
    fn: Callable[..., dict]
    sources: list[str] = field(default_factory=list)

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": self.params, "required": self.required},
            },
        }

    def run(self, ctx: Ctx, args: dict | None) -> dict:
        args = dict(args or {})
        clean = {}
        for k, v in args.items():
            if k not in self.params:
                continue
            if v in (None, "", "null"):
                continue
            t = self.params[k].get("type")
            try:
                if t == "integer":
                    v = int(float(v))
                elif t == "number":
                    v = float(v)
                elif t == "boolean" and isinstance(v, str):
                    v = v.lower() in ("1", "true", "yes")
            except (TypeError, ValueError):
                raise ToolError(f"argument {k!r} must be {t}") from None
            clean[k] = v
        missing = [r for r in self.required if r not in clean]
        if missing:
            raise ToolError(f"missing required argument(s): {', '.join(missing)}")
        result = self.fn(ctx, **clean)
        result.setdefault("as_of", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
        if self.sources:
            result.setdefault("source", ", ".join(self.sources))
        return result


REGISTRY: dict[str, Tool] = {}

SKILLS = {
    "core": "Season, gameweek and deadline; find players and teams",
    "fpl": "Fantasy Premier League: players, prices, injuries, managers, leagues, captaincy, transfers",
    "matches": "Fixtures, results, live scores, match events and line-ups",
    "table": "League table and team form",
    "stats": "Player and team stat leaders and season stats (Opta)",
    "rules": "FPL and Premier League rules",
}


def tool(name: str, description: str, skill: str, params: dict | None = None, required: list[str] | None = None,
         sources: list[str] | None = None):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, skill, params or {}, required or [], fn, sources or [])
        return fn
    return deco


def run_tool(ctx: Ctx, name: str, args: dict | None) -> dict:
    t = REGISTRY.get(name)
    if not t:
        return {"error": f"unknown tool {name!r}"}
    try:
        return t.run(ctx, args)
    except ToolError as e:
        return {"error": str(e)}
    except Exception as e:  # network/data problems must not crash the agent
        return {"error": f"{type(e).__name__}: {e}"}


def to_json(obj: Any, max_chars: int | None = None) -> str:
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
    if max_chars and len(s) > max_chars:
        s = s[: max_chars - 40] + '..."[truncated]"'
    return s


# ---- name resolution ---------------------------------------------------------

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


TEAM_ALIASES = {
    "spurs": "tottenham", "tottenham hotspur": "tottenham", "man utd": "man utd", "man united": "man utd",
    "manchester united": "man utd", "united": "man utd", "mufc": "man utd", "man city": "man city",
    "manchester city": "man city", "city": "man city", "mcfc": "man city", "wolves": "wolves",
    "wolverhampton": "wolves", "wolverhampton wanderers": "wolves", "villa": "aston villa", "forest": "nott m forest",
    "nottingham forest": "nott m forest", "notts forest": "nott m forest", "newcastle united": "newcastle",
    "toon": "newcastle", "gunners": "arsenal", "the arsenal": "arsenal", "blues": "chelsea", "reds": "liverpool",
    "hammers": "west ham", "west ham united": "west ham", "palace": "crystal palace", "brighton and hove albion": "brighton",
    "brighton hove albion": "brighton", "seagulls": "brighton", "cherries": "bournemouth", "afc bournemouth": "bournemouth",
    "bees": "brentford", "toffees": "everton", "cottagers": "fulham", "saints": "southampton", "foxes": "leicester",
    "leeds united": "leeds", "black cats": "sunderland", "clarets": "burnley", "ipswich town": "ipswich",
}


def resolve_team(data: Data, name: str) -> dict:
    teams = list(data.teams().values())
    q = norm(str(name))
    q = TEAM_ALIASES.get(q, q)
    for t in teams:
        if q in (norm(t["name"]), norm(t["short_name"])):
            return t
    choices = {t["id"]: norm(t["name"]) for t in teams}
    best = process.extractOne(q, choices, scorer=fuzz.WRatio)
    if best and best[1] >= 75:
        return data.teams()[best[2]]
    raise ToolError(f"no Premier League team matches {name!r}. Teams: {', '.join(t['name'] for t in teams)}")


def player_names(p: dict) -> list[str]:
    out = [p["web_name"], f"{p['first_name']} {p['second_name']}", p["second_name"]]
    if p.get("known_name"):
        out.append(p["known_name"])
    return [norm(x) for x in out if x]


def find_players(data: Data, name: str, limit: int = 5) -> list[tuple[dict, float]]:
    q = norm(str(name))
    players = data.players()
    scored: dict[int, float] = {}
    for pid, p in players.items():
        names = player_names(p)
        if q in names:
            s = 100.0
        else:
            s = max(max(fuzz.WRatio(q, n) for n in names), max(fuzz.token_set_ratio(q, n) for n in names) - 2)
        if s >= 70:
            scored[pid] = s
    # prefer players who actually play when names tie
    ranked = sorted(scored.items(), key=lambda kv: (kv[1], players[kv[0]]["total_points"]), reverse=True)
    return [(players[pid], score) for pid, score in ranked[:limit]]


def resolve_player(data: Data, name: str | int) -> dict:
    players = data.players()
    if isinstance(name, int) or str(name).isdigit():
        p = players.get(int(name))
        if p:
            return p
    matches = find_players(data, str(name), limit=5)
    if not matches:
        raise ToolError(f"no FPL player matches {name!r}")
    top, score = matches[0]
    if len(matches) > 1 and score < 100 and matches[1][1] >= score - 1:
        opts = "; ".join(f"{p['web_name']} ({data.teams()[p['team']]['short_name']}, id {p['id']})" for p, _ in matches[:4])
        raise ToolError(f"{name!r} is ambiguous: {opts}. Call again with the id.")
    return top


# Import tool modules so they register themselves.
from pl_agent.tools import fpl, matches, rules, stats  # noqa: E402,F401
