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

from pl_agent.account import TEAM_ID_HELP
from pl_agent.sources import Data


class ToolError(Exception):
    """Raised for user-facing problems (bad name, missing team id...)."""


@dataclass
class Ctx:
    data: Data
    team_id: int | None = None  # saved with `pl-agent connect`
    account: dict | None = None  # imported my-team snapshot (see account.py)
    squad: dict | None = None  # squad read from a screenshot (see screenshot.py), used without a team id


@dataclass
class Tool:
    name: str
    description: str
    skill: str
    params: dict[str, dict]
    required: list[str]
    fn: Callable[..., dict]
    sources: list[str] = field(default_factory=list)
    # optional overrides the model should only pass when the user actually said the value
    user_only: list[str] = field(default_factory=list)
    # numeric params where 0 is a real value (otherwise 0 means "not given")
    zero_ok: list[str] = field(default_factory=list)
    # works from a screenshot squad when there's no team id
    squad_ok: bool = False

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
            # small models fill optional numbers with 0 (max_price=0, limit=0): treat as "use the default"
            if t in ("integer", "number") and v <= 0 and k not in self.required and k not in self.zero_ok:
                continue
            clean[k] = v
        if "team_id" in self.params and "team_id" not in clean and getattr(ctx, "team_id", None):
            clean["team_id"] = ctx.team_id
        missing = [r for r in self.required if r not in clean]
        if "team_id" in missing and self.squad_ok and getattr(ctx, "squad", None):
            missing.remove("team_id")
        if missing:
            hint = ""
            if "team_id" in missing:
                hint = f". {TEAM_ID_HELP} Run `pl-agent connect --team-id <id>` to save it."
            raise ToolError(f"missing required argument(s): {', '.join(missing)}{hint}")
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


def tool(
    name: str,
    description: str,
    skill: str,
    params: dict | None = None,
    required: list[str] | None = None,
    sources: list[str] | None = None,
    user_only: list[str] | None = None,
    zero_ok: list[str] | None = None,
    squad_ok: bool = False,
):
    def deco(fn):
        REGISTRY[name] = Tool(
            name,
            description,
            skill,
            params or {},
            required or [],
            fn,
            sources or [],
            user_only or [],
            zero_ok or [],
            squad_ok,
        )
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
    # values are FPL's own (normalised) team names
    "tottenham": "spurs",
    "tottenham hotspur": "spurs",
    "thfc": "spurs",
    "man united": "man utd",
    "manchester united": "man utd",
    "united": "man utd",
    "mufc": "man utd",
    "manchester city": "man city",
    "city": "man city",
    "mcfc": "man city",
    "wolverhampton": "wolves",
    "wolverhampton wanderers": "wolves",
    "villa": "aston villa",
    "forest": "nott m forest",
    "nottingham forest": "nott m forest",
    "notts forest": "nott m forest",
    "nottm forest": "nott m forest",
    "newcastle united": "newcastle",
    "toon": "newcastle",
    "gunners": "arsenal",
    "the blues": "chelsea",
    "hammers": "west ham",
    "west ham united": "west ham",
    "palace": "crystal palace",
    "brighton and hove albion": "brighton",
    "brighton hove albion": "brighton",
    "seagulls": "brighton",
    "cherries": "bournemouth",
    "afc bournemouth": "bournemouth",
    "bees": "brentford",
    "toffees": "everton",
    "cottagers": "fulham",
    "saints": "southampton",
    "foxes": "leicester",
    "leeds united": "leeds",
    "black cats": "sunderland",
    "clarets": "burnley",
    "ipswich": "ipswich town",
    "tractor boys": "ipswich town",
    "coventry": "coventry city",
    "sky blues": "coventry city",
    "hull": "hull city",
    "tigers": "hull city",
}


def resolve_team(data: Data, name: str) -> dict:
    teams = list(data.teams().values())
    raw = norm(str(name))
    for t in teams:
        if raw in (norm(t["name"]), norm(t["short_name"])):
            return t
    q = TEAM_ALIASES.get(raw, raw)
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
    """Exact (or near-exact) name match only. Anything weaker raises with suggestions,
    so the agent never silently answers about the wrong player."""
    players = data.players()
    if isinstance(name, int) or str(name).isdigit():
        p = players.get(int(name))
        if p:
            return p
    cands = find_players(data, str(name), limit=5)
    teams = data.teams()
    opts = "; ".join(
        f"{p['web_name']} ({teams[p['team']]['short_name']}, id {p['id']})" for p, _ in cands[:4]
    )
    if not matches:
        raise ToolError(f"no current FPL player matches {name!r} (he may have left the Premier League)")
    top, score = cands[0]
    if score < 90:
        raise ToolError(
            f"no exact match for {name!r} among current FPL players. Closest: {opts}. "
            "If none is right, the player is probably not in the Premier League this season."
        )
    if len(cands) > 1 and score < 100 and cands[1][1] >= score - 1:
        raise ToolError(f"{name!r} is ambiguous: {opts}. Call again with the id.")
    return top


# Import tool modules so they register themselves.
from pl_agent.tools import fpl, matches, rules, stats  # noqa: E402,F401
