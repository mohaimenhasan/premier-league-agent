"""Fantasy Premier League tools."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from pl_agent import account
from pl_agent import optimizer as opt
from pl_agent import projections as pj
from pl_agent.sources import POSITIONS, STATUS
from pl_agent.tools import Ctx, ToolError, find_players, resolve_player, resolve_team, tool

SRC = "fantasy.premierleague.com"
XP_NOTE = (
    "xp = this tool's expected points (component model: minutes, xG/xA, clean-sheet odds, bonus, defensive "
    "contributions); fpl_ep_next = FPL's own projection. Both are estimates."
)
POS_FILTER = {
    "gk": 1,
    "gkp": 1,
    "goalkeeper": 1,
    "keeper": 1,
    "def": 2,
    "defender": 2,
    "mid": 3,
    "midfielder": 3,
    "fwd": 4,
    "forward": 4,
    "striker": 4,
}


def _price(p: dict) -> float:
    return p["now_cost"] / 10


def _pos(p: dict) -> str:
    return POSITIONS[p["element_type"]]


def _dt(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def _fmt_dt(s: str | None) -> str | None:
    d = _dt(s)
    return d.strftime("%a %d %b %Y %H:%M UTC") if d else None


def _until(s: str | None) -> str | None:
    d = _dt(s)
    if not d:
        return None
    secs = (d - datetime.now(timezone.utc)).total_seconds()
    if secs < 0:
        return "passed"
    days, rem = divmod(int(secs), 86400)
    return f"{days}d {rem // 3600}h"


def _availability(p: dict) -> dict:
    out = {"status": STATUS.get(p["status"], p["status"])}
    if p.get("chance_of_playing_next_round") is not None:
        out["chance_next_gw"] = f"{p['chance_of_playing_next_round']}%"
    if p.get("news"):
        out["news"] = p["news"]
    return out


def _row(ctx: Ctx, p: dict, model: pj.Model | None = None) -> dict:
    teams = ctx.data.teams()
    r = {
        "player": p["web_name"],
        "id": p["id"],
        "team": teams[p["team"]]["short_name"],
        "pos": _pos(p),
        "price": _price(p),
        "owned": f"{p['selected_by_percent']}%",
        "form": float(p["form"]),
        "total_pts": p["total_points"],
    }
    if model:
        x = model.xp.get(p["id"], {})
        r["xp_next"] = x.get("by_event", {}).get(model.events[0]) if model.events else None
        if len(model.events) > 1:
            r[f"xp_{len(model.events)}gw"] = x.get("total")
    if p["status"] != "a":
        r["availability"] = _availability(p)
    return r


def _model(ctx: Ctx, horizon: int = 5) -> pj.Model:
    return pj.get_model(ctx.data, max(1, min(horizon, 8)))


# ---------------------------------------------------------------------------
@tool(
    "gameweek_info",
    "Current season and gameweek: deadline for the next gameweek, whether the current one is "
    "finished, price-change times, chip windows, and upcoming blank/double gameweeks.",
    "core",
    sources=[SRC],
)
def gameweek_info(ctx: Ctx) -> dict:
    d = ctx.data
    cur, nxt = d.current_event(), d.next_event()
    bs = d.bootstrap()
    out = {"season": d.season_label(), "now": datetime.now(timezone.utc).strftime("%a %d %b %Y %H:%M UTC")}
    if cur:
        out["current_gameweek"] = {
            "id": cur["id"],
            "finished": cur["finished"],
            "average_score": cur.get("average_entry_score"),
            "highest_score": cur.get("highest_score"),
        }
    if nxt:
        out["next_gameweek"] = {
            "id": nxt["id"],
            "deadline": _fmt_dt(nxt["deadline_time"]),
            "time_left": _until(nxt["deadline_time"]),
        }
    deadlines = bs.get("game_config", {}).get("settings", {}).get("price_change_deadlines") or []
    upcoming = [x for x in deadlines if _dt(x) and _dt(x) > datetime.now(timezone.utc)]
    if upcoming:
        out["next_price_change"] = _fmt_dt(upcoming[0])
    out["chip_windows"] = [
        f"{c['name']}: GW{c['start_event']}-{c['stop_event']}" for c in bs.get("chips", [])
    ]
    # blanks / doubles in the next 8 gameweeks
    if nxt:
        counts: dict[int, dict[int, int]] = {}
        for f in d.fpl.fixtures().data:
            ev = f.get("event")
            if ev and nxt["id"] <= ev < nxt["id"] + 8:
                for t in (f["team_h"], f["team_a"]):
                    counts.setdefault(ev, {}).setdefault(t, 0)
                    counts[ev][t] += 1
        teams = d.teams()
        special = []
        for ev in sorted(counts):
            dbl = [teams[t]["short_name"] for t, n in counts[ev].items() if n >= 2]
            blank = [teams[t]["short_name"] for t in teams if t not in counts[ev]]
            if dbl or blank:
                special.append({"gameweek": ev, "double": dbl, "blank": blank})
        out["blank_and_double_gameweeks"] = special or "none scheduled in the next 8 gameweeks"
        unscheduled = [f for f in d.fpl.fixtures().data if f.get("event") is None]
        if unscheduled:
            out["postponed_fixtures_without_date"] = len(unscheduled)
    return out


@tool(
    "find_player",
    "Look up players by name (fuzzy). Returns id, team, position, price and status. Use it when a "
    "name is ambiguous or misspelled.",
    "core",
    {"name": {"type": "string"}},
    ["name"],
    sources=[SRC],
)
def find_player(ctx: Ctx, name: str) -> dict:
    teams = ctx.data.teams()
    res = find_players(ctx.data, name, limit=6)
    if not res:
        raise ToolError(f"no FPL player matches {name!r}")
    return {
        "matches": [
            {
                "id": p["id"],
                "name": f"{p['first_name']} {p['second_name']}",
                "web_name": p["web_name"],
                "team": teams[p["team"]]["name"],
                "pos": _pos(p),
                "price": _price(p),
                "status": STATUS.get(p["status"]),
                "match_score": round(s),
            }
            for p, s in res
        ]
    }


@tool(
    "player_profile",
    "Everything about one FPL player: price, ownership, form, points, xG/xA, availability "
    "news, set-piece duties, projected points for upcoming fixtures and recent gameweeks.",
    "fpl",
    {"player": {"type": "string", "description": "Name or FPL id"}},
    ["player"],
    sources=[SRC],
)
def player_profile(ctx: Ctx, player: str) -> dict:
    d = ctx.data
    p = resolve_player(d, player)
    teams = d.teams()
    model = _model(ctx)
    x = model.xp.get(p["id"], {})
    out = {
        "player": f"{p['first_name']} {p['second_name']}",
        "web_name": p["web_name"],
        "id": p["id"],
        "team": teams[p["team"]]["name"],
        "position": _pos(p),
        "price": _price(p),
        "price_change_this_gw": p["cost_change_event"] / 10,
        "price_change_season": p["cost_change_start"] / 10,
        "owned_by": f"{p['selected_by_percent']}%",
        "total_points": p["total_points"],
        "points_per_game": float(p["points_per_game"]),
        "form": float(p["form"]),
        "minutes": p["minutes"],
        "starts": p.get("starts"),
        "goals": p["goals_scored"],
        "assists": p["assists"],
        "clean_sheets": p["clean_sheets"],
        "bonus": p["bonus"],
        "defensive_contribution": p.get("defensive_contribution"),
        "xg": float(p["expected_goals"]),
        "xa": float(p["expected_assists"]),
        "xgi_per_90": float(p["expected_goal_involvements_per_90"]),
        "availability": _availability(p),
        "set_pieces": {
            k: p.get(f"{k}_order")
            for k in ("penalties", "direct_freekicks", "corners_and_indirect_freekicks")
            if p.get(f"{k}_order")
        },
        "fpl_ep_next": float(p["ep_next"] or 0),
        "projection": {
            "total": x.get("total"),
            "by_gameweek": x.get("by_event"),
            "fixtures": [
                {
                    "gw": f["event"],
                    "opponent": teams[f["opponent"]]["short_name"] + (" (H)" if f["home"] else " (A)"),
                    "xp": f["xp"],
                    "p_start": f["p_start"],
                    "xmins": f["xmins"],
                    "p_clean_sheet": f["p_clean_sheet"],
                    "components": f["components"],
                }
                for f in x.get("fixtures", [])[:6]
            ],
        },
        "note": XP_NOTE,
    }
    try:
        hist = d.fpl.element_summary(p["id"]).data.get("history", [])[-5:]
        out["last_5_gameweeks"] = [
            {
                "gw": h["round"],
                "opponent": teams[h["opponent_team"]]["short_name"],
                "minutes": h["minutes"],
                "points": h["total_points"],
                "goals": h["goals_scored"],
                "assists": h["assists"],
                "bonus": h["bonus"],
                "xg": float(h.get("expected_goals") or 0),
            }
            for h in hist
        ]
    except Exception:
        pass
    return out


@tool(
    "compare_players",
    "Side-by-side comparison of 2-5 players: price, points, form, xG/xA, ownership, availability "
    "and projected points.",
    "fpl",
    {"players": {"type": "string", "description": "Comma-separated names"}},
    ["players"],
    sources=[SRC],
)
def compare_players(ctx: Ctx, players: str) -> dict:
    names = [
        n.strip() for n in str(players).replace(" vs ", ",").replace(" and ", ",").split(",") if n.strip()
    ]
    if not 2 <= len(names) <= 5:
        raise ToolError("give 2-5 players separated by commas")
    model = _model(ctx)
    rows = []
    for n in names:
        p = resolve_player(ctx.data, n)
        r = _row(ctx, p, model)
        r.update(
            {
                "ppg": float(p["points_per_game"]),
                "minutes": p["minutes"],
                "goals": p["goals_scored"],
                "assists": p["assists"],
                "xg": float(p["expected_goals"]),
                "xa": float(p["expected_assists"]),
                "xgi_per_90": float(p["expected_goal_involvements_per_90"]),
                "bonus": p["bonus"],
                "fpl_ep_next": float(p["ep_next"] or 0),
            }
        )
        rows.append(r)
    key = f"xp_{len(model.events)}gw"
    rows.sort(key=lambda r: r.get(key) or 0, reverse=True)
    return {"players": rows, "sorted_by": key, "note": XP_NOTE}


SORTS = {
    "xp": "projected points over the horizon",
    "xp_next": "projected points next gameweek",
    "value": "projected points above a 2-points-per-gameweek appearance baseline, per £m (VAPM-style: rewards "
    "players who actually return, not just cheap starters)",
    "points_per_million": "season points per £m",
    "form": "FPL form (average points over the last 30 days)",
    "total_points": "season points",
    "points_per_game": "points per game",
    "xgi_per_90": "expected goal involvements per 90 (min 450 minutes)",
    "ownership": "selected by %",
    "differential": "rank-gain potential = projected points x (1 - ownership), only players owned by under 10%",
    "transfers_in": "transfers in this gameweek",
    "price_rise": "closest to a price rise (official FPL predictor)",
    "bonus": "season bonus points",
    "defensive_contribution": "season defensive contribution",
    "cheapest": "lowest price",
}


@tool(
    "best_players",
    "Ranked FPL player list with filters. sort_by: " + ", ".join(SORTS) + ". Filter by position, "
    "team, max_price. Use for 'best midfielders under 7m', 'differentials', 'who to buy'.",
    "fpl",
    {
        "sort_by": {"type": "string", "enum": list(SORTS)},
        "position": {"type": "string", "enum": ["GKP", "DEF", "MID", "FWD"]},
        "team": {"type": "string"},
        "max_price": {"type": "number", "description": "In £m, e.g. 7.5"},
        "min_price": {"type": "number"},
        "include_unavailable": {"type": "boolean"},
        "horizon": {"type": "integer", "description": "Gameweeks to project (1-8, default 5)"},
        "limit": {"type": "integer", "description": "Default 10, max 25"},
    },
    sources=[SRC],
)
def best_players(
    ctx: Ctx,
    sort_by: str = "xp",
    position: str | None = None,
    team: str | None = None,
    max_price: float | None = None,
    min_price: float | None = None,
    include_unavailable: bool = False,
    horizon: int = 5,
    limit: int = 10,
) -> dict:
    d = ctx.data
    sort_by = sort_by if sort_by in SORTS else "xp"
    model = _model(ctx, horizon)
    ps = list(d.players().values())
    if position:
        et = POS_FILTER.get(position.lower())
        if not et:
            raise ToolError("position must be GKP, DEF, MID or FWD")
        ps = [p for p in ps if p["element_type"] == et]
    if team:
        tid = resolve_team(d, team)["id"]
        ps = [p for p in ps if p["team"] == tid]
    if max_price is not None:
        ps = [p for p in ps if _price(p) <= max_price + 1e-9]
    if min_price is not None:
        ps = [p for p in ps if _price(p) >= min_price - 1e-9]
    if not include_unavailable:
        ps = [
            p
            for p in ps
            if p["status"] not in ("u", "n")
            and (
                p.get("chance_of_playing_next_round") is None
                or p["chance_of_playing_next_round"] > 0
                or sort_by not in ("xp_next",)
            )
        ]
        ps = [
            p
            for p in ps
            if not (p["status"] in ("i", "s") and model.xp.get(p["id"], {}).get("total", 0) == 0)
        ]
    xp = lambda p: model.xp.get(p["id"], {}).get("total", 0.0)  # noqa: E731
    xpn = lambda p: (
        model.xp.get(p["id"], {}).get("by_event", {}).get(model.events[0], 0.0) if model.events else 0.0
    )  # noqa: E731
    keys = {
        "xp": xp,
        "xp_next": xpn,
        "value": lambda p: (xp(p) - 2.0 * len(model.fixtures.get(p["team"], []))) / _price(p),
        "points_per_million": lambda p: p["total_points"] / _price(p),
        "form": lambda p: float(p["form"]),
        "total_points": lambda p: p["total_points"],
        "points_per_game": lambda p: float(p["points_per_game"]),
        "xgi_per_90": lambda p: float(p["expected_goal_involvements_per_90"]),
        "ownership": lambda p: float(p["selected_by_percent"]),
        "differential": lambda p: xp(p) * (1 - float(p["selected_by_percent"]) / 100),
        "transfers_in": lambda p: p["transfers_in_event"],
        "price_rise": lambda p: float(p.get("price_change_percent") or 0),
        "bonus": lambda p: p["bonus"],
        "defensive_contribution": lambda p: p.get("defensive_contribution") or 0,
        "cheapest": lambda p: -_price(p),
    }
    if sort_by == "xgi_per_90":
        ps = [p for p in ps if p["minutes"] >= 450]
    if sort_by == "differential":
        ps = [p for p in ps if float(p["selected_by_percent"]) < 10]
    # primary key, then projected points, then season points (stable, meaningful tie-breaks)
    ps.sort(key=lambda p: (keys[sort_by](p), xp(p), p["total_points"]), reverse=True)
    limit = max(1, min(limit, 25))
    rows = []
    for p in ps[:limit]:
        r = _row(ctx, p, model)
        if sort_by == "value":
            r["value_per_m"] = round(keys["value"](p), 2)
        elif sort_by == "points_per_million":
            r["points_per_m"] = round(keys[sort_by](p), 1)
        elif sort_by == "differential":
            r["rank_gain_score"] = round(keys[sort_by](p), 2)
        elif sort_by in (
            "xgi_per_90",
            "transfers_in",
            "price_rise",
            "bonus",
            "defensive_contribution",
            "points_per_game",
        ):
            r[sort_by] = keys[sort_by](p)
        rows.append(r)
    return {
        "sorted_by": f"{sort_by} ({SORTS[sort_by]})",
        "gameweeks": model.events,
        "players": rows,
        "note": XP_NOTE,
    }


@tool(
    "injuries",
    "Injured, doubtful and suspended players with FPL news and expected return. Optional team filter.",
    "fpl",
    {"team": {"type": "string"}},
    sources=[SRC],
)
def injuries(ctx: Ctx, team: str | None = None) -> dict:
    d = ctx.data
    teams = d.teams()
    ps = [
        p
        for p in d.players().values()
        if p["status"] in ("i", "d", "s")
        or (p.get("chance_of_playing_next_round") not in (None, 100) and p["status"] != "u")
    ]
    if team:
        tid = resolve_team(d, team)["id"]
        ps = [p for p in ps if p["team"] == tid]
    ps.sort(key=lambda p: (float(p["selected_by_percent"]), p["total_points"]), reverse=True)
    rows = []
    for p in ps[:40]:
        ret = pj.return_date(p)
        rows.append(
            {
                "player": p["web_name"],
                "team": teams[p["team"]]["short_name"],
                "pos": _pos(p),
                "owned": f"{p['selected_by_percent']}%",
                **_availability(p),
                "expected_return": ret.strftime("%d %b %Y") if ret else None,
                "news_updated": _fmt_dt(p.get("news_added")),
            }
        )
    return {"count": len(ps), "players": rows, "sorted_by": "ownership"}


@tool(
    "fixture_difficulty",
    "Which teams have the easiest/hardest upcoming fixtures over N gameweeks (default 5). "
    "Uses FPL's official difficulty and this tool's team-strength model (expected goals for/against, clean-sheet odds). "
    "rank_by: attack, defence or official.",
    "fpl",
    {
        "gameweeks": {"type": "integer"},
        "rank_by": {"type": "string", "enum": ["attack", "defence", "official"]},
        "team": {"type": "string"},
    },
    sources=[SRC],
)
def fixture_difficulty(
    ctx: Ctx, gameweeks: int = 5, rank_by: str = "attack", team: str | None = None
) -> dict:
    d = ctx.data
    model = _model(ctx, gameweeks)
    teams = d.teams()
    rows = []
    for tid, t in teams.items():
        fx = sorted(model.fixtures.get(tid, []), key=lambda f: f.event)
        n = len(fx)
        rows.append(
            {
                "team": t["name"],
                "fixtures": n,
                "run": ", ".join(
                    f"GW{f.event} {teams[f.opponent]['short_name']}{'(H)' if f.home else '(A)'}" for f in fx
                ),
                "avg_official_fdr": round(sum(f.fdr for f in fx) / n, 2) if n else None,
                "expected_goals_for": round(sum(f.lam_for for f in fx), 2),
                "expected_goals_against": round(sum(f.lam_against for f in fx), 2),
                "expected_clean_sheets": round(sum(f.p_clean_sheet for f in fx), 2),
            }
        )
    if team:
        name = resolve_team(d, team)["name"]
        rows = [r for r in rows if r["team"] == name]
    key = {
        "attack": lambda r: -r["expected_goals_for"],
        "defence": lambda r: -r["expected_clean_sheets"],
        "official": lambda r: r["avg_official_fdr"] if r["avg_official_fdr"] is not None else 9,
    }.get(rank_by, lambda r: -r["expected_goals_for"])
    rows.sort(key=key)
    return {
        "gameweeks": model.events,
        "ranked_by": rank_by,
        "teams": rows,
        "note": "Totals add up doubles and drop blanks. Team strength = recency-weighted xG and goals for/against, "
        "shrunk to league average, with measured home advantage.",
    }


@tool(
    "price_changes",
    "Likely FPL price rises and falls tonight (official FPL price predictor), this gameweek's "
    "changes so far, and most transferred in/out.",
    "fpl",
    sources=[SRC],
)
def price_changes(ctx: Ctx) -> dict:
    d = ctx.data
    teams = d.teams()
    ps = list(d.players().values())

    def pred(p):
        proj = p.get("price_change_projections") or []
        tonight = next((x for x in proj if x.get("offset") == 0), {})
        return {
            "player": p["web_name"],
            "team": teams[p["team"]]["short_name"],
            "price": _price(p),
            "progress": f"{p.get('price_change_percent')}%",
            "projected_tonight": f"{tonight.get('projected_percent')}%",
            "likelihood_tonight": tonight.get("likelihood"),
            "owned": f"{p['selected_by_percent']}%",
        }

    rise = sorted(
        [p for p in ps if float(p.get("price_change_percent") or 0) > 0],
        key=lambda p: float(p["price_change_percent"]),
        reverse=True,
    )[:10]
    fall = sorted(
        [p for p in ps if float(p.get("price_change_percent") or 0) < 0],
        key=lambda p: float(p["price_change_percent"]),
    )[:10]
    changed = sorted(
        [p for p in ps if p["cost_change_event"]], key=lambda p: p["cost_change_event"], reverse=True
    )
    deadlines = d.bootstrap().get("game_config", {}).get("settings", {}).get("price_change_deadlines") or []
    nxt = next((x for x in deadlines if _dt(x) and _dt(x) > datetime.now(timezone.utc)), None)
    return {
        "next_price_update": _fmt_dt(nxt),
        "likely_risers": [pred(p) for p in rise],
        "likely_fallers": [pred(p) for p in fall],
        "changed_this_gameweek": [
            {
                "player": p["web_name"],
                "team": teams[p["team"]]["short_name"],
                "price": _price(p),
                "change": p["cost_change_event"] / 10,
            }
            for p in changed[:20]
        ],
        "most_transferred_in": [
            {"player": p["web_name"], "in": p["transfers_in_event"]}
            for p in sorted(ps, key=lambda p: p["transfers_in_event"], reverse=True)[:5]
        ],
        "most_transferred_out": [
            {"player": p["web_name"], "out": p["transfers_out_event"]}
            for p in sorted(ps, key=lambda p: p["transfers_out_event"], reverse=True)[:5]
        ],
        "note": "progress is FPL's own price-change predictor (100% = change due; likelihood -5..5, negative = fall). "
        "A projection above 100% is likely but not guaranteed.",
    }


@tool(
    "gameweek_points",
    "FPL points so far in a gameweek (default: current): top scorers, and whether bonus points "
    "have been added yet.",
    "fpl",
    {"gameweek": {"type": "integer"}, "limit": {"type": "integer"}},
    sources=[SRC],
)
def gameweek_points(ctx: Ctx, gameweek: int | None = None, limit: int = 15) -> dict:
    d = ctx.data
    ev = gameweek or (d.current_event() or {}).get("id")
    if not ev:
        raise ToolError("the season hasn't started")
    live = d.fpl.live(ev).data["elements"]
    players, teams = d.players(), d.teams()
    rows = sorted(live, key=lambda e: e["stats"]["total_points"], reverse=True)[: max(1, min(limit, 30))]
    status = d.fpl.event_status().data
    return {
        "gameweek": ev,
        "top_scorers": [
            {
                "player": players[e["id"]]["web_name"],
                "team": teams[players[e["id"]]["team"]]["short_name"],
                "points": e["stats"]["total_points"],
                "minutes": e["stats"]["minutes"],
                "goals": e["stats"]["goals_scored"],
                "assists": e["stats"]["assists"],
                "bonus": e["stats"]["bonus"],
                "bps": e["stats"]["bps"],
            }
            for e in rows
            if e["id"] in players
        ],
        "bonus_status": [
            {
                "date": s["date"],
                "bonus_added": s["bonus_added"],
                "points": {"r": "confirmed", "p": "provisional", "": "not started"}.get(
                    s["points"], s["points"]
                ),
            }
            for s in status.get("status", [])
            if s.get("event") == ev
        ],
        "league_status": status.get("leagues"),
    }


# ---- manager tools -----------------------------------------------------------


def _latest_picks(ctx: Ctx, team_id: int) -> tuple[int, dict]:
    d = ctx.data
    cur = d.current_event()
    if not cur:
        raise ToolError("no gameweek has started yet; FPL teams become visible after the first deadline")
    ev = cur["id"]
    try:
        picks = d.fpl.entry_picks(team_id, ev).data
    except Exception as e:
        raise ToolError(
            f"couldn't load picks for team {team_id} in GW{ev} ({e}). Check the team id (the number in your FPL points page URL)."
        ) from e
    if picks.get("active_chip") == "freehit" and ev > 1:
        picks = d.fpl.entry_picks(team_id, ev - 1).data  # free hit squads revert
    return ev, picks


def _selling_prices(ctx: Ctx, team_id: int, squad: list[int]) -> dict[int, int]:
    players = ctx.data.players()
    purchase: dict[int, int] = {}
    try:
        for t in sorted(ctx.data.fpl.entry_transfers(team_id).data, key=lambda t: t["time"]):
            purchase[t["element_in"]] = t["element_in_cost"]
    except Exception:
        pass
    out = {}
    for pid in squad:
        p = players[pid]
        buy = purchase.get(pid, p["now_cost"] - p["cost_change_start"])
        out[pid] = opt.selling_price(buy, p["now_cost"])
    return out


def _team_state(ctx: Ctx, team_id: int) -> dict:
    """Squad, selling prices, bank, free transfers and chips: exact from an imported my-team
    snapshot when there is one for this team, otherwise estimated from public data."""
    d = ctx.data
    acc = ctx.account
    nxt = d.next_event()
    if acc and acc.get("team_id") == team_id:
        mt = acc["my_team"]
        ft = account.free_transfers(mt)
        return {
            "squad": [p["element"] for p in mt["picks"]],
            "picks": mt["picks"],
            "selling": {p["element"]: p["selling_price"] for p in mt["picks"]},
            "bank": mt["transfers"].get("bank") or 0,
            "ft": 5 if ft is None else ft,
            "unlimited_transfers": ft is None,
            "chips": account.chip_windows(mt),
            "source": f"your imported my-team data (exact, imported {acc.get('imported_at', '')[:16].replace('T', ' ')} UTC)",
        }
    _, picks = _latest_picks(ctx, team_id)
    hist = d.fpl.entry_history(team_id).data
    squad = [pk["element"] for pk in picks["picks"]]
    return {
        "squad": squad,
        "picks": picks["picks"],
        "selling": _selling_prices(ctx, team_id, squad),
        "bank": picks.get("entry_history", {}).get("bank", 0),
        "ft": opt.free_transfers_from_history(hist, nxt["id"]) if nxt else 1,
        "unlimited_transfers": False,
        "chips": _chip_windows(ctx, hist),
        "history": hist,
        "source": "public data as of the last deadline: selling prices and free transfers are estimates and pending "
        "transfers aren't visible (run `pl-agent connect --import` for exact values)",
    }


def _chips_left(ctx: Ctx, history: dict) -> list[str]:
    used = {(c["name"], c["event"]) for c in history.get("chips", [])}
    nxt = ctx.data.next_event()
    ev = nxt["id"] if nxt else 39
    left = []
    for c in ctx.data.bootstrap().get("chips", []):
        if c["stop_event"] < ev:
            continue
        if any(name == c["name"] and c["start_event"] <= e <= c["stop_event"] for name, e in used):
            continue
        left.append(f"{c['name']} (until GW{c['stop_event']})")
    return left


def _season_average(rows: list[dict]) -> float | None:
    return round(rows[-1]["total_points"] / len(rows), 2) if rows else None


@tool(
    "fpl_history",
    "FPL manager's performance over the past N weeks: gameweek scores, transfer hits, average, "
    "best week and overall rank change. Includes the current week unless completed_only is true.",
    "fpl",
    {
        "team_id": {"type": "integer"},
        "last": {
            "type": "integer",
            "description": "Number of gameweeks, default 8",
            "minimum": 1,
            "maximum": 38,
        },
        "completed_only": {"type": "boolean"},
    },
    ["team_id"],
    sources=[SRC],
)
def fpl_history(ctx: Ctx, team_id: int, last: int = 8, completed_only: bool = False) -> dict:
    history = ctx.data.fpl.entry_history(team_id).data
    finished = {e["id"] for e in ctx.data.events() if e.get("finished")}
    rows = sorted(history["current"], key=lambda r: r["event"])
    if completed_only:
        rows = [r for r in rows if r["event"] in finished]
    if not rows:
        raise ToolError("No gameweek history available for this team in the selected period.")

    selected = rows[-max(1, min(last, 38)) :]
    previous = rows[-len(selected) - 1] if len(rows) > len(selected) else None
    start = previous.get("overall_rank") if previous else None
    end = selected[-1].get("overall_rank")
    weeks = []
    for row in selected:
        hits = row.get("event_transfers_cost") or 0
        weeks.append(
            {
                "gw": row["event"],
                "points": row["points"],
                "hits": hits,
                "net": row["points"] - hits,
                "overall_rank": row.get("overall_rank"),
            }
        )
    total = sum(w["net"] for w in weeks)
    best = max(w["net"] for w in weeks)
    provisional = [w["gw"] for w in weeks if w["gw"] not in finished]
    return {
        "team_id": team_id,
        "gameweeks": len(weeks),
        "net_points": total,
        "average_net_points": round(total / len(weeks), 2),
        "season_average": _season_average(rows),
        "best_gameweeks": [w["gw"] for w in weeks if w["net"] == best],
        "rank_before_period": start,
        "overall_rank": end,
        "places_gained": start - end if start and end else None,
        "provisional_gameweeks": provisional,
        "rank_source": "FPL gameweek history"
        + (" (may update separately from the live profile)" if provisional else ""),
        "weekly": weeks,
    }


@tool(
    "fpl_team",
    "A manager's FPL team by team id (the number in the FPL points page URL): squad, captain, "
    "points, rank, bank, team value, estimated free transfers, chips left, and projected points. "
    "For past gameweeks use fpl_history.",
    "fpl",
    {"team_id": {"type": "integer"}},
    ["team_id"],
    sources=[SRC],
)
def fpl_team(ctx: Ctx, team_id: int) -> dict:
    d = ctx.data
    entry = d.fpl.entry(team_id).data
    hist = d.fpl.entry_history(team_id).data
    ev, picks = _latest_picks(ctx, team_id)
    players = d.players()
    model = _model(ctx)
    nxt = d.next_event()
    eh = picks.get("entry_history", {})
    squad = []
    for pk in picks["picks"]:
        p = players[pk["element"]]
        r = _row(ctx, p, model)
        r["role"] = (
            "captain"
            if pk["is_captain"]
            else "vice"
            if pk["is_vice_captain"]
            else ("bench" if pk["position"] > 11 else "starter")
        )
        squad.append(r)
    return {
        "team_id": team_id,
        "manager": f"{entry.get('player_first_name', '')} {entry.get('player_last_name', '')}".strip(),
        "team_name": entry.get("name"),
        "overall_points": entry.get("summary_overall_points"),
        "season_average": _season_average(hist["current"]),
        "overall_rank": entry.get("summary_overall_rank"),
        "gameweek": ev,
        "gw_points": eh.get("points"),
        "transfer_cost_this_gw": eh.get("event_transfers_cost"),
        "bank": (eh.get("bank") or 0) / 10,
        "team_value": (eh.get("value") or 0) / 10,
        "active_chip": picks.get("active_chip"),
        **_exact_or_estimate(ctx, team_id, hist, nxt),
        "squad": squad,
        "note": XP_NOTE,
    }


def _exact_or_estimate(ctx: Ctx, team_id: int, hist: dict, nxt: dict | None) -> dict:
    acc = ctx.account
    if acc and acc.get("team_id") == team_id:
        st = _team_state(ctx, team_id)
        players, teams = ctx.data.players(), ctx.data.teams()
        return {
            "free_transfers_now": "unlimited" if st["unlimited_transfers"] else st["ft"],
            "bank_now": st["bank"] / 10,
            "selling_prices": {
                f"{players[p]['web_name']} ({teams[players[p]['team']]['short_name']})": v / 10
                for p, v in st["selling"].items()
            },
            "squad_now_including_pending_transfers": [players[p]["web_name"] for p in st["squad"]],
            "chips_left": [f"{account_chip_name(c)} (until GW{b})" for c, (a, b) in st["chips"].items()],
            "team_data": st["source"],
        }
    return {
        "free_transfers_next_gw_estimate": opt.free_transfers_from_history(hist, nxt["id"]) if nxt else None,
        "chips_left": _chips_left(ctx, hist),
        "team_data": "public data as of the last deadline (run `pl-agent connect --import` for exact selling "
        "prices, free transfers and pending transfers)",
    }


def account_chip_name(c: str) -> str:
    return {
        "bboost": "Bench Boost",
        "3xc": "Triple Captain",
        "freehit": "Free Hit",
        "wildcard": "Wildcard",
    }.get(c, c)


@tool(
    "mini_league",
    "Classic mini-league standings by league id (top 25).",
    "fpl",
    {"league_id": {"type": "integer"}},
    ["league_id"],
    sources=[SRC],
)
def mini_league(ctx: Ctx, league_id: int) -> dict:
    data = ctx.data.fpl.classic_league(league_id).data
    res = data.get("standings", {}).get("results", [])[:25]
    return {
        "league": data.get("league", {}).get("name"),
        "standings": [
            {
                "rank": r["rank"],
                "manager": r["player_name"],
                "team": r["entry_name"],
                "team_id": r["entry"],
                "gw": r["event_total"],
                "total": r["total"],
            }
            for r in res
        ],
    }


@tool(
    "captain_picks",
    "Best captain options for the next gameweek by projected points, with ownership for "
    "template-vs-differential choices. Give team_id to choose from that squad; otherwise all players.",
    "fpl",
    {"team_id": {"type": "integer"}, "limit": {"type": "integer"}},
    sources=[SRC],
)
def captain_picks(ctx: Ctx, team_id: int | None = None, limit: int = 5) -> dict:
    d = ctx.data
    model = _model(ctx, 1)
    players = d.players()
    pool = [pk["element"] for pk in _latest_picks(ctx, team_id)[1]["picks"]] if team_id else list(players)
    ev = model.events[0] if model.events else None
    ranked = sorted(pool, key=lambda pid: model.xp.get(pid, {}).get("by_event", {}).get(ev, 0), reverse=True)
    rows = []
    for pid in ranked[: max(1, min(limit, 10))]:
        r = _row(ctx, players[pid], model)
        fx = model.xp[pid]["fixtures"]
        this = [f for f in fx if f["event"] == ev]
        r["fixtures"] = ", ".join(
            f"{d.teams()[f['opponent']]['short_name']}{'(H)' if f['home'] else '(A)'}" for f in this
        )
        r["p_start"] = round(min(1.0, sum(f["p_start"] for f in this)), 2)
        xgi = sum(f["xg"] + f["xa"] for f in this)
        r["chance_of_goal_or_assist"] = f"{round(100 * (1 - math.exp(-xgi)))}%"
        if players[pid]["element_type"] in (1, 2) and this:
            r["clean_sheet_chance"] = f"{round(100 * max(f['p_clean_sheet'] for f in this))}%"
        r["fpl_ep_next"] = float(players[pid]["ep_next"] or 0)
        rows.append(r)
    return {
        "gameweek": ev,
        "ranked_by": "projected points next gameweek",
        "options": rows,
        "advice": "Captain the highest projection unless chasing rank: a low-owned pick with a similar projection "
        "gains more if it hauls, but loses more if it blanks.",
        "note": XP_NOTE,
    }


def _names(ctx: Ctx, s: str | None) -> set[int]:
    if not s:
        return set()
    return {resolve_player(ctx.data, n.strip())["id"] for n in str(s).split(",") if n.strip()}


@tool(
    "plan_transfers",
    "Optimise an FPL team's transfers, starting XI, bench and captain over the next few "
    "gameweeks (mixed-integer solver). Needs team_id, or wildcard=true without team_id to build the best "
    "£100m squad from scratch. Compares the plan with making no transfers.",
    "fpl",
    {
        "team_id": {"type": "integer"},
        "horizon": {"type": "integer", "description": "Gameweeks to plan (1-8, default 5)"},
        "max_transfers_per_gw": {"type": "integer", "description": "Default 2"},
        "free_transfers": {
            "type": "integer",
            "description": "Only if the user states it; otherwise omit (estimated)",
        },
        "bank": {
            "type": "number",
            "description": "Only if the user states it, £m; otherwise omit (read from FPL)",
        },
        "wildcard": {"type": "boolean", "description": "Plan as if playing a wildcard now"},
        "keep": {"type": "string", "description": "Comma-separated players to keep"},
        "avoid": {"type": "string", "description": "Comma-separated players to avoid"},
    },
    sources=[SRC],
    user_only=["free_transfers", "bank"],
    zero_ok=["max_transfers_per_gw", "bank"],
)
def plan_transfers(
    ctx: Ctx,
    team_id: int | None = None,
    horizon: int = 5,
    max_transfers_per_gw: int = 2,
    free_transfers: int | None = None,
    bank: float | None = None,
    wildcard: bool = False,
    keep: str | None = None,
    avoid: str | None = None,
) -> dict:
    d = ctx.data
    horizon = max(1, min(horizon, 8))
    model = _model(ctx, horizon)
    if not model.events:
        raise ToolError("no upcoming gameweeks to plan")
    players, teams = d.players(), d.teams()
    xp = {pid: x["by_event"] for pid, x in model.xp.items()}
    squad: list[int] = []
    selling: dict[int, int] = {}
    bank_t = 1000
    ft = 1
    if team_id:
        st = _team_state(ctx, team_id)
        squad, selling, bank_t, ft = st["squad"], st["selling"], st["bank"], st["ft"]
        wildcard = wildcard or st["unlimited_transfers"]
    elif not wildcard:
        raise ToolError(
            f"Give team_id, or set wildcard=true to build a squad from scratch. {account.TEAM_ID_HELP}"
        )
    if bank is not None:
        bank_t = round(bank * 10)
    if free_transfers is not None:
        ft = max(1, min(5, free_transfers))  # FPL always gives at least 1 for the next gameweek
    o = opt.Options(
        horizon_events=model.events,
        free_transfers=ft,
        bank=bank_t,
        max_transfers_per_gw=max_transfers_per_gw,
        wildcard_now=wildcard or not squad,
        lock=_names(ctx, keep),
        ban=_names(ctx, avoid),
    )
    plan = opt.optimise(players, xp, squad, selling, o)
    if not plan.gameweeks:
        raise ToolError(f"solver could not find a plan ({plan.status})")
    nm = lambda pid: (
        f"{players[pid]['web_name']} ({teams[players[pid]['team']]['short_name']}, {_pos(players[pid])})"
    )  # noqa: E731
    out_gws = []
    for g in plan.gameweeks:
        out_gws.append(
            {
                "gameweek": g.event,
                "transfers_out": [
                    f"{nm(p)} sell £{selling.get(p, players[p]['now_cost']) / 10:.1f}m" for p in g.sell
                ],
                "transfers_in": [
                    f"{nm(p)} £{_price(players[p]):.1f}m, xp {xp[p].get(g.event, 0):.1f}" for p in g.buy
                ],
                "free_transfers_available": g.free_transfers_before,
                "hits": g.hits,
                "point_cost": -4 * g.hits,
                "captain": nm(g.captain),
                "vice": nm(g.vice),
                "starting_xi": [nm(p) for p in g.xi],
                "bench_in_order": [nm(p) for p in g.bench],
                "projected_points": g.xp_xi,
                "bank_after": g.bank_after / 10,
            }
        )
    result = {
        "gameweeks": out_gws,
        "solver_status": plan.status,
        "free_transfers_used_for_plan": ft,
        "bank_start": bank_t / 10,
        "team_data": st["source"] if team_id else "wildcard from £100m",
        "assumptions": "Prices fixed at today's; projections are estimates; future weeks are discounted by 10% "
        "per week; 1.5 points of value per unused free transfer at the end; -4 per extra transfer.",
    }
    if squad and not wildcard:
        roll = opt.optimise(
            players,
            xp,
            squad,
            selling,
            opt.Options(horizon_events=model.events, free_transfers=ft, bank=bank_t, max_transfers_per_gw=0),
        )
        if roll.gameweeks:
            base = sum(g.xp_xi for g in roll.gameweeks)
            new = sum(g.xp_xi - 4 * g.hits for g in plan.gameweeks)
            result["vs_no_transfers"] = {
                "no_transfer_projection": round(base, 2),
                "plan_projection_after_hits": round(new, 2),
                "gain": round(new - base, 2),
            }
    return result


CHIP_NAMES = {"bboost": "Bench Boost", "3xc": "Triple Captain", "freehit": "Free Hit", "wildcard": "Wildcard"}
# Rough community benchmarks for a "good" chip week (points gained vs not playing it).
CHIP_BENCHMARK = {"bboost": 15.0, "3xc": 11.0, "freehit": 12.0, "wildcard": 15.0}


def _chip_windows(ctx: Ctx, history: dict | None) -> dict[str, tuple[int, int]]:
    """Chips still playable: name -> (first GW, last GW) of the current window not yet used."""
    used = {(c["name"], c["event"]) for c in (history or {}).get("chips", [])}
    nxt = ctx.data.next_event()
    ev = nxt["id"] if nxt else 39
    out: dict[str, tuple[int, int]] = {}
    for c in sorted(ctx.data.bootstrap().get("chips", []), key=lambda c: c["start_event"]):
        if c["stop_event"] < ev or c["name"] in out:
            continue
        if any(n == c["name"] and c["start_event"] <= e <= c["stop_event"] for n, e in used):
            continue
        out[c["name"]] = (max(ev, c["start_event"]), c["stop_event"])
    return out


@tool(
    "chip_advice",
    "When to play FPL chips (Bench Boost, Triple Captain, Free Hit, Wildcard) over the next gameweeks: "
    "projected points each chip would add per gameweek for a team, blank/double gameweeks, and the best week. "
    "Give team_id for a specific team; without it, shows league-wide doubles/blanks and the best Triple Captain options.",
    "fpl",
    {
        "team_id": {"type": "integer"},
        "horizon": {"type": "integer", "description": "Gameweeks to look at (1-8, default 6)"},
    },
    sources=[SRC],
)
def chip_advice(ctx: Ctx, team_id: int | None = None, horizon: int = 6) -> dict:
    d = ctx.data
    horizon = max(1, min(horizon, 8))
    model = _model(ctx, horizon)
    if not model.events:
        raise ToolError("no upcoming gameweeks")
    players, teams = d.players(), d.teams()
    pos = {pid: p["element_type"] for pid, p in players.items()}
    xp = {pid: x["by_event"] for pid, x in model.xp.items()}
    fixtures_per_team = {ev: {t: 0 for t in teams} for ev in model.events}
    for t, fxs in model.fixtures.items():
        for f in fxs:
            fixtures_per_team[f.event][t] += 1

    def nm(pid: int) -> str:
        return f"{players[pid]['web_name']} ({teams[players[pid]['team']]['short_name']})"

    weeks = []
    for ev in model.events:
        counts = fixtures_per_team[ev]
        weeks.append(
            {
                "gameweek": ev,
                "teams_with_double": sorted(teams[t]["short_name"] for t, n in counts.items() if n >= 2),
                "teams_with_blank": sorted(teams[t]["short_name"] for t, n in counts.items() if n == 0),
            }
        )
    if not team_id:
        for w in weeks:
            ev = w["gameweek"]
            best = sorted(players, key=lambda pid: -xp.get(pid, {}).get(ev, 0.0))[:3]
            w["best_triple_captain"] = [f"{nm(pid)} {xp[pid][ev]:.1f} xp" for pid in best]
        return {
            "gameweeks": weeks,
            "note": "Give team_id to see how many points each chip would add for that team. Usual wisdom: Bench Boost "
            "and Triple Captain in double gameweeks, Free Hit in blank gameweeks, Wildcard before a fixture swing "
            "or to set up for doubles. These are projections, not certainties.",
        }

    st = _team_state(ctx, team_id)
    windows = st["chips"]
    squad, selling, bank = st["squad"], st["selling"], st["bank"]
    budget = bank + sum(selling.values())
    gains: dict[str, dict[int, float]] = {c: {} for c in CHIP_NAMES}
    for w in weeks:
        ev = w["gameweek"]
        pts = {pid: xp.get(pid, {}).get(ev, 0.0) for pid in squad}
        xi, bench, cap, total = opt.best_xi(squad, pos, pts)
        w["your_players_with_double"] = [
            nm(p) for p in squad if fixtures_per_team[ev][players[p]["team"]] >= 2
        ]
        w["your_players_with_blank"] = [
            nm(p) for p in squad if fixtures_per_team[ev][players[p]["team"]] == 0
        ]
        w["projected_points_no_chip"] = total
        w["bench_boost_gain"] = gains["bboost"][ev] = round(sum(pts[p] for p in bench), 2)
        w["triple_captain_gain"] = gains["3xc"][ev] = round(pts[cap], 2)
        w["triple_captain_pick"] = nm(cap)
        if "freehit" in windows:
            fh = opt.optimise(
                players,
                xp,
                [],
                {},
                opt.Options(
                    horizon_events=[ev],
                    bank=budget,
                    wildcard_now=True,
                    max_transfers_per_gw=15,
                    time_limit=20,
                ),
            )
            if fh.gameweeks:
                w["free_hit_gain"] = gains["freehit"][ev] = round(fh.gameweeks[0].xp_xi - total, 2)
    if "wildcard" in windows:
        base = opt.optimise(
            players,
            xp,
            squad,
            selling,
            opt.Options(
                horizon_events=model.events,
                free_transfers=st["ft"],
                bank=bank,
                time_limit=30,
            ),
        )
        wc = opt.optimise(
            players,
            xp,
            squad,
            selling,
            opt.Options(horizon_events=model.events, bank=bank, wildcard_now=True, time_limit=30),
        )
        if base.gameweeks and wc.gameweeks:

            def score(plan: opt.Plan) -> float:
                return sum(g.xp_xi - 4 * g.hits for g in plan.gameweeks)

            gains["wildcard"][model.events[0]] = round(score(wc) - score(base), 2)

    advice = []
    for chip, (first, last) in windows.items():
        in_window = {ev: g for ev, g in gains[chip].items() if first <= ev <= last}
        label = CHIP_NAMES.get(chip, chip)
        if not in_window:
            advice.append(
                f"{label}: available GW{first}-{last}; no gameweek in that window is inside the projection horizon yet."
            )
            continue
        ev, g = max(in_window.items(), key=lambda kv: kv[1])
        expires_soon = last <= model.events[-1]
        if chip == "wildcard":
            verdict = "worth playing now" if g >= CHIP_BENCHMARK[chip] else "hold"
            advice.append(
                f"{label}: a wildcard now projects +{g:.1f} pts over GW{model.events[0]}-{model.events[-1]} vs "
                f"normal transfers -> {verdict} (benchmark ~{CHIP_BENCHMARK[chip]:.0f})."
            )
            continue
        if g >= CHIP_BENCHMARK[chip]:
            verdict = f"best in GW{ev} (+{g:.1f} pts), a good week"
        elif expires_soon:
            verdict = f"best in GW{ev} (+{g:.1f} pts); below the usual ~{CHIP_BENCHMARK[chip]:.0f} but the chip expires after GW{last}, so use it"
        else:
            verdict = f"best so far GW{ev} (+{g:.1f} pts), below the usual ~{CHIP_BENCHMARK[chip]:.0f}: consider holding for a double/blank gameweek"
        advice.append(f"{label}: {verdict}.")
    return {
        "chips_available": {CHIP_NAMES.get(c, c): f"GW{a}-{b}" for c, (a, b) in windows.items()},
        "team_data": st["source"],
        "advice": advice,
        "gameweeks": weeks,
        "note": "Gains are projected points vs not using the chip that week, with the current squad (Free Hit: best "
        "squad within your selling value). Planned transfers would change them. Projections, not certainties.",
    }
