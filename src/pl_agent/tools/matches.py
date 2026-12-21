"""Fixtures, results, live scores, match details, league table and team form."""

from __future__ import annotations

from datetime import datetime

from pl_agent.tools import Ctx, ToolError, resolve_team, tool

FPL_SRC = "fantasy.premierleague.com"
PL_SRC = "premierleague.com (Opta)"


def _ko(s: str | None) -> str | None:
    if not s:
        return None
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt.strftime("%a %d %b %Y %H:%M UTC")


def _fixture_row(f: dict, teams: dict, team_id: int | None = None) -> dict:
    if team_id:
        home = f["team_h"] == team_id
        opp = teams[f["team_a"] if home else f["team_h"]]["name"]
        row = {
            "gameweek": f.get("event"),
            "kickoff": _ko(f.get("kickoff_time")) or "TBC (postponed or unscheduled)",
            "match": f"{teams[team_id]['name']} vs {opp} ({'home' if home else 'away'})",
            "opponent": opp,
            "venue": "home" if home else "away",
        }
        if f.get("started"):
            gf, ga = (f.get("team_h_score"), f.get("team_a_score"))
            if not home:
                gf, ga = ga, gf
            row["score"] = f"{gf}-{ga} ({teams[team_id]['short_name']} first)"
            if gf is not None and ga is not None:
                row["result"] = "W" if gf > ga else "D" if gf == ga else "L"
            row["status"] = (
                "FT" if f.get("finished") or f.get("finished_provisional") else f"live {f.get('minutes')}'"
            )
        else:
            row["difficulty"] = f["team_h_difficulty"] if home else f["team_a_difficulty"]
        return row
    row = {
        "gameweek": f.get("event"),
        "kickoff": _ko(f.get("kickoff_time")) or "TBC (postponed or unscheduled)",
        "home": teams[f["team_h"]]["name"],
        "away": teams[f["team_a"]]["name"],
    }
    if f.get("started"):
        row["score"] = f"{f.get('team_h_score')}-{f.get('team_a_score')}"
        row["status"] = (
            "FT"
            if f.get("finished")
            else ("FT (provisional)" if f.get("finished_provisional") else f"live {f.get('minutes')}'")
        )
    else:
        row["home_difficulty"] = f["team_h_difficulty"]
        row["away_difficulty"] = f["team_a_difficulty"]
    return row


@tool(
    "fixtures",
    "Fixtures and results. Filter by team and/or gameweek; default is the next gameweek. "
    "Use upcoming=N for a team's next N matches or recent=N for its last N results.",
    "matches",
    {
        "team": {"type": "string", "description": "Team name, e.g. 'Arsenal' or 'Spurs'"},
        "gameweek": {"type": "integer", "description": "Gameweek 1-38"},
        "upcoming": {"type": "integer", "description": "Next N matches for the team"},
        "recent": {"type": "integer", "description": "Last N results for the team"},
    },
    sources=[FPL_SRC],
)
def fixtures(
    ctx: Ctx,
    team: str | None = None,
    gameweek: int | None = None,
    upcoming: int | None = None,
    recent: int | None = None,
) -> dict:
    d = ctx.data
    teams = d.teams()
    fx = d.fpl.fixtures().data
    tid = resolve_team(d, team)["id"] if team else None
    if tid:
        fx = [f for f in fx if tid in (f["team_h"], f["team_a"])]
    if gameweek:
        fx = [f for f in fx if f.get("event") == gameweek]
    elif tid and recent:
        fx = [f for f in fx if f.get("finished") or f.get("finished_provisional")]
        fx = sorted(fx, key=lambda f: f.get("kickoff_time") or "")[-recent:]
    elif tid:
        fx = [f for f in fx if not f.get("finished") and not f.get("finished_provisional")]
        fx = sorted(fx, key=lambda f: (f.get("kickoff_time") is None, f.get("kickoff_time") or ""))[
            : upcoming or 5
        ]
    else:
        cur, nxt = d.current_event(), d.next_event()
        ev = (cur if cur and not cur.get("finished") else nxt) or cur
        fx = [f for f in fx if f.get("event") == (ev["id"] if ev else None)]
        gameweek = ev["id"] if ev else None
    fx = sorted(fx, key=lambda f: (f.get("kickoff_time") is None, f.get("kickoff_time") or ""))
    out = {"gameweek": gameweek} if gameweek else {"team": teams[tid]["name"]} if tid else {}
    out["fixtures"] = [_fixture_row(f, teams, tid) for f in fx]
    out["note"] = "difficulty ratings are FPL's (1 easy - 5 hard)"
    return out


@tool(
    "live_scores",
    "Scores right now for the current gameweek: live, finished and upcoming matches.",
    "matches",
    sources=[PL_SRC],
)
def live_scores(ctx: Ctx) -> dict:
    d = ctx.data
    ev = d.current_event() or d.next_event()
    if not ev:
        raise ToolError("no current gameweek")
    data = d.pulse.matches(d.season(), matchweek=ev["id"]).data["data"]
    rows = []
    for m in sorted(data, key=lambda m: m.get("kickoff") or ""):
        h, a = m["homeTeam"], m["awayTeam"]
        period = m.get("period")
        row = {
            "home": h["name"],
            "away": a["name"],
            "kickoff_uk": f"{m.get('kickoff')} {m.get('kickoffTimezone', '')}".strip(),
            "status": {"PreMatch": "not started", "FullTime": "FT"}.get(
                period, f"{period} {m.get('clock', '')}'".strip()
            ),
        }
        if period != "PreMatch":
            row["score"] = f"{h.get('score')}-{a.get('score')}"
        rows.append(row)
    return {"gameweek": ev["id"], "matches": rows}


def _find_match(ctx: Ctx, team: str, opponent: str | None, gameweek: int | None) -> dict:
    d = ctx.data
    tid = resolve_team(d, team)["id"]
    oid = resolve_team(d, opponent)["id"] if opponent else None
    fx = [f for f in d.fpl.fixtures().data if tid in (f["team_h"], f["team_a"])]
    if oid:
        fx = [f for f in fx if oid in (f["team_h"], f["team_a"])]
    if gameweek:
        fx = [f for f in fx if f.get("event") == gameweek]
    started = [f for f in fx if f.get("started")]
    if not started:
        raise ToolError("no matching match has kicked off yet; use the fixtures tool for upcoming games")
    return sorted(started, key=lambda f: f.get("kickoff_time") or "")[-1]


@tool(
    "match_details",
    "Goals, assists, cards, substitutions and line-ups for one match that has started. "
    "Give a team, optionally the opponent or gameweek; default is that team's latest match.",
    "matches",
    {
        "team": {"type": "string"},
        "opponent": {"type": "string"},
        "gameweek": {"type": "integer"},
        "include_lineups": {"type": "boolean", "description": "Include starting XIs (longer output)"},
    },
    ["team"],
    sources=[PL_SRC, FPL_SRC],
)
def match_details(
    ctx: Ctx,
    team: str,
    opponent: str | None = None,
    gameweek: int | None = None,
    include_lineups: bool = False,
) -> dict:
    d = ctx.data
    f = _find_match(ctx, team, opponent, gameweek)
    mid = f["code"]
    m = d.pulse.match(mid).data
    ev = d.pulse.match_events(mid).data
    lu = d.pulse.match_lineups(mid).data
    names: dict[str, str] = {}
    xi: dict[str, list[str]] = {}
    for side in ("home_team", "away_team"):
        t = lu.get(side) or {}
        for p in t.get("players", []):
            names[str(p["id"])] = f"{p.get('firstName', '')} {p.get('lastName', '')}".strip()
        xi[side] = [names[str(p["id"])] for p in t.get("players", [])[:11]]
    nm = lambda pid: names.get(str(pid), f"player {pid}") if pid else None  # noqa: E731

    def side(s: dict) -> dict:
        return {
            "goals": [
                {
                    "minute": g["time"],
                    "scorer": nm(g.get("playerId")),
                    "assist": nm(g.get("assistPlayerId")),
                    "type": g.get("goalType"),
                }
                for g in s.get("goals", [])
            ],
            "cards": [
                {"minute": c["time"], "player": nm(c.get("playerId")), "card": c["type"]}
                for c in s.get("cards", [])
            ],
            "subs": [
                {"minute": x["time"], "on": nm(x.get("playerOnId")), "off": nm(x.get("playerOffId"))}
                for x in s.get("subs", [])
            ],
        }

    h, a = m["homeTeam"], m["awayTeam"]
    out = {
        "match": f"{h['name']} {h.get('score')}-{a.get('score')} {a['name']}",
        "status": m.get("period"),
        "clock": m.get("clock"),
        "gameweek": m.get("matchWeek"),
        "kickoff_uk": m.get("kickoff"),
        "venue": m.get("ground"),
        "attendance": m.get("attendance"),
        "half_time": f"{h.get('halfTimeScore')}-{a.get('halfTimeScore')}",
        h["name"]: side(ev.get("homeTeam", {})),
        a["name"]: side(ev.get("awayTeam", {})),
    }
    if include_lineups:
        out["lineups"] = {
            h["name"]: {"formation": (lu.get("home_team") or {}).get("formation"), "xi": xi.get("home_team")},
            a["name"]: {"formation": (lu.get("away_team") or {}).get("formation"), "xi": xi.get("away_team")},
        }
    return out


@tool(
    "league_table",
    "The Premier League table: position, played, W/D/L, goals, goal difference and points. "
    "view = overall (default), home or away.",
    "table",
    {"view": {"type": "string", "enum": ["overall", "home", "away"]}},
    sources=[PL_SRC],
)
def league_table(ctx: Ctx, view: str = "overall") -> dict:
    d = ctx.data
    st = d.pulse.standings(d.season()).data
    view = view if view in ("overall", "home", "away") else "overall"
    rows = []
    for e in st["tables"][0]["entries"]:
        s = e[view]
        rows.append(
            {
                "pos": s["position"],
                "team": e["team"]["name"],
                "p": s["played"],
                "w": s["won"],
                "d": s["drawn"],
                "l": s["lost"],
                "gf": s["goalsFor"],
                "ga": s["goalsAgainst"],
                "gd": s["goalsFor"] - s["goalsAgainst"],
                "pts": s["points"],
            }
        )
    rows.sort(key=lambda r: r["pos"])
    if not rows:
        raise ToolError("The Premier League hasn't published standings for this view yet.")
    out = {"season": d.season_label(), "after_matchweek": st.get("matchweek"), "view": view, "table": rows}
    if st.get("deductions"):
        out["points_deductions"] = st["deductions"]
    return out


@tool(
    "team_form",
    "A team's last N results (default 5) with W/D/L, goals and current league position.",
    "table",
    {"team": {"type": "string"}, "last": {"type": "integer"}},
    ["team"],
    sources=[FPL_SRC, PL_SRC],
)
def team_form(ctx: Ctx, team: str, last: int = 5) -> dict:
    d = ctx.data
    t = resolve_team(d, team)
    teams = d.teams()
    fx = [
        f
        for f in d.fpl.fixtures().data
        if t["id"] in (f["team_h"], f["team_a"]) and (f.get("finished") or f.get("finished_provisional"))
    ]
    fx = sorted(fx, key=lambda f: f.get("kickoff_time") or "")[-max(1, min(last, 38)) :]
    res, pts = [], 0
    for f in fx:
        home = f["team_h"] == t["id"]
        gf, ga = (f["team_h_score"], f["team_a_score"]) if home else (f["team_a_score"], f["team_h_score"])
        r = "W" if gf > ga else "D" if gf == ga else "L"
        pts += {"W": 3, "D": 1, "L": 0}[r]
        opp = teams[f["team_a"] if home else f["team_h"]]["name"]
        res.append(
            {
                "gameweek": f["event"],
                "opponent": opp,
                "venue": "H" if home else "A",
                "score": f"{gf}-{ga}",
                "result": r,
            }
        )
    pos = None
    try:
        for e in d.pulse.standings(d.season()).data["tables"][0]["entries"]:
            if int(e["team"]["id"]) == t["code"]:
                pos = e["overall"]["position"]
    except Exception:
        pass
    return {
        "team": t["name"],
        "form": "".join(r["result"] for r in res),
        "points_from_these": pts,
        "league_position": pos,
        "results": res,
    }
