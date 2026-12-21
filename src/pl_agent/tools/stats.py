"""Season stat leaders and per-player/per-team season stats.

Opta leaderboards come from premierleague.com. Its API silently ignores sort keys
it doesn't know (returning unsorted data), so only keys verified to sort are
allowed, and every response is re-checked to be in descending order.
Expected goals/assists, bonus and similar FPL-tracked stats come from the FPL API.
"""

from __future__ import annotations

from pl_agent.sources import POSITIONS
from pl_agent.tools import Ctx, ToolError, resolve_player, resolve_team, tool

PL_SRC = "premierleague.com (Opta)"
FPL_SRC = "fantasy.premierleague.com"

# user-facing name -> (sort key, stats field). Verified to sort correctly on 2026-12-20.
OPTA_PLAYER_STATS = {
    "goals": ("goals", "goals"),
    "assists": ("goal_assists", "goalAssists"),
    "clean_sheets": ("clean_sheets", "cleanSheets"),
    "saves": ("saves_made", "savesMade"),
    "shots": ("total_shots", "totalShots"),
    "shots_on_target": ("shots_on_target_inc_goals", "shotsOnTargetIncGoals"),
    "chances_created": ("key_passes_attempt_assists", "keyPassesAttemptAssists"),
    "penalty_goals": ("penalty_goals", "penaltyGoals"),
    "headed_goals": ("headed_goals", "headedGoals"),
    "hit_woodwork": ("hit_woodwork", "hitWoodwork"),
    "yellow_cards": ("yellow_cards", "yellowCards"),
    "red_cards": ("total_red_cards", "totalRedCards"),
    "fouls": ("total_fouls_conceded", "totalFoulsConceded"),
    "offsides": ("offsides", "offsides"),
    "appearances": ("appearances", "appearances"),
    "minutes": ("time_played", "timePlayed"),
    "passes": ("total_passes", "totalPasses"),
    "touches": ("touches", "touches"),
    "tackles": ("total_tackles", "totalTackles"),
    "tackles_won": ("tackles_won", "tacklesWon"),
    "interceptions": ("interceptions", "interceptions"),
    "clearances": ("total_clearances", "totalClearances"),
    "blocks": ("blocks", "blocks"),
    "recoveries": ("recoveries", "recoveries"),
    "duels_won": ("duels_won", "duelsWon"),
    "aerial_duels_won": ("aerial_duels_won", "aerialDuelsWon"),
    "dribbles": ("successful_dribbles", "successfulDribbles"),
    "crosses": ("successful_crosses_open_play", "successfulCrossesOpenPlay"),
}

# FPL-tracked season totals
FPL_PLAYER_STATS = {
    "xg": "expected_goals",
    "xa": "expected_assists",
    "xgi": "expected_goal_involvements",
    "xg_per_90": "expected_goals_per_90",
    "xa_per_90": "expected_assists_per_90",
    "xgi_per_90": "expected_goal_involvements_per_90",
    "bonus": "bonus",
    "bps": "bps",
    "defensive_contribution": "defensive_contribution",
    "ict_index": "ict_index",
}

POSITION_MAP = {
    "goalkeeper": ("Goalkeeper", 1),
    "defender": ("Defender", 2),
    "midfielder": ("Midfielder", 3),
    "forward": ("Forward", 4),
}


@tool(
    "stat_leaders",
    "Season leaders for a stat, e.g. goals, assists, clean_sheets, saves, xg, xa, xgi, "
    "bonus, defensive_contribution, tackles, chances_created, yellow_cards. Optional position filter.",
    "stats",
    {
        "stat": {"type": "string", "enum": sorted(OPTA_PLAYER_STATS) + sorted(FPL_PLAYER_STATS)},
        "position": {"type": "string", "enum": list(POSITION_MAP)},
        "limit": {"type": "integer", "description": "How many players (default 10, max 25)"},
    },
    ["stat"],
    sources=[PL_SRC, FPL_SRC],
)
def stat_leaders(ctx: Ctx, stat: str, position: str | None = None, limit: int = 10) -> dict:
    d = ctx.data
    stat = stat.lower().strip().replace(" ", "_")
    limit = max(1, min(limit, 25))
    pos = POSITION_MAP.get((position or "").lower().rstrip("s"))
    if stat in FPL_PLAYER_STATS:
        field = FPL_PLAYER_STATS[stat]
        teams = d.teams()
        ps = [p for p in d.players().values() if not pos or p["element_type"] == pos[1]]
        if stat.endswith("_per_90"):
            ps = [p for p in ps if p["minutes"] >= 450]  # avoid tiny samples
        ps.sort(key=lambda p: float(p.get(field) or 0), reverse=True)
        rows = [
            {
                "rank": i + 1,
                "player": p["web_name"],
                "team": teams[p["team"]]["name"],
                "position": POSITIONS[p["element_type"]],
                stat: float(p.get(field) or 0),
                "minutes": p["minutes"],
            }
            for i, p in enumerate(ps[:limit])
        ]
        out = {"stat": stat, "season": d.season_label(), "leaders": rows, "source": FPL_SRC}
        if stat.endswith("_per_90"):
            out["note"] = "players with at least 450 minutes"
        return out
    if stat not in OPTA_PLAYER_STATS:
        raise ToolError(
            f"unknown stat {stat!r}. Options: {', '.join(sorted(OPTA_PLAYER_STATS) + sorted(FPL_PLAYER_STATS))}"
        )
    key, field = OPTA_PLAYER_STATS[stat]
    data = d.pulse.player_leaderboard(d.season(), key, position=pos[0] if pos else None, limit=limit).data[
        "data"
    ]
    values = [float(r["stats"].get(field) or 0) for r in data]
    if values != sorted(values, reverse=True):
        raise ToolError(f"premierleague.com returned unsorted data for {stat!r}; not trusting it")
    rows = [
        {
            "rank": i + 1,
            "player": r["playerMetadata"]["name"],
            "team": r["playerMetadata"].get("currentTeam", {}).get("name"),
            "position": r["playerMetadata"].get("position"),
            stat: int(v) if v.is_integer() else v,
            "appearances": int(r["stats"].get("appearances") or 0),
        }
        for i, (r, v) in enumerate(zip(data, values))
    ]
    return {"stat": stat, "season": d.season_label(), "leaders": rows, "source": PL_SRC}


PLAYER_STAT_FIELDS = [
    "appearances",
    "starts",
    "timePlayed",
    "goals",
    "goalAssists",
    "totalShots",
    "shotsOnTargetIncGoals",
    "keyPassesAttemptAssists",
    "penaltyGoals",
    "cleanSheets",
    "goalsConceded",
    "savesMade",
    "totalTackles",
    "interceptions",
    "totalClearances",
    "recoveries",
    "duelsWon",
    "successfulDribbles",
    "totalPasses",
    "yellowCards",
    "totalRedCards",
]


@tool(
    "player_season_stats",
    "Detailed season stats for one player (Opta: shots, chances created, tackles, passes...) "
    "plus FPL expected stats (xG, xA).",
    "stats",
    {"player": {"type": "string"}},
    ["player"],
    sources=[PL_SRC, FPL_SRC],
)
def player_season_stats(ctx: Ctx, player: str) -> dict:
    d = ctx.data
    p = resolve_player(d, player)
    out = {
        "player": f"{p['first_name']} {p['second_name']}",
        "team": d.teams()[p["team"]]["name"],
        "season": d.season_label(),
        "fpl_expected": {
            k: float(p.get(f) or 0)
            for k, f in FPL_PLAYER_STATS.items()
            if k in ("xg", "xa", "xgi", "xg_per_90", "xa_per_90", "xgi_per_90")
        },
    }
    try:
        raw = d.pulse.player_season_stats(d.season(), p["code"]).data
        stats = raw.get("stats", raw) if isinstance(raw, dict) else {}
        if isinstance(stats, list):
            stats = {s.get("name"): s.get("value") for s in stats if isinstance(s, dict)}
        out["opta"] = {k: stats[k] for k in PLAYER_STAT_FIELDS if k in stats}
    except Exception as e:
        out["opta_error"] = str(e)
    return out


TEAM_STATS = {
    "goals": "goals",
    "goals_conceded": "goalsConceded",
    "clean_sheets": "cleanSheets",
    "xg": "expectedGoals",
    "shots": "totalShots",
    "possession": "possessionPercentage",
    "passing_accuracy": "passingAccuracy",
    "tackles_won": "tacklesWon",
    "yellow_cards": "yellowCards",
    "corners_won": "cornersWon",
}


@tool(
    "team_stats",
    "Season stats for one team (goals, xG, conceded, clean sheets, shots, possession, passing accuracy...).",
    "stats",
    {"team": {"type": "string"}},
    ["team"],
    sources=[PL_SRC],
)
def team_stats(ctx: Ctx, team: str) -> dict:
    d = ctx.data
    t = resolve_team(d, team)
    data = d.pulse.team_leaderboard(d.season(), "goals", limit=20).data["data"]
    row = next((r for r in data if int(r["teamMetadata"]["id"]) == t["code"]), None)
    if not row:
        raise ToolError(f"no season stats found for {t['name']}")
    s = row["stats"]
    games = s.get("gamesPlayed") or 0
    out = {k: s.get(f) for k, f in TEAM_STATS.items()}
    out["xg_conceded_on_target"] = s.get("expectedGoalsOnTargetConceded")
    return {"team": t["name"], "season": d.season_label(), "games": int(games), "stats": out}
