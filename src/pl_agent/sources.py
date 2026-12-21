"""Clients for the two keyless live sources.

FPL:       https://fantasy.premierleague.com/api/
Pulselive: https://sdp-prem-prod.premier-league-prod.pulselive.com/api/  (powers premierleague.com, Opta data)

ID links (verified 2026-12-20):
  FPL team.code     == Pulselive team id
  FPL player.code   == Pulselive player id
  FPL fixture.code  == Pulselive matchId
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pl_agent.http import Fetched, HttpCache

FPL = "https://fantasy.premierleague.com/api"
PULSE = "https://sdp-prem-prod.premier-league-prod.pulselive.com/api"
PL_COMPETITION = 8

# Cache TTLs (seconds). Short enough to stay accurate, long enough to be polite.
TTL_BOOTSTRAP = 300  # FPL itself caches bootstrap for 300s
TTL_LIVE = 60
TTL_FIXTURES = 300
TTL_ENTRY = 300
TTL_STATIC = 6 * 3600
TTL_STANDINGS = 120

POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
STATUS = {
    "a": "available",
    "d": "doubtful",
    "i": "injured",
    "s": "suspended",
    "u": "unavailable",
    "n": "not in squad",
}


class FplClient:
    def __init__(self, http: HttpCache):
        self.http = http

    def _get(self, path: str, ttl: float) -> Fetched:
        return self.http.get(f"{FPL}/{path}", ttl)

    def bootstrap(self) -> Fetched:
        return self._get("bootstrap-static/", TTL_BOOTSTRAP)

    def fixtures(self, event: int | None = None) -> Fetched:
        return self._get(f"fixtures/?event={event}" if event else "fixtures/", TTL_FIXTURES)

    def live(self, event: int) -> Fetched:
        return self._get(f"event/{event}/live/", TTL_LIVE)

    def element_summary(self, element_id: int) -> Fetched:
        return self._get(f"element-summary/{element_id}/", TTL_BOOTSTRAP)

    def entry(self, team_id: int) -> Fetched:
        return self._get(f"entry/{team_id}/", TTL_ENTRY)

    def entry_history(self, team_id: int) -> Fetched:
        return self._get(f"entry/{team_id}/history/", TTL_ENTRY)

    def entry_picks(self, team_id: int, event: int) -> Fetched:
        return self._get(f"entry/{team_id}/event/{event}/picks/", TTL_ENTRY)

    def entry_transfers(self, team_id: int) -> Fetched:
        return self._get(f"entry/{team_id}/transfers/", TTL_ENTRY)

    def classic_league(self, league_id: int, page: int = 1) -> Fetched:
        return self._get(f"leagues-classic/{league_id}/standings/?page_standings={page}", TTL_ENTRY)

    def event_status(self) -> Fetched:
        return self._get("event-status/", TTL_LIVE)


class PulseClient:
    def __init__(self, http: HttpCache):
        self.http = http

    def _get(self, path: str, ttl: float) -> Fetched:
        return self.http.get(f"{PULSE}/{path}", ttl)

    def standings(self, season: int) -> Fetched:
        return self._get(f"v5/competitions/{PL_COMPETITION}/seasons/{season}/standings", TTL_STANDINGS)

    def matches(
        self, season: int, matchweek: int | None = None, team: int | None = None, limit: int = 100
    ) -> Fetched:
        q = f"v2/matches?competition={PL_COMPETITION}&season={season}&_limit={limit}"
        if matchweek:
            q += f"&matchweek={matchweek}"
        if team:
            q += f"&team={team}"
        return self._get(q, TTL_LIVE)

    def all_matches(self, season: int, ttl: float = TTL_FIXTURES) -> list[dict]:
        """Every match of a season (follows the cursor pagination)."""
        base = f"v2/matches?competition={PL_COMPETITION}&season={season}&_limit=100"
        out, cursor = [], None
        for _ in range(10):
            page = self._get(base + (f"&_next={cursor}" if cursor else ""), ttl).data
            out.extend(page.get("data", []))
            cursor = (page.get("pagination") or {}).get("_next")
            if not cursor:
                break
        return out

    def match(self, match_id: int | str) -> Fetched:
        return self._get(f"v2/matches/{match_id}", TTL_LIVE)

    def match_events(self, match_id: int | str) -> Fetched:
        return self._get(f"v1/matches/{match_id}/events", TTL_LIVE)

    def match_lineups(self, match_id: int | str) -> Fetched:
        return self._get(f"v3/matches/{match_id}/lineups", TTL_LIVE)

    def match_stats(self, match_id: int | str) -> Fetched:
        return self._get(f"v3/matches/{match_id}/stats", TTL_LIVE)

    def player_leaderboard(
        self, season: int, sort: str, position: str | None = None, limit: int = 10
    ) -> Fetched:
        q = f"v3/competitions/{PL_COMPETITION}/seasons/{season}/players/stats/leaderboard?_sort={sort}:desc&_limit={limit}"
        if position:
            q += f"&position={position}"
        return self._get(q, TTL_STANDINGS)

    def team_leaderboard(self, season: int, sort: str, limit: int = 20) -> Fetched:
        return self._get(
            f"v2/competitions/{PL_COMPETITION}/teams/stats/leaderboard?season={season}&_sort={sort}:desc&_limit={limit}",
            TTL_STANDINGS,
        )

    def player_season_stats(self, season: int, player_id: int | str) -> Fetched:
        return self._get(
            f"v1/competitions/{PL_COMPETITION}/seasons/{season}/players/{player_id}/stats", TTL_STANDINGS
        )

    def player(self, player_id: int | str) -> Fetched:
        return self._get(f"v1/players/{player_id}", TTL_STATIC)


class Data:
    """One place for tools to get live data plus small, derived lookups."""

    def __init__(self, http: HttpCache):
        self.http = http
        self.fpl = FplClient(http)
        self.pulse = PulseClient(http)

    # ---- FPL derived views -------------------------------------------------
    def bootstrap(self) -> dict[str, Any]:
        return self.fpl.bootstrap().data

    def bootstrap_meta(self) -> Fetched:
        return self.fpl.bootstrap()

    def teams(self) -> dict[int, dict]:
        return {t["id"]: t for t in self.bootstrap()["teams"]}

    def players(self) -> dict[int, dict]:
        return {p["id"]: p for p in self.bootstrap()["elements"]}

    def events(self) -> list[dict]:
        return self.bootstrap()["events"]

    def current_event(self) -> dict | None:
        return next((e for e in self.events() if e.get("is_current")), None)

    def next_event(self) -> dict | None:
        return next((e for e in self.events() if e.get("is_next")), None)

    def season(self) -> int:
        """Season id as Pulselive uses it: the starting year (2026 = 2026/27)."""
        first = self.events()[0]["deadline_time"]
        dt = datetime.fromisoformat(first.replace("Z", "+00:00"))
        return dt.year if dt.month >= 7 else dt.year - 1

    def season_label(self) -> str:
        s = self.season()
        return f"{s}/{str(s + 1)[-2:]}"

    def team_by_code(self) -> dict[int, dict]:
        return {t["code"]: t for t in self.bootstrap()["teams"]}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)
