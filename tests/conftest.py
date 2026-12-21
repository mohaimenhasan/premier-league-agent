"""Shared fakes: a tiny in-memory league so tests run offline and fast."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

TEAMS = [
    {"id": 1, "code": 3, "name": "Arsenal", "short_name": "ARS", "strength": 5},
    {"id": 2, "code": 43, "name": "Man City", "short_name": "MCI", "strength": 5},
    {"id": 3, "code": 6, "name": "Spurs", "short_name": "TOT", "strength": 4},
    {"id": 4, "code": 1, "name": "Man Utd", "short_name": "MUN", "strength": 4},
    {"id": 5, "code": 17, "name": "Nott'm Forest", "short_name": "NFO", "strength": 3},
]


def player(pid, name, team, pos, cost, **kw):
    base = {
        "id": pid,
        "code": 1000 + pid,
        "web_name": name,
        "first_name": name,
        "second_name": name,
        "team": team,
        "element_type": pos,
        "now_cost": cost,
        "status": "a",
        "news": "",
        "news_added": None,
        "chance_of_playing_next_round": None,
        "selected_by_percent": "10.0",
        "total_points": 50,
        "event_points": 2,
        "minutes": 900,
        "form": "4.0",
        "expected_goals": "1.0",
        "expected_assists": "1.0",
        "defensive_contribution": 10,
        "cost_change_event": 0,
        "cost_change_start": 0,
        "points_per_game": "4.0",
        "ep_next": "4.0",
        "starts": 10,
    }
    base.update(kw)
    return base


PLAYERS = [
    player(1, "Saka", 1, 3, 95, first_name="Bukayo", second_name="Saka"),
    player(2, "Haaland", 2, 4, 150, first_name="Erling", second_name="Haaland"),
    player(3, "Saliba", 1, 2, 60, first_name="William", second_name="Saliba"),
    player(4, "Salia", 5, 4, 45, first_name="Vakhtang", second_name="Salia"),
    player(5, "B.Fernandes", 4, 3, 117, first_name="Bruno", second_name="Borges Fernandes"),
    player(6, "Son", 3, 3, 90, first_name="Heung-min", second_name="Son"),
]


class FakeData:
    def __init__(self, teams=TEAMS, players=PLAYERS):
        self._teams = {t["id"]: t for t in teams}
        self._players = {p["id"]: p for p in players}
        start = datetime(2026, 8, 21, 18, tzinfo=timezone.utc)
        self._events = [
            {
                "id": i,
                "deadline_time": (start + timedelta(days=7 * (i - 1))).isoformat().replace("+00:00", "Z"),
                "finished": i < 16,
                "is_current": i == 16,
                "is_next": i == 17,
                "data_checked": i < 16,
            }
            for i in range(1, 39)
        ]

    def teams(self):
        return self._teams

    def players(self):
        return self._players

    def events(self):
        return self._events

    def current_event(self):
        return next(e for e in self._events if e["is_current"])

    def next_event(self):
        return next(e for e in self._events if e["is_next"])

    def season(self):
        return 2026

    def season_label(self):
        return "2026/27"

    def bootstrap(self):
        return {
            "teams": list(self._teams.values()),
            "elements": list(self._players.values()),
            "events": self._events,
        }


@pytest.fixture
def data():
    return FakeData()
