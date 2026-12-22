import math
from datetime import datetime, timezone

import pytest

from pl_agent import projections as pj


def test_expected_floor_div_matches_brute_force():
    lam = 2.7
    brute = sum((k // 3) * math.exp(-lam) * lam**k / math.factorial(k) for k in range(60))
    assert pj.expected_floor_div(lam, 3) == pytest.approx(brute, rel=1e-6)
    assert pj.expected_floor_div(0, 2) == 0


def test_return_date_parses_fpl_news_and_rolls_year():
    p = {"news": "Hamstring injury - Expected back 03 Jan", "news_added": "2026-12-20T10:00:00Z"}
    assert pj.return_date(p) == datetime(2027, 1, 3, tzinfo=timezone.utc)
    p = {"news": "Suspended until 30 Dec", "news_added": "2026-12-20T10:00:00Z"}
    assert pj.return_date(p) == datetime(2026, 12, 30, tzinfo=timezone.utc)
    assert pj.return_date({"news": "Knock - 75% chance of playing"}) is None


def test_availability_uses_return_date_then_flags():
    p = {
        "status": "i",
        "news": "Thigh injury - Expected back 27 Dec",
        "news_added": "2026-12-01T00:00:00Z",
        "chance_of_playing_next_round": 0,
    }
    before = datetime(2026, 12, 26, 15, tzinfo=timezone.utc)
    after = datetime(2026, 12, 30, 15, tzinfo=timezone.utc)
    assert pj.availability_at(p, before, 0) == 0.0
    assert pj.availability_at(p, after, 1) == 0.85
    assert pj.availability_at({"status": "u"}, after, 3) == 0.0
    assert pj.availability_at({"status": "d", "chance_of_playing_next_round": 75}, None, 0) == 0.75
    # doubtful players recover over time
    assert pj.availability_at({"status": "d", "chance_of_playing_next_round": 50}, None, 2) > 0.75


def rows(minutes, starts=None):
    starts = starts or [1 if m >= 60 else 0 for m in minutes]
    return [(i, 1, {"minutes": m, "starts": s}) for i, (m, s) in enumerate(zip(minutes, starts))]


def test_absence_mask_drops_injury_spells_but_not_benchings():
    # 3 zero-minute games then back as a starter: an injury spell, dropped
    mask = pj._absence_mask(rows([90, 0, 0, 0, 90]), "a")
    assert mask == [False, True, True, True, False]
    # a single benching is real rotation risk: kept
    assert pj._absence_mask(rows([90, 0, 90]), "a") == [False, False, False]
    # currently injured: trailing zeros dropped
    assert pj._absence_mask(rows([90, 90, 0, 0]), "i") == [False, False, True, True]
    # fit but not playing lately: trailing zeros kept (dropped from the team)
    assert pj._absence_mask(rows([90, 90, 0, 0]), "a") == [False, False, False, False]


def test_model_is_built_once_per_horizon_when_chats_ask_at_the_same_time(monkeypatch):
    import threading
    import time
    from types import SimpleNamespace

    builds = []

    def slow_build(data, horizon):
        builds.append(horizon)
        time.sleep(0.05)
        return SimpleNamespace(horizon=horizon)

    monkeypatch.setattr(pj, "build", slow_build)
    monkeypatch.setattr(pj, "_CACHE", {})
    fetched = datetime(2026, 12, 21, tzinfo=timezone.utc)
    data = SimpleNamespace(bootstrap_meta=lambda: SimpleNamespace(fetched_at=fetched))
    results = []
    threads = [
        threading.Thread(target=lambda h=h: results.append(pj.get_model(data, h))) for h in [5] * 6 + [3] * 2
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(builds) == [3, 5] and len(results) == 8
    assert len({id(m) for m in results if m.horizon == 5}) == 1
    assert pj.get_model(data, 3).horizon == 3 and len(builds) == 2
