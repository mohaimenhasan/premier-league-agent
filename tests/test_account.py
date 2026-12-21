import json

import pytest

from pl_agent import account
from pl_agent.tools import Ctx, Tool


def my_team(limit=2, made=1, bank=15):
    picks = [{"element": (i % 6) + 1, "position": i + 1, "selling_price": 50 + i} for i in range(15)]
    return {
        "picks": picks,
        "chips": [
            {"name": "bboost", "status_for_entry": "available", "start_event": 20, "stop_event": 38},
            {"name": "wildcard", "status_for_entry": "played", "start_event": 2, "stop_event": 19},
        ],
        "transfers": {"limit": limit, "made": made, "bank": bank, "value": 1000, "cost": 4, "status": "cost"},
    }


@pytest.mark.parametrize(
    "raw, msg",
    [("not json", "not valid JSON"), ({"foo": 1}, "no 'picks'"), ({"picks": [{"element": 1}]}, "15 picks")],
)
def test_parse_rejects_wrong_data(raw, msg):
    with pytest.raises(account.ImportErrorFPL, match=msg):
        account.parse_my_team(raw)


def test_free_transfers_and_chips():
    assert account.free_transfers(account.parse_my_team(my_team(2, 1))) == 1
    assert account.free_transfers(account.parse_my_team(my_team(1, 3))) == 0
    assert account.free_transfers(account.parse_my_team(my_team(None, 0))) is None
    assert account.chip_windows(account.parse_my_team(my_team())) == {"bboost": (20, 38)}


def test_snapshot_is_ignored_after_the_deadline(tmp_path, data):
    snap = account.save(tmp_path, 7, json.dumps(my_team()), data)
    assert snap["valid_for_gameweek"] == 17
    assert account.load(tmp_path, data)["team_id"] == 7
    stale = {**snap, "valid_for_gameweek": 16}
    account.path(tmp_path).write_text(json.dumps(stale))
    assert account.load(tmp_path, data) is None
    assert account.forget(tmp_path) and not account.forget(tmp_path)


def test_unknown_players_are_rejected(tmp_path, data):
    bad = my_team()
    bad["picks"][0]["element"] = 999
    with pytest.raises(account.ImportErrorFPL, match="999"):
        account.save(tmp_path, 7, bad, data)


def test_saved_team_id_is_used_when_not_given(data):
    seen = {}
    t = Tool(
        "t",
        "d",
        "fpl",
        {"team_id": {"type": "integer"}},
        ["team_id"],
        lambda ctx, team_id: seen.update(id=team_id) or {},
    )
    t.run(Ctx(data, team_id=42), {})
    assert seen["id"] == 42
    seen.clear()
    t.run(Ctx(data, team_id=42), {"team_id": 5})
    assert seen["id"] == 5
