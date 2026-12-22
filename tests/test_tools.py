from types import SimpleNamespace

import pytest

from pl_agent.router import route
from pl_agent.tools import REGISTRY, Ctx, ToolError, resolve_player, resolve_team, run_tool
from pl_agent.tools.rules import _tokens


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Spurs", "Spurs"),
        ("tottenham", "Spurs"),
        ("Man United", "Man Utd"),
        ("man city", "Man City"),
        ("Nottingham Forest", "Nott'm Forest"),
        ("forest", "Nott'm Forest"),
        ("ARS", "Arsenal"),
        ("arsenl", "Arsenal"),
    ],
)
def test_resolve_team(data, name, expected):
    assert resolve_team(data, name)["name"] == expected


def test_resolve_team_rejects_teams_not_in_league(data):
    with pytest.raises(ToolError, match="Teams:"):
        resolve_team(data, "Wolves")


def test_resolve_player_exact_and_full_names(data):
    assert resolve_player(data, "saka")["id"] == 1
    assert resolve_player(data, "Erling Haaland")["id"] == 2
    assert resolve_player(data, "2")["id"] == 2


def test_resolve_player_never_guesses_a_different_player(data):
    # Salah isn't in this league: must not silently become Salia or Saliba
    with pytest.raises(ToolError) as e:
        resolve_player(data, "Salah")
    assert "Salia" in str(e.value) and "not in the Premier League" in str(e.value)


def test_router_picks_relevant_skills():
    assert route("who should I captain?")[:2] == ["core", "fpl"]
    assert "table" in route("show me the league table")
    assert "stats" in route("who has the most assists this season")
    assert "matches" in route("what was the score in the Arsenal game")
    assert "rules" in route("how do autosubs work")
    assert route("hello") == ["core", "fpl", "matches", "table"]
    # follow-ups inherit the previous topic
    assert "table" in route("and Chelsea?", "show me the league table")


def test_rules_tokens_expand_fpl_slang():
    assert "automatic" in _tokens("how do autosubs work")
    assert "bench" in _tokens("when to play bb")
    assert _tokens("transfers") == _tokens("transfer")


def test_fpl_history_uses_net_scores_and_pre_period_rank(data):
    rows = [
        {"event": 14, "points": 41, "total_points": 41, "overall_rank": 100},
        {"event": 15, "points": 51, "total_points": 88, "overall_rank": 105, "event_transfers_cost": 4},
        {"event": 16, "points": 49, "total_points": 137, "overall_rank": 80},
    ]
    data.fpl = SimpleNamespace(entry_history=lambda team_id: SimpleNamespace(data={"current": rows}))
    ctx = Ctx(data, team_id=42)
    result = run_tool(ctx, "fpl_history", {"last": 2})
    assert result["team_id"] == 42 and result["gameweeks"] == 2
    assert result["net_points"] == 96 and result["average_net_points"] == 48
    assert result["best_gameweeks"] == [16] and result["provisional_gameweeks"] == [16]
    assert result["weekly"][0]["net"] == 47 and result["places_gained"] == 20
    finished = run_tool(ctx, "fpl_history", {"completed_only": True})
    assert [w["gw"] for w in finished["weekly"]] == [14, 15]
    assert finished["net_points"] == 88 and finished["places_gained"] is None
    rows.clear()
    assert "No gameweek history" in run_tool(ctx, "fpl_history", {})["error"]


def test_fpl_history_credits_the_vice_captain_and_scores_each_transfer(data, monkeypatch):
    from pl_agent.tools import fpl

    rows = [
        {"event": 14, "points": 60, "total_points": 60, "overall_rank": 100},
        {"event": 15, "points": 50, "total_points": 110, "overall_rank": 90},
    ]
    picks = {
        14: [{"element": 2, "is_captain": True, "multiplier": 3}, {"element": 1, "is_vice_captain": True}],
        15: [{"element": 2, "is_captain": True, "multiplier": 2}, {"element": 1, "is_vice_captain": True}],
    }
    data.fpl = SimpleNamespace(
        entry_history=lambda team_id: SimpleNamespace(
            data={"current": rows, "chips": [{"event": 14, "name": "3xc"}]}
        ),
        entry_picks=lambda team_id, ev: SimpleNamespace(data={"picks": picks[ev]}),
        entry_transfers=lambda team_id: SimpleNamespace(
            data=[{"event": 15, "element_in": 6, "element_out": 5}]
        ),
    )
    played = lambda pts: {"minutes": 90, "total_points": pts}  # noqa: E731
    stats = {
        14: {2: played(10), 1: played(3)},
        15: {2: {"minutes": 0, "total_points": 0}, 1: played(7), 6: played(9), 5: played(2)},
    }
    monkeypatch.setattr(fpl, "_model", lambda ctx: SimpleNamespace(history=stats))
    result = run_tool(Ctx(data, team_id=42), "fpl_history", {})
    assert [w["captain"] for w in result["weekly"]] == ["Haaland TC", "Saka (vice)"]
    assert [w["captain_points"] for w in result["weekly"]] == [30, 14] and result["captain_points"] == 44
    assert result["transfers"] == [
        {"gw": 15, "out": "B.Fernandes", "in": "Son", "points_since": {"out": 2, "in": 9}, "gain": 7}
    ]


def test_every_tool_has_a_valid_schema():
    for t in REGISTRY.values():
        s = t.schema()["function"]
        assert s["name"] and len(s["description"]) > 20
        assert set(t.required) <= set(t.params)
        for spec in t.params.values():
            assert spec.get("type") in ("string", "integer", "number", "boolean")


def test_zero_for_optional_numbers_means_default():
    from pl_agent.tools import Tool

    seen = {}
    t = Tool(
        "t",
        "test tool for argument cleaning",
        "core",
        {"max_price": {"type": "number"}, "limit": {"type": "integer"}, "n": {"type": "integer"}},
        [],
        lambda ctx, **kw: seen.update(kw) or {},
        zero_ok=["n"],
    )
    t.run(None, {"max_price": 0, "limit": "0", "n": 0, "unknown": 1})
    assert seen == {"n": 0}


def test_squad_tools_work_from_a_screenshot_without_a_team_id(data):
    from dataclasses import replace

    from pl_agent.tools import fpl

    picks = [
        {"element": pid, "position": i, "selling_price": 90 if pid == 1 else None}
        for i, pid in enumerate([1, 2, 3], 1)
    ]
    ctx = Ctx(
        data, squad={"picks": picks, "bank": None, "free_transfers": None, "read_at": "2026-12-22T03:00:00"}
    )
    st = fpl._team_state(ctx, None)
    assert st["squad"] == [1, 2, 3] and st["selling"] == {1: 90, 2: 150, 3: 60}
    assert (st["bank"], st["ft"], st["unlimited_transfers"]) == (0, 1, False)
    assert st["source"].startswith("the user's screenshot of their squad (read 2026-12-22 03:00 UTC)")
    assert "assumed £0.0m in the bank and 1 free transfer" in st["source"]
    assert "selling prices are estimates" in st["source"]

    def echo(ctx, **kw):
        return {"args": kw}

    assert replace(REGISTRY["transfer_advice"], fn=echo).run(ctx, {})["args"] == {}
    with pytest.raises(ToolError, match="team_id"):
        replace(REGISTRY["fpl_history"], fn=echo).run(ctx, {})  # history needs the real team
    with pytest.raises(ToolError, match="team_id"):
        replace(REGISTRY["transfer_advice"], fn=echo).run(Ctx(data), {})  # and without a screenshot
    with pytest.raises(ToolError, match="team id"):
        fpl._team_state(Ctx(data), None)
