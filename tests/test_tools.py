import pytest

from pl_agent.router import route
from pl_agent.tools import REGISTRY, ToolError, resolve_player, resolve_team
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
