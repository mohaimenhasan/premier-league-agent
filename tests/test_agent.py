import json

from pl_agent import agent as agent_mod
from pl_agent.agent import Agent, compact, unsupported_numbers
from pl_agent.config import Settings
from pl_agent.providers import Reply, ToolCall


def test_compact_trims_lists_not_values():
    big = {"players": [{"name": f"p{i}", "xp": i / 10} for i in range(200)], "as_of": "now"}
    out = compact(big, 800)
    assert len(out) <= 900
    data = json.loads(out)
    assert data["as_of"] == "now" and "note" in data
    assert data["players"][0] == {"name": "p0", "xp": 0.0}


def test_compact_leaves_small_results_alone():
    assert json.loads(compact({"a": [1, 2]}, 100)) == {"a": [1, 2]}


def test_unsupported_numbers_allows_rounding_and_ignores_context_numbers():
    evidence = '{"xp_next": 5.51, "price": 15.9, "owned": "78.7%", "total_pts": 114}'
    ok = "Captain Haaland (£15.9m, 78.7% owned): 5.5 xP next, 114 pts in GW17 of 2026/27, kick-off 15:00, top 3."
    assert unsupported_numbers(ok, evidence) == []
    bad = "Haaland has 131 points and xG/90 of 0.95."
    assert unsupported_numbers(bad, evidence) == ["131", "0.95"]


class FakeProvider:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None, on_token=None, temperature=0.2):
        self.calls.append((messages, tools))
        return self.replies.pop(0)


def make_agent(provider, reviewer=None, monkeypatch=None, results=None):
    calls = []

    def fake_run(ctx, name, args):
        calls.append((name, args))
        return (results or {}).get(name, {"error": "unknown"})

    monkeypatch.setattr(agent_mod, "run_tool", fake_run)
    s = Settings(max_steps=3)
    a = Agent(s, data=object(), provider=provider, reviewer=reviewer)  # offline: system prompt falls back
    return a, calls


def test_agent_calls_tool_then_answers(monkeypatch):
    p = FakeProvider(
        [
            Reply("", [ToolCall("c1", "league_table", {})]),
            Reply("Arsenal top on 37 points."),
        ]
    )
    a, calls = make_agent(
        p, monkeypatch=monkeypatch, results={"league_table": {"table": [{"team": "Arsenal", "pts": 37}]}}
    )
    ans = a.ask("who is top of the league table?")
    assert ans.text == "Arsenal top on 37 points."
    assert calls == [("league_table", {})]
    assert ans.unsupported_numbers == []
    tool_msg = p.calls[1][0][-1]
    assert tool_msg["role"] == "tool" and "Arsenal" in tool_msg["content"]
    # router limited the tool list
    names = {t["function"]["name"] for t in p.calls[0][1]}
    assert "league_table" in names and "plan_transfers" not in names


def test_agent_flags_numbers_not_in_data(monkeypatch):
    p = FakeProvider([Reply("", [ToolCall("c1", "league_table", {})]), Reply("Arsenal have 99 points.")])
    a, _ = make_agent(p, monkeypatch=monkeypatch, results={"league_table": {"pts": 37}})
    ans = a.ask("league table")
    assert ans.unsupported_numbers == ["99"]
    assert "couldn't match 99" in ans.text


def test_reviewer_fixes_wrong_numbers(monkeypatch):
    p = FakeProvider([Reply("", [ToolCall("c1", "league_table", {})]), Reply("Arsenal have 99 points.")])
    r = FakeProvider([Reply("Arsenal have 37 points.")])
    a, _ = make_agent(p, reviewer=r, monkeypatch=monkeypatch, results={"league_table": {"pts": 37}})
    ans = a.ask("league table")
    assert ans.text == "Arsenal have 37 points."
    assert ans.reviewed_by == "fake" and ans.unsupported_numbers == []


def test_step_limit_forces_an_answer(monkeypatch):
    loop = [Reply("", [ToolCall(f"c{i}", "league_table", {"view": str(i)})]) for i in range(3)]
    p = FakeProvider([*loop, Reply("Done.")])
    a, calls = make_agent(p, monkeypatch=monkeypatch, results={"league_table": {"ok": 1}})
    ans = a.ask("table")
    assert ans.text == "Done." and len(calls) == 3
    assert p.calls[-1][1] is None  # final call without tools


def test_repeated_identical_tool_call_is_not_refetched(monkeypatch):
    p = FakeProvider(
        [
            Reply("", [ToolCall("c1", "league_table", {})]),
            Reply("", [ToolCall("c2", "league_table", {})]),
            Reply("ok"),
        ]
    )
    a, calls = make_agent(p, monkeypatch=monkeypatch, results={"league_table": {"x": 1}})
    a.ask("table")
    assert len(calls) == 1


def test_history_carries_only_final_turns(monkeypatch):
    p = FakeProvider([Reply("first"), Reply("second")])
    a, _ = make_agent(p, monkeypatch=monkeypatch)
    a.ask("hi")
    a.ask("and again?")
    msgs = p.calls[1][0]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]


def test_invented_override_arguments_are_dropped(monkeypatch):
    args = {"team_id": 1, "free_transfers": 0, "bank": 0, "horizon": 3}
    p = FakeProvider([Reply("", [ToolCall("c1", "plan_transfers", dict(args))]), Reply("ok")])
    a, calls = make_agent(p, monkeypatch=monkeypatch, results={"plan_transfers": {}})
    a.ask("plan my transfers, team id 1, next 3 gameweeks")
    assert calls[0][1] == {"team_id": 1, "horizon": 3}
    p = FakeProvider([Reply("", [ToolCall("c1", "plan_transfers", dict(args, bank=1.5))]), Reply("ok")])
    a, calls = make_agent(p, monkeypatch=monkeypatch, results={"plan_transfers": {}})
    a.ask("team 1, I have 1.5m in the bank")
    assert calls[0][1]["bank"] == 1.5 and "free_transfers" not in calls[0][1]
