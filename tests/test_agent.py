import json
from types import SimpleNamespace

import pytest

from pl_agent import agent as agent_mod
from pl_agent.agent import Agent, compact, unsupported_numbers
from pl_agent.config import Settings
from pl_agent.providers import Reply, ToolCall
from pl_agent.router import report_request


def test_compact_trims_lists_not_values():
    big = {"players": [{"name": f"p{i}", "xp": i / 10} for i in range(200)], "as_of": "now"}
    out = compact(big, 800)
    assert len(out) <= 900
    data = json.loads(out)
    assert data["as_of"] == "now" and "note" in data
    assert data["players"][0] == {"name": "p0", "xp": 0.0}


def test_compact_leaves_small_results_alone():
    assert json.loads(compact({"a": [1, 2]}, 100)) == {"a": [1, 2]}


def test_tool_output_budget_depends_on_where_the_model_runs():
    azure = "https://example.openai.azure.com/openai/v1"
    assert Settings().tool_chars == 4000  # small local model
    assert Settings(model="deepseek-v4.1-flash:cloud").tool_chars == 16000
    assert Settings(base_url=azure, model="gpt").tool_chars == 16000
    assert Settings(base_url=azure, max_tool_chars=900).tool_chars == 900


def test_unsupported_numbers_allows_rounding_and_ignores_context_numbers():
    evidence = '{"xp_next": 5.51, "price": 15.9, "owned": "78.7%", "total_pts": 114}'
    ok = "Captain Haaland (£15.9m, 78.7% owned): 5.5 xP next, 114 pts in GW17 of 2026/27, kick-off 15:00, top 3."
    assert unsupported_numbers(ok, evidence) == []
    bad = "Haaland has 131 points and xG/90 of 0.95."
    assert unsupported_numbers(bad, evidence) == ["131", "0.95"]


def test_verifies_the_whole_rank_instead_of_individual_digit_groups():
    evidence = '{"overall_rank":1863924,"points":[12,345]}'
    assert unsupported_numbers("Rank: 1,863,924.", evidence) == []
    assert unsupported_numbers("Rank: 1,863,925.", evidence) == ["1863925"]
    assert unsupported_numbers("12 and 345 points", evidence) == []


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
    ans = a.ask("How many points do Arsenal have in the league table?")
    assert ans.unsupported_numbers == ["99"]
    assert "couldn't match 99" in ans.text


def test_reviewer_fixes_wrong_numbers(monkeypatch):
    p = FakeProvider([Reply("", [ToolCall("c1", "league_table", {})]), Reply("Arsenal have 99 points.")])
    r = FakeProvider([Reply("Arsenal have 37 points.")])
    a, _ = make_agent(p, reviewer=r, monkeypatch=monkeypatch, results={"league_table": {"pts": 37}})
    ans = a.ask("How many points do Arsenal have in the league table?")
    assert ans.text == "Arsenal have 37 points."
    assert ans.reviewed_by == "fake" and ans.unsupported_numbers == []


def test_step_limit_forces_an_answer(monkeypatch):
    loop = [Reply("", [ToolCall(f"c{i}", "league_table", {"view": str(i)})]) for i in range(3)]
    p = FakeProvider([*loop, Reply("Done.")])
    a, calls = make_agent(p, monkeypatch=monkeypatch, results={"league_table": {"ok": 1}})
    ans = a.ask("Compare home and away tables")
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
    a.ask("Compare home and away tables")
    assert len(calls) == 1


def test_standings_are_rendered_in_full_without_model_or_context_trimming(monkeypatch):
    rows = [dict(pos=i, team=f"Club {i}", p=1, w=0, d=1, l=0, gf=1, ga=1, gd=0, pts=1) for i in range(1, 21)]
    table = {"table": rows, "season": "2026/27", "view": "away", "as_of": "now", "source": "Opta"}
    a, calls = make_agent(FakeProvider([]), monkeypatch=monkeypatch, results={"league_table": table})
    a.s.max_tool_chars = 150
    assert a.ask("How is my team doing?").needs_team_id
    answer = a.ask("Show me the Premier League away table", stream=True)
    assert calls == [("league_table", {"view": "away"})]
    assert all(f"| {i} | Club {i} |" in answer.text for i in range(1, 21))
    assert a.history[-1]["content"] == answer.text and answer.tools_used[0]["ok"]


def test_history_follow_up_uses_the_same_team_and_reports_data_errors(data, tmp_path):
    rows = [
        {"event": n, "points": 50, "total_points": n * 50, "overall_rank": 100000 - n} for n in range(1, 17)
    ]
    data.fpl = SimpleNamespace(entry_history=lambda team_id: SimpleNamespace(data={"current": rows}))
    agent = Agent(Settings(cache_dir=tmp_path), data=data, provider=FakeProvider([Reply("Ready")]))
    assert agent.ask("How is my team doing?").needs_team_id
    agent.ask("this is my url https://fantasy.premierleague.com/en/entry/42/event/16")
    answer = agent.ask("How did I do over the past 8 weeks?")
    assert answer.tools_used[0]["args"] == {"team_id": 42, "last": 8, "completed_only": False}
    assert "GW9-GW16: 400 points" in answer.text and "up 8 places" in answer.text
    assert "GW16 is provisional" in answer.text
    rows.clear()
    answer = agent.ask("How did I do in the last eight completed gameweeks?")
    assert not answer.tools_used[0]["ok"] and "No gameweek history" in answer.text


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


@pytest.mark.parametrize(
    "question",
    [
        "Can you review my Premier League fantasy team?",
        "Rate my team 2 free transfers, 1.5m in the bank",
        "Plan my transfers for the next 3 gameweeks",
        "Who should I captain in GW17?",
        "How many points did I score?",
        "How did I do over the past 8 weeks?",
        "Is anyone in my squad injured?",
        "When should I use my chips?",
    ],
)
def test_personal_question_asks_before_calling_model(monkeypatch, question):
    agent, calls = make_agent(FakeProvider([]), monkeypatch=monkeypatch)
    answer = agent.ask(question, stream=True)
    assert answer.needs_team_id and "Points" in answer.text and "/entry/" in answer.text
    assert not calls and not agent.history


@pytest.mark.parametrize(
    "reply",
    [
        "42",
        "My team ID is 42",
        "https://fantasy.premierleague.com/entry/42/event/17",
        "this is my url https://fantasy.premierleague.com/en/entry/42/event/16",
    ],
)
def test_id_reply_resumes_original_question_and_only_lasts_for_chat(monkeypatch, reply):
    provider = FakeProvider(
        [
            Reply("", [ToolCall("a", "plan_transfers", {"team_id": 17})]),
            Reply("Plan"),
            Reply("", [ToolCall("b", "captain_picks", {})]),
            Reply("Captain"),
        ]
    )
    agent, calls = make_agent(provider, monkeypatch=monkeypatch)
    question = "Plan my transfers for GW17"
    assert agent.ask(question).needs_team_id
    for invalid in (
        "0",
        "-2",
        "1.5",
        "bad",
        "https://example.org/entry/12/event/17",
        "https://other.fantasy.premierleague.com/en/entry/42/event/16",
    ):
        assert agent.ask(invalid).needs_team_id
    assert agent.ask(reply).text == "Plan"
    assert provider.calls[0][0][1]["content"] == question
    assert agent.ask("Who should I captain?").text == "Captain"
    assert calls == [("plan_transfers", {"team_id": 42}), ("captain_picks", {"team_id": 42})]
    agent.reset()
    assert agent.ask(question).needs_team_id


def test_saved_id_and_explicit_one_off_id(monkeypatch):
    provider = FakeProvider(
        [
            Reply("", [ToolCall("a", "fpl_team", {})]),
            Reply("Other"),
            Reply("", [ToolCall("b", "fpl_team", {"team_id": 1234567})]),
            Reply("Mine"),
        ]
    )
    agent, calls = make_agent(provider, monkeypatch=monkeypatch)
    agent.s.team_id = 77
    agent.reset()
    agent.ask("Review my team, team_id=39")
    agent.ask("Show my team")
    assert calls == [("fpl_team", {"team_id": 39}), ("fpl_team", {"team_id": 77})]


def test_skip_and_general_questions_do_not_require_a_team(monkeypatch):
    provider = FakeProvider([Reply("Captain options"), Reply("Rules"), Reply("Fixtures")])
    agent, _ = make_agent(provider, monkeypatch=monkeypatch)
    assert agent.ask("Rate my team").needs_team_id
    assert not agent.ask("skip").needs_team_id
    assert agent.ask("Best FPL captains for GW17?").text == "Captain options"
    assert agent.ask("How do I change my captain?").text == "Rules"
    assert agent.ask("Arsenal's next 3 fixtures").text == "Fixtures"


def test_transfer_and_chip_requests_are_reported_without_the_model(monkeypatch):
    def card(name, player, run):
        form = {"points": [2, 10], "total": 12, "starts": 2, "goals": 1, "assists": 0, "xgi": 0.8}
        return {"name": name, "player": player, "fixture_run": run, "risks": [], "last_5": form}

    move = {
        "out": card("Iwobi", "Iwobi (FUL MID) £5.4m", "BHA(H) 4"),
        "in": card("Rudoni", "Rudoni (COV MID) £5.1m", "CHE(H) 3"),
        "transfer": "free transfer",
        "team_gain": {"GW17-21": 6.3, "next_gw": 1.3},
        "bank_after": 0.5,
        "for": ["Takes penalties"],
        "against": [],
        "alternatives": [],
    }
    squad_row = {
        "player": "Rodon (LEE, DEF)",
        "sell_price": 4.2,
        "xp": 3.1,
        "fixtures": "AVL(A) 3, EVE(H) 3",
        "last_5_points": 1,
        "best_swap": "Ajayi £4.2m +3.0 pts",
        "flags": ["Rotation risk: 13% chance to start GW17"],
    }
    results = {
        "transfer_advice": {
            "gameweeks": "GW17-21",
            "free_transfers": 2,
            "bank": 0.2,
            "suggested_moves": [move],
            "squad": [squad_row],
            "method": "Projections.",
            "source": "FPL",
            "as_of": "now",
        },
        "chip_advice": {
            "advice": ["GW18 Bench Boost (+16.6)"],
            "note": "Projections.",
            "source": "FPL",
            "as_of": "now",
        },
    }
    agent, calls = make_agent(FakeProvider([]), monkeypatch=monkeypatch, results=results)
    agent.s.team_id = 77
    agent.reset()
    text = agent.ask("What transfers should I make this week?").text
    assert "**Iwobi → Rudoni (COV MID) £5.1m**, free transfer, £0.5m left: **+6.3 pts**" in text
    assert "| avl 3, EVE 3 | 1 | Ajayi £4.2m +3.0 | 13% to start |" in text
    assert "GW18 Bench Boost" in agent.ask("chip advice").text
    assert calls == [("transfer_advice", {"team_id": 77}), ("chip_advice", {"team_id": 77})]
    # questions that need reasoning still go to the model
    assert report_request("Plan my transfers for the next 3 gameweeks") is None
    assert report_request("Should I sell Havertz?") is None


def test_unexpected_manager_tool_never_uses_a_guessed_id(monkeypatch):
    provider = FakeProvider([Reply("", [ToolCall("a", "fpl_team", {"team_id": 1234567})])])
    agent, calls = make_agent(provider, monkeypatch=monkeypatch)
    assert agent.ask("Look up this manager").needs_team_id
    assert not calls


def test_a_screenshot_squad_answers_my_team_questions_but_not_history(monkeypatch, data):
    provider = FakeProvider(
        [Reply("", [ToolCall("a", "fpl_team", {"team_id": 1234567})]), Reply("Looks good")]
    )
    results = {"transfer_advice": {"error": "no data"}}
    agent, calls = make_agent(provider, monkeypatch=monkeypatch, results=results)
    agent.data = data
    agent.ctx.team_id = None
    agent.ctx.squad = {"picks": [{"element": 1}, {"element": 2}], "valid_for_gameweek": 17}

    assert agent.ask("Rate my team").text == "Looks good"
    system = provider.calls[0][0][0]["content"]
    assert "screenshot of their FPL squad: Saka, Haaland" in system
    assert calls[0] == ("fpl_team", {})  # the guessed id is dropped
    agent.ask("What transfers should I make this week?")
    assert calls[1] == ("transfer_advice", {})

    history = agent.ask("How did I do over the past 8 weeks?")
    assert history.needs_team_id and history.text.startswith("Your screenshot shows your squad, but not")
    agent.ask("skip")

    data._events[16]["is_next"], data._events[17]["is_next"] = False, True  # the GW17 deadline passes
    assert agent.ask("Rate my team").needs_team_id and agent.ctx.squad is None


def test_reading_a_screenshot_ends_the_wait_for_a_team_id(monkeypatch, data):
    agent, _ = make_agent(FakeProvider([]), monkeypatch=monkeypatch)
    agent.data = data
    agent.ctx.team_id = agent.ctx.squad = None
    assert agent.ask("Who should I captain?").needs_team_id
    assert agent.pending_question == "Who should I captain?"

    squad = {"picks": [{"element": 1}], "valid_for_gameweek": 17}
    monkeypatch.setattr(agent_mod.screenshot, "read", lambda provider, data, image: squad)
    assert agent.read_screenshot(b"png") is squad
    assert agent.pending_question is None and agent.ctx.squad is squad
