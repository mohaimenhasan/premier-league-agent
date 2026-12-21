import io
import json

from pl_agent.checker import Checker, diff, report_markdown
from pl_agent.mcp_server import handle, serve
from pl_agent.tools import REGISTRY, Ctx


def entry(tid, name, pos, w, d, lost, gf, ga, pts=None):
    half = lambda x: x // 2  # noqa: E731
    o = {
        "position": pos,
        "played": w + d + lost,
        "won": w,
        "drawn": d,
        "lost": lost,
        "goalsFor": gf,
        "goalsAgainst": ga,
        "points": 3 * w + d if pts is None else pts,
    }
    h = {k: half(v) if k != "position" else pos for k, v in o.items()}
    a = {k: (v - h[k]) if k != "position" else pos for k, v in o.items()}
    return {"team": {"id": str(tid), "name": name}, "overall": o, "home": h, "away": a}


def standings(rows):
    return {"tables": [{"entries": rows}], "deductions": [], "live": False}


def good_table():
    rows = []
    for i in range(20):
        w = 20 - i
        rows.append(entry(i + 1, f"T{i}", i + 1, w, 0, 0, w * 2, 0))
    # balance goals: give all goals against to the last team
    rows[-1]["overall"]["goalsAgainst"] = sum(r["overall"]["goalsFor"] for r in rows)
    rows[-1]["home"]["goalsAgainst"] = rows[-1]["overall"]["goalsAgainst"] // 2
    rows[-1]["away"]["goalsAgainst"] = rows[-1]["overall"]["goalsAgainst"] - rows[-1]["home"]["goalsAgainst"]
    return rows


def run_table_check(rows):
    c = Checker(data=None)
    c._st = standings(rows)
    ok, detail = c.table_invariants()[:2]
    return ok, detail


def test_table_invariants_pass_on_consistent_table():
    ok, detail = run_table_check(good_table())
    assert ok, detail


def test_table_invariants_catch_wrong_points():
    rows = good_table()
    rows[3]["overall"]["points"] += 1
    ok, detail = run_table_check(rows)
    assert not ok and "points != 3W+D" in detail


def test_diff_reports_prices_injuries_moves_and_results():
    old = {
        "players": {"1": {"name": "Saka", "team": "ARS", "price": 9.5, "status": "a", "news": ""}},
        "fixtures": {
            "10": {"gw": 17, "kickoff": "2026-12-26T15:00:00Z", "home": "ARS", "away": "CHE", "score": None}
        },
        "table": [{"team": "Arsenal", "pos": 1}],
    }
    new = {
        "players": {
            "1": {"name": "Saka", "team": "ARS", "price": 9.4, "status": "i", "news": "Thigh injury"},
            "2": {"name": "New", "team": "CHE", "price": 4.5, "status": "a", "news": ""},
        },
        "fixtures": {
            "10": {"gw": 17, "kickoff": "2026-12-27T15:00:00Z", "home": "ARS", "away": "CHE", "score": "2-1"}
        },
        "table": [{"team": "Arsenal", "pos": 2}],
    }
    ch = diff(old, new)
    assert ch["price_changes"] == ["Saka (ARS) down £9.5m -> £9.4m"]
    assert "Thigh injury" in ch["injury_news"][0]
    assert ch["new_players"] and ch["fixture_moves"] and ch["new_results"] == ["ARS v CHE 2-1"]
    assert ch["table_moves"] == ["Arsenal: 1 -> 2"]
    md = report_markdown([], ch, "2026-12-20")
    assert "Price changes (1)" in md and "Changes since 2026-12-20" in md


def mcp_roundtrip(*msgs):
    out = io.StringIO()
    serve(ctx=None, stdin=io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n"), stdout=out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_mcp_initialize_and_list_tools():
    replies = mcp_roundtrip(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "nope"},
    )
    assert [r["id"] for r in replies] == [1, 2, 3]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert {t["name"] for t in replies[1]["result"]["tools"]} == set(REGISTRY)
    assert replies[2]["error"]["code"] == -32601


def test_mcp_unknown_tool_is_an_error():
    (r,) = mcp_roundtrip(
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "x", "arguments": {}}}
    )
    assert r["error"]["code"] == -32602


def test_mcp_prompts_for_missing_id_but_accepts_a_saved_team(data):
    request = {"id": 1, "method": "tools/call", "params": {"name": "fpl_team", "arguments": {}}}
    error = handle(Ctx(data), request)["result"]
    assert error["isError"] and "/entry/" in error["content"][0]["text"]
    tools = handle(Ctx(data, team_id=42), {"id": 2, "method": "tools/list"})["result"]["tools"]
    squad = next(t for t in tools if t["name"] == "fpl_team")
    assert "team_id" not in squad["inputSchema"]["required"]
