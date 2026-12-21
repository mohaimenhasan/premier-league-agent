"""Data-accuracy checker.

Run daily (see .github/workflows/daily-check.yml) and on demand with
``pl-agent check``. It catches the ways live football data goes wrong:

* source broke or changed shape  -> schema contract checks
* internally inconsistent data   -> invariants (20 teams, 38 GWs, 380 fixtures, table arithmetic...)
* two official sources disagree  -> FPL vs premierleague.com scores, team ids and the league table
* silent API behaviour changes   -> every stat sort key we rely on must still return sorted data
* our own model/optimizer drift  -> projections and a wildcard solve must stay within sane bounds
* data changed since yesterday   -> snapshot + diff report (prices, injuries, kick-off times, scores, table)

Each check is an error (data we serve would be wrong) or a warning (worth a look).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pl_agent.sources import Data

ERROR, WARN = "error", "warn"

PLAYER_KEYS = {
    "id",
    "code",
    "web_name",
    "first_name",
    "second_name",
    "team",
    "element_type",
    "now_cost",
    "status",
    "news",
    "chance_of_playing_next_round",
    "selected_by_percent",
    "total_points",
    "event_points",
    "minutes",
    "form",
    "expected_goals",
    "expected_assists",
    "defensive_contribution",
    "cost_change_event",
    "cost_change_start",
    "news_added",
    "points_per_game",
    "ep_next",
    "starts",
}
TEAM_KEYS = {"id", "code", "name", "short_name", "strength"}
EVENT_KEYS = {"id", "deadline_time", "finished", "is_current", "is_next", "data_checked"}
FIXTURE_KEYS = {
    "id",
    "code",
    "event",
    "team_h",
    "team_a",
    "team_h_score",
    "team_a_score",
    "finished",
    "finished_provisional",
    "kickoff_time",
    "started",
    "team_h_difficulty",
    "team_a_difficulty",
}
LIVE_KEYS = {
    "minutes",
    "starts",
    "expected_goals",
    "expected_assists",
    "total_points",
    "bps",
    "saves",
    "defensive_contribution",
    "goals_scored",
    "assists",
}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    severity: str = ERROR
    seconds: float = 0.0


class Checker:
    def __init__(self, data: Data, quick: bool = False):
        self.d = data
        self.quick = quick
        self.results: list[Check] = []

    # -- plumbing ---------------------------------------------------------------
    def _run(self, name: str, fn: Callable[[], tuple[bool, str] | tuple[bool, str, str]]) -> None:
        t = time.monotonic()
        try:
            out = fn()
            ok, detail = out[0], out[1]
            sev = out[2] if len(out) > 2 else ERROR
        except Exception as e:  # a crashing check is a failing check
            ok, detail, sev = False, f"{type(e).__name__}: {e}", ERROR
        self.results.append(Check(name, ok, detail, sev, round(time.monotonic() - t, 2)))

    def run(self) -> list[Check]:
        checks: list[tuple[str, Callable]] = [
            ("fpl.schema", self.fpl_schema),
            ("fpl.teams", self.fpl_teams),
            ("fpl.events", self.fpl_events),
            ("fpl.players", self.fpl_players),
            ("fpl.fixtures", self.fpl_fixtures),
            ("fpl.live_points", self.fpl_live_points),
            ("pulse.team_ids", self.pulse_team_ids),
            ("pulse.table_invariants", self.table_invariants),
            ("cross.scores", self.cross_scores),
            ("cross.kickoffs", self.cross_kickoffs),
            ("cross.table", self.cross_table),
            ("freshness", self.freshness),
            ("model.projections", self.model_projections),
        ]
        if not self.quick:
            checks += [
                ("pulse.sort_keys", self.pulse_sort_keys),
                ("model.backtest", self.model_backtest),
                ("optimizer.wildcard", self.optimizer_wildcard),
                ("tools.smoke", self.tools_smoke),
            ]
        for name, fn in checks:
            self._run(name, fn)
        return self.results

    # -- cached source views ----------------------------------------------------
    _fx = _pm = _st = None

    def fixtures(self) -> list[dict]:
        if self._fx is None:
            self._fx = self.d.fpl.fixtures().data
        return self._fx

    def pulse_matches(self) -> list[dict]:
        if self._pm is None:
            self._pm = self.d.pulse.all_matches(self.d.season())
        return self._pm

    def standings(self) -> dict:
        if self._st is None:
            self._st = self.d.pulse.standings(self.d.season()).data
        return self._st

    # -- FPL ----------------------------------------------------------------------
    def fpl_schema(self):
        b = self.d.bootstrap()
        problems = []
        for key in ("events", "teams", "elements", "element_types", "game_config"):
            if key not in b:
                problems.append(f"bootstrap missing {key}")
        for label, rows, need in (
            ("player", b.get("elements", []), PLAYER_KEYS),
            ("team", b.get("teams", []), TEAM_KEYS),
            ("event", b.get("events", []), EVENT_KEYS),
            ("fixture", self.fixtures(), FIXTURE_KEYS),
        ):
            if not rows:
                problems.append(f"no {label} rows")
                continue
            missing = need - set(rows[0])
            if missing:
                problems.append(f"{label} missing {sorted(missing)}")
        scoring = (b.get("game_config") or {}).get("scoring") or {}
        for k in ("goals_scored", "assists", "clean_sheets", "saves", "defensive_contribution"):
            if k not in scoring:
                problems.append(f"game_config.scoring missing {k}")
        return (
            not problems,
            "; ".join(problems) or "bootstrap, fixtures and scoring have every field we use",
        )

    def fpl_teams(self):
        teams = self.d.bootstrap()["teams"]
        ids, codes = [t["id"] for t in teams], [t["code"] for t in teams]
        ok = len(teams) == 20 and len(set(ids)) == 20 and len(set(codes)) == 20
        return ok, f"{len(teams)} teams, {len(set(ids))} unique ids, {len(set(codes))} unique codes"

    def fpl_events(self):
        ev = self.d.events()
        cur = [e["id"] for e in ev if e.get("is_current")]
        nxt = [e["id"] for e in ev if e.get("is_next")]
        dl = [e["deadline_time"] for e in ev]
        problems = []
        if len(ev) != 38:
            problems.append(f"{len(ev)} gameweeks (expected 38)")
        if len(cur) > 1 or len(nxt) > 1:
            problems.append(f"current={cur} next={nxt}")
        if cur and nxt and nxt[0] != cur[0] + 1:
            problems.append(f"next GW {nxt[0]} doesn't follow current {cur[0]}")
        if dl != sorted(dl):
            problems.append("deadlines not in order")
        return not problems, "; ".join(
            problems
        ) or f"38 gameweeks, current {cur[:1]}, next {nxt[:1]}, deadlines ordered"

    def fpl_players(self):
        ps = self.d.bootstrap()["elements"]
        team_ids = set(self.d.teams())
        problems = []
        if len({p["id"] for p in ps}) != len(ps):
            problems.append("duplicate player ids")
        bad_price = [p["web_name"] for p in ps if not 30 <= p["now_cost"] <= 200]
        bad_team = [p["web_name"] for p in ps if p["team"] not in team_ids]
        bad_pos = [p["web_name"] for p in ps if p["element_type"] not in (1, 2, 3, 4)]
        bad_status = [p["web_name"] for p in ps if p["status"] not in "adinsu"]
        bad_chance = [
            p["web_name"] for p in ps if p["chance_of_playing_next_round"] not in (None, 0, 25, 50, 75, 100)
        ]
        for label, rows in (
            ("price out of range", bad_price),
            ("unknown team", bad_team),
            ("bad position", bad_pos),
            ("unknown status", bad_status),
            ("odd chance_of_playing", bad_chance),
        ):
            if rows:
                problems.append(f"{label}: {rows[:5]}")
        per_team = Counter(p["team"] for p in ps)
        thin = [t for t in team_ids if per_team.get(t, 0) < 18]
        if thin:
            problems.append(f"teams with <18 players: {thin}")
        return not problems, "; ".join(problems) or f"{len(ps)} players, all ids/prices/teams/statuses valid"

    def fpl_fixtures(self):
        fx = self.fixtures()
        problems = []
        if len(fx) != 380:
            problems.append(f"{len(fx)} fixtures (expected 380)")
        home, away = Counter(f["team_h"] for f in fx), Counter(f["team_a"] for f in fx)
        odd = [t for t in self.d.teams() if home[t] != 19 or away[t] != 19]
        if odd:
            problems.append(f"teams without 19 home/19 away: {odd}")
        pairs = Counter((f["team_h"], f["team_a"]) for f in fx)
        dup = [k for k, n in pairs.items() if n > 1]
        if dup:
            problems.append(f"duplicate pairings: {dup[:3]}")
        no_score = [
            f["id"] for f in fx if f["finished"] and (f["team_h_score"] is None or f["team_a_score"] is None)
        ]
        if no_score:
            problems.append(f"finished without score: {no_score[:5]}")
        if len({f["code"] for f in fx}) != len(fx):
            problems.append("duplicate fixture codes")
        done = sum(1 for f in fx if f["finished"])
        return not problems, "; ".join(problems) or f"380 fixtures, 19H/19A each, {done} finished with scores"

    def fpl_live_points(self):
        """Bootstrap event_points must equal the live endpoint's total_points for the current GW."""
        cur = self.d.current_event()
        if not cur:
            return True, "no current gameweek (pre-season)", WARN
        live = self.d.fpl.live(cur["id"]).data["elements"]
        missing = LIVE_KEYS - set(live[0]["stats"]) if live else LIVE_KEYS
        if missing:
            return False, f"live stats missing {sorted(missing)}"
        lp = {e["id"]: e["stats"]["total_points"] for e in live}
        diff = [
            p["web_name"]
            for p in self.d.bootstrap()["elements"]
            if p["id"] in lp and p["event_points"] != lp[p["id"]]
        ]
        if diff:
            # bootstrap is cached up to 5 min by FPL during live games, so a few differences can be timing
            return (
                len(diff) <= 5,
                f"{len(diff)} players' GW{cur['id']} points differ between bootstrap and live: {diff[:5]}",
                WARN,
            )
        return True, f"GW{cur['id']} points agree for {len(lp)} players"

    # -- Pulselive / cross-source ----------------------------------------------------
    def pulse_team_ids(self):
        pulse_ids = {int(e["team"]["id"]) for e in self.standings()["tables"][0]["entries"]}
        fpl_codes = {t["code"] for t in self.d.bootstrap()["teams"]}
        ok = pulse_ids == fpl_codes
        detail = (
            "FPL team codes == premierleague.com team ids"
            if ok
            else (
                f"only in FPL: {sorted(fpl_codes - pulse_ids)}, only on PL site: {sorted(pulse_ids - fpl_codes)}"
            )
        )
        return ok, detail

    def table_invariants(self):
        st = self.standings()
        rows = st["tables"][0]["entries"]
        ded = defaultdict(int)
        for d in st.get("deductions") or []:
            tid = (d.get("team") or {}).get("id") or d.get("teamId")
            ded[str(tid)] += int(d.get("points") or d.get("deduction") or 0)
        problems = []
        if len(rows) != 20:
            problems.append(f"{len(rows)} rows")
        pos = sorted(r["overall"]["position"] for r in rows)
        if pos != list(range(1, 21)):
            problems.append(f"positions {pos}")
        for r in rows:
            o, name = r["overall"], r["team"]["name"]
            if o["played"] != o["won"] + o["drawn"] + o["lost"]:
                problems.append(f"{name}: played != W+D+L")
            if o["points"] != 3 * o["won"] + o["drawn"] - abs(ded[r["team"]["id"]]):
                problems.append(f"{name}: points != 3W+D-deductions")
            for k in ("played", "won", "drawn", "lost", "goalsFor", "goalsAgainst", "points"):
                if r["home"][k] + r["away"][k] != o[k]:
                    problems.append(f"{name}: home+away {k} != overall")
                    break
        if sum(r["overall"]["goalsFor"] for r in rows) != sum(r["overall"]["goalsAgainst"] for r in rows):
            problems.append("total goals for != total goals against")
        ordered = sorted(rows, key=lambda r: r["overall"]["position"])
        pts = [r["overall"]["points"] for r in ordered]
        if pts != sorted(pts, reverse=True):
            problems.append("table not ordered by points")
        return not problems, "; ".join(
            problems[:6]
        ) or "20 rows; W/D/L, points, home+away and goal totals add up"

    def _pairs(self):
        by_code = {int(m["matchId"]): m for m in self.pulse_matches()}
        return [(f, by_code.get(f["code"])) for f in self.fixtures()]

    def cross_scores(self):
        teams = self.d.teams()
        compared, problems, missing = 0, [], 0
        for f, m in self._pairs():
            if not (f["finished"] or f["finished_provisional"]):
                continue
            if m is None:
                missing += 1
                continue
            if m.get("period") != "FullTime":
                continue
            compared += 1
            ph, pa = int(m["homeTeam"]["id"]), int(m["awayTeam"]["id"])
            if (teams[f["team_h"]]["code"], teams[f["team_a"]]["code"]) != (ph, pa):
                problems.append(f"fixture {f['id']}: teams differ")
            elif (f["team_h_score"], f["team_a_score"]) != (
                m["homeTeam"].get("score"),
                m["awayTeam"].get("score"),
            ):
                problems.append(
                    f"{teams[f['team_h']]['short_name']} v {teams[f['team_a']]['short_name']}: "
                    f"FPL {f['team_h_score']}-{f['team_a_score']} vs PL {m['homeTeam'].get('score')}-{m['awayTeam'].get('score')}"
                )
        if missing:
            problems.append(f"{missing} finished FPL fixtures not found on premierleague.com")
        return not problems, "; ".join(
            problems[:6]
        ) or f"{compared} finished matches: identical teams and scores in both sources"

    def cross_kickoffs(self):
        """Postponed/moved games: FPL and the PL site should agree on kick-off (PL times are UK local)."""
        offsets = {"GMT": 0, "UTC": 0, "BST": 1}
        diffs, compared = [], 0
        for f, m in self._pairs():
            if m is None or not f.get("kickoff_time") or not m.get("kickoff"):
                continue
            off = offsets.get(m.get("kickoffTimezone", "GMT"))
            if off is None:
                continue
            a = datetime.fromisoformat(f["kickoff_time"].replace("Z", "+00:00"))
            b = datetime.strptime(m["kickoff"], "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone(timedelta(hours=off))
            )
            compared += 1
            if abs((a - b).total_seconds()) > 60:
                diffs.append(
                    f"fixture {f['id']} (GW{f['event']}): FPL {a:%d %b %H:%M}Z vs PL {b.astimezone(timezone.utc):%d %b %H:%M}Z"
                )
        if diffs:
            return False, f"{len(diffs)} kick-off differences: " + "; ".join(diffs[:4]), WARN
        return True, f"{compared} kick-off times agree"

    def cross_table(self):
        """Rebuild the table from FPL results and compare with the official standings."""
        teams = self.d.teams()
        tab = {t["code"]: Counter() for t in teams.values()}
        for f in self.fixtures():
            if not (f["finished"] or f["finished_provisional"]) or f["team_h_score"] is None:
                continue
            h, a = teams[f["team_h"]]["code"], teams[f["team_a"]]["code"]
            hs, as_ = f["team_h_score"], f["team_a_score"]
            for side, gf, ga in ((h, hs, as_), (a, as_, hs)):
                tab[side].update(
                    played=1,
                    gf=gf,
                    ga=ga,
                    won=gf > ga,
                    drawn=gf == ga,
                    lost=gf < ga,
                    points=3 if gf > ga else 1 if gf == ga else 0,
                )
        st = self.standings()
        problems = []
        for r in st["tables"][0]["entries"]:
            o, mine = r["overall"], tab.get(int(r["team"]["id"]), Counter())
            theirs = {
                "played": o["played"],
                "won": o["won"],
                "drawn": o["drawn"],
                "lost": o["lost"],
                "gf": o["goalsFor"],
                "ga": o["goalsAgainst"],
            }
            bad = {k: (mine[k], v) for k, v in theirs.items() if mine[k] != v}
            if bad:
                problems.append(
                    f"{r['team']['name']}: "
                    + ", ".join(f"{k} FPL {x} vs PL {y}" for k, (x, y) in bad.items())
                )
        if problems and st.get("live"):
            return False, "table is live; " + "; ".join(problems[:4]), WARN
        return not problems, "; ".join(
            problems[:4]
        ) or "table rebuilt from FPL results matches premierleague.com exactly"

    def freshness(self):
        meta = self.d.bootstrap_meta()
        age = meta.age_seconds
        ok = age < 3600
        return (
            ok,
            f"FPL bootstrap is {age / 60:.0f} min old"
            + ("" if ok else " (source unreachable? serving stale cache)"),
            WARN,
        )

    def pulse_sort_keys(self):
        from pl_agent.tools.stats import OPTA_PLAYER_STATS

        season, broken = self.d.season(), []
        for stat, (key, field) in OPTA_PLAYER_STATS.items():
            rows = self.d.pulse.player_leaderboard(season, key, limit=10).data.get("data", [])
            vals = [float(r["stats"].get(field) or 0) for r in rows]
            if not rows or vals != sorted(vals, reverse=True) or not any(vals):
                broken.append(stat)
        return not broken, (
            f"sort keys no longer sorting: {broken}"
            if broken
            else f"all {len(OPTA_PLAYER_STATS)} stat leaderboards return sorted data"
        )

    # -- our own model ------------------------------------------------------------------
    def model_projections(self):
        from pl_agent.projections import get_model

        m = get_model(self.d, 5)
        problems = []
        if not 1.0 <= m.mu <= 2.2:
            problems.append(f"league goal rate mu={m.mu:.2f}")
        if not 1.0 <= m.home_adv <= 1.6:
            problems.append(f"home advantage {m.home_adv:.2f}")
        vals = [x for v in m.xp.values() for x in v.get("by_event", {}).values()]
        if any(math.isnan(x) or x < 0 or x > 25 for x in vals):
            problems.append("projection outside 0..25 or NaN")
        players = self.d.players()
        top = sorted(m.xp.items(), key=lambda kv: kv[1].get("total", 0), reverse=True)[:3]
        top_s = ", ".join(f"{players[pid]['web_name']} {v['total']:.1f}" for pid, v in top)
        regulars = [p for p in players.values() if p["minutes"] > 900 and p["status"] == "a"]
        zero = [p["web_name"] for p in regulars if m.xp.get(p["id"], {}).get("total", 0) <= 0]
        if len(zero) > len(regulars) * 0.1:
            problems.append(f"{len(zero)} fit regulars projected 0 (e.g. {zero[:3]})")
        return not problems, "; ".join(
            problems
        ) or f"mu={m.mu:.2f}, home x{m.home_adv:.2f}; top 5-GW xP: {top_s}"

    def model_backtest(self):
        from pl_agent.backtest import backtest

        rs = backtest(self.d, 3)
        if not rs:
            return True, "not enough finished gameweeks to backtest yet", WARN
        m = sum(r.corr_model for r in rs) / len(rs)
        f = sum(r.corr_form for r in rs) / len(rs)
        tm = sum(r.top20_model for r in rs) / len(rs)
        tf = sum(r.top20_form for r in rs) / len(rs)
        gws = ", ".join(str(r.gameweek) for r in rs)
        detail = (
            f"GW {gws}: correlation with actual points {m:.2f} (form baseline {f:.2f}); "
            f"top-20 picks averaged {tm:.1f} pts (form {tf:.1f})"
        )
        return m >= f or tm >= tf, detail, WARN

    def optimizer_wildcard(self):
        from pl_agent.tools import Ctx, run_tool

        r = run_tool(Ctx(self.d), "plan_transfers", {"wildcard": True, "horizon": 2})
        if "error" in r:
            return False, r["error"]
        g = r["gameweeks"][0]
        squad = g["starting_xi"] + g["bench_in_order"]
        clubs = Counter(s.split("(")[1].split(",")[0] for s in squad)
        problems = []
        if len(squad) != 15 or len(g["starting_xi"]) != 11:
            problems.append(f"squad {len(squad)} / XI {len(g['starting_xi'])}")
        if max(clubs.values()) > 3:
            problems.append(f"more than 3 from one club: {clubs.most_common(1)}")
        if g["bank_after"] < 0:
            problems.append("over budget")
        return not problems, "; ".join(
            problems
        ) or f"wildcard squad valid, {g['projected_points']} xP in GW{g['gameweek']}"

    def tools_smoke(self):
        from pl_agent.tools import REGISTRY, Ctx, run_tool

        ctx, failed = Ctx(self.d), []
        samples = {
            "find_player": {"name": "Haaland"},
            "player_profile": {"player": "Haaland"},
            "compare_players": {"players": "Haaland, Palmer"},
            "team_form": {"team": "Arsenal"},
            "team_stats": {"team": "Arsenal"},
            "player_season_stats": {"player": "Haaland"},
            "stat_leaders": {"stat": "goals"},
            "search_rules": {"query": "wildcard"},
            "match_details": {"team": "Arsenal"},
        }
        skip = {"fpl_team", "mini_league", "plan_transfers"}
        n = 0
        for name, t in REGISTRY.items():
            if name in skip or (t.required and name not in samples):
                continue
            n += 1
            r = run_tool(ctx, name, samples.get(name, {}))
            if "error" in r:
                failed.append(f"{name}: {r['error'][:80]}")
        return not failed, "; ".join(failed) or f"{n} tools ran without errors"


# --------------------------------------------------------------------------- snapshot + diff


def snapshot(d: Data) -> dict:
    teams = d.teams()
    players = {
        str(p["id"]): {
            "name": p["web_name"],
            "team": teams[p["team"]]["short_name"],
            "price": p["now_cost"] / 10,
            "status": p["status"],
            "news": p["news"],
            "chance": p["chance_of_playing_next_round"],
            "points": p["total_points"],
            "owned": p["selected_by_percent"],
        }
        for p in d.bootstrap()["elements"]
    }
    fixtures = {
        str(f["id"]): {
            "gw": f["event"],
            "kickoff": f["kickoff_time"],
            "home": teams[f["team_h"]]["short_name"],
            "away": teams[f["team_a"]]["short_name"],
            "score": None if f["team_h_score"] is None else f"{f['team_h_score']}-{f['team_a_score']}",
        }
        for f in d.fpl.fixtures().data
    }
    table = [
        {
            "pos": r["overall"]["position"],
            "team": r["team"]["name"],
            "pts": r["overall"]["points"],
            "played": r["overall"]["played"],
        }
        for r in sorted(
            d.pulse.standings(d.season()).data["tables"][0]["entries"], key=lambda r: r["overall"]["position"]
        )
    ]
    cur = d.current_event()
    return {
        "taken_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "season": d.season_label(),
        "current_gameweek": cur["id"] if cur else None,
        "players": players,
        "fixtures": fixtures,
        "table": table,
    }


def diff(old: dict, new: dict) -> dict:
    op, np_ = old.get("players", {}), new.get("players", {})
    out: dict[str, list] = defaultdict(list)
    for pid, p in np_.items():
        o = op.get(pid)
        if o is None:
            out["new_players"].append(f"{p['name']} ({p['team']}, £{p['price']}m)")
            continue
        if p["price"] != o["price"]:
            arrow = "up" if p["price"] > o["price"] else "down"
            out["price_changes"].append(f"{p['name']} ({p['team']}) {arrow} £{o['price']}m -> £{p['price']}m")
        if p["team"] != o["team"]:
            out["transfers"].append(f"{p['name']}: {o['team']} -> {p['team']}")
        if (p["status"], p["news"]) != (o["status"], o["news"]):
            out["injury_news"].append(
                f"{p['name']} ({p['team']}): [{o['status']}] {o['news'] or 'fit'} -> [{p['status']}] {p['news'] or 'fit'}"
            )
    for pid, o in op.items():
        if pid not in np_:
            out["removed_players"].append(f"{o['name']} ({o['team']})")
    of, nf = old.get("fixtures", {}), new.get("fixtures", {})
    for fid, f in nf.items():
        o = of.get(fid)
        if not o:
            continue
        label = f"{f['home']} v {f['away']}"
        if f["kickoff"] != o["kickoff"] or f["gw"] != o["gw"]:
            out["fixture_moves"].append(f"{label}: GW{o['gw']} {o['kickoff']} -> GW{f['gw']} {f['kickoff']}")
        if o["score"] and f["score"] and o["score"] != f["score"]:
            out["score_corrections"].append(f"{label}: {o['score']} -> {f['score']}")
        if not o["score"] and f["score"]:
            out["new_results"].append(f"{label} {f['score']}")
    opos = {r["team"]: r["pos"] for r in old.get("table", [])}
    for r in new.get("table", []):
        if r["team"] in opos and opos[r["team"]] != r["pos"]:
            out["table_moves"].append(f"{r['team']}: {opos[r['team']]} -> {r['pos']}")
    return dict(out)


def latest_snapshot(folder: Path, before: str) -> tuple[str, dict] | None:
    files = sorted(p for p in folder.glob("*.json") if p.stem < before)
    if not files:
        return None
    return files[-1].stem, json.loads(files[-1].read_text(encoding="utf-8"))


TITLES = {
    "price_changes": "Price changes",
    "injury_news": "Injury and availability news",
    "fixture_moves": "Fixture changes",
    "new_results": "New results",
    "score_corrections": "Score corrections",
    "table_moves": "Table moves",
    "new_players": "New players",
    "removed_players": "Removed players",
    "transfers": "Club changes",
}


def report_markdown(checks: list[Check], changes: dict | None, since: str | None) -> str:
    errors = [c for c in checks if not c.ok and c.severity == ERROR]
    warns = [c for c in checks if not c.ok and c.severity == WARN]
    status = "FAIL" if errors else ("PASS with warnings" if warns else "PASS")
    lines = [
        f"# Data check: {status}",
        "",
        f"Run at {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for c in checks:
        mark = "ok" if c.ok else ("**FAIL**" if c.severity == ERROR else "warn")
        lines.append(f"| `{c.name}` | {mark} | {c.detail.replace('|', '/')} |")
    if changes is not None:
        lines += ["", f"## Changes since {since}" if since else "## Changes", ""]
        if not changes:
            lines.append("No changes.")
        for key, title in TITLES.items():
            rows = changes.get(key)
            if rows:
                lines += [f"### {title} ({len(rows)})", *[f"- {r}" for r in rows[:60]]]
                if len(rows) > 60:
                    lines.append(f"- ...and {len(rows) - 60} more")
                lines.append("")
    return "\n".join(lines) + "\n"


def results_json(checks: list[Check], changes: dict | None) -> str:
    return json.dumps(
        {"checks": [asdict(c) for c in checks], "changes": changes}, indent=2, ensure_ascii=False
    )
