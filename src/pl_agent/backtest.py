"""Backtest the expected-points model on gameweeks that have already been played.

For each target gameweek t, the model is rebuilt using only what was known before
t (results, xG and minutes up to t-1) and its projections for t are compared
with the points players actually scored. A simple "form" baseline (average
points over the team's last 4 matches) is scored the same way.

Limits: player availability (injury flags) and team news from the past aren't
published by FPL, so every player is treated as available. That makes the
model look worse than it is live (it will project injured players), and it
affects the baseline equally.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from pl_agent import projections as pj
from pl_agent.sources import Data


class _PastFpl:
    def __init__(self, fpl, before: int):
        self._fpl, self._before = fpl, before

    def __getattr__(self, name):
        return getattr(self._fpl, name)

    def fixtures(self, event=None):
        f = copy.copy(self._fpl.fixtures(event))
        rows = []
        for x in f.data:
            if x.get("event") and x["event"] >= self._before:
                x = {
                    **x,
                    "finished": False,
                    "finished_provisional": False,
                    "started": False,
                    "team_h_score": None,
                    "team_a_score": None,
                }
            rows.append(x)
        f.data = rows
        return f


class PastData(Data):
    """The live data as it looked just before gameweek `before` (as far as FPL lets us)."""

    def __init__(self, live: Data, before: int):
        self.http = live.http
        self.pulse = live.pulse
        self.fpl = _PastFpl(live.fpl, before)
        self._live, self._before = live, before
        boot = copy.copy(live.bootstrap())
        boot["events"] = [
            {
                **e,
                "finished": e["id"] < before,
                "is_current": e["id"] == before - 1,
                "is_next": e["id"] == before,
            }
            for e in boot["events"]
        ]
        boot["elements"] = [
            {**p, "status": "a", "chance_of_playing_next_round": None, "news": "", "news_added": None}
            for p in boot["elements"]
        ]
        self._boot = boot

    def bootstrap(self):
        return self._boot

    def bootstrap_meta(self):
        return self._live.bootstrap_meta()


@dataclass
class GwResult:
    gameweek: int
    players: int
    mae_model: float
    mae_form: float
    corr_model: float
    corr_form: float
    top20_model: float
    top20_form: float
    top20_best: float


def _corr(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else 0.0


def _form(hist: dict[int, dict[int, dict]], pid: int, events: list[int]) -> float:
    last = events[-4:]
    return sum(pj._f(hist.get(e, {}).get(pid, {}).get("total_points")) for e in last) / max(1, len(last))


def backtest_gameweek(live: Data, gw: int) -> GwResult:
    past = PastData(live, gw)
    model = pj.build(past, horizon=1)
    finished = [e for e in range(1, gw)]
    hist = pj._live_history(live, finished + [gw])
    actual = {pid: pj._f(st.get("total_points")) for pid, st in hist[gw].items()}
    teams_playing = {f.team for fxs in model.fixtures.values() for f in fxs}
    pids = [pid for pid, p in past.players().items() if p["team"] in teams_playing and pid in actual]
    deadline = next(e["deadline_time"][:10] for e in past.events() if e["id"] == gw)
    pids = [pid for pid in pids if (past.players()[pid].get("team_join_date") or "") <= deadline]
    # judge on players who were realistic picks: played recently or projected to
    pids = [pid for pid in pids if model.xp[pid]["total"] > 1.0 or _form(hist, pid, finished) > 1.0]
    m = [model.xp[pid]["by_event"].get(gw, 0.0) for pid in pids]
    f = [_form(hist, pid, finished) for pid in pids]
    a = [actual[pid] for pid in pids]

    def top20(scores):
        order = sorted(range(len(pids)), key=lambda i: -scores[i])[:20]
        return sum(a[i] for i in order) / max(1, len(order))

    return GwResult(
        gw,
        len(pids),
        round(sum(abs(x - y) for x, y in zip(m, a)) / len(a), 3),
        round(sum(abs(x - y) for x, y in zip(f, a)) / len(a), 3),
        round(_corr(m, a), 3),
        round(_corr(f, a), 3),
        round(top20(m), 2),
        round(top20(f), 2),
        round(top20(a), 2),
    )


def backtest(live: Data, gameweeks: int = 6) -> list[GwResult]:
    done = [e["id"] for e in live.events() if e.get("finished")]
    targets = [g for g in done if g >= 5][-gameweeks:]
    return [backtest_gameweek(live, g) for g in targets]
