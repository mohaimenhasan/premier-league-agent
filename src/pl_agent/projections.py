"""Expected points (xPts) per player per fixture, built from components.

Method (following public FPL modelling practice: FPL Review's xMins docs, FPL Toolkit's
methodology, solioanalytics/open-fpl-solver and SaafirHale/fpl-optimizer):

1. Team strength. For every finished gameweek, team xG for/against is the sum of
   its players' xG (FPL live data). Attack A and defence D ratings are a blend of
   xG (70%) and goals (30%), recency-weighted (half-life 10 matches), shrunk to the
   league average (K = 6 matches), and normalised so the average team is 1.0.
   Home advantage h is measured from this season's results, shrunk toward 1.15.
   Expected goals in a fixture: lambda_home = mu*A_home*D_away*sqrt(h),
   lambda_away = mu*A_away*D_home/sqrt(h).

2. Minutes. Per player, recency-weighted (half-life 4 team matches) since he joined:
   start probability s, P(60+ | start), sub-appearance probability q and minutes
   when starting. Availability a comes from FPL status/chance_of_playing and the
   return date in the news ("Expected back 27 Dec", "Suspended until 30 Dec").

3. Rates per 90, shrunk to the position average (K = 3 x 90 minutes):
   goals = 85% xG + 15% actual goals, assists = 85% xA + 15% actual, saves,
   defensive-contribution hits, yellow/red cards; bonus per appearance (K = 5).

4. Points per fixture, using the scoring rules read live from FPL's game_config:
   appearance  1*P(appear) + 1*P(60+)
   goals       pts_goal[pos] * rate_g * E[min]/90 * opponent factor
   assists     pts_assist     * rate_a * E[min]/90 * opponent factor
   clean sheet pts_cs[pos] * P(60+) * exp(-lambda_opp)
   conceded    -1 * P(60+) * E[floor(N/2)],  N ~ Poisson(lambda_opp)   (GKP/DEF)
   saves       P(start) * E[floor(S/3)],     S ~ Poisson(save rate)      (GKP)
   def. contr. 2 * P(hit threshold)   (DEF 10 CBIT, MID/FWD 12 CBIRT)
   bonus, cards
   The opponent factor is lambda_team / (mu*A_team): how much easier or harder
   this fixture is than the team's average one.

Double gameweeks add fixtures; blank gameweeks score 0. Projections are
estimates; FPL's own ep_next is reported next to them for comparison.
"""

from __future__ import annotations

import math
import re
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pl_agent.sources import Data

PLAYER_HALF_LIFE = 4.0  # minutes / start probability: recent selection matters most
RATE_HALF_LIFE = 10.0  # scoring rates: need a bigger sample to be stable
INJURY_STREAK = 3  # 0-minute runs this long, followed by a start, are treated as absences (injury/suspension)
TEAM_HALF_LIFE = 10.0
TEAM_K = 6.0
RATE_K = 3.0
BONUS_K = 5.0
HOME_PRIOR, HOME_K = 1.15, 50.0
DC_THRESHOLD = {2: 10, 3: 12, 4: 12}
POS_KEY = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
TTL_FINISHED_LIVE = 6 * 3600


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam**k / math.factorial(k)


def expected_floor_div(lam: float, n: int, kmax: int = 30) -> float:
    """E[floor(X / n)] for X ~ Poisson(lam)."""
    if lam <= 0:
        return 0.0
    return sum((k // n) * poisson_pmf(k, lam) for k in range(n, kmax))


def _f(x) -> float:
    try:
        return float(x or 0)
    except (TypeError, ValueError):
        return 0.0


MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
RETURN_RE = re.compile(r"(?:expected back|suspended until|until|back)\s+(\d{1,2})\s+([A-Za-z]{3})", re.I)


def return_date(p: dict) -> datetime | None:
    m = RETURN_RE.search(p.get("news") or "")
    if not m:
        return None
    day, mon = int(m.group(1)), MONTHS.get(m.group(2).lower()[:3])
    if not mon:
        return None
    added = p.get("news_added")
    ref = datetime.fromisoformat(added.replace("Z", "+00:00")) if added else datetime.now(timezone.utc)
    year = ref.year if (mon, day) >= (ref.month, ref.day) else ref.year + 1
    try:
        return datetime(year, mon, day, tzinfo=timezone.utc)
    except ValueError:
        return None


def availability_at(p: dict, kickoff: datetime | None, index: int) -> float:
    """Probability the player is available for a fixture. index = gameweeks ahead (0 = next)."""
    status = p.get("status", "a")
    if status in ("u", "n") or p.get("removed"):
        return 0.0
    ret = return_date(p)
    if ret and kickoff:
        if kickoff < ret:
            return 0.0
        return 0.85 if status in ("i", "d") else 1.0
    c = p.get("chance_of_playing_next_round")
    a0 = (c / 100.0) if c is not None else {"a": 1.0, "d": 0.5, "i": 0.0, "s": 0.0}.get(status, 1.0)
    if index == 0:
        return a0
    if status == "s":
        return 1.0 if index >= 2 else 0.5
    return a0 + (1 - a0) * (0.5 if index == 1 else 0.8)


@dataclass
class TeamRating:
    attack: float
    defence: float
    matches: float


@dataclass
class FixtureView:
    fixture_id: int
    event: int
    team: int
    opponent: int
    home: bool
    kickoff: datetime | None
    lam_for: float
    lam_against: float
    fdr: int

    @property
    def p_clean_sheet(self) -> float:
        return math.exp(-self.lam_against)


@dataclass
class PlayerProfile:
    start: float = 0.0
    p60_given_start: float = 0.85
    sub: float = 0.3
    min_start: float = 80.0
    min_sub: float = 20.0
    rate_g: float = 0.0
    rate_a: float = 0.0
    rate_saves: float = 0.0
    rate_dc: float = 0.0
    rate_yellow: float = 0.0
    rate_red: float = 0.0
    bonus_per_app: float = 0.0
    team_matches: float = 0.0


@dataclass
class Model:
    events: list[int]
    mu: float
    home_adv: float
    teams: dict[int, TeamRating]
    fixtures: dict[int, list[FixtureView]]  # team -> upcoming fixtures in the horizon
    profiles: dict[int, PlayerProfile]
    xp: dict[int, dict] = field(default_factory=dict)
    history: dict[int, dict[int, dict]] = field(default_factory=dict)  # gameweek -> player -> live stats
    results: dict[int, dict[int, list[dict]]] = field(
        default_factory=dict
    )  # team -> gameweek -> played fixtures


def _finished_events(data: Data) -> list[int]:
    return [e["id"] for e in data.events() if e.get("finished") or e.get("is_current")]


def _live_history(data: Data, events: list[int]) -> dict[int, dict[int, dict]]:
    """event -> player id -> stats (summed over that gameweek's fixtures)."""
    out = {}
    cur = data.current_event()
    for ev in events:
        url = f"https://fantasy.premierleague.com/api/event/{ev}/live/"
        ttl = 60 if cur and ev == cur["id"] and not cur.get("finished") else TTL_FINISHED_LIVE
        rows = data.http.get(url, ttl).data.get("elements", [])
        out[ev] = {r["id"]: r["stats"] for r in rows}
    return out


def _team_matches_by_event(data: Data) -> tuple[dict[int, dict[int, list[dict]]], list[dict]]:
    by: dict[int, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    fx = data.fpl.fixtures().data
    for f in fx:
        if f.get("event") and (f.get("finished") or f.get("finished_provisional")):
            by[f["team_h"]][f["event"]].append(f)
            by[f["team_a"]][f["event"]].append(f)
    return by, fx


def _weights(n: int, half_life: float) -> list[float]:
    """weights for items ordered oldest..newest"""
    return [0.5 ** ((n - 1 - i) / half_life) for i in range(n)]


def _team_ratings(data: Data, hist, team_fx, players) -> tuple[float, dict[int, TeamRating]]:
    team_xg: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for ev, rows in hist.items():
        for pid, st in rows.items():
            p = players.get(pid)
            if p and team_fx[p["team"]].get(ev):
                team_xg[p["team"]][ev] += _f(st.get("expected_goals"))
    raw: dict[int, tuple[list, list, list]] = {}
    for tid in data.teams():
        att, dfn, n = [], [], []
        for ev in sorted(team_fx[tid]):
            fs = team_fx[tid][ev]
            gf = sum(f["team_h_score"] if f["team_h"] == tid else f["team_a_score"] for f in fs)
            ga = sum(f["team_a_score"] if f["team_h"] == tid else f["team_h_score"] for f in fs)
            opp = [f["team_a"] if f["team_h"] == tid else f["team_h"] for f in fs]
            xga = sum(team_xg[o].get(ev, 0.0) / max(1, len(team_fx[o][ev])) for o in opp)
            att.append(0.7 * team_xg[tid].get(ev, 0.0) + 0.3 * gf)
            dfn.append(0.7 * xga + 0.3 * ga)
            n.append(len(fs))
        raw[tid] = (att, dfn, n)
    tot_goals = sum(sum(a) for a, _, _ in raw.values())
    tot_matches = sum(sum(n) for _, _, n in raw.values())
    mu = tot_goals / tot_matches if tot_matches and tot_goals > 0 else 1.4
    teams: dict[int, TeamRating] = {}
    for tid, (att, dfn, n) in raw.items():
        w = _weights(len(att), TEAM_HALF_LIFE)
        wn = sum(wi * ni for wi, ni in zip(w, n))
        a = (sum(wi * x for wi, x in zip(w, att)) + TEAM_K * mu) / (wn + TEAM_K) / mu
        d = (sum(wi * x for wi, x in zip(w, dfn)) + TEAM_K * mu) / (wn + TEAM_K) / mu
        teams[tid] = TeamRating(a, d, sum(n))
    return mu, teams


def _home_advantage(all_fx: list[dict]) -> float:
    done = [f for f in all_fx if f.get("finished") or f.get("finished_provisional")]
    hg = sum(f["team_h_score"] for f in done)
    ag = sum(f["team_a_score"] for f in done)
    ratio = hg / ag if ag else HOME_PRIOR
    return (ratio * len(done) + HOME_PRIOR * HOME_K) / (len(done) + HOME_K)


def _absence_mask(rows: list[tuple[int, int, dict]], status: str) -> list[bool]:
    """True for matches to drop from the minutes sample because the player was (very likely) unavailable.

    - a trailing run of 0-minute matches when FPL currently flags the player (injured/doubtful/suspended)
    - any run of >= INJURY_STREAK 0-minute matches that ended with the player starting again
    """
    zero = [_f(st.get("minutes")) == 0 for _, _, st in rows]
    drop = [False] * len(rows)
    i = 0
    while i < len(rows):
        if not zero[i]:
            i += 1
            continue
        j = i
        while j < len(rows) and zero[j]:
            j += 1
        trailing = j == len(rows)
        returned_as_starter = not trailing and _f(rows[j][2].get("starts")) > 0
        if (trailing and status in ("i", "d", "s")) or (returned_as_starter and j - i >= INJURY_STREAK):
            for k in range(i, j):
                drop[k] = True
        i = j
    return drop


def _profiles(data: Data, players, finished, hist, team_fx) -> dict[int, PlayerProfile]:
    pos_tot: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    per_player: dict[int, list[tuple[int, int, dict]]] = defaultdict(list)
    for pid, p in players.items():
        joined = p.get("team_join_date")
        jd = datetime.fromisoformat(joined).date() if joined else None
        et = p["element_type"]
        for ev in finished:
            fs = team_fx[p["team"]].get(ev)
            if not fs:
                continue
            ko = fs[0].get("kickoff_time")
            if jd and ko and datetime.fromisoformat(ko.replace("Z", "+00:00")).date() < jd:
                continue
            st = hist.get(ev, {}).get(pid, {})
            per_player[pid].append((ev, len(fs), st))
            mins = _f(st.get("minutes"))
            pt = pos_tot[et]
            pt["min"] += mins
            for k, src in (
                ("xg", "expected_goals"),
                ("xa", "expected_assists"),
                ("g", "goals_scored"),
                ("a", "assists"),
                ("saves", "saves"),
                ("yc", "yellow_cards"),
                ("rc", "red_cards"),
            ):
                pt[k] += _f(st.get(src))
            if mins > 0:
                pt["apps"] += 1
                pt["bonus"] += _f(st.get("bonus"))
                thr = DC_THRESHOLD.get(et)
                if thr and _f(st.get("defensive_contribution")) / max(1, len(fs)) >= thr:
                    pt["dc"] += 1
    prior = {}
    for et, pt in pos_tot.items():
        n90 = pt["min"] / 90 or 1
        prior[et] = {
            "g": (pt["xg"] * 0.85 + pt["g"] * 0.15) / n90,
            "a": (pt["xa"] * 0.85 + pt["a"] * 0.15) / n90,
            "saves": pt["saves"] / n90,
            "dc": pt["dc"] / n90,
            "yc": pt["yc"] / n90,
            "rc": pt["rc"] / n90,
            "bonus": pt["bonus"] / max(1, pt["apps"]),
        }
    default_prior = {"g": 0.1, "a": 0.1, "saves": 0.0, "dc": 0.0, "yc": 0.1, "rc": 0.0, "bonus": 0.2}

    profiles: dict[int, PlayerProfile] = {}
    for pid, p in players.items():
        et = p["element_type"]
        pr = prior.get(et, default_prior)
        all_rows = per_player.get(pid, [])
        drop = _absence_mask(all_rows, p.get("status", "a"))
        rows = [r for r, d in zip(all_rows, drop) if not d]  # minutes sample (absences removed)
        w = _weights(len(rows), PLAYER_HALF_LIFE)
        wr = _weights(len(all_rows), RATE_HALF_LIFE)

        def W(key, rows=rows, w=w):
            return sum(wi * _f(st.get(key)) for wi, (_, _, st) in zip(w, rows))

        def R(key, rows=all_rows, w=wr):
            return sum(wi * _f(st.get(key)) for wi, (_, _, st) in zip(w, rows))

        def S(pred, val=lambda n, st: 1.0, rows=rows, w=w):
            return sum(wi * val(n, st) for wi, (_, n, st) in zip(w, rows) if pred(n, st))

        def SR(pred, val=lambda n, st: 1.0, rows=all_rows, w=wr):
            return sum(wi * val(n, st) for wi, (_, n, st) in zip(w, rows) if pred(n, st))

        matches = sum(wi * n for wi, (_, n, _) in zip(w, rows))
        starts = W("starts")
        mins = R("minutes")
        started = lambda n, st: _f(st.get("starts")) > 0  # noqa: E731
        subbed = lambda n, st: _f(st.get("minutes")) > 0 and not _f(st.get("starts"))  # noqa: E731
        s60 = S(lambda n, st, started=started: started(n, st) and _f(st.get("minutes")) / max(1, n) >= 60)
        subs = S(subbed)
        start_mins = S(started, lambda n, st: _f(st.get("minutes")) / max(1, n))
        sub_mins = S(subbed, lambda n, st: _f(st.get("minutes")))
        n90 = mins / 90
        prof = PlayerProfile(team_matches=matches)
        prof.start = min(1.0, starts / matches) if matches else (0.5 if p["minutes"] else 0.1)
        prof.p60_given_start = (s60 + 0.85 * 2) / (starts + 2)
        prof.sub = (subs + 0.3 * 2) / (max(0.0, matches - starts) + 2)
        prof.min_start = (start_mins + 80 * 2) / (starts + 2)
        prof.min_sub = (sub_mins + 20 * 2) / (subs + 2)
        g_obs = 0.85 * R("expected_goals") + 0.15 * R("goals_scored")
        a_obs = 0.85 * R("expected_assists") + 0.15 * R("assists")
        prof.rate_g = (g_obs + RATE_K * pr["g"]) / (n90 + RATE_K)
        prof.rate_a = (a_obs + RATE_K * pr["a"]) / (n90 + RATE_K)
        prof.rate_saves = (R("saves") + RATE_K * pr["saves"]) / (n90 + RATE_K)
        prof.rate_yellow = (R("yellow_cards") + RATE_K * pr["yc"]) / (n90 + RATE_K)
        prof.rate_red = (R("red_cards") + RATE_K * pr["rc"]) / (n90 + RATE_K)
        thr = DC_THRESHOLD.get(et)
        if thr:
            hits = SR(lambda n, st, thr=thr: _f(st.get("defensive_contribution")) / max(1, n) >= thr)
            prof.rate_dc = (hits + RATE_K * pr["dc"]) / (n90 + RATE_K)
        apps = SR(lambda n, st: _f(st.get("minutes")) > 0)
        prof.bonus_per_app = (R("bonus") + BONUS_K * pr["bonus"]) / (apps + BONUS_K)
        profiles[pid] = prof
    return profiles


def build(data: Data, horizon: int = 5) -> Model:
    nxt = data.next_event()
    start = nxt["id"] if nxt else None
    events = [e for e in range(start, start + horizon) if e <= 38] if start else []
    players = data.players()
    finished = _finished_events(data)
    hist = _live_history(data, finished)
    team_fx, all_fx = _team_matches_by_event(data)
    mu, teams = _team_ratings(data, hist, team_fx, players)
    home_adv = _home_advantage(all_fx)

    fixtures: dict[int, list[FixtureView]] = defaultdict(list)
    sh = math.sqrt(home_adv)
    for f in all_fx:
        if f.get("event") not in events:
            continue
        h, a = f["team_h"], f["team_a"]
        lh = mu * teams[h].attack * teams[a].defence * sh
        la = mu * teams[a].attack * teams[h].defence / sh
        ko = (
            datetime.fromisoformat(f["kickoff_time"].replace("Z", "+00:00"))
            if f.get("kickoff_time")
            else None
        )
        fixtures[h].append(FixtureView(f["id"], f["event"], h, a, True, ko, lh, la, f["team_h_difficulty"]))
        fixtures[a].append(FixtureView(f["id"], f["event"], a, h, False, ko, la, lh, f["team_a_difficulty"]))

    model = Model(
        events,
        mu,
        home_adv,
        teams,
        fixtures,
        _profiles(data, players, finished, hist, team_fx),
        history=hist,
        results=team_fx,
    )
    scoring = data.bootstrap().get("game_config", {}).get("scoring", {})
    for pid, p in players.items():
        model.xp[pid] = score_player(model, p, scoring)
    return model


def _pos_val(scoring: dict, key: str, pos: str, default: float) -> float:
    v = scoring.get(key, default)
    return float(v.get(pos, default)) if isinstance(v, dict) else float(v)


def score_fixture(
    model: Model, p: dict, prof: PlayerProfile, fx: FixtureView, index: int, scoring: dict
) -> dict:
    pos = POS_KEY[p["element_type"]]
    a = availability_at(p, fx.kickoff, index)
    p_start = a * prof.start
    p_sub = a * (1 - prof.start) * prof.sub
    p_app = p_start + p_sub
    p60 = p_start * prof.p60_given_start
    e_min = p_start * prof.min_start + p_sub * prof.min_sub
    team = model.teams[fx.team]
    opp_factor = fx.lam_for / (model.mu * team.attack) if team.attack > 0 else 1.0
    e_goals = prof.rate_g * e_min / 90 * opp_factor
    e_assists = prof.rate_a * e_min / 90 * opp_factor
    short = _pos_val(scoring, "short_play", pos, 1)
    long_ = _pos_val(scoring, "long_play", pos, 2)
    c = {
        "appearance": short * p_app + (long_ - short) * p60,
        "goals": _pos_val(scoring, "goals_scored", pos, 4) * e_goals,
        "assists": _pos_val(scoring, "assists", pos, 3) * e_assists,
        "clean_sheet": _pos_val(scoring, "clean_sheets", pos, 0) * p60 * fx.p_clean_sheet,
        "goals_conceded": _pos_val(scoring, "goals_conceded", pos, 0)
        * p60
        * expected_floor_div(fx.lam_against, 2),
        "saves": 0.0,
        "defensive_contribution": 0.0,
        "bonus": 0.0,
        "cards": _pos_val(scoring, "yellow_cards", pos, -1) * (prof.rate_yellow * e_min / 90)
        + _pos_val(scoring, "red_cards", pos, -3) * (prof.rate_red * e_min / 90),
    }
    if pos == "GKP":
        lam_s = prof.rate_saves * prof.min_start / 90 * (fx.lam_against / model.mu)
        c["saves"] = _pos_val(scoring, "saves", pos, 1) * p_start * expected_floor_div(lam_s, 3)
    dc_pts = _pos_val(scoring, "defensive_contribution", pos, 0)
    if dc_pts and prof.rate_dc:
        c["defensive_contribution"] = dc_pts * min(0.95, prof.rate_dc * e_min / 90)
    if pos in ("MID", "FWD"):
        scale = math.sqrt(opp_factor)
    else:
        scale = math.sqrt(fx.p_clean_sheet / math.exp(-model.mu))
    c["bonus"] = p_app * prof.bonus_per_app * scale
    total = sum(c.values())
    return {
        "fixture": fx.fixture_id,
        "event": fx.event,
        "opponent": fx.opponent,
        "home": fx.home,
        "fdr": fx.fdr,
        "team_xg": round(fx.lam_for, 2),
        "availability": round(a, 2),
        "p_start": round(p_start, 2),
        "p_60": round(p60, 2),
        "xmins": round(e_min, 1),
        "xg": round(e_goals, 2),
        "xa": round(e_assists, 2),
        "p_clean_sheet": round(fx.p_clean_sheet, 2),
        "components": {k: round(v, 2) for k, v in c.items()},
        "xp": round(total, 2),
    }


def score_player(model: Model, p: dict, scoring: dict) -> dict:
    prof = model.profiles[p["id"]]
    by_event = {e: 0.0 for e in model.events}
    detail = []
    far = datetime.max.replace(tzinfo=timezone.utc)
    for fx in sorted(model.fixtures.get(p["team"], []), key=lambda f: (f.event, f.kickoff or far)):
        r = score_fixture(model, p, prof, fx, model.events.index(fx.event), scoring)
        by_event[fx.event] += r["xp"]
        detail.append(r)
    by_event = {e: round(v, 2) for e, v in by_event.items()}
    return {"by_event": by_event, "total": round(sum(by_event.values()), 2), "fixtures": detail}


_CACHE: dict[tuple, Model] = {}
_CACHE_LOCK = threading.Lock()


def get_model(data: Data, horizon: int = 5) -> Model:
    """Build the model once per bootstrap refresh (FPL data changes at most every 5 minutes).

    Thread-safe, so one process can serve several chats: a build happens once and older
    refreshes are dropped while other horizons are kept."""
    key = (id(data), horizon, data.bootstrap_meta().fetched_at.isoformat())
    with _CACHE_LOCK:
        model = _CACHE.get(key)
        if model is None:
            model = build(data, horizon)
            for old in [k for k in _CACHE if k[:1] + k[2:] != key[:1] + key[2:]]:
                del _CACHE[old]
            _CACHE[key] = model
    return model
