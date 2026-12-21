"""Evidence and decisions for transfers and chips, built on the projection model.

evidence()        what a transfer decision should rest on for one player: fixtures and their
                  difficulty, recent and season output, minutes, set pieces, price and risks
compare()         reasons for and against swapping one player for another
single_moves()    every one-for-one swap ranked by the change in the team's projected score
                  (best XI plus captain each gameweek, so a bench upgrade is worth little)
suggest_moves()   a consistent set of moves for this gameweek: the best swap, then the best swap
                  after that one, while each clears the bar for a free transfer or a -4 hit
schedule_chips()  at most one chip per gameweek, chosen to maximise the projected gain

Thresholds follow common FPL practice: a -4 only when the whole team gains clearly more than
four points over the horizon; rolling a free transfer has value unless you already have five.
"""

from __future__ import annotations

import itertools
from collections import Counter

from pl_agent import optimizer as opt
from pl_agent import projections as pj
from pl_agent.sources import POSITIONS, STATUS

# Premier League: 5 yellows by the club's 19th league match = 1-match ban, 10 by the 32nd = 2, 15 = 3.
YELLOW_BANS = ((5, 19, 1), (10, 32, 2), (15, 38, 3))
ROTATION_RISK = 0.75
TOUGH_FDR = 3.8
MAX_FREE_TRANSFERS = 5
HIT_COST = 4.0
HIT_MARGIN = 2.0  # projections are noisy, so a hit must clear 6 points over the horizon
FT_VALUE = 1.5  # what the solver values a rolled free transfer at
DECAY = 0.9
LAST = 5


def _f(x) -> float:
    try:
        return float(x or 0)
    except (TypeError, ValueError):
        return 0.0


def _opponent(f: dict, teams: dict[int, dict]) -> str:
    return teams[f["opponent"]]["short_name"] + ("(H)" if f["home"] else "(A)")


def _fixtures(x: dict, model: pj.Model, teams: dict[int, dict], et: int) -> list[str]:
    out = []
    by_event: dict[int, list[dict]] = {}
    for f in x.get("fixtures", []):
        by_event.setdefault(f["event"], []).append(f)
    for ev in model.events:
        fs = by_event.get(ev)
        if not fs:
            out.append(f"GW{ev} no fixture")
            continue
        for f in fs:
            odds = f"clean sheet {f['p_clean_sheet']:.0%}" if et in (1, 2) else f"team xG {f['team_xg']:.1f}"
            out.append(f"GW{ev} {_opponent(f, teams)} FDR {f['fdr']}, {odds}, xP {f['xp']:.1f}")
    return out


def recent(p: dict, model: pj.Model, last: int = LAST) -> dict:
    """The player's last `last` club gameweeks (0-minute weeks included: they show rotation or injury)."""
    played = model.results.get(p["team"], {})
    joined = p.get("team_join_date") or ""
    gws = [
        ev
        for ev in sorted(played)
        if ev in model.history and (played[ev][0].get("kickoff_time") or "")[:10] >= joined[:10]
    ][-last:]
    if not gws:
        return {}
    rows = [(ev, model.history[ev].get(p["id"], {})) for ev in gws]

    def total(key: str) -> int:
        return int(sum(_f(st.get(key)) for _, st in rows))

    points = [int(_f(st.get("total_points"))) for _, st in rows]
    out = {
        "gameweeks": f"GW{gws[0]}-{gws[-1]}" if len(gws) > 1 else f"GW{gws[0]}",
        "points": points,
        "total": sum(points),
        "minutes": [int(_f(st.get("minutes"))) for _, st in rows],
        "starts": sum(1 for _, st in rows if _f(st.get("starts")) > 0),
        "goals": total("goals_scored"),
        "assists": total("assists"),
        "xgi": round(sum(_f(st.get("expected_goal_involvements")) for _, st in rows), 2),
        "bonus": total("bonus"),
    }
    et = p["element_type"]
    if et in (1, 2):
        out["clean_sheets"] = total("clean_sheets")
    if et == 1:
        out["saves"] = total("saves")
    threshold = pj.DC_THRESHOLD.get(et)
    if threshold:
        out["defcon_hits"] = sum(
            1
            for ev, st in rows
            if _f(st.get("defensive_contribution")) / max(1, len(played[ev])) >= threshold
        )
    return out


def season(p: dict) -> dict:
    et = p["element_type"]
    out = {
        "points": p.get("total_points"),
        "points_per_game": _f(p.get("points_per_game")),
        "starts": p.get("starts"),
        "minutes": p.get("minutes"),
        "goals": p.get("goals_scored", 0),
        "assists": p.get("assists", 0),
        "xg": _f(p.get("expected_goals")),
        "xa": _f(p.get("expected_assists")),
        "xgi_per_90": _f(p.get("expected_goal_involvements_per_90")),
        "bonus": p.get("bonus", 0),
    }
    if et in (1, 2):
        out["clean_sheets"] = p.get("clean_sheets", 0)
    if et == 1:
        out["saves"] = p.get("saves", 0)
    else:
        out["defcon_per_90"] = _f(p.get("defensive_contribution_per_90"))
    return out


def set_pieces(p: dict) -> str | None:
    parts = []
    for key, label in (
        ("penalties_order", "penalties"),
        ("direct_freekicks_order", "direct free kicks"),
        ("corners_and_indirect_freekicks_order", "corners/indirect free kicks"),
    ):
        n = p.get(key)
        if n in (1, 2):
            parts.append(f"{label} ({'first choice' if n == 1 else 'second choice'})")
    return ", ".join(parts) or None


def price(p: dict) -> dict:
    out = {
        "change_this_gw": _f(p.get("cost_change_event")) / 10,
        "net_transfers_this_gw": int(_f(p.get("transfers_in_event")) - _f(p.get("transfers_out_event"))),
    }
    tonight = next((x for x in p.get("price_change_projections") or [] if x.get("offset") == 0), {})
    pct = _f(tonight.get("projected_percent"))
    if pct >= 100:
        out["tonight"] = "rise likely"
    elif pct <= -100:
        out["tonight"] = "fall likely"
    return out


def risks(p: dict, model: pj.Model, x: dict, avg_fdr: float | None) -> list[str]:
    out = []
    status, chance = p.get("status", "a"), p.get("chance_of_playing_next_round")
    if status != "a" or chance not in (None, 100):
        text = STATUS.get(status, status).capitalize()
        if chance is not None:
            text += f", {chance}% chance to play next gameweek"
        if p.get("news"):
            text += f": {p['news']}"
        out.append(text)
    fixtures = x.get("fixtures", [])
    if model.events and status == "a":
        first = [f for f in fixtures if f["event"] == model.events[0]]
        start = min(1.0, sum(f["p_start"] for f in first))
        if first and start < ROTATION_RISK:
            out.append(f"Rotation risk: {start:.0%} chance to start GW{model.events[0]}")
    blanks = [ev for ev in model.events if ev not in {f["event"] for f in fixtures}]
    if blanks:
        out.append("No fixture in " + ", ".join(f"GW{ev}" for ev in blanks))
    played = sum(len(fs) for fs in model.results.get(p["team"], {}).values())
    yellows = int(_f(p.get("yellow_cards")))
    for n, by, ban in YELLOW_BANS:
        if yellows == n - 1 and played < by:
            out.append(
                f"{yellows} yellow cards: one more in his club's next {by - played} league matches "
                f"means a {ban}-match ban"
            )
            break
    if avg_fdr is not None and avg_fdr >= TOUGH_FDR:
        out.append(f"Tough fixtures: average FDR {avg_fdr:.1f}")
    return out


def evidence(p: dict, model: pj.Model, teams: dict[int, dict]) -> dict:
    """Everything a transfer for or against this player should rest on."""
    et = p["element_type"]
    x = model.xp.get(p["id"], {})
    fixtures = x.get("fixtures", [])
    events = model.events
    avg_fdr = round(sum(f["fdr"] for f in fixtures) / len(fixtures), 1) if fixtures else None
    first = [f for f in fixtures if events and f["event"] == events[0]]
    card = {
        "name": p["web_name"],
        "player": f"{p['web_name']} ({teams[p['team']]['short_name']} {POSITIONS[et]}) £{p['now_cost'] / 10:.1f}m",
        "id": p["id"],
        "owned": f"{p['selected_by_percent']}%",
        "horizon": f"GW{events[0]}-{events[-1]}" if len(events) > 1 else f"GW{events[0]}",
        "xp_next_gw": round(x.get("by_event", {}).get(events[0], 0.0), 2),
        "xp_horizon": round(x.get("total", 0.0), 2),
        "start_chance_next_gw": f"{min(1.0, sum(f['p_start'] for f in first)):.0%}" if first else "0%",
        "fixtures": _fixtures(x, model, teams, et),
        "fixture_run": ", ".join(f"{_opponent(f, teams)} {f['fdr']}" for f in fixtures),
        "avg_fdr": avg_fdr,
        "last_5": recent(p, model),
        "season": season(p),
        "price": price(p),
    }
    if et in (1, 2):
        card["expected_clean_sheets"] = round(sum(f["p_clean_sheet"] * f["p_60"] for f in fixtures), 2)
    if duties := set_pieces(p):
        card["set_pieces"] = duties
    card["risks"] = risks(p, model, x, avg_fdr)
    return card


def compare(out: dict, inn: dict, et: int) -> dict:
    """Reasons for and against replacing `out` with `inn` (both evidence cards, same position)."""
    pro: list[str] = []
    con: list[str] = []
    a, b = inn["xp_horizon"], out["xp_horizon"]
    (pro if a >= b else con).append(f"Projects {a:.1f} pts vs {b:.1f} over {inn['horizon']}")
    fa, fb = inn.get("avg_fdr"), out.get("avg_fdr")
    if fa is not None and fb is not None:
        if fb - fa >= 0.4:
            pro.append(f"Easier fixtures: average FDR {fa:.1f} vs {fb:.1f}")
        elif fa - fb >= 0.4:
            con.append(f"Harder fixtures: average FDR {fa:.1f} vs {fb:.1f}")
    ra, rb = inn.get("last_5") or {}, out.get("last_5") or {}
    if ra and rb:
        diff = ra["total"] - rb["total"]
        if diff >= 5:
            pro.append(f"Better form: {ra['total']} pts in his last 5 vs {rb['total']}")
        elif diff <= -5:
            con.append(f"Worse form: {ra['total']} pts in his last 5 vs {rb['total']}")
        if et in (3, 4):
            diff = ra["xgi"] - rb["xgi"]
            if diff >= 0.8:
                pro.append(f"More attacking threat: xGI {ra['xgi']:.1f} vs {rb['xgi']:.1f} over the last 5")
            elif diff <= -0.8:
                con.append(f"Less attacking threat: xGI {ra['xgi']:.1f} vs {rb['xgi']:.1f} over the last 5")
        diff = ra["starts"] - rb["starts"]
        if diff >= 2:
            pro.append(f"More secure minutes: {ra['starts']} starts in the last 5 vs {rb['starts']}")
        elif diff <= -2:
            con.append(f"Less secure minutes: {ra['starts']} starts in the last 5 vs {rb['starts']}")
        if "defcon_hits" in ra and "defcon_hits" in rb:
            diff = ra["defcon_hits"] - rb["defcon_hits"]
            if diff >= 2:
                pro.append(
                    f"More defensive contribution points: {ra['defcon_hits']} of the last 5 vs {rb['defcon_hits']}"
                )
            elif diff <= -2:
                con.append(
                    f"Fewer defensive contribution points: {ra['defcon_hits']} of the last 5 vs {rb['defcon_hits']}"
                )
    if et in (1, 2):
        ca, cb = inn.get("expected_clean_sheets", 0.0), out.get("expected_clean_sheets", 0.0)
        if ca - cb >= 0.4:
            pro.append(f"More clean sheet chances: {ca:.1f} expected vs {cb:.1f}")
        elif cb - ca >= 0.4:
            con.append(f"Fewer clean sheet chances: {ca:.1f} expected vs {cb:.1f}")
    if "penalties (first choice)" in (inn.get("set_pieces") or "") and "penalties (first choice)" not in (
        out.get("set_pieces") or ""
    ):
        pro.append("Takes penalties")
    if inn["price"].get("tonight") == "rise likely":
        pro.append("Price likely to rise tonight")
    if out["price"].get("tonight") == "fall likely":
        pro.append(f"{out['name']}'s price is likely to fall tonight")
    pro.extend(f"{out['name']}: {r}" for r in out.get("risks", []))
    con.extend(inn.get("risks", []))
    return {"for": pro, "against": con}


# ---- one-for-one swaps ---------------------------------------------------------------------


def team_points(squad: list[int], position: dict[int, int], xp: dict, events: list[int]) -> list[float]:
    """Projected score per gameweek: best legal XI plus the captain's points again, plus the
    solver's small weights for bench cover (so a dead bench slot still counts for a little)."""
    out = []
    for ev in events:
        pts = {p: xp.get(p, {}).get(ev, 0.0) for p in squad}
        _, bench, _, total = opt.best_xi(squad, position, pts)
        cover = sum(w * pts[p] for w, p in zip((opt.BENCH_GK_W, *opt.BENCH_OUTFIELD_W), bench))
        out.append(total + cover)
    return out


def benched(players: dict[int, dict], xp: dict, squad: list[int], out: int, inn: int, ev: int) -> bool:
    """Whether the incoming player would miss the best XI in gameweek ev (so he only adds bench cover)."""
    new = [inn if p == out else p for p in squad]
    position = {p: players[p]["element_type"] for p in new}
    xi, _, _, _ = opt.best_xi(new, position, {p: xp.get(p, {}).get(ev, 0.0) for p in new})
    return inn not in xi


def single_moves(
    players: dict[int, dict],
    xp: dict[int, dict[int, float]],
    squad: list[int],
    selling: dict[int, int],
    bank: int,
    events: list[int],
    sells: set[int] | None = None,
    position: int | None = None,
    max_price: int | None = None,
    pool: int = 25,
) -> list[dict]:
    """Every affordable, legal one-for-one swap, best first by discounted team gain."""
    pos = {pid: p["element_type"] for pid, p in players.items()}
    base = team_points(squad, pos, xp, events)
    clubs = Counter(players[p]["team"] for p in squad)
    owned = set(squad)
    moves = []
    for out in squad:
        if (sells and out not in sells) or (position and pos[out] != position):
            continue
        budget = selling.get(out, players[out]["now_cost"]) + bank
        cap = budget if max_price is None else min(budget, max_price)
        candidates = [
            pid
            for pid, p in players.items()
            if pos[pid] == pos[out]
            and pid not in owned
            and p["now_cost"] <= cap
            and p.get("status") not in ("u", "n")
            and not p.get("removed")
            and clubs[p["team"]] - (players[out]["team"] == p["team"]) < 3
            and sum(xp.get(pid, {}).values()) > 0
        ]
        candidates.sort(key=lambda pid: -sum(xp.get(pid, {}).values()))
        for pid in candidates[:pool]:
            pts = team_points([pid if q == out else q for q in squad], pos, xp, events)
            gain = [a - b for a, b in zip(pts, base)]
            moves.append(
                {
                    "out": out,
                    "in": pid,
                    "gain": round(sum(gain), 2),
                    "gain_next": round(gain[0], 2),
                    "score": round(sum(g * DECAY**i for i, g in enumerate(gain)), 2),
                    "bank_after": budget - players[pid]["now_cost"],
                }
            )
    moves.sort(key=lambda m: (-m["score"], -m["gain"]))
    return moves


def move_threshold(free_transfers: int, made: int) -> tuple[float, bool]:
    """Minimum discounted gain for the next move, and whether it costs a hit."""
    if made >= free_transfers:
        return HIT_COST + HIT_MARGIN, True
    # at the five-transfer cap an unused transfer is lost, so the first one costs nothing
    if made == 0 and free_transfers >= MAX_FREE_TRANSFERS:
        return 0.5, False
    return FT_VALUE, False


def suggest_moves(
    players: dict[int, dict],
    xp: dict[int, dict[int, float]],
    squad: list[int],
    selling: dict[int, int],
    bank: int,
    events: list[int],
    free_transfers: int,
    sells: set[int] | None = None,
    position: int | None = None,
    max_price: int | None = None,
    max_hits: int = 1,
) -> list[dict]:
    """Apply the best swap, re-rank, repeat while each move clears its bar."""
    squad, selling, bank = list(squad), dict(selling), bank
    bought: set[int] = set()
    plan: list[dict] = []
    while len(plan) < free_transfers + max_hits:
        moves = [
            m
            for m in single_moves(players, xp, squad, selling, bank, events, sells, position, max_price)
            if m["out"] not in bought
        ]
        if not moves:
            break
        best = moves[0]
        need, hit = move_threshold(free_transfers, len(plan))
        if best["score"] < need:
            break
        alternatives = [m for m in moves if m["out"] == best["out"] and m["in"] != best["in"]][:3]
        plan.append({**best, "hit": hit, "alternatives": alternatives})
        squad = [best["in"] if q == best["out"] else q for q in squad]
        selling[best["in"]] = players[best["in"]]["now_cost"]
        bank = best["bank_after"]
        bought.add(best["in"])
        if sells:
            sells = sells - {best["out"]}
            if not sells:
                break
    return plan


# ---- chips ---------------------------------------------------------------------------------


def schedule_chips(
    gains: dict[str, dict[int, float]],
    must_use: set[str],
    benchmark: dict[str, float],
    fixed: dict[str, int] | None = None,
) -> tuple[dict[str, int], float]:
    """At most one chip per gameweek, maximising the projected gain.

    gains[chip][gw] is the gain from playing the chip that week (only weeks in its window).
    A chip in must_use expires inside the horizon, so any gain beats losing it; other chips are
    only scheduled when they reach their benchmark, otherwise they are better held.
    `fixed` pins chips to weeks (e.g. a Wildcard now).
    """
    fixed = dict(fixed or {})
    chips = [c for c in gains if c not in fixed and gains[c]]

    def weeks(chip: str) -> list[int | None]:
        return [None] + [
            ev
            for ev, g in gains[chip].items()
            if ev not in fixed.values() and (chip in must_use or g >= benchmark.get(chip, 0.0))
        ]

    best: dict[str, int] = {}
    best_total = float("-inf")
    for combo in itertools.product(*(weeks(c) for c in chips)):
        used = [ev for ev in combo if ev is not None]
        if len(used) != len(set(used)):
            continue
        total = sum(gains[c][ev] for c, ev in zip(chips, combo) if ev is not None)
        if total > best_total + 1e-9:
            best_total = total
            best = {c: ev for c, ev in zip(chips, combo) if ev is not None}
    fixed_total = sum(gains.get(c, {}).get(ev, 0.0) for c, ev in fixed.items())
    return {**fixed, **best}, round(fixed_total + max(best_total, 0.0), 2)
