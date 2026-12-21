"""Multi-gameweek squad / transfer optimiser (mixed-integer program, PuLP + CBC).

Formulation follows solioanalytics/open-fpl-solver and SaafirHale/fpl-optimizer:
for every gameweek in the horizon choose squad (2 GKP / 5 DEF / 5 MID / 3 FWD,
max 3 per club), starting XI (1 GKP, >=3 DEF, >=2 MID, >=1 FWD), captain, vice
and an ordered bench, with transfers, bank and free-transfer roll-over:

    F[g+1] = min(5, max(0, F[g] - T[g]) + 1),   hits[g] >= T[g] - F[g]

A Wildcard or Free Hit week uses that week's new free transfer and keeps the banked
ones, so F[g+1] = F[g] after a chip week.

Objective (decay d, default 0.9):
    sum_g d^g * ( sum_p xp[p,g] * (xi + captain + 0.05*vice + bench weights) - 4 * hits[g] )
    + 1.5 * free transfers left at the end

In a planned Bench Boost week every bench player counts in full.

Simplifications (stated so answers can mention them): future prices are fixed at
today's price, a player sold during the plan isn't bought back, and bench weights
approximate autosub value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pulp

POS_COUNT = {1: 2, 2: 5, 3: 5, 4: 3}
XI_MIN = {1: 1, 2: 3, 3: 2, 4: 1}
XI_MAX = {1: 1, 2: 5, 3: 5, 4: 3}
BENCH_OUTFIELD_W = (0.15, 0.05, 0.01)
BENCH_GK_W = 0.02
VICE_W = 0.05


@dataclass
class Options:
    horizon_events: list[int]
    free_transfers: int = 1
    bank: int = 0  # tenths of £m
    max_transfers_per_gw: int = 2
    hit_cost: float = 4.0
    decay: float = 0.9
    ft_value: float = 1.5
    wildcard_now: bool = False
    pool_per_position: int = 30
    lock: set[int] = field(default_factory=set)
    ban: set[int] = field(default_factory=set)
    bench_boost: set[int] = field(default_factory=set)  # gameweeks where the whole bench scores
    time_limit: int = 60


@dataclass
class GwPlan:
    event: int
    buy: list[int]
    sell: list[int]
    xi: list[int]
    bench: list[int]  # order: GK, then outfield 1..3
    captain: int
    vice: int
    hits: int
    free_transfers_before: int
    xp_xi: float  # incl. captain double
    bank_after: int


@dataclass
class Plan:
    status: str
    gameweeks: list[GwPlan]
    objective: float


def _var(m: pulp.LpProblem, name: str, lb=None, ub=None, cat: str = "Continuous"):
    """Create a variable on PuLP 2.x/3.x (LpVariable) and 4.x (problem.add_variable)."""
    if hasattr(m, "add_variable"):
        return m.add_variable(name, lowBound=lb, upBound=ub, cat=cat)
    return pulp.LpVariable(name, lowBound=lb, upBound=ub, cat=cat)


def _solver(time_limit: float):
    """HiGHS (via highspy) first, then CBC bundled with older PuLP."""
    available = pulp.listSolvers(onlyAvailable=True)
    for name in ("HiGHS", "PULP_CBC_CMD", "HiGHS_CMD", "COIN_CMD"):
        if name in available:
            return pulp.getSolver(name, msg=False, timeLimit=time_limit)
    raise RuntimeError("no MILP solver available: pip install highspy")


def best_xi(
    squad: list[int], position: dict[int, int], points: dict[int, float]
) -> tuple[list[int], list[int], int, float]:
    """Best legal XI for one gameweek from a 15-man squad (1 GK, >=3 DEF, >=2 MID, >=1 FWD).

    Greedy is optimal here: fill each position's minimum with its best players, then take the best
    remaining outfielders under the per-position maximum. Returns (xi, bench in order [GK first],
    captain, points incl. captain).
    """
    by = {
        e: sorted((p for p in squad if position[p] == e), key=lambda p: -points.get(p, 0.0))
        for e in (1, 2, 3, 4)
    }
    xi = by[1][:1] + by[2][: XI_MIN[2]] + by[3][: XI_MIN[3]] + by[4][: XI_MIN[4]]
    rest = sorted(
        (p for e in (2, 3, 4) for p in by[e][XI_MIN[e] :]),
        key=lambda p: -points.get(p, 0.0),
    )
    count = {e: sum(1 for p in xi if position[p] == e) for e in (2, 3, 4)}
    for p in rest:
        if len(xi) == 11:
            break
        if count[position[p]] < XI_MAX[position[p]]:
            xi.append(p)
            count[position[p]] += 1
    bench = by[1][1:] + sorted(
        (p for p in squad if p not in xi and position[p] != 1), key=lambda p: -points.get(p, 0.0)
    )
    captain = max(xi, key=lambda p: points.get(p, 0.0)) if xi else 0
    total = sum(points.get(p, 0.0) for p in xi) + points.get(captain, 0.0)
    return xi, bench, captain, round(total, 2)


def optimise(
    players: dict[int, dict],
    xp: dict[int, dict[int, float]],
    squad: list[int],
    selling: dict[int, int],
    opts: Options,
) -> Plan:
    events = opts.horizon_events
    G = range(len(events))
    init = set(squad)

    # candidate pool: best per position by horizon xP + current squad + locks
    pool: set[int] = set(init) | set(opts.lock)
    for et in POS_COUNT:
        cands = [
            pid
            for pid, p in players.items()
            if p["element_type"] == et
            and pid not in opts.ban
            and p.get("status") != "u"
            and not p.get("removed")
        ]
        cands.sort(key=lambda pid: sum(xp.get(pid, {}).values()), reverse=True)
        pool.update(cands[: opts.pool_per_position])
        # best value and cheapest options too, so a budget squad is always possible
        playing = [pid for pid in cands if sum(xp.get(pid, {}).values()) > 0] or cands
        by_value = sorted(
            playing, key=lambda pid: sum(xp.get(pid, {}).values()) / players[pid]["now_cost"], reverse=True
        )
        pool.update(by_value[: opts.pool_per_position // 2])
        pool.update(sorted(playing, key=lambda pid: players[pid]["now_cost"])[: POS_COUNT[et] + 3])
    P = sorted(pool)
    cost = {p: players[p]["now_cost"] for p in P}
    sell_price = {p: selling.get(p, cost[p]) for p in P}
    x = {(p, g): xp.get(p, {}).get(events[g], 0.0) for p in P for g in G}
    et = {p: players[p]["element_type"] for p in P}
    team = {p: players[p]["team"] for p in P}

    m = pulp.LpProblem("fpl", pulp.LpMaximize)

    def B(name):
        return {(p, g): _var(m, f"{name}_{p}_{g}", cat="Binary") for p in P for g in G}

    sq, xi, cap, vc, buy, sell = B("sq"), B("xi"), B("cap"), B("vc"), B("buy"), B("sell")
    bench = {k: B(f"b{k}") for k in range(4)}  # 0 = bench GK, 1..3 outfield order
    ft = {i: _var(m, f"ft_{i}", 0, 5, "Integer") for i in range(len(events) + 1)}
    hits = {g: _var(m, f"hits_{g}", 0, None, "Integer") for g in G}
    bank = {g: _var(m, f"bank_{g}", 0, None) for g in G}

    m += ft[0] == max(0, min(5, opts.free_transfers))
    for g in G:
        for p in P:
            prev = (1 if p in init else 0) if g == 0 else sq[(p, g - 1)]
            m += sq[(p, g)] == prev + buy[(p, g)] - sell[(p, g)]
            m += buy[(p, g)] + sell[(p, g)] <= 1
            if p in init:
                m += buy[(p, g)] == 0
            m += xi[(p, g)] <= sq[(p, g)]
            m += cap[(p, g)] + vc[(p, g)] <= xi[(p, g)]
            m += xi[(p, g)] + pulp.lpSum(bench[k][(p, g)] for k in range(4)) == sq[(p, g)]
            if et[p] == 1:
                for k in (1, 2, 3):
                    m += bench[k][(p, g)] == 0
            else:
                m += bench[0][(p, g)] == 0
            if p in opts.lock:
                m += sq[(p, g)] == 1
        for e, n in POS_COUNT.items():
            m += pulp.lpSum(sq[(p, g)] for p in P if et[p] == e) == n
            m += pulp.lpSum(xi[(p, g)] for p in P if et[p] == e) >= XI_MIN[e]
            m += pulp.lpSum(xi[(p, g)] for p in P if et[p] == e) <= XI_MAX[e]
        for t in set(team.values()):
            m += pulp.lpSum(sq[(p, g)] for p in P if team[p] == t) <= 3
        m += pulp.lpSum(xi[(p, g)] for p in P) == 11
        m += pulp.lpSum(cap[(p, g)] for p in P) == 1
        m += pulp.lpSum(vc[(p, g)] for p in P) == 1
        for k in range(4):
            m += pulp.lpSum(bench[k][(p, g)] for p in P) == 1
        prev_bank = opts.bank if g == 0 else bank[g - 1]
        m += bank[g] == prev_bank + pulp.lpSum(sell_price[p] * sell[(p, g)] for p in P) - pulp.lpSum(
            cost[p] * buy[(p, g)] for p in P
        )
        n_tr = pulp.lpSum(buy[(p, g)] for p in P)
        if g == 0 and opts.wildcard_now:
            m += hits[g] == 0
            m += ft[g + 1] <= ft[g]  # the chip uses this week's free transfer; banked ones are kept
        else:
            m += n_tr <= opts.max_transfers_per_gw
            m += hits[g] >= n_tr - ft[g]
            m += ft[g + 1] <= ft[g] - n_tr + hits[g] + 1
        m += ft[g + 1] >= 1

    obj = []
    for g in G:
        w = opts.decay**g
        boost = events[g] in opts.bench_boost
        for p in P:
            if boost:
                bench_val = pulp.lpSum(bench[k][(p, g)] for k in range(4))
            else:
                bench_val = BENCH_GK_W * bench[0][(p, g)] + pulp.lpSum(
                    BENCH_OUTFIELD_W[k - 1] * bench[k][(p, g)] for k in (1, 2, 3)
                )
            obj.append(w * x[(p, g)] * (xi[(p, g)] + cap[(p, g)] + VICE_W * vc[(p, g)] + bench_val))
            obj.append(-0.001 * buy[(p, g)])  # break ties toward fewer moves
        obj.append(-w * opts.hit_cost * hits[g])
    obj.append(opts.ft_value * ft[len(events)])
    m += pulp.lpSum(obj)

    res = m.solve(_solver(opts.time_limit))
    if hasattr(pulp, "LpStatus"):  # PuLP < 4
        status = pulp.LpStatus[m.status]
    else:
        status = getattr(getattr(res, "status", None), "name", str(res))
    if status not in ("Optimal", "TimeLimit", "Not Solved") or pulp.value(m.objective) is None:
        return Plan(status, [], 0.0)

    val = lambda v: round(v.value() or 0)  # noqa: E731
    if not any(val(xi[(p, 0)]) for p in P):  # time limit hit before any feasible solution
        return Plan(status, [], 0.0)
    plans = []
    for g in G:
        xi_ids = [p for p in P if val(xi[(p, g)])]
        bench_ids = [next(p for p in P if val(bench[k][(p, g)])) for k in range(4)]
        c = next(p for p in P if val(cap[(p, g)]))
        v = next(p for p in P if val(vc[(p, g)]))
        plans.append(
            GwPlan(
                event=events[g],
                buy=[p for p in P if val(buy[(p, g)])],
                sell=[p for p in P if val(sell[(p, g)])],
                xi=sorted(xi_ids, key=lambda p: (et[p], -x[(p, g)])),
                bench=bench_ids,
                captain=c,
                vice=v,
                hits=val(hits[g]),
                free_transfers_before=val(ft[g]),
                xp_xi=round(sum(x[(p, g)] for p in xi_ids) + x[(c, g)], 2),
                bank_after=round(bank[g].value() or 0),
            )
        )
    return Plan(status, plans, round(pulp.value(m.objective) or 0, 2))


def selling_price(purchase: int, current: int) -> int:
    """FPL rule (tenths of £m): you keep half of any rise, rounded down; falls are taken in full."""
    if current <= purchase:
        return current
    return purchase + (current - purchase) // 2


def free_transfers_from_history(history: dict, next_event: int) -> int:
    """Estimate free transfers available for next_event from a manager's public history.

    F starts at 1 before GW2 (GW1 transfers are unlimited), then
    F[next] = min(5, max(0, F - T) + 1); a Wildcard/Free Hit week uses that week's new
    transfer and keeps the banked ones, so F is unchanged.
    FPL sometimes grants extra transfers (e.g. tournament top-ups) that this can't see,
    so the answer is an estimate and users can override it.
    """
    chips = {c["event"]: c["name"] for c in history.get("chips", [])}
    by_event = {h["event"]: h for h in history.get("current", [])}
    if not by_event:
        return 1
    start = min(by_event)
    f = 1
    for ev in range(start + 1, next_event):
        h = by_event.get(ev)
        t = h["event_transfers"] if h else 0
        if chips.get(ev) in ("wildcard", "freehit"):
            continue
        f = min(5, max(0, f - t) + 1)
    return f
