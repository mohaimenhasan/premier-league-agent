import random

import pytest

from pl_agent import advice as adv
from pl_agent import optimizer as opt


def league(seed=1):
    rng = random.Random(seed)
    players, xp, pid = {}, {}, 0
    for team in range(1, 21):
        for pos, n in ((1, 2), (2, 3), (3, 3), (4, 2)):
            for _ in range(n):
                pid += 1
                cost = {1: 45, 2: 50, 3: 70, 4: 75}[pos] + rng.randint(0, 40)
                players[pid] = {"id": pid, "element_type": pos, "team": team, "now_cost": cost}
                base = cost / 20 + rng.random()
                xp[pid] = {1: round(base, 2), 2: round(base * rng.uniform(0.8, 1.2), 2)}
    return players, xp


def check_squad(players, ids, xi, bench, captain):
    assert len(ids) == 15
    counts = {e: sum(1 for p in ids if players[p]["element_type"] == e) for e in (1, 2, 3, 4)}
    assert counts == {1: 2, 2: 5, 3: 5, 4: 3}
    clubs = {}
    for p in ids:
        clubs[players[p]["team"]] = clubs.get(players[p]["team"], 0) + 1
    assert max(clubs.values()) <= 3
    assert len(xi) == 11 and len(bench) == 4 and set(xi) | set(bench) == set(ids)
    xi_pos = [players[p]["element_type"] for p in xi]
    assert xi_pos.count(1) == 1 and xi_pos.count(2) >= 3 and xi_pos.count(3) >= 2 and xi_pos.count(4) >= 1
    assert captain in xi


def test_wildcard_builds_a_legal_squad_within_budget():
    players, xp = league()
    plan = opt.optimise(players, xp, [], {}, opt.Options(horizon_events=[1, 2], bank=1000, wildcard_now=True))
    assert plan.gameweeks
    g = plan.gameweeks[0]
    squad = g.xi + g.bench
    check_squad(players, squad, g.xi, g.bench, g.captain)
    assert sum(players[p]["now_cost"] for p in squad) + g.bank_after == 1000
    assert g.bank_after >= 0
    assert g.hits == 0


def test_injured_player_is_replaced_with_a_free_transfer():
    players, xp = league()
    plan = opt.optimise(players, xp, [], {}, opt.Options(horizon_events=[1], bank=1000, wildcard_now=True))
    g = plan.gameweeks[0]
    squad = g.xi + g.bench
    starter = next(p for p in g.xi if players[p]["element_type"] == 3)
    for ev in xp[starter]:
        xp[starter][ev] = 0.0  # ruled out
    selling = {p: players[p]["now_cost"] for p in squad}
    plan2 = opt.optimise(
        players,
        xp,
        squad,
        selling,
        opt.Options(horizon_events=[1, 2], free_transfers=1, bank=g.bank_after + 300),
    )
    g1 = plan2.gameweeks[0]
    assert starter in g1.sell
    assert g1.hits == 0
    check_squad(players, g1.xi + g1.bench, g1.xi, g1.bench, g1.captain)


def test_no_transfers_allowed_keeps_squad():
    players, xp = league()
    plan = opt.optimise(players, xp, [], {}, opt.Options(horizon_events=[1], bank=1000, wildcard_now=True))
    squad = plan.gameweeks[0].xi + plan.gameweeks[0].bench
    keep = opt.optimise(
        players,
        xp,
        squad,
        {p: players[p]["now_cost"] for p in squad},
        opt.Options(horizon_events=[1, 2], bank=0, max_transfers_per_gw=0),
    )
    for g in keep.gameweeks:
        assert not g.buy and not g.sell
        assert set(g.xi + g.bench) == set(squad)


@pytest.mark.parametrize(
    "purchase,current,expected",
    [(50, 50, 50), (50, 51, 50), (50, 52, 51), (50, 53, 51), (50, 48, 48), (75, 80, 77)],
)
def test_selling_price_keeps_half_of_rises_rounded_down(purchase, current, expected):
    assert opt.selling_price(purchase, current) == expected


def hist(transfers, chips=()):
    return {
        "current": [{"event": e, "event_transfers": t} for e, t in transfers.items()],
        "chips": [{"event": e, "name": n} for e, n in chips],
    }


def test_free_transfers_bank_up_to_five():
    assert opt.free_transfers_from_history(hist({e: 0 for e in range(1, 10)}), 10) == 5


def test_free_transfers_spent_and_hits():
    # GW1 start; GW2 1 FT used -> 1 for GW3; GW3 3 transfers (2 hits) -> 1 for GW4
    assert opt.free_transfers_from_history(hist({1: 0, 2: 1, 3: 3}), 4) == 1
    # roll twice -> 3
    assert opt.free_transfers_from_history(hist({1: 0, 2: 0, 3: 0}), 4) == 3


def test_chip_week_keeps_banked_free_transfers_without_adding_one():
    # 2 FTs at GW3; the Wildcard uses GW3's new transfer and the banked one carries over
    h = hist({1: 0, 2: 0, 3: 14}, chips=[(3, "wildcard")])
    assert opt.free_transfers_from_history(h, 4) == 2
    assert opt.free_transfers_from_history(h, 5) == 3


def test_best_xi_respects_formation_and_picks_captain():
    pos = {
        1: 1,
        2: 1,
        **{i: 2 for i in range(3, 8)},
        **{i: 3 for i in range(8, 13)},
        **{i: 4 for i in range(13, 16)},
    }
    pts = {i: float(i) for i in pos}  # forwards highest
    pts[3] = pts[4] = pts[5] = 0.1  # weak defenders still must start (min 3)
    xi, bench, captain, total = opt.best_xi(list(pos), pos, pts)
    assert len(xi) == 11 and len(bench) == 4
    assert [pos[p] for p in xi].count(2) >= 3
    assert [pos[p] for p in xi].count(4) == 3
    assert captain == 15
    assert bench[0] == 1  # backup keeper first on bench (the better keeper starts)
    assert total == pytest.approx(sum(pts[p] for p in xi) + pts[15])


def small_squad():
    # a 4-4-2 of 4-point players with a 20-point captain, and a bench of zeros (id 7 is the spare defender)
    spec = [(1, 4), (1, 0), (2, 4), (2, 4), (2, 4), (2, 4), (2, 0), (3, 4), (3, 4), (3, 4), (3, 4), (3, 0)]
    spec += [(4, 20), (4, 4), (4, 0)]
    players = {
        i: {"id": i, "element_type": pos, "team": i, "now_cost": 50} for i, (pos, _) in enumerate(spec, 1)
    }
    xp = {i: {1: pts} for i, (_, pts) in enumerate(spec, 1)}
    return players, xp


@pytest.mark.parametrize(
    "better_by,free_transfers,expected",
    [(0.5, 5, "free"), (0.5, 1, None), (5.0, 0, None), (6.0, 0, "hit")],
)
def test_a_move_must_beat_the_value_of_a_free_transfer_or_a_hit(better_by, free_transfers, expected):
    players, xp = small_squad()
    players[16] = {"id": 16, "element_type": 2, "team": 16, "now_cost": 50}
    xp[16] = {1: 4 + better_by}
    squad = list(range(1, 16))
    plan = adv.suggest_moves(players, xp, squad, {p: 50 for p in squad}, 0, [1], free_transfers)
    if expected is None:
        assert plan == []
    else:
        # the dead bench slot goes, so the displaced starter becomes useful cover
        assert [(m["out"], m["in"], m["hit"]) for m in plan] == [(7, 16, expected == "hit")]


def test_benched_spots_a_signing_who_would_not_start():
    players, xp = small_squad()
    players[16] = {"id": 16, "element_type": 2, "team": 16, "now_cost": 50}
    squad = list(range(1, 16))
    xp[16] = {1: 4.5}
    assert not adv.benched(players, xp, squad, 7, 16, 1)
    xp[16] = {1: 1.0}
    assert adv.benched(players, xp, squad, 7, 16, 1)


def test_chip_schedule_plays_one_chip_per_gameweek_and_holds_chips_that_do_not_expire():
    gains = {
        "bboost": {17: 7.1, 18: 16.6, 19: 6.8},
        "3xc": {17: 5.5, 18: 5.9, 19: 5.9},
        "freehit": {17: 4.7, 18: 5.3, 19: 6.7},
    }
    benchmark = {"bboost": 15, "3xc": 11, "freehit": 12}
    plan, total = adv.schedule_chips(gains, set(gains), benchmark, fixed={"wildcard": 17})
    assert plan == {"wildcard": 17, "bboost": 18, "freehit": 19} and total == 23.3
    plan, total = adv.schedule_chips(gains, set(), benchmark, fixed={"wildcard": 17})
    assert plan == {"wildcard": 17, "bboost": 18} and total == 16.6
