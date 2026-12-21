# How the numbers are made

Everything here lives in [`projections.py`](../src/pl_agent/projections.py) (expected points), [`optimizer.py`](../src/pl_agent/optimizer.py) (transfers, captain, bench, chips) and [`tools/fpl.py`](../src/pl_agent/tools/fpl.py) (sorting and chip advice). The language model never computes any of this. It calls tools and explains the results.

## Expected points (xP)

The approach follows public FPL modelling practice: Poisson team-strength models (Maher 1982, Dixon & Coles 1997), FPL Review's minutes ("xMins") approach, solioanalytics/open-fpl-solver, and SaafirHale/fpl-optimizer. Each player's xP for each fixture is the sum of components, scored with the **live FPL scoring rules** read from `game_config`. Rule changes, such as 2025/26 defensive contributions, are picked up automatically.

### 1. Team strength

- For every finished gameweek, a team's xG is the sum of its players' xG from FPL's live data.
- Attack rating: 70% xG + 30% goals scored. Defence rating: 70% xG conceded + 30% goals conceded.
- Ratings are recency-weighted (half-life 10 matches), shrunk toward the league average (6 matches of prior) and normalised so the average team is 1.0.
- Home advantage is measured from this season's results and shrunk toward 1.15 (50 matches of prior).
- Expected goals in a fixture: `λ_home = μ · A_home · D_away · √h` and `λ_away = μ · A_away · D_home / √h`, where μ is the league goal rate.
- Clean-sheet probability is `exp(−λ_against)`.

### 2. Minutes

Selection risk is the biggest source of FPL error, so minutes get their own model:

- P(start), P(60+ | start), P(sub appearance) and minutes when starting/subbing are recency-weighted with a half-life of 4 team matches, counted from the day the player joined the club.
- **Absences aren't rotation.** A run of 3+ zero-minute matches followed by a start counts as injury or suspension and is removed from the sample. So is a trailing zero run while FPL flags the player as injured, doubtful or suspended. A single benching is kept, because that is real rotation risk.
- Availability per fixture comes from FPL's `chance_of_playing_next_round` and status. When the news gives a return date ("Expected back 27 Dec", "Suspended until 30 Dec"), fixtures before it are 0 and fixtures after it are 85% for injuries. Doubtful players recover gradually over the following weeks.

### 3. Per-90 rates

- Goal rate: 85% xG + 15% actual goals per 90 (xG predicts future goals better than goals do; a little finishing signal is kept). Assists work the same way with xA.
- Also saves, defensive-contribution threshold hits (DEF ≥ 10 CBIT, MID/FWD ≥ 12 CBIRT per match), yellow and red cards.
- Recency-weighted (half-life 10 matches) and shrunk toward the position average with 3 × 90 minutes of prior, so a player with 120 good minutes isn't projected like an elite starter.
- Bonus: points per appearance, shrunk with 5 appearances of prior, then scaled by fixture (attacking returns for MID/FWD, clean-sheet odds for GK/DEF).

### 4. Points per fixture

| Component | Formula |
|---|---|
| Appearance | `1 · P(appear) + 1 · P(60+)` |
| Goals | `pts_goal[pos] · rate_g · E[min]/90 · opponent factor` |
| Assists | `pts_assist · rate_a · E[min]/90 · opponent factor` |
| Clean sheet | `pts_cs[pos] · P(60+) · exp(−λ_against)` |
| Goals conceded | `−1 · P(60+) · E[⌊N/2⌋]`, N ~ Poisson(λ_against) (GK/DEF) |
| Saves | `P(start) · E[⌊S/3⌋]`, S ~ Poisson(save rate × opponent) (GK) |
| Defensive contribution | `2 · min(0.95, hit rate · E[min]/90)` |
| Bonus, cards | per-appearance / per-90 rates |

The opponent factor is `λ_for / (μ · A_team)`: how much easier or harder this fixture is than the team's average one. Double gameweeks add fixtures; blank gameweeks score 0. FPL's own `ep_next` is shown next to our projection for comparison, but it is never blended in.

### Validation

`pl-agent backtest` rebuilds the model using only data from before each gameweek, then compares it with the points actually scored. The baseline is "form", the average points over the last 4 gameweeks. 2026/27, GW8–15, about 330 relevant players per gameweek:

| | Model | Form baseline |
|---|---|---|
| Mean absolute error | **2.07** | 2.22 |
| Correlation with actual points | **0.30** | 0.24 |
| Avg actual points of each method's top 20 | **4.97** | 3.88 |

The model won on all three measures in every gameweek. A grid search over 81 combinations of the half-lives and shrinkage constants moved the correlation by at most 0.005, so the research defaults are kept rather than tuned to a few weeks. Single-gameweek FPL points are very noisy: even perfect knowledge of the top 20 averages only about 11 points.

Historical injury flags aren't published, so the backtest treats everyone as available. That understates the model's live accuracy.

## Sorting (`best_players`)

| sort_by | Meaning | Why |
|---|---|---|
| `xp` | projected points over the horizon (default 5 GWs) | the standard planning metric |
| `xp_next` | projected points next gameweek | short-term picks |
| `value` | `(xP − 2 · fixtures) / price` | "value added per million": points above the 2-pt appearance baseline any starter gets, so cheap non-returners don't dominate |
| `points_per_million` | season points / price | the classic metric, for comparison |
| `differential` | `xP · (1 − ownership)`, players under 10% owned | your rank moves with what you score that others don't, so a differential's worth scales with how few own it |
| `form`, `total_points`, `points_per_game`, `xgi_per_90` (min 450 min), `ownership`, `transfers_in`, `bonus`, `defensive_contribution`, `cheapest` | as named | |
| `price_rise` | FPL's own price-change progress | |

Ties break on projected points, then season points. Unavailable players (status u/n, or injured with zero projection) are excluded unless asked for.

## Transfers, captain and bench (`plan_transfers`)

A multi-gameweek mixed-integer program (PuLP with the HiGHS solver), following the approach of the open FPL solvers:

- **Decisions per gameweek:** squad (2 GK, 5 DEF, 5 MID, 3 FWD, max 3 per club), starting XI (1 GK, 3–5 DEF, 2–5 MID, 1–3 FWD), captain, vice-captain, ordered bench, buys and sells.
- **Objective:** XI xP + captain xP + small weights for vice (0.05) and bench (0.15/0.05/0.01 outfield, 0.02 GK, for autosub value). Future weeks are discounted by 0.9 per week; each hit costs 4; each unused free transfer at the end is worth 1.5 points. Ties lean toward fewer moves.
- **Money:** selling price is the purchase price plus half the rise, rounded down to £0.1m (`purchase + ⌊(now − purchase)/2⌋`). Purchase prices come from the manager's public transfer history. Prices are assumed fixed over the horizon.
- **Free transfers:** `F_next = min(5, max(0, F − transfers) + 1)`. In a Wildcard or Free Hit week that week's new transfer is used by the chip and the banked ones carry over, so `F_next = F`. The starting count is estimated from public history; FPL's occasional extra grants aren't visible, so it can be overridden.
- **Bench Boost weeks** (`chip_advice` asks for this when planning a Wildcard before a Bench Boost): bench players count in full.
- **Candidates:** the best 30 per position by xP, plus the best value and cheapest playing options (so a legal budget squad always exists), plus the current squad and any `keep` players.
- The result is compared with making no transfers, so "roll the transfer" is a visible option.
- For the first gameweek each move comes with the evidence below and the top 3 captain options.

## Transfer advice (`transfer_advice`)

One-for-one swaps you can explain, built on the same projections ([`advice.py`](../src/pl_agent/advice.py)):

- **Gain** of a swap = the team's projected score with it minus without it, summed over the horizon: best XI + captain each week, plus the bench weights above. Ranking discounts later weeks by 0.9.
- **Moves are picked one at a time**, each given the ones before. A free transfer must gain at least 1.5 (the value of keeping it); with 5 banked, the first one only needs 0.5, since an unused transfer is lost. A −4 hit must gain 6. At most one hit is suggested.
- **Evidence for each player:** fixtures with FPL's difficulty (FDR), team xG and clean-sheet odds; last 5 club games (points, minutes, starts, goals, assists, xGI, bonus, clean sheets, defensive-contribution hits); season totals; penalty and set-piece duty; price change and tonight's predicted move; ownership.
- **For and against** come from that evidence: projection, fixture difficulty, form, attacking threat, starts, defensive contributions, clean sheets, penalties, price. Risks are flagged: injury and news, start chance under 75%, blanks, one yellow card away from a ban, and an average FDR of 3.8 or worse.
- **Squad review:** every player with his projection, fixtures, last-5 points, flags and best single swap, weakest first.
- Chips that expire inside the horizon are flagged, because a Wildcard replaces these moves.

## Captaincy (`captain_picks`)

Ranked by next-gameweek xP. Also shown: P(start), the chance of a goal or assist (`1 − exp(−(xG + xA))`), clean-sheet odds for defenders, ownership and FPL's own projection. Captain the top projection unless you're chasing rank and a low-owned option is close.

## Chips (`chip_advice`)

For each gameweek in the horizon, with the user's current squad:

- **Bench Boost** gain = xP of the 4 bench players. Worth it at about 15+, typically in a double gameweek.
- **Triple Captain** gain = the captain's xP. Worth it at about 11+, typically a premium with a double gameweek.
- **Free Hit** gain = best one-week squad within your selling value minus your best XI. Worth it at about 12+, typically in a blank gameweek.
- **Wildcard** gain = optimised plan with a wildcard now minus the normal transfer plan over the horizon. Worth it at about 15+.

Chip windows (two halves of the season) and chips already used come from the public history. The benchmarks are community rules of thumb, and the output says so.

**Chips that expire inside the horizon** (for example all four first-half chips before the GW19 deadline) get one schedule instead of separate advice: at most one chip per gameweek, chosen to maximise the total projected gain, with a Wildcard only considered for the next gameweek. Chips played after a Wildcard are scored with the Wildcard squad, and when a Bench Boost follows, a second Wildcard squad is built with the bench counting in full. A chip that can't fit is reported as lost rather than silently dropped.

## Known limits

- Prices are held fixed in multi-week plans.
- No lineup leaks or press-conference news beyond what FPL's `news` field says.
- Set-piece duties are shown (`player_profile`, `transfer_advice`) but only enter the model through the player's past xG/xA.
- Projections are estimates. The tools say so, and so should the agent.
