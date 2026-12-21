# FPL rules (stable parts)

Live values (points per action, chip windows, squad limits, budget) are read from the FPL API by the `fpl_rules` tool. This file covers how the rules work.
Official rules: https://fantasy.premierleague.com/help/rules

## Squad
- 15 players: 2 goalkeepers, 5 defenders, 5 midfielders, 3 forwards.
- Starting budget £100.0m. At most 3 players from any one Premier League club.
- Each gameweek you pick 11 starters in a legal formation: 1 goalkeeper, at least 3 defenders, at least 2 midfielders and at least 1 forward.

## Captain and vice-captain
- Your captain's points are doubled (tripled with Triple Captain).
- If the captain plays 0 minutes, the vice-captain's points are doubled instead.

## Automatic substitutions
- If a starter plays 0 minutes, he is replaced by the first eligible bench player, in your bench order, as long as the formation stays legal.
- The substitute goalkeeper can only replace the starting goalkeeper.

## Transfers
- You get 1 free transfer per gameweek. Unused free transfers roll over, up to a maximum of 5.
- Each extra transfer costs 4 points (a "hit").
- Wildcard and Free Hit don't use up your saved free transfers, but you don't gain one that week either: you keep the same number for the next gameweek.
- Transfers before the first gameweek deadline are unlimited and free.

## Suspensions
- Premier League yellow-card bans: 5 yellows by the club's 19th league match means a 1-match ban; 10 by the 32nd, 2 matches; 15, 3 matches.
- A red card is a ban of at least 1 match. Suspended players score 0 and are flagged in FPL.

## Player prices
- Prices change during the season based on transfers in and out. FPL publishes a price-change predictor.
- Selling price: if a player's price has risen since you bought him, you get half the rise back (rounded down to £0.1m). If it has fallen, you lose the full fall.

## Chips
- Wildcard: unlimited free transfers for one gameweek; the changes are permanent.
- Free Hit: unlimited free transfers for one gameweek; your squad goes back to how it was at the next deadline.
- Bench Boost: your bench players' points also count for one gameweek.
- Triple Captain: your captain scores triple instead of double for one gameweek.
- There are two of each chip: one set for the first half of the season and one for the second half (windows are listed by `fpl_rules`). Only one chip can be played per gameweek.

## Scoring overview
- Playing up to 59 minutes: 1 point. 60 minutes or more: 2 points.
- Goals: points depend on position (goalkeepers and defenders score the most per goal, forwards the least).
- Assist: 3 points.
- Clean sheet (needs 60+ minutes): goalkeepers and defenders 4, midfielders 1.
- Goalkeepers and defenders lose 1 point for every 2 goals conceded while on the pitch.
- Goalkeepers get 1 point per 3 saves, 5 for a penalty save.
- Penalty miss -2, yellow card -1, red card -3, own goal -2.
- Defensive contributions: 2 points when a defender makes 10 clearances, blocks, interceptions and tackles (CBIT) in a match, or a midfielder or forward makes 12 including ball recoveries (CBIRT). Capped at 2 per match.
- Bonus points: the 3 best players in each match by the Bonus Points System (BPS) get 3, 2 and 1 bonus points. Ties share.

## Gameweeks
- 38 gameweeks. The deadline is normally 90 minutes before the first kick-off of the gameweek.
- Blank gameweek: some teams have no match (often because of cup ties). Double gameweek: some teams play twice.
