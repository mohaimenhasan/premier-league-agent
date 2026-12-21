# Research: a Premier League agent harness

Goal: a Claude Code–style agent that helps people ask better questions about the Premier League and get answers grounded in live data. It covers Fantasy Premier League (FPL), fixtures, results, injuries, stats and team news.

Short answer: **yes, it's possible.** The model doesn't need to "know" live data. The harness gives it tools that fetch live data when it needs it. That's the same way Claude Code reads files instead of memorising your repo.

---

## 1. How live data gets into the model

The model never gets trained on live data. Each turn works like this:

```
user question
  -> harness sends: system prompt + tool list + conversation
  -> model replies with a tool call, e.g. get_player("Saka")
  -> harness runs the tool (HTTP call to the FPL API), trims the result
  -> harness sends the trimmed result back to the model
  -> model answers (or calls another tool)
```

This is called tool calling, and Ollama supports it. On 2026-12-20, `nemotron-3-nano:4b` correctly returned `get_weather {"city":"Seattle"}` through Ollama's `/v1/messages` endpoint.

Two ways to expose the tools:
- **Built into the harness.** Simplest, and the fewest tokens.
- **As an MCP server.** The same tools would then also work in Claude Desktop, VS Code, Copilot and so on. Several FPL MCP servers already exist (see section 4).

---

## 2. Data sources

### Official FPL API (free, no key)
Base: `https://fantasy.premierleague.com/api/`. It's unofficial and undocumented, but it's what the FPL site itself uses. These were probed on 2026-12-20:

| Endpoint | What you get | Notes |
|---|---|---|
| `bootstrap-static/` | All 686 players, 20 teams, 38 gameweeks, chips, game rules | ~1.8 MB. Cached by FPL for 300s, so fetch at most every 5 min |
| `fixtures/` and `fixtures/?event={gw}` | Fixtures, scores, difficulty ratings (FDR), per-match stats | GW16 had 10 fixtures |
| `event/{gw}/live/` | Live points + stats for every player in one call | 686 rows. This is the cheapest way to get live scores |
| `element-summary/{id}/` | One player's history and upcoming fixtures | ~17 KB |
| `entry/{team_id}/` | A manager's team info | Public, no login |
| `entry/{team_id}/event/{gw}/picks/` | A manager's picks for a gameweek | Public |
| `leagues-classic/{id}/standings/` | Mini-league standings | Public |
| `event-status/` | Whether bonus points have been added, and whether points are provisional | Useful during live gameweeks |

Useful player fields that are already in `bootstrap-static`:
- **Price and selection:** `now_cost` (in tenths: 158 = £15.8m), `selected_by_percent`, `transfers_in_event`
- **Form and FPL's own projections:** `form`, `ep_next` / `ep_this` (FPL's expected points)
- **Underlying stats:** `expected_goals`, `expected_assists`, `expected_goal_involvements` and their per-90 versions, `defensive_contribution`
- **Injuries and availability:** `news`, `chance_of_playing_next_round`, `status`
- **Set-piece takers:** `penalties_order`, `corners_and_indirect_freekicks_order`
- **Prices:** `price_change_projections`

There's no published rate limit, so cache aggressively and be polite.

### Premier League official site API (Pulselive)
This is the API that powers premierleague.com. Its data comes from Opta: match events, lineups, about 200 team stats per match, commentary and standings. Host: `sdp-prem-prod.premier-league-prod.pulselive.com`. It's also undocumented. FPL fixtures carry a `pulse_id` that links the two APIs. There's a working reference in `DanielTomaro13/sportsdata-mcp` (`documentation/PremierLeague.md`).

### Paid / keyed APIs (only if needed later)
| Provider | Free tier | Paid | Good for |
|---|---|---|---|
| football-data.org | 12 competitions, 10 calls/min, delayed scores | €12/mo live | Simple fixtures, standings |
| API-Football | 100 requests/day | $19/mo (7,500/day, live every 15s) | Live events, lineups, odds |
| Sportmonks | 2 leagues | from €29/mo | Production apps, xG add-on |
| The Odds API | 500 credits/mo | paid | Betting odds as a strength signal |

### News, injuries, press conferences
- `news` + `chance_of_playing_*` in FPL `bootstrap-static` covers most FPL use cases.
- premierleague.com publishes an injury roundup for all clubs.
- starting11.com aggregates press conferences and team news from club sources.
- Club and BBC Sport RSS feeds work for headlines. Check each site's terms before scraping.

---

## 3. Legal / terms (read before going public)

The FPL API is public, but the Premier League hasn't granted permission to use it. A compliance write-up (`Jellman86/autoFPL`, `docs/compliance/fpl-terms-boundary.md`) lists these as off-limits:
- Collecting FPL passwords or cookies, or automating a user's account (auto transfers, captain changes, chips)
- Commercial redistribution of FPL data without rights
- Claiming the access is official

**Safe default:** personal / non-commercial use, read-only, public endpoints only, cache responses, never log in as the user. Ask for their public team ID instead. Revisit this if it ever becomes a product.

---

## 4. Prior art worth reading (don't reinvent)

| Repo | What it is | Use it for |
|---|---|---|
| `fantasypl/mcp` | Go MCP server: captaincy, transfers, fixture difficulty, differentials, price predictions, mini-leagues | Tool ideas and naming |
| `pmc-a/fpl-mcp-server` | Smaller MCP: player search (fuzzy), compare, gameweek status, manager team | Minimal tool set to copy |
| `SaafirHale/fpl-optimizer` | Expected-points model + PuLP integer program for squad/transfers/captain/chips, backtested (beat form-based picks: 2,005 vs 1,894 pts in 2025/26) | The "optimize" brain. The model calls the solver instead of doing maths |
| `sertalpbilal/fpl_optimized` | Well-known optimizer | Reference only. **Commercial use needs a license** |
| `ahwurm/localharness` | Open-source agent harness built for local LLMs (Ollama etc.), YAML agents, MCP, permission gate | Harness design reference |
| Vercel Academy "Build an AI agent harness" | Course: tool loop, tool design, system prompts, context pruning, subagents | How to build the loop |

Key idea: **the LLM should not do the optimisation itself.** Small models are bad at maths and budget constraints. Let a solver (integer programming) pick the squad, and have the LLM ask clarifying questions, call tools, and explain the result.

---

## 5. What "optimize their questions" can mean

There are two jobs, and the harness should do both:
1. **Sharpen the question.** "Who should I captain?" turns into: which gameweek, whose team (team ID), how much risk they want (template pick vs differential), and how far ahead to plan. The agent asks one or two short follow-ups instead of guessing.
2. **Optimise the decision.** Transfers, captain, bench order, chip timing, budget, all using live data plus the solver.

Example flow:
```
User: should I sell Saka?
Agent: [get_player Saka] -> news "Thigh injury - Expected back 27 Dec", chance 0%
       [get_my_team 123456] -> owns Saka, £0.4m in bank, 1 free transfer
       [optimize_transfers horizon=3] -> best swap + projected gain
Agent: Saka is out until about 27 Dec, so he misses GW17. Best like-for-like
       is X (+4.1 pts over 3 GWs). If you have no other issues, hold the
       transfer until next week.
```

---

## 6. Running it on this PC (hardware reality)

Measured on 2026-12-20 (i7-8700, 16 GB RAM, no usable GPU, Ollama CPU-only):

| Model | Prompt read | Reply speed |
|---|---|---|
| `nemotron-3-nano:4b` | ~31 tok/s | ~9 tok/s |

Claude Code sends about 16,800 tokens of system prompt, which takes roughly 9 minutes before the first word. **Our harness must be tiny:**
- System prompt + tool definitions under ~2,000 tokens, so the first reply takes about a minute, and later turns are faster because of Ollama's prompt cache.
- Tools return **pre-digested, small** results. Never send raw `bootstrap-static` (1.8 MB). Return the 5–10 rows that matter.
- Few tools (about 6–8), each with a short description.
- Make the model pluggable. Use the local 4B model for dev/offline, and an Ollama `:cloud` model or a hosted API for real speed. Ollama's OpenAI-compatible `/v1/chat/completions` and Anthropic-compatible `/v1/messages` both work, so switching is just a config change.

---

## 7. Proposed shape (for when we start coding)

- **Language:** TypeScript (Node) or Python. Python is better if we reuse PuLP/pandas for the optimiser; TypeScript is better for a polished terminal UI.
- **Pieces:**
  1. `data/` – FPL + Pulselive clients with on-disk cache (5 min for bootstrap, 60s for live during matches).
  2. `tools/` – about 6–8 tools: `search_player`, `get_player`, `get_fixtures`, `get_live_gameweek`, `get_my_team`, `get_league`, `optimize_transfers`, `team_news`.
  3. `agent/` – the loop: model call, tool call, trim, repeat. Includes a step limit and context pruning.
  4. `cli/` – terminal chat (like Claude Code).
  5. Optional: expose `tools/` as an MCP server too.
- **Milestones:** (1) data clients + cache, (2) 3 tools + agent loop on the local 4B model, (3) solver tool, (4) MCP server, (5) live match mode.

## 8. Decisions (2026-12-20)

- **Public, open source, anyone can install it.**
- **Scope: anything Premier League.** That includes FPL, results, fixtures, table, players, stats, injuries, transfers news, history, rules and live matches. FPL is one skill among several.

### What "public and installable" changes

**No hosted service.** Each user runs their own copy against public endpoints, the same model `fantasypl/mcp` uses. That keeps us out of "redistributing FPL data". We ship code, not data.
- No API keys required for the core features (FPL + Pulselive are keyless).
- Optional keyed sources (API-Football, odds) are opt-in via env vars, and each user brings their own key.
- Cache on the user's machine, respect limits, and send a clear User-Agent.
- README disclaimer: not affiliated with the Premier League or FPL; personal, non-commercial use; read-only.
- License: MIT for our code. Don't vendor `sertalpbilal/fpl_optimized` (commercial restrictions); write our own solver or use MIT/BSD-licensed code.

**Bring your own model.** Most users won't have a GPU, so the model must be a config choice:
- Ollama local (default for privacy/offline, e.g. `nemotron-3-nano:4b`)
- Ollama `:cloud` models
- Any OpenAI-compatible or Anthropic-compatible API with the user's own key

Both Ollama APIs (`/v1/chat/completions`, `/v1/messages`) cover all of these, so one provider layer is enough.

**Install in one command.** Options:
| Ecosystem | Install | Notes |
|---|---|---|
| Python | `pipx install premier-league-agent` / `uvx premier-league-agent` | Best for the solver (PuLP ships CBC binaries), pandas for stats |
| Node | `npm i -g premier-league-agent` / `npx` | Best terminal UI libs (Ink); solver via `javascript-lp-solver` or `highs` WASM |

Also ship the tools as an **MCP server** (`premier-league-agent mcp`), so people can use them from Claude Desktop, VS Code, Copilot, Cursor and similar apps without our chat UI. This gets the most reach for the least extra work.

### "Anything Premier League" = a skill per domain
Keep the core prompt tiny and load domain instructions only when needed:

| Skill | Tools | Data |
|---|---|---|
| FPL | `search_player`, `get_player`, `get_my_team`, `get_league`, `optimize_transfers`, `captain_picks` | FPL API |
| Matches | `get_fixtures`, `get_live_match`, `get_match_events`, `get_lineups` | FPL `event/live`, Pulselive |
| Table & form | `get_table`, `get_team_form` | Pulselive / football-data.org |
| Players & stats | `get_player_stats`, `compare_players` | FPL + Pulselive (Opta) |
| News & injuries | `get_injuries`, `get_team_news` | FPL `news` fields, premierleague.com |
| Rules & history | `search_docs` | Bundled notes (FPL rules, PL records) |

A small router picks which skill's tools to show the model on each turn. That keeps the tool list short, which matters a lot on small local models.

## 9. What was built (2026-12-21)

The open questions are settled. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [MODEL.md](MODEL.md).

- **Python**, installable with `uvx` / `uv tool install` / `pipx` straight from GitHub. PuLP with the HiGHS solver (`highspy` wheels on every platform).
- **Name:** `premier-league-agent`; the command is `pl-agent`.
- **Sources:** FPL API + Pulselive only (both keyless). The id links were verified: FPL `team.code` = PL team id, `player.code` = PL player id, `fixture.code` = PL match id. Pulselive leaderboards silently ignore unknown sort keys and return unsorted rows, so only verified keys are used and every response is checked for sort order.
- **Agent design:** OpenAI's practical agents guide (a single agent, a few well-described tools, a step limit, guardrails) plus a light version of the HydraFusion draft → critique → revise idea. Answers are checked for numbers that aren't in the tool output, and only those go to an optional stronger model.
- **No vector DB.** Structured tools, rapidfuzz for names, BM25 over two small markdown notes.
- **Prompt budget held:** 600–1,750 tokens per turn including tool schemas, vs ~16,800 for Claude Code. On the i7-8700 CPU, `nemotron-3-nano:4b` answers a fixtures question in about 75–95 s end to end.
- **MCP:** our own ~100-line stdio JSON-RPC server, because the official SDK's API changed between 1.x and 2.x. Verified with the official Python MCP client.
- **Accuracy:** `pl-agent check` plus a daily GitHub Action (cross-source scores, kick-offs, table, invariants, schema, sort keys, model backtest, snapshot diffs), with automatic issues on failure.
- **Model:** a component xP model, backtested against a form baseline on GW8–15 (top-20 picks: 4.97 vs 3.88 actual points per player).

## 10. npm install and connecting an FPL account (2026-12-21)

**npm.** The Node launcher runs `uvx --from <bundled wheel> pl-agent ...`. If uv is missing, it downloads the official binary from Astral's GitHub releases into `~/.cache/pl-agent/uv`. Users don't need Git or a separate source download. The launcher leaves stdout untouched for MCP.

**FPL login.** In 2026 FPL moved sign-in to PingOne (OIDC with PKCE), and the API now takes `X-API-Authorization: Bearer <token>`. The old `users.premierleague.com` cookie login no longer resolves, so every community library's username/password login is broken. Without a token, `/api/my-team/{id}/` returns 403 and `/api/me/` returns `player: null`. FPL offers no OAuth or API for third-party apps, so there is no legitimate "Sign in with FPL" button to build.

**What we do instead:**

1. **Team id** (`pl-agent connect --team-id N`). Everything public works: squad at the last deadline, history, chips used, transfers, leagues. Free transfers come from the transfer history (banking up to 5, as in 2024/25+), and selling prices from FPL's 50% sell-on rule.
2. **my-team import** (`pl-agent connect --import file` / `--paste`). The user copies the `/api/my-team/{id}/` response from their own signed-in browser's Network tab. That gives exact `selling_price` per pick, `transfers.limit/made/bank`, chip `status_for_entry` and pending transfers. It is validated (15 picks, known player ids), stored locally, and ignored after the next deadline. Tools say whether they used exact or estimated data.

We rejected asking for passwords, storing the bearer token, and browser automation. They are fragile, a security risk, and further against the terms.

**Terms.** The FPL terms forbid using automated systems to access or extract information from the game. That covers even public reads. Every community tool (and this one) relies on those endpoints being tolerated for personal use. The README says so plainly. This tool is read-only, cached and rate-limited, never logs in, and never changes a team.

**Publishing.** Every push to `main` that passes CI publishes to npm through `.github/workflows/release.yml` using trusted publishing (GitHub OIDC) and provenance. The release waits for the Linux and Windows jobs only. macOS runs separately (`macos.yml`), because GitHub's hosted macOS runners can wait so long for capacity that GitHub drops the job, which used to block publishing. No manual tag or version bump is needed. The workflow adds the first-parent commit count since the last version bump to the patch number, only in the build checkout. A push with several commits publishes one version and can skip patch numbers. To start a new release line, change the base version in `pyproject.toml`, `src/pl_agent/__init__.py` and `npm/package.json` together. Rerunning a published commit does not publish twice. A matching owner-created `vX.Y.Z` tag also creates a GitHub release.

## 11. FPL rules that shape the advice (2026/27, checked 2026-12-21)

Checked against the official FPL rules and chips guide, the game's `bootstrap-static` settings and community explainers (OneFPL, Fantasy Football Scout):

- **Scoring:** goals are worth 10 (GK), 6 (DEF), 5 (MID) or 4 (FWD); assists 3; clean sheets 4 for GK/DEF and 1 for MID. Defensive contributions add 2 points, at most once a match: 10 clearances, blocks, interceptions and tackles for defenders, 12 (plus recoveries) for midfielders and forwards.
- **Chips:** two of each (Wildcard, Free Hit, Bench Boost, Triple Captain), one set per half of the season. The first set must be played by the GW19 deadline or it is lost. Only one chip per gameweek, and the Free Hit can't be played in consecutive gameweeks across the two halves.
- **Free transfers:** one a week, banked up to 5, −4 per extra transfer. A Wildcard or Free Hit uses that week's new transfer and keeps the banked ones, so the count stays the same for the next week. The solver used to add one after a chip week; that is fixed.
- **Suspensions:** 5 yellow cards by a club's 19th league match is a 1-match ban; 10 by the 32nd is 2; 15 is 3. Players one yellow away are flagged.

**What this changed.** Transfer advice now explains each move with fixtures and FDR, last-5 form, set pieces, price movement and risks, and asks each move to beat the value of the free transfer it uses (or the −4 hit). When chips are about to expire, chip advice plans them together, one per gameweek, instead of judging each against a benchmark it may never reach. Manager history adds the FPL average, captain and bench points, and what each transfer has scored since. See [MODEL.md](MODEL.md).
