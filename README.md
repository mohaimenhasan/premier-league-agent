# premier-league-agent

An open-source terminal agent for anything Premier League: Fantasy Premier League (FPL) advice, fixtures, results, live scores, the table, player and team stats, injuries and rules. Answers come from live official data, not the model's memory.

```
$ pl-agent ask "What are Arsenal's next 3 fixtures?"
  > fixtures(team='Arsenal', upcoming=3)
Arsenal's next 3 fixtures (as of 21 Dec 2026 01:45 UTC):

 GW  Date & Time                Opponent        Venue  Difficulty
 17  Sun 27 Dec 2026 19:00 UTC  Crystal Palace  Away   2
 18  Wed 30 Dec 2026 19:30 UTC  Fulham          Away   2
 19  Sat 02 Jan 2027 15:00 UTC  Ipswich Town    Home   2
```

- **Live and keyless.** Data comes straight from the official FPL API and premierleague.com (Opta). No API keys, no login, no scraping.
- **Your team, safely.** Save your FPL team id, and optionally import your exact selling prices and free transfers from your own browser. No password, ever.
- **Bring your own model.** Local Ollama by default (works on a laptop CPU), or any OpenAI-compatible API: OpenAI, Ollama cloud, OpenRouter, Groq, LM Studio, vLLM.
- **Real maths.** Expected points come from a component model (minutes, xG/xA, clean-sheet odds, bonus, defensive contributions). Transfers, captain, bench and chips come from a mixed-integer solver. The language model never does the maths.
- **Checked accuracy.** Every number in an answer is checked against the data the tools returned. A daily job cross-checks the two official sources and diffs the data day to day. See [Accuracy](#accuracy).
- **Works in other apps.** `pl-agent mcp` exposes every tool to Claude Desktop, Claude Code, VS Code, Cursor and other MCP clients.

## Install

**With Node.js** (easiest, nothing else needed):

```sh
npx premier-league-agent          # run it once
npm install -g premier-league-agent
pl-agent doctor
```

The npm package is a small launcher. On first run it downloads [uv](https://docs.astral.sh/uv/) (one ~20 MB file, kept in `~/.cache/pl-agent`) unless you already have it. uv then fetches Python and the agent itself. Nothing is installed system-wide.

**With Python 3.10+**, using [uv](https://docs.astral.sh/uv/):

```sh
uv tool install git+https://github.com/mohaimenhasan/premier-league-agent
# or run without installing:
uvx --from git+https://github.com/mohaimenhasan/premier-league-agent pl-agent
```

With pipx or pip:

```sh
pipx install git+https://github.com/mohaimenhasan/premier-league-agent
pip install git+https://github.com/mohaimenhasan/premier-league-agent
```

Then check everything is reachable:

```sh
pl-agent doctor
```

## Connect your FPL team

```sh
pl-agent connect --team-id 1234567
```

Your team id is the number in the URL of your Points page: `fantasy.premierleague.com/entry/<id>/event/16`. Once saved, "my team", "plan my transfers" and "when should I use my chips" just work, in chat and over MCP.

With only the team id, the agent sees what FPL shows publicly: your squad at the last deadline, history, chips used and mini-leagues. Free transfers are worked out from your history, and selling prices are estimated with FPL's 50% sell-on rule.

**Exact data (optional, about a minute per gameweek).** Selling prices, free transfers, chips left and transfers you've made since the deadline are only shown to you, when you're signed in. FPL has no login for third-party apps, so this tool never asks for your password or holds a login token. Instead, you copy that one response from your own browser:

1. Sign in at fantasy.premierleague.com and open **Pick Team**.
2. Open developer tools (F12), go to the **Network** tab, reload, and type `my-team` in the filter.
3. Click the request `.../api/my-team/<id>/`, open **Response**, and copy everything.
4. Save it as `my-team.json` and run `pl-agent connect --import my-team.json` (or `pl-agent connect --paste`).

```
$ pl-agent connect --import my-team.json
Imported exact team data for GW17: bank £1.5m, free transfers 1, chips available: bboost.
```

The file stays on your computer and is ignored once the next deadline passes. Every team answer says whether it used your exact data or public estimates. `pl-agent connect` shows the status, `pl-agent connect --how` repeats these steps, and `pl-agent connect --forget` removes everything.

## Pick a model

The agent talks to any OpenAI-compatible chat API. Settings come from environment variables (`PL_AGENT_<NAME>`) or `~/.config/pl-agent/config.toml` (`pl-agent config init` writes one).

| Setup | How |
|---|---|
| **Local, private, free** (default) | Install [Ollama](https://ollama.com), then `ollama pull nemotron-3-nano:4b`. Any tool-calling model works (`qwen3:4b`, `llama3.1:8b`...). |
| **Ollama cloud** (fast, free tier) | `ollama signin`, then `pl-agent config set model gpt-oss:120b-cloud` |
| **OpenAI** | `pl-agent config set base_url https://api.openai.com/v1`, `pl-agent config set model gpt-4.1-mini`, `pl-agent config set api_key sk-...` |
| **Any OpenAI-compatible API** | Set `base_url`, `model` and `api_key` the same way (OpenRouter, Groq, LM Studio, vLLM, llama.cpp server). |

Optional: set `escalate_model` (and `escalate_base_url` / `escalate_api_key` if it lives elsewhere) to a stronger model. When an answer contains a number that isn't in the fetched data, that model reviews and fixes the answer. Without it, you get a warning note instead.

On a CPU-only machine a 4B model needs about 1–2 minutes per answer. The prompt is kept under ~2,000 tokens so that stays practical. A cloud model answers in seconds.

## Use it

```sh
pl-agent                                  # interactive chat
pl-agent ask "Arsenal's next 3 fixtures"  # one question
pl-agent ask --json "league table"        # machine-readable

pl-agent tools                            # list the data tools
pl-agent tool captain_picks limit=5       # run a tool directly, no model needed (JSON out)
pl-agent tool plan_transfers team_id=1234567 horizon=5
pl-agent tool best_players sort_by=value position=MID max_price=7

pl-agent check                            # verify live data accuracy
pl-agent backtest                         # how well the points model did on past gameweeks
```

Things you can ask:

- *Who should I captain?* · *Best midfielders under £7m for the next 5 gameweeks* · *Differentials under 10% owned*
- *Plan my transfers* · *When should I play my Bench Boost?* · *Is it worth wildcarding now?*
- *Who's injured at Chelsea and when are they back?* · *Which players will rise in price tonight?*
- *Live scores* · *Who scored for Newcastle at Brentford?* · *Show the table* · *Spurs' last 5 results*
- *Most assists this season* · *Compare Haaland, Isak and Calvert-Lewin* · *How do autosubs work?*

Save your team id with `pl-agent connect` (above) so you don't have to repeat it. The agent never asks for your password.

## Tools

| Skill | Tools |
|---|---|
| Core | `gameweek_info`, `find_player` |
| FPL | `player_profile`, `compare_players`, `best_players`, `injuries`, `fixture_difficulty`, `price_changes`, `gameweek_points`, `fpl_team`, `mini_league`, `captain_picks`, `plan_transfers`, `chip_advice` |
| Matches | `fixtures`, `live_scores`, `match_details` |
| Table | `league_table`, `team_form` |
| Stats | `stat_leaders`, `player_season_stats`, `team_stats` |
| Rules | `search_rules`, `fpl_rules` |

`best_players` sorts by: `xp` (projected points), `xp_next`, `value` (points above a 2-pt/gameweek appearance baseline per £m), `points_per_million`, `form`, `total_points`, `points_per_game`, `xgi_per_90`, `ownership`, `differential` (projected points × (1 − ownership), under 10% owned), `transfers_in`, `price_rise`, `bonus`, `defensive_contribution`, `cheapest`. Ties break on projected points, then season points.

How the numbers are made: [docs/MODEL.md](docs/MODEL.md). How the agent works: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Use the tools from Claude, VS Code, Cursor (MCP)

Claude Code:

```sh
claude mcp add premier-league -- npx -y premier-league-agent mcp
```

Claude Desktop (`claude_desktop_config.json`), Cursor (`~/.cursor/mcp.json`) and most other clients:

```json
{
  "mcpServers": {
    "premier-league": {
      "command": "npx",
      "args": ["-y", "premier-league-agent", "mcp"]
    }
  }
}
```

VS Code (`.vscode/mcp.json`):

```json
{
  "servers": {
    "premier-league": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "premier-league-agent", "mcp"]
    }
  }
}
```

Without Node, use `"command": "uvx", "args": ["--from", "git+https://github.com/mohaimenhasan/premier-league-agent", "pl-agent", "mcp"]`. A team id saved with `pl-agent connect` is used by the MCP tools too.

If you installed it with `uv tool install` or `pipx`, use `"command": "pl-agent", "args": ["mcp"]`.

## Accuracy

Football data goes wrong in quiet ways: an API changes shape, a score gets corrected, a game is moved, a stat endpoint starts returning unsorted rows. Every layer is built to catch this:

1. **Live sources only.** Tools fetch from the official APIs with short caches (60 s live, 5 min for FPL data). Every result carries an `as_of` time and its source.
2. **No guessing names.** A player or team that doesn't match exactly gets an error with suggestions, never a silent best guess. Example: Salah isn't in this season's game, so he doesn't quietly become Saliba.
3. **Numbers are checked.** After each answer, every number is matched against the tool results. Unmatched numbers trigger the review model, or a visible warning.
4. **`pl-agent check`** (run daily by [GitHub Actions](.github/workflows/daily-check.yml)):
   - schema contracts for every field used
   - invariants: 20 teams, 38 gameweeks, 380 fixtures, 19 home and 19 away each, table arithmetic
   - cross-checks between FPL and premierleague.com: every final score, every kick-off time, team ids, and the whole table rebuilt from FPL results
   - every stat sort key still returns sorted data
   - the points model, optimizer and every tool still produce sane output
   - a backtest showing the model still beats a form baseline
   - a snapshot diff of prices, injury news, fixture moves, score corrections and table moves

   Failures open a GitHub issue automatically, and the issue closes once the check passes again.
5. **Backtested model.** `pl-agent backtest` rebuilds the model as it was before each past gameweek. On GW8–15 of 2026/27 it beat a form baseline every week: its top 20 picks averaged 4.97 actual points vs 3.88.

## Develop

```sh
git clone https://github.com/mohaimenhasan/premier-league-agent && cd premier-league-agent
uv venv && uv pip install -e ".[dev]"
pytest              # offline unit tests
pytest -m live      # live API checks
ruff check src tests && ruff format --check src tests
```

## Disclaimer

Not affiliated with or endorsed by the Premier League or Fantasy Premier League. It reads publicly available data, read-only, for personal and non-commercial use. Each user runs their own copy; no data is redistributed. Projections are estimates, not guarantees.

The FPL [terms](https://fantasy.premierleague.com/help/terms) restrict automated access to the game. This tool only reads, at a gentle rate with caching, the same endpoints the FPL site and long-standing community tools use. It never logs in, and never makes transfers or changes your team. You use it at your own discretion.

## License

MIT
