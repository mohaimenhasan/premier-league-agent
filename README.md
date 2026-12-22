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

- **Live football data.** Reading public stats from FPL and premierleague.com (Opta) needs no API key.
- **Your team, safely.** Save your FPL team id, or send a screenshot of your team, and optionally import your exact selling prices and free transfers from your own browser. No password, ever.
- **Pick your AI.** Use your own key for OpenAI, Claude, Gemini, Azure OpenAI, OpenRouter, Groq and more, run Ollama locally without a key, or bring any OpenAI-compatible address.
- **Real maths.** Expected points come from a component model (minutes, xG/xA, clean-sheet odds, bonus, defensive contributions). Transfers, captain, bench and chips come from a mixed-integer solver. The language model never does the maths.
- **Checked accuracy.** Every number in an answer is checked against the data the tools returned. A daily job cross-checks the two official sources and diffs the data day to day. See [Accuracy](#accuracy).
- **Works in other apps.** `pl-agent mcp` exposes every tool to Claude Desktop, Claude Code, VS Code, Cursor and other MCP clients.

## Install

**With Node.js** (easiest, nothing else needed):

```sh
npx premier-league-agent
```

1. Choose how to connect: an API key for a listed provider, a cloud sign-in, your own endpoint, or local Ollama. Type `/` to see all providers.
2. Pick a model or deployment. For Azure, choose **Sign in with Microsoft** to find deployments without copying a key. If using a key, paste it at the hidden prompt, never in chat.
3. Ask a question, for example "Who should I captain?" The agent will ask for your [FPL team ID](#connect-your-fpl-team) if it needs your squad.

To install the `pl-agent` command permanently, run `npm install -g premier-league-agent`, then `pl-agent`.

The npm package includes the agent. On first run the launcher downloads [uv](https://docs.astral.sh/uv/) (one ~20 MB file, kept in `~/.cache/pl-agent`) unless you already have it. uv then fetches Python and the agent's dependencies. Nothing is installed system-wide.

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

Start the same guided setup:

```sh
pl-agent
```

## Connect your FPL team

Ask "Who should I captain?" or "Plan my transfers" in chat. If you haven't connected a team, the agent asks for your **FPL team ID** before calling the model. Reply with the number or paste your Points page URL. It resumes your question and remembers the ID until you type `/reset` or exit. Type `skip` to cancel.

The ID is the number after `/entry/` in your Points page URL. For example, `fantasy.premierleague.com/en/entry/1234567/event/16` means team **1234567**, not gameweek 16. To save it across chats and use it with MCP:

```sh
pl-agent connect --team-id 1234567
```

Type `/history` or ask "How did I do over the past 8 weeks?" for weekly scores against the FPL average, captain points, bench points, transfer costs, rank movement and how each transfer has paid off. The latest week may still be provisional. For finished weeks only, ask for the last eight completed gameweeks or run `pl-agent tool fpl_history last=8 completed_only=true` with a saved team ID. For the full Premier League standings, type `/table`.

Type `/transfers` for suggested moves with the evidence behind each one: the projected gain for your team, fixtures and their difficulty, the last 5 games (points, goals, assists, xGI, starts), set pieces, price changes and the reasons against. It also reviews every player in your squad, weakest first. Ask "Should I sell Havertz?" to see his best replacements. Type `/chips` for a chip plan; when chips are about to expire it fits them in one per gameweek.

You can also include `team ID 1234567` in a question. Interactive `pl-agent ask` prompts when needed. Piped output and `ask --json` never wait for input; JSON includes `"needs_team_id": true` when the ID is missing.

With only the team id, the agent sees what FPL shows publicly: your squad at the last deadline, history, chips used and mini-leagues. Free transfers are worked out from your history, and selling prices are estimated with FPL's 50% sell-on rule.

**No team ID? Use a screenshot.** Take a screenshot of your **Pick Team**, **Points** or **Transfers** page (website or app) showing all 15 players, then:

```
$ pl-agent connect --screenshot team.png
Got your squad from the screenshot.
 • Starting XI: Verbruggen, Van Hecke, Gabriel, De Cuyper, Iwobi (V), Groß, Tavernier, B.Fernandes, Haaland (C), Havertz, Calvert-Lewin
 • Bench: Kinsky, McAteer, Rodon, O'Nien
I couldn't see your money in the bank or free transfers, so I'll assume £0.0m and 1 free transfer. ...
```

In chat, type `/screenshot team.png` (or drag the file in after `/screenshot`). The model reads the names, clubs, captain and bench; the agent matches them to FPL's player list itself and checks it's a legal squad (15 players, 2/5/5/3, at most 3 per club). `/transfers`, `/chips`, captain picks and squad reviews then work without a team ID. History and rank still need the ID, because a screenshot doesn't show it. The Transfers page also shows your bank, free transfers and selling prices; from other pages they're assumed (say yours in the question, like "transfers, I have 2 free transfers and £1.5m"). This needs a model that reads images (GPT-4o or newer, Gemini, Claude, or a vision model in Ollama such as `qwen2.5vl`). A saved team ID takes priority. The squad is kept on your computer until the next deadline.

**Exact data (optional, about a minute per gameweek).** Selling prices, free transfers, chips left and transfers you've made since the deadline are only shown to you, when you're signed in. FPL has no login for third-party apps, so this tool never asks for your password or holds a login token. Instead, you copy that one response from your own browser:

1. Sign in at fantasy.premierleague.com and open **Pick Team**.
2. Open developer tools (F12), go to the **Network** tab, reload, and type `my-team` in the filter.
3. Click the request `.../api/my-team/<id>/`, open **Response**, and copy everything.
4. Save it as `my-team.json` and run `pl-agent connect --import my-team.json` (or `pl-agent connect --paste`).

```
$ pl-agent connect --import my-team.json
Imported exact team data for GW17: bank £1.5m, free transfers 1, chips available: bboost.
```

The file stays on your computer and is ignored once the next deadline passes. Every team answer says whether it used your exact data or public estimates. `pl-agent connect` shows the status, `pl-agent connect --how` repeats these steps, and `pl-agent connect --forget` removes everything, including a screenshot squad.

## Pick a model

Run `pl-agent login` or type `/login` in chat. Choose **Log in with an API key** for a listed provider, **Log in with a cloud provider** for Microsoft sign-in, **Bring your own API key** for a custom address, or **Run locally** for Ollama. To skip the menu, try `pl-agent login groq`.

In chat, type `/` for all commands. During setup, `/` lists all providers or all options in the current model picker. Choose a model by number, search by name, or press Enter to accept the suggested model. The app checks the connection before saving. Switching providers starts a new conversation.

| Setup | Where to get a key |
|---|---|
| **OpenAI** | [OpenAI Platform](https://platform.openai.com/api-keys) |
| **Claude** | [Claude Console](https://platform.claude.com/keys/api-keys) |
| **Gemini** | [Google AI Studio](https://aistudio.google.com/apikey) |
| **Ollama** | [Install Ollama](https://ollama.com/download), then run `ollama pull nemotron-3-nano:4b`. No key needed for local models. |
| **Azure OpenAI** | [Sign in with Microsoft or use a key](#azure-openai-and-other-addresses). |
| **OpenRouter** | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Groq** | [console.groq.com/keys](https://console.groq.com/keys) |
| **Mistral** | [console.mistral.ai/api-keys](https://console.mistral.ai/api-keys) |
| **xAI Grok** | [console.x.ai](https://console.x.ai/team/default/api-keys) |
| **Together AI** | [api.together.ai](https://api.together.ai/settings/projects/~current/api-keys) |
| **Fireworks AI** | [app.fireworks.ai](https://app.fireworks.ai/settings/users/api-keys) |
| **Cerebras** | [cloud.cerebras.ai](https://cloud.cerebras.ai) |
| **Hugging Face** | [Create a token](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained) |
| **NVIDIA** | [build.nvidia.com](https://build.nvidia.com/explore/discover) |
| **DeepSeek** | [platform.deepseek.com](https://platform.deepseek.com/api_keys) |
| **DeepInfra** | [deepinfra.com/dash/keys](https://deepinfra.com/dash/keys) |
| **Nebius** | [tokenfactory.nebius.com](https://tokenfactory.nebius.com/project/api-keys) |
| **Other address** | Any OpenAI-compatible service. See below. |

Some providers need credit or a payment method before a key works. The menu notes which. The key flows were checked against provider documentation and a local test server, not live accounts, so if a provider's setup page has moved, use **Other address** and open an issue.

Cloud providers receive your questions and tool results, including team details if you ask about your squad. API usage can cost extra even if you pay for a chat subscription. The setup saves keys in your computer's password store, not in the config file, and a key saved for one address is only ever sent to that address. If no store is available, chat can use the key for the current session only. `pl-agent logout` removes the saved provider keys and selection, not your FPL team ID. It doesn't revoke keys at the provider.

Already configured? The setup skips existing model settings, non-interactive runs, JSON, MCP and direct tools. For a custom OpenAI-compatible endpoint, set `PL_AGENT_BASE_URL`, `PL_AGENT_MODEL` and `PL_AGENT_API_KEY`. Environment variables override `~/.config/pl-agent/config.toml`. Use `pl-agent doctor` to check connectivity.

Optional: set `escalate_model` to a stronger model. If it lives at a different endpoint, set `escalate_base_url` and provide a separate `PL_AGENT_ESCALATE_API_KEY`. When an answer contains a number that isn't in the fetched data, that model reviews the answer. Without it, you get a warning note instead.

On a CPU-only machine a 4B model needs about 1–2 minutes per answer. The prompt is kept under ~2,000 tokens so that stays practical. A cloud model answers in seconds.

### Azure OpenAI and other addresses

Run `pl-agent login azure` and choose one of two options:

1. **Sign in with Microsoft**: install the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) if needed, then follow the Microsoft prompt. Single subscriptions and resources are selected automatically. Always choose your deployment by number, even if there's just one. Press Enter to go back without testing or saving. Your account needs permission to list deployments and use the model. Azure CLI manages the sign-in and refreshes access. `pl-agent logout` disconnects the app without signing you out of Azure CLI.
2. **I have an API key**: open *Keys and Endpoint* on your resource in the [Azure portal](https://portal.azure.com). Enter the address, paste your key at the hidden prompt and enter the deployment name from *Model deployments*. Use the deployment name, not the underlying model name.

You can paste an OpenAI endpoint (`https://my-resource.openai.azure.com/openai/v1`), a Foundry resource (`https://my-resource.services.ai.azure.com`) or a project (`https://my-resource.services.ai.azure.com/api/projects/my-project`). Project URLs keep their project scope.

Azure uses the Responses API so the model can reason and call football tools together. By default the deployment chooses the reasoning effort. To request a specific level on supported models, run `pl-agent config set azure_reasoning_effort high` or set `PL_AGENT_AZURE_REASONING_EFFORT`. Higher effort can cost more. Use `auto` to restore the default and allow older deployments to use Chat Completions.

Choose **Other address** for anything else that speaks the OpenAI API, such as a company gateway, LM Studio, vLLM or a provider not listed (Cloudflare Workers AI, AWS Bedrock, Moonshot, Z.ai, MiniMax and similar). Paste its address (usually ending in `/v1`), the key if it uses one, and pick from the models it lists or type a name. Plain `http://` is only accepted for `localhost`, private network addresses and `.local` names, so your key is never sent unencrypted over the internet.

Some services behave differently from the standard API, for example models that insist on their own temperature. The app retries without the setting if the service rejects it. A few providers (such as Moonshot) require extra reasoning fields that this app doesn't send yet, so they may fail partway through a conversation.

## Use it

```sh
pl-agent                                  # interactive chat
pl-agent ask "Arsenal's next 3 fixtures"  # one question
pl-agent ask --json "league table"        # machine-readable

pl-agent tools                            # list the data tools
pl-agent tool captain_picks limit=5       # run a tool directly, no model needed (JSON out)
pl-agent tool plan_transfers team_id=1234567 horizon=5
pl-agent tool transfer_advice team_id=1234567 sell=Havertz
pl-agent tool best_players sort_by=value position=MID max_price=7

pl-agent check                            # verify live data accuracy
pl-agent backtest                         # how well the points model did on past gameweeks
```

Things you can ask:

- *Who should I captain?* · *Best midfielders under £7m for the next 5 gameweeks* · *Differentials under 10% owned*
- *Plan my transfers* · *Should I sell Havertz?* · *When should I play my Bench Boost?* · *Is it worth wildcarding now?*
- *Who's injured at Chelsea and when are they back?* · *Which players will rise in price tonight?*
- *Live scores* · *Who scored for Newcastle at Brentford?* · *Show the table* · *Spurs' last 5 results*
- *Most assists this season* · *Compare Haaland, Isak and Calvert-Lewin* · *How do autosubs work?*

Save your team id with `pl-agent connect` (above) so you don't have to repeat it. The agent never asks for your password.

## Tools

| Skill | Tools |
|---|---|
| Core | `gameweek_info`, `find_player` |
| FPL | `player_profile`, `compare_players`, `best_players`, `injuries`, `fixture_difficulty`, `price_changes`, `gameweek_points`, `fpl_team`, `fpl_history`, `mini_league`, `captain_picks`, `transfer_advice`, `plan_transfers`, `chip_advice` |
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
