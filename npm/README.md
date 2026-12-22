# premier-league-agent

A terminal AI agent for anything Premier League and Fantasy Premier League. It covers FPL transfers, captaincy and chips, fixtures, live scores, the table, stats, injuries and rules, all from live official data. It also runs as an MCP server for Claude, VS Code and Cursor.

```sh
npx premier-league-agent                 # chat
npx premier-league-agent ask "Who should I captain?"
npm install -g premier-league-agent      # then: pl-agent
```

On first run, choose an API key for a listed provider (OpenAI, Claude, Gemini, Groq and more), a cloud sign-in, your own endpoint and key, or local Ollama. Type `/` for all providers, all models in the picker or all commands in chat.

For Azure, run `pl-agent login azure`. **Sign in with Microsoft** uses the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) to find deployments. Choose a deployment by number, even if only one is listed. **I have an API key** accepts an OpenAI endpoint, Foundry resource or Foundry project URL.

Paste API keys only at the hidden prompt, never in chat. Keys go in your computer's password store. API usage may cost extra. Local Ollama needs no key. Use `/login` in chat to switch providers, or `pl-agent logout` to disconnect.

For questions about your own squad, enter your FPL team ID or paste your Points page URL when prompted. The ID is the number after `/entry/`. Use `/transfers` for suggested moves with the evidence, `/chips` for a chip plan, `/history` for your last eight gameweeks and `/table` for Premier League standings. Chat remembers your team until you exit or type `/reset`. To save it across sessions (no password):

```sh
pl-agent connect --team-id 1234567       # the number in your Points page URL
pl-agent connect --screenshot team.png   # or: read your squad from a screenshot (no team ID needed)
pl-agent connect --how                   # optional: import exact selling prices / free transfers
```

In chat, `/screenshot team.png` does the same. Screenshots need a model that reads images.

Use it from an MCP client:

```json
{ "mcpServers": { "premier-league": { "command": "npx", "args": ["-y", "premier-league-agent", "mcp"] } } }
```

This package includes the Python agent. The launcher uses [uv](https://docs.astral.sh/uv/) if you have it. Otherwise it downloads uv once into `~/.cache/pl-agent`. uv fetches Python and the agent's dependencies. Needs Node 18+.

Environment overrides: `PL_AGENT_UVX` (path to a uvx binary), `PL_AGENT_SOURCE` (where to install the agent from, e.g. a local checkout).

Full docs, model setup and accuracy checks: https://github.com/mohaimenhasan/premier-league-agent

Not affiliated with the Premier League or Fantasy Premier League. MIT licence.
