# premier-league-agent

A terminal AI agent for anything Premier League and Fantasy Premier League. It covers FPL transfers, captaincy and chips, fixtures, live scores, the table, stats, injuries and rules, all from live official data. It also runs as an MCP server for Claude, VS Code and Cursor.

```sh
npx premier-league-agent                 # chat
npx premier-league-agent ask "Who should I captain?"
npm install -g premier-league-agent      # then: pl-agent
```

On first run, choose your AI from the menu: OpenAI, Claude, Gemini, Azure OpenAI, OpenRouter, Groq, Ollama (local, free) and more, or **Other address** for any OpenAI-compatible service. For cloud AI, follow the link to create an API key and paste it at the hidden prompt. The key goes in your computer's password store, not in chat. API usage may cost extra. Local Ollama needs no key. Use `/login` in chat to switch providers (or `pl-agent login groq` to jump to one), or `pl-agent logout` to remove saved keys.

For questions about your own squad, enter your FPL team ID or paste your Points page URL when prompted. The ID is the number after `/entry/`. Chat remembers it until you exit or type `/reset`. To save it across sessions (no password):

```sh
pl-agent connect --team-id 1234567       # the number in your Points page URL
pl-agent connect --how                   # optional: import exact selling prices / free transfers
```

Use it from an MCP client:

```json
{ "mcpServers": { "premier-league": { "command": "npx", "args": ["-y", "premier-league-agent", "mcp"] } } }
```

The agent itself is Python. This package is a small launcher: on first run it uses [uv](https://docs.astral.sh/uv/) if you have it. Otherwise it downloads uv once into `~/.cache/pl-agent`, and uv fetches Python and the agent. Needs Node 18+.

Environment overrides: `PL_AGENT_UVX` (path to a uvx binary), `PL_AGENT_SOURCE` (where to install the agent from, e.g. a local checkout).

Full docs, model setup and accuracy checks: https://github.com/mohaimenhasan/premier-league-agent

Not affiliated with the Premier League or Fantasy Premier League. MIT licence.
