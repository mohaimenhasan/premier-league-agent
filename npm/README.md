# premier-league-agent

A terminal AI agent for anything Premier League and Fantasy Premier League. It covers FPL transfers, captaincy and chips, fixtures, live scores, the table, stats, injuries and rules, all from live official data. It also runs as an MCP server for Claude, VS Code and Cursor.

```sh
npx premier-league-agent                 # chat
npx premier-league-agent ask "Who should I captain?"
npm install -g premier-league-agent      # then: pl-agent
```

Connect your FPL team (no password):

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
