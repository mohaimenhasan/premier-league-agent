# Architecture

```
question
  │
  ▼
router.py ── keyword match → skills (core + fpl / matches / table / stats / rules)
  │
  ▼
agent.py ── loop (max 8 steps):
  │           model(system prompt + short history + question, tools of the chosen skills)
  │             ├─ tool calls → tools/* → live data (cached) → compacted JSON → back to the model
  │             └─ text      → final answer
  │
  ├─ verifier: every number in the answer must appear in the tool results (rounding allowed)
  │     └─ mismatch → reviewer model rewrites the answer (if configured), else a visible warning
  ▼
answer (+ which tools ran, unsupported numbers, reviewer)
```

## Modules

| Module | Job |
|---|---|
| `config.py` | Settings from env vars (`PL_AGENT_*`) > `~/.config/pl-agent/config.toml` > defaults |
| `onboarding.py` | Interactive provider selection, model discovery and OS key storage. Saved key references only resolve for their original provider. |
| `http.py` | Disk cache with fetch time, TTLs, retries with backoff, polite rate limit, serves stale cache only if the source is down |
| `sources.py` | FPL and premierleague.com (Pulselive) clients and the id links between them (FPL `team.code` = PL team id, `player.code` = PL player id, `fixture.code` = PL match id) |
| `tools/` | The tool registry plus FPL, match, stats and rules tools. Each tool returns small, pre-digested JSON with `as_of` and `source` |
| `projections.py` | Expected-points model ([MODEL.md](MODEL.md)) |
| `optimizer.py` | MILP for transfers, captain, bench; best XI; selling prices; free-transfer history |
| `advice.py` | Evidence for transfer and chip advice: fixtures, last-5 form, set pieces, prices, risks, one-for-one swaps and the one-chip-per-gameweek schedule |
| `providers.py` | OpenAI-compatible chat (streaming tool-call deltas) and native Ollama (`num_ctx`, thinking off). Picks up tool calls that small models write as text. Sends pictures in each API's own format |
| `router.py`, `prompts.py` | Keep the prompt small: about 600–1,750 tokens including tool schemas |
| `agent.py` | The loop, tool-output trimming, repeat-call cache, number verifier, reviewer pass, and direct reports (`/table`, `/history`, `/transfers`, `/chips`) rendered without the model |
| `mcp_server.py` | MCP over stdio (JSON-RPC), dependency-free |
| `account.py` | Your FPL account without a login: the saved team id plus an optional my-team import (exact selling prices, free transfers, chips), stored locally and dropped after the next deadline |
| `screenshot.py` | A squad read from a screenshot: one model call reads names, clubs, positions, captain and bench as JSON; the names are matched to FPL players here (name, cut-off prefix, club, position) and checked as a legal squad. Squad tools use it when there's no team id |
| `checker.py` | Data-accuracy checks, snapshots, diffs, markdown report |
| `backtest.py` | Point-in-time model rebuild and scoring |
| `cli.py` | `chat`, `ask`, `login`, `logout`, `tool`, `tools`, `mcp`, `check`, `backtest`, `connect`, `doctor`, `config` |
| `render.py` | Streams Markdown answers to the terminal as formatted blocks instead of raw `**` and `|` |
| `npm/` | The npm launcher (`npx premier-league-agent`): runs the Python CLI through uv, downloading uv first if needed |

## Design choices

**One agent, few tools per turn.** This follows OpenAI's *A practical guide to building agents*: start with a single agent and well-described tools, with an explicit exit condition (a final answer, or the step limit). Small local models pick tools much more reliably from 5–13 schemas than from 25, so the router shows only the relevant skill groups. `core` is always included, and the model can call any tool.

**Tools do the work.** Name matching, maths, sorting and optimisation are deterministic code with tests. The model chooses tools and explains results. This is what makes a 4B model usable.

**Verify, then escalate.** The answer is checked against the evidence. A stronger model is called only when the check fails. This borrows the draft → critique → revise idea from multi-model ensembles like GitHub's HydraFusion, but pays for the second model only when it's needed.

**No vector database.** The data is structured and live, so structured tools beat retrieval. Fuzzy name matching (rapidfuzz) covers names, and a small BM25 index covers the rules notes. Embeddings would add install weight and a model download for no accuracy gain.

**Tool output written for the model.** Fields are named for what they mean: team-perspective fixtures (`opponent`, `venue: away`) rather than `home`/`away` columns. An early test showed a 4B model misreading home/away columns; after the change it was correct.

**Tool output sized for the model.** Results are trimmed (longest lists first) to 4,000 characters for small local models and 16,000 for hosted ones, including Ollama `:cloud` models, so transfer advice keeps its evidence. Set `max_tool_chars` to override.

**Fail loudly.** Unknown players and teams return errors with suggestions instead of a best guess. Unsorted stat leaderboards are rejected. Missing fields fail the daily check.
