"""Minimal MCP (Model Context Protocol) server over stdio.

Exposes every registered tool to MCP clients (Claude Desktop, Claude Code,
VS Code, Cursor...). The stdio transport is newline-delimited JSON-RPC 2.0;
it is small enough to implement directly, which avoids pinning an SDK whose
API changes between major versions.
"""

from __future__ import annotations

import json
import sys
from typing import IO

from pl_agent import __version__
from pl_agent.tools import REGISTRY, Ctx, run_tool

SUPPORTED = ["2025-06-18", "2025-03-26", "2024-11-05"]
INSTRUCTIONS = (
    "Live Premier League and Fantasy Premier League data (official FPL and premierleague.com APIs). "
    "Use these tools for any fact about fixtures, results, the table, players, prices, injuries or FPL; "
    "don't answer such facts from memory. For the user's own FPL team, never guess a team ID. "
)


def tool_list(connected: bool = False) -> list[dict]:
    out = []
    for t in REGISTRY.values():
        out.append(
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": {
                    "type": "object",
                    "properties": t.params,
                    "required": [k for k in t.required if not (connected and k == "team_id")],
                },
                "annotations": {"readOnlyHint": True, "openWorldHint": True},
            }
        )
    return out


def handle(ctx: Ctx, msg: dict) -> dict | None:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notification
        return None
    params = msg.get("params") or {}
    connected = bool(ctx and ctx.team_id)
    if method == "initialize":
        want = params.get("protocolVersion")
        result = {
            "protocolVersion": want if want in SUPPORTED else SUPPORTED[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "premier-league-agent", "version": __version__},
            "instructions": INSTRUCTIONS
            + (
                "A team ID is saved. Omit team_id to use it."
                if connected
                else "If missing, ask for the number after /entry/ in the URL of their FPL Points page."
            ),
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": tool_list(connected)}
    elif method == "tools/call":
        name = params.get("name", "")
        if name not in REGISTRY:
            return _error(mid, -32602, f"unknown tool {name!r}")
        out = run_tool(ctx, name, params.get("arguments") or {})
        text = json.dumps(out, ensure_ascii=False, indent=1)
        result = {"content": [{"type": "text", "text": text}], "isError": "error" in out}
    elif method in ("resources/list", "prompts/list"):
        result = {method.split("/")[0]: []}
    else:
        return _error(mid, -32601, f"method not found: {method}")
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def _error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def serve(ctx: Ctx, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = _error(None, -32700, "parse error")
        else:
            batch = msg if isinstance(msg, list) else [msg]
            replies = [r for r in (handle(ctx, m) for m in batch) if r is not None]
            reply = replies if isinstance(msg, list) else (replies[0] if replies else None)
        if reply:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()
