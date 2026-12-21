"""Your FPL account, without logging in.

Two levels:

1. Team id (public). Saved with ``pl-agent connect --team-id N``. Everything public
   about the team works: squad as of the last deadline, history, chips used,
   transfers, mini-leagues. Selling prices and free transfers are estimated.

2. "my-team" import (exact). FPL only shows selling prices, the exact free
   transfers, chip availability and pending (not yet deadline-locked) transfers
   to the signed-in owner, at /api/my-team/{id}/. FPL has no API for third-party
   apps, and this tool never asks for your password or stores a login token.
   Instead you copy that JSON from your own signed-in browser and import it:
   ``pl-agent connect --import my-team.json``. It is kept locally and used until
   the next deadline passes (then it is out of date and ignored).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from pl_agent.sources import Data

FILE = "my-team.json"
TEAM_ID_HELP = (
    "Open your FPL Points page in a browser. Your team ID is the number after /entry/ in the address. "
    "For example, in fantasy.premierleague.com/en/entry/1234567/event/16 it's 1234567."
)

_TEAM_ID = re.compile(
    r"(?:(?<![\w.])(?:https?://)?fantasy\.premierleague\.com/(?:[a-z]{2}(?:-[a-z]{2})?/)?entry/"
    r"|\b(?:team|entry|manager|fpl)[ _-]*id\b\s*(?:is\s+|[:=]\s*)?#?"
    r"|\bteam\s+(?:is\s+|#)?(?=\d{5,}|\d+(?:[.,!?]|$)))"
    r"([0-9]{1,10})(?![\w-]|\.[0-9])",
    re.I,
)


def team_id_from_text(text: str, *, reply: bool = False) -> int | None:
    """Only accept an unlabelled number when we just asked for it, never a budget or GW."""
    text = text.strip()
    match = _TEAM_ID.search(text)
    if not match and reply:
        match = re.fullmatch(r"(?:(?:my )?id\s*(?:is|[:=])?\s*)?#?([0-9]{1,10})", text, re.I)
    return (int(match[1]) or None) if match else None


class ImportErrorFPL(ValueError):
    pass


def path(cache_dir: Path) -> Path:
    return Path(cache_dir) / FILE


def parse_my_team(raw: str | dict) -> dict:
    """Validate a /api/my-team/{id}/ response and keep the fields we use."""
    try:
        obj = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as e:
        raise ImportErrorFPL(f"not valid JSON ({e})") from None
    if not isinstance(obj, dict) or "picks" not in obj:
        raise ImportErrorFPL(
            "this doesn't look like FPL's my-team data (no 'picks'). Copy the response of the "
            "request to /api/my-team/<your id>/ from your browser's developer tools (Network tab)."
        )
    picks = obj["picks"]
    if len(picks) != 15 or any("element" not in p or "selling_price" not in p for p in picks):
        raise ImportErrorFPL("expected 15 picks with 'element' and 'selling_price'")
    tr = obj.get("transfers") or {}
    return {
        "picks": [
            {
                k: p.get(k)
                for k in (
                    "element",
                    "position",
                    "selling_price",
                    "purchase_price",
                    "is_captain",
                    "is_vice_captain",
                    "multiplier",
                )
            }
            for p in picks
        ],
        "chips": [
            {
                k: c.get(k)
                for k in ("name", "status_for_entry", "played_by_entry", "start_event", "stop_event")
            }
            for c in obj.get("chips") or []
        ],
        "transfers": {k: tr.get(k) for k in ("limit", "made", "bank", "value", "cost", "status")},
    }


def save(cache_dir: Path, team_id: int, raw: str | dict, data: Data) -> dict:
    mt = parse_my_team(raw)
    players = data.players()
    unknown = [p["element"] for p in mt["picks"] if p["element"] not in players]
    if unknown:
        raise ImportErrorFPL(
            f"player ids {unknown} aren't in this season's FPL data; is the export from this season?"
        )
    nxt = data.next_event()
    snap = {
        "team_id": int(team_id),
        "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "valid_for_gameweek": nxt["id"] if nxt else None,
        "my_team": mt,
    }
    p = path(cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(snap), encoding="utf-8")
    return snap


def load(cache_dir: Path, data: Data | None = None) -> dict | None:
    """The imported snapshot, or None if missing or from before the last deadline."""
    p = path(cache_dir)
    if not p.exists():
        return None
    try:
        snap = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if data is not None:
        try:
            nxt = data.next_event()
        except Exception:
            return snap
        if nxt and snap.get("valid_for_gameweek") != nxt["id"]:
            return None
    return snap


def forget(cache_dir: Path) -> bool:
    p = path(cache_dir)
    if p.exists():
        p.unlink()
        return True
    return False


def free_transfers(mt: dict) -> int | None:
    """Free transfers left for the coming deadline. None = unlimited (wildcard/free hit active or pre-season)."""
    tr = mt.get("transfers") or {}
    limit, made = tr.get("limit"), tr.get("made") or 0
    if limit is None:
        return None
    return max(0, int(limit) - int(made))


def chip_windows(mt: dict) -> dict[str, tuple[int, int]]:
    out = {}
    for c in mt.get("chips") or []:
        if c.get("status_for_entry") == "available" and c.get("name"):
            out[c["name"]] = (c.get("start_event") or 1, c.get("stop_event") or 38)
    return out


HOW_TO = """How to export your FPL "my-team" data (about 1 minute, once per gameweek):

1. Sign in at https://fantasy.premierleague.com and open the "Pick Team" page.
2. Open your browser's developer tools (F12, or Cmd+Option+I on Mac) and go to the Network tab.
3. Reload the page. In the filter box type:  my-team
4. Click the request named  <your team id>/  (URL .../api/my-team/<id>/), open "Response",
   select all and copy it.
5. Save it to a file (e.g. my-team.json) and run:
       pl-agent connect --team-id <id> --import my-team.json
   or paste it directly:   pl-agent connect --team-id <id> --paste

Nothing else is read. Your password and login token never leave your browser. The data is
stored only on this computer and ignored after the next deadline (re-import after transfers).
"""
