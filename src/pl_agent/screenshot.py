"""Read an FPL squad from a screenshot.

FPL's site and app show a squad as shirts with short names (often cut off, like "B.Fernan...") and
never show the team ID. One model call reads the names, clubs, positions, captain and bench as JSON.
The names are then matched to FPL's player list here, so the model never picks a player ID. A
squad read from a screenshot is used until the next deadline, like an imported my-team snapshot.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pl_agent.providers import image_message
from pl_agent.sources import Data
from pl_agent.tools import ToolError, find_players, norm, resolve_team

FILE = "squad.json"
MAX_BYTES = 15_000_000
SHAPE = {1: 2, 2: 5, 3: 5, 4: 3}  # 2 goalkeepers, 5 defenders, 5 midfielders, 3 forwards
POSITIONS = {"gkp": 1, "gk": 1, "goalkeeper": 1, "def": 2, "defender": 2, "mid": 3, "midfielder": 3}
POSITIONS |= {"fwd": 4, "fw": 4, "forward": 4}
POSITION_NAMES = {1: "goalkeepers", 2: "defenders", 3: "midfielders", 4: "forwards"}

PROMPT = """This picture should be a screenshot of a Fantasy Premier League squad: the Pick Team, Points or \
Transfers page, on the website or in the app. Return JSON only, with no other text:
{"players": [{"name": "the name exactly as printed under the shirt", "club": "the Premier League club, from \
the shirt", "position": "GKP, DEF, MID or FWD", "bench": false, "captain": false, "vice_captain": false, \
"price": null}], "team_name": null, "bank": null, "free_transfers": null}
- List the players row by row from the top of the pitch, left to right, then the substitutes left to right.
- position: from the player's row on the pitch, or the label above a substitute.
- captain: the player with a C badge. vice_captain: the player with a V badge.
- price: only a price in £ shown for that player (the Transfers page), as a number in £m. The number \
under a player on the Points page is points, not a price.
- bank (money in the bank or money remaining, £m) and free_transfers: only if they are shown.
- If the picture isn't an FPL squad, return {"players": []}."""

NOT_A_SQUAD = (
    "I couldn't find an FPL squad in that picture. Send a screenshot of your Pick Team, Points or "
    "Transfers page showing all 15 players."
)
UNCLEAR = "I couldn't read a squad from that picture. Try a sharper screenshot of your Pick Team page."


class ScreenshotError(ValueError):
    """The picture isn't a readable FPL squad. The message is meant for the user."""


def mime_type(image: bytes) -> str | None:
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image[:4] == b"RIFF" and image[8:12] == b"WEBP":
        return "image/webp"
    if image[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def read(provider, data: Data, image: bytes) -> dict:
    """Ask the model what the screenshot shows, then turn it into a checked squad snapshot."""
    mime = mime_type(image)
    if not mime:
        raise ScreenshotError("That file isn't a picture I can read. Send a PNG or JPEG screenshot.")
    if len(image) > MAX_BYTES:
        raise ScreenshotError("That picture is too big. Send a screenshot under 15 MB.")
    reply = provider.chat([image_message(PROMPT, image, mime)], temperature=0)
    return snapshot(data, parse(reply.content))


def parse(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    try:
        found = json.loads(text[start : end + 1]) if 0 <= start < end else None
    except ValueError:
        found = None
    if not isinstance(found, dict) or not isinstance(found.get("players"), list):
        raise ScreenshotError(UNCLEAR)
    return found


def snapshot(data: Data, found: dict, now: datetime | None = None) -> dict:
    """Match what the model read to FPL players and check it's a legal 15-player squad."""
    rows = [r for r in found["players"] if isinstance(r, dict) and str(r.get("name") or "").strip()]
    if not rows:
        raise ScreenshotError(NOT_A_SQUAD)
    players = data.players()
    picks, unmatched = [], []
    for row in rows:
        pid = match_player(data, row, exclude={p["element"] for p in picks})
        if pid is None:
            unmatched.append(str(row["name"]).strip())
            continue
        picks.append(
            {
                "element": pid,
                "bench": row.get("bench") is True,
                "is_captain": row.get("captain") is True,
                "is_vice_captain": row.get("vice_captain") is True,
                "selling_price": _selling_price(row.get("price"), players[pid]),
            }
        )
    if unmatched:
        raise ScreenshotError(
            f"I couldn't match {', '.join(unmatched)} to this season's FPL players. "
            "Try a sharper screenshot, or one of the Pick Team page."
        )
    names = ", ".join(players[p["element"]]["web_name"] for p in picks)
    if len(picks) != 15:
        raise ScreenshotError(
            f"I could only see {len(picks)} of your 15 players ({names}). "
            "Send a screenshot that shows the whole squad, including the substitutes."
        )
    shape = Counter(players[p["element"]]["element_type"] for p in picks)
    if shape != Counter(SHAPE):
        counts = ", ".join(f"{shape[t]} {POSITION_NAMES[t]}" for t in SHAPE)
        raise ScreenshotError(
            f"That doesn't add up to an FPL squad: I read {counts} ({names}). Try a sharper screenshot."
        )
    clubs = Counter(players[p["element"]]["team"] for p in picks)
    if max(clubs.values()) > 3:
        raise ScreenshotError(f"That squad has more than 3 players from one club ({names}). Try again.")

    bench_known = sum(p["bench"] for p in picks) == 4
    starters = [p for p in picks if not (bench_known and p["bench"])]
    bench = [p for p in picks if bench_known and p["bench"]]
    starters.sort(key=lambda p: players[p["element"]]["element_type"])
    bench.sort(key=lambda p: players[p["element"]]["element_type"] != 1)  # FPL's bench starts with the keeper
    if sum(p["is_captain"] for p in picks) != 1 or sum(p["is_vice_captain"] for p in picks) > 1:
        for p in picks:
            p["is_captain"] = p["is_vice_captain"] = False
    for position, p in enumerate(starters + bench, 1):
        p["position"] = position
        del p["bench"]
    nxt = data.next_event()
    return {
        "picks": starters + bench,
        "bench_known": bench_known,
        "bank": _tenths(found.get("bank"), 0, 1000),
        "free_transfers": _whole(found.get("free_transfers"), 0, 5),
        "team_name": str(found["team_name"]).strip() if found.get("team_name") else None,
        "read_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "valid_for_gameweek": nxt["id"] if nxt else None,
    }


def _fold(name: str) -> str:
    for a, b in (("ß", "ss"), ("ø", "o"), ("Ø", "O"), ("æ", "ae"), ("đ", "d"), ("ł", "l"), ("ı", "i")):
        name = name.replace(a, b)
    return " ".join(norm(name).split())


def _names(p: dict) -> list[str]:
    names = [p["web_name"], f"{p['first_name']} {p['second_name']}", p["second_name"], p.get("known_name")]
    return [_fold(n) for n in names if n]


def match_player(data: Data, row: dict, exclude: set[int] = frozenset()) -> int | None:
    """The FPL player a screenshot row shows: exact name, then a cut-off name's prefix, then fuzzy;
    narrowed by club and position. Equal candidates go to the most-owned player."""
    raw = str(row.get("name") or "").strip()
    stem = _fold(raw.rstrip(".… "))
    if not stem:
        return None
    players = {pid: p for pid, p in data.players().items() if pid not in exclude}
    names = {pid: _names(p) for pid, p in players.items()}
    found = [pid for pid, ns in names.items() if stem in ns]
    if not found and len(stem) >= 3:
        found = [pid for pid, ns in names.items() if any(n.startswith(stem) for n in ns)]
    if not found:
        found = [p["id"] for p, score in find_players(data, raw.rstrip(".… "), limit=5) if score >= 85]
        found = [pid for pid in found if pid in players]
    for key, value in (("team", _club(data, row.get("club"))), ("element_type", _position(row))):
        narrowed = [pid for pid in found if value and players[pid][key] == value]
        found = narrowed or found
    if not found:
        return None
    return max(found, key=lambda pid: float(players[pid].get("selected_by_percent") or 0))


def _club(data: Data, club) -> int | None:
    if not club:
        return None
    try:
        return resolve_team(data, str(club))["id"]
    except ToolError:
        return None


def _position(row: dict) -> int | None:
    return POSITIONS.get(str(row.get("position") or "").strip().lower())


def _tenths(value, low: int, high: int) -> int | None:
    try:
        tenths = round(float(str(value).replace("£", "").replace("m", "")) * 10)
    except (TypeError, ValueError):
        return None
    return tenths if low <= tenths <= high else None


def _whole(value, low: int, high: int) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if low <= number <= high else None


def _selling_price(price, player: dict) -> int | None:
    """A shown price counts only if it could be a selling price: never above today's, at most £3m below."""
    tenths = _tenths(price, 35, 200)
    now = player["now_cost"]
    return tenths if tenths is not None and now - 30 <= tenths <= now else None


# ---- saving (the CLI keeps one squad; the Telegram bot keeps one per user) ----------------------


def is_current(snap: dict, data: Data) -> bool:
    """A squad is only trusted until the deadline after it was read."""
    try:
        nxt = data.next_event()
    except Exception:  # offline: keep it rather than lose it
        return True
    return not nxt or snap.get("valid_for_gameweek") == nxt["id"]


def path(cache_dir: Path) -> Path:
    return Path(cache_dir) / FILE


def save(cache_dir: Path, snap: dict) -> None:
    p = path(cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(snap), encoding="utf-8")


def load(cache_dir: Path, data: Data | None = None) -> dict | None:
    p = path(cache_dir)
    try:
        snap = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(snap, dict) or not snap.get("picks"):
        return None
    return snap if data is None or is_current(snap, data) else None


def forget(cache_dir: Path) -> bool:
    p = path(cache_dir)
    if p.exists():
        p.unlink()
        return True
    return False


def describe(snap: dict, data: Data) -> str:
    """What was read, in Markdown, so the user can check it."""
    players = data.players()

    def name(p: dict) -> str:
        badge = " (C)" if p.get("is_captain") else " (V)" if p.get("is_vice_captain") else ""
        return players[p["element"]]["web_name"] + badge

    picks = snap["picks"]
    lines = ["**Got your squad from the screenshot.**", ""]
    if snap.get("bench_known"):
        lines.append(f"- Starting XI: {', '.join(name(p) for p in picks[:11])}")
        lines.append(f"- Bench: {', '.join(name(p) for p in picks[11:])}")
    else:
        lines.append(f"- Squad: {', '.join(name(p) for p in picks)}")
    bank, ft = snap.get("bank"), snap.get("free_transfers")
    if bank is not None:
        lines.append(f"- Bank: £{bank / 10:.1f}m")
    if ft is not None:
        lines.append(f"- Free transfers: {ft}")
    missing = [what for what, value in (("money in the bank", bank), ("free transfers", ft)) if value is None]
    if missing:
        lines.extend(
            [
                "",
                f"I couldn't see your {' or '.join(missing)}, so I'll assume "
                + " and ".join(
                    text for text, value in (("£0.0m", bank), ("1 free transfer", ft)) if value is None
                )
                + ". Say yours in your question for better advice, for example "
                '"transfers, I have 2 free transfers and £1.5m".',
            ]
        )
    if snap.get("valid_for_gameweek"):
        lines.extend(["", f"I'll use it until the GW{snap['valid_for_gameweek']} deadline."])
    return "\n".join(lines)
