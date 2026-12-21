"""Pick which skills (tool groups) the model sees for a question.

Small local models choose tools far more reliably from 5-10 tools than from 25,
and every tool schema costs prompt tokens. The router is a cheap keyword match;
``core`` is always included and the model can still call any registered tool.
"""

from __future__ import annotations

import re

KEYWORDS: dict[str, list[str]] = {
    "fpl": [
        "fpl",
        "fantasy",
        "captain",
        "captaincy",
        "transfer",
        "wildcard",
        "free hit",
        "bench boost",
        "triple captain",
        "chip",
        "differential",
        "price",
        "rise",
        "fall",
        "value",
        "budget",
        "bank",
        "ownership",
        "owned",
        "template",
        "my team",
        "team id",
        "mini league",
        "mini-league",
        "league id",
        "rank",
        "points",
        "xp",
        "expected points",
        "pick",
        "buy",
        "sell",
        "bring in",
        "get rid",
        "replace",
        "injur",
        "doubt",
        "suspend",
        "news",
        "fit",
        "fixture difficulty",
        "fdr",
        "easy fixtures",
        "best fixtures",
        "worst fixtures",
        "rotation",
        "punt",
        "cheap",
        "enabler",
        "premium",
        "haul",
        "bonus",
        "bps",
        "defensive contribution",
        "cbit",
        "start or",
        "who should",
        "worth",
        "form",
        "gameweek",
        "gw",
        "dgw",
        "bgw",
        "double",
        "blank",
        "plan",
    ],
    "matches": [
        "fixture",
        "fixtures",
        "result",
        "results",
        "score",
        "scores",
        "live",
        "match",
        "game",
        "kick off",
        "kickoff",
        "kick-off",
        "playing",
        "play next",
        "lineup",
        "line-up",
        "line up",
        "starting xi",
        "scored",
        "goalscorer",
        "assist",
        "card",
        "red card",
        "sub",
        "won",
        "lost",
        "draw",
        "beat",
        "vs",
        " v ",
        "against",
        "today",
        "tonight",
        "tomorrow",
        "weekend",
        "when do",
        "when is",
        "derby",
    ],
    "table": [
        "table",
        "standings",
        "position",
        "top four",
        "top 4",
        "top of",
        "bottom",
        "relegat",
        "title",
        "points gap",
        "league leaders",
        "form",
        "unbeaten",
        "streak",
        "champions league spot",
        "europe",
    ],
    "stats": [
        "stat",
        "stats",
        "most goals",
        "top scorer",
        "golden boot",
        "most assists",
        "clean sheets",
        "xg",
        "xa",
        "xgi",
        "shots",
        "tackles",
        "passes",
        "chances",
        "saves",
        "possession",
        "leaders",
        "how many goals",
        "how many assists",
        "season so far",
        "per 90",
        "conversion",
    ],
    "rules": [
        "rule",
        "rules",
        "how does",
        "how do",
        "what happens",
        "explain",
        "allowed",
        "can i",
        "deadline",
        "autosub",
        "auto sub",
        "auto-sub",
        "scoring",
        "how many points",
        "tiebreak",
        "tie-break",
        "var",
        "offside",
        "relegation",
        "promotion",
        "how many teams",
        "selling price",
        "chip rules",
    ],
}

DEFAULT = ["fpl", "matches", "table"]


_PERSONAL_FPL = re.compile(
    r"\b(?:my (?:(?:(?:premier league|e?pl) )?fantasy|fpl|team|squad|line ?up|starting (?:xi|11)|"
    r"bench|captain|(?:free )?transfers?|chips?|wildcard|free hit|rank|points|players?|picks?|gw\d+)"
    r"|rmt|(?:my stats|did i do) in (?:fpl|fantasy)"
    r"|who(?:m)? (?:should|do|can) i (?:captain|bench|start|sell|transfer|bring in)"
    r"|(?:what|which) transfers? (?:should|can) i (?:make|do)"
    r"|should i (?:play |use )?(?:wildcard|free hit|bench boost|triple captain|take a hit)"
    r"|(?:free transfers?|chips?|points) (?:do|did) i (?:have|get|score))\b"
)


_TABLE_REQUEST = re.compile(
    r"(?:(?:can you |could you )?(?:show|give|get|list|display)(?: me)? |what(?:'s| is| are) )?"
    r"(?:the )?(?:(?:current|latest|full|live|overall) )*"
    r"(?:(?:premier league|epl|pl|league) )?(?:(home|away) )?(?:tables?|standings)"
)
_HISTORY_REQUEST = re.compile(
    r"(?:how (?:did i do|have i done|have i been doing|did my team do)|"
    r"(?:(?:show|give) (?:me )?)?my (?:fpl )?(?:performance|history|results|scores|points)) "
    r"(?:(?:over|in|for) )?(?:the )?(?:last|past) (\d{1,2}|[a-z]+) (completed |finished )?"
    r"(?:weeks?|gameweeks?|gws?)"
)
_COUNTS = {
    word: n
    for n, word in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)
}
_WEEK = r"(?: (?:this|next) (?:week|gameweek|gw))?"
_TRANSFER_REQUEST = re.compile(
    r"(?:(?:give me |show me |get )?(?:my )?(?:fpl )?transfer (?:advice|suggestions|recommendations|targets)"
    r"|(?:suggest|recommend) (?:some |my )?transfers"
    r"|(?:what|which) transfers? should i (?:make|do)"
    r"|who should i (?:transfer(?: in| out)?|sell|buy|bring in|get in))" + _WEEK
)
_CHIP_REQUEST = re.compile(
    r"(?:(?:give me |show me )?(?:my )?(?:fpl )?chip (?:advice|plan|strategy)"
    r"|when should i (?:use|play) my chips"
    r"|(?:what|which) chips? should i (?:use|play)(?: and when)?)" + _WEEK
)


def report_request(question: str) -> tuple[str, dict] | None:
    """Only standalone requests for a table, scorecard or advice report, not questions asking for analysis."""
    text = " ".join(question.lower().split()).strip(" !?.").removeprefix("please ").removesuffix(" please")
    if table := _TABLE_REQUEST.fullmatch(text):
        return "league_table", {"view": table[1] or "overall"}
    if history := _HISTORY_REQUEST.fullmatch(text):
        count = history[1]
        last = int(count) if count.isdecimal() else _COUNTS.get(count, 0)
        if 1 <= last <= 38:
            return "fpl_history", {"last": last, "completed_only": bool(history[2])}
    if _TRANSFER_REQUEST.fullmatch(text):
        return "transfer_advice", {}
    if _CHIP_REQUEST.fullmatch(text):
        return "chip_advice", {}
    return None


def personal_fpl_question(question: str) -> bool:
    """Requests that need the manager's actual squad rather than league-wide advice."""
    q = re.sub(r"[\s_-]+", " ", question.lower())
    if re.search(r"\b(?:how (?:do i|to) (?:change|set|pick)|how many players can i|what happens if)\b", q):
        return False
    return bool(_PERSONAL_FPL.search(q))


def route(question: str, history: str = "") -> list[str]:
    q = " " + re.sub(r"\s+", " ", (question or "").lower()) + " "
    picked = [skill for skill, words in KEYWORDS.items() if any(w in q for w in words)]
    if not picked and history:
        picked = route(history)[1:]  # follow-up like "and him?" keeps the previous topic
    if not picked:
        picked = DEFAULT
    return ["core", *[s for s in picked if s != "core"]]
