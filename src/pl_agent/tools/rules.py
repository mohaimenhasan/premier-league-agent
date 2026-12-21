"""Rules: live FPL rules from the API plus keyword (BM25) search over a small built-in knowledge base.

No vector database: the knowledge base is a few pages of rules, and keyword search
finds the right section reliably. Live, structured data goes through the other tools.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from importlib import resources

from pl_agent.tools import Ctx, tool

SRC = "fantasy.premierleague.com"
WORD = re.compile(r"[a-z0-9]+")
STOP = set(
    "the a an and or of to in on for is are be by with what how do does can i my you it if at as".split()
)


SYNONYMS = {
    "autosub": "automatic substitution",
    "autosubs": "automatic substitutions",
    "fh": "free hit",
    "wc": "wildcard",
    "bb": "bench boost",
    "tc": "triple captain",
    "3xc": "triple captain",
    "ft": "free transfer",
    "fts": "free transfers",
    "dc": "defensive contribution",
    "defcon": "defensive contribution",
    "cs": "clean sheet",
    "gd": "goal difference",
    "relegated": "relegation",
    "subs": "substitutes",
    "hit": "hit points cost",
}


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _tokens(s: str) -> list[str]:
    words = []
    for w in WORD.findall(s.lower()):
        words.extend(WORD.findall(SYNONYMS.get(w, w)))
    return [_stem(w) for w in words if w not in STOP]


def _sections() -> list[tuple[str, str]]:
    out = []
    for f in sorted(resources.files("pl_agent.kb").iterdir(), key=lambda f: f.name):
        if not f.name.endswith(".md"):
            continue
        doc = f.read_text(encoding="utf-8")
        title = doc.splitlines()[0].lstrip("# ").strip()
        for part in re.split(r"\n(?=## )", doc):
            head = part.splitlines()[0].lstrip("# ").strip()
            out.append((f"{title} > {head}" if head != title else title, part.strip()))
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [_tokens(d) for d in docs]
        self.avg = sum(len(t) for t in self.toks) / max(1, len(self.toks))
        self.df = Counter(w for t in self.toks for w in set(t))
        self.n, self.k1, self.b = len(docs), k1, b

    def scores(self, q: str) -> list[float]:
        qt = _tokens(q)
        out = []
        for t in self.toks:
            tf = Counter(t)
            s = 0.0
            for w in qt:
                if w not in tf:
                    continue
                idf = math.log(1 + (self.n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += (
                    idf
                    * tf[w]
                    * (self.k1 + 1)
                    / (tf[w] + self.k1 * (1 - self.b + self.b * len(t) / self.avg))
                )
            out.append(s)
        return out


_INDEX: tuple[list[tuple[str, str]], BM25] | None = None


def _index():
    global _INDEX
    if _INDEX is None:
        secs = _sections()
        _INDEX = (secs, BM25([f"{h}\n{b}" for h, b in secs]))
    return _INDEX


@tool(
    "search_rules",
    "Search the built-in rules notes (FPL rules: transfers, chips, captaincy, autosubs, prices, "
    "scoring; Premier League: tie-breakers, relegation, squads, substitutes).",
    "rules",
    {"query": {"type": "string"}},
    ["query"],
)
def search_rules(ctx: Ctx, query: str) -> dict:
    secs, bm = _index()
    sc = bm.scores(query)
    ranked = sorted(range(len(secs)), key=lambda i: sc[i], reverse=True)[:3]
    hits = [{"section": secs[i][0], "text": secs[i][1]} for i in ranked if sc[i] > 0]
    return {"results": hits or "no matching section", "source": "built-in notes (official links inside)"}


@tool(
    "fpl_rules",
    "Current FPL scoring (points per action by position), squad limits, budget, transfer rules and "
    "chip windows, read live from FPL.",
    "rules",
    sources=[SRC],
)
def fpl_rules(ctx: Ctx) -> dict:
    bs = ctx.data.bootstrap()
    gc = bs.get("game_config", {})
    sc = {
        k: v
        for k, v in gc.get("scoring", {}).items()
        if not k.startswith("mng_") and v not in (0, {"DEF": 0, "FWD": 0, "GKP": 0, "MID": 0})
    }
    r = gc.get("rules", bs.get("game_settings", {}))
    return {
        "scoring": sc,
        "scoring_notes": {
            "goals_conceded": "per 2 goals conceded",
            "saves": "per 3 saves",
            "defensive_contribution": "DEF need 10 CBIT, MID/FWD need 12 CBIRT in a match",
            "short_play/long_play": "1-59 minutes / 60+ minutes",
        },
        "squad": {
            "size": r.get("squad_squadsize"),
            "starters": r.get("squad_squadplay"),
            "max_per_club": r.get("squad_team_limit"),
            "budget": (r.get("squad_total_spend") or 0) / 10,
        },
        "transfers": {
            "max_saved_free_transfers": 1 + (r.get("max_extra_free_transfers") or 0),
            "hit_cost": 4,
            "sell_on_fee": "you keep half of any price rise (rounded down)",
        },
        "chips": [
            {"chip": c["name"], "from_gw": c["start_event"], "to_gw": c["stop_event"]}
            for c in bs.get("chips", [])
        ],
    }
