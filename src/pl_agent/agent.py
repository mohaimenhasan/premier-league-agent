"""The agent loop.

One model, a small set of tools, a hard step limit (the pattern recommended in
OpenAI's "A practical guide to building agents"), plus a cheap guardrail that
checks every number in the answer against the tool results. If numbers can't
be traced to data, an optional stronger model reviews and fixes the draft
(a light version of the draft -> critique -> revise idea behind HydraFusion);
without one, the answer gets a warning note instead of being silently wrong.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from pl_agent import account, screenshot
from pl_agent.config import Settings
from pl_agent.http import HttpCache
from pl_agent.prompts import system_prompt
from pl_agent.providers import ChatProvider, ProviderError, Reply
from pl_agent.router import personal_fpl_question, report_request, route
from pl_agent.sources import Data
from pl_agent.tools import REGISTRY, SKILLS, Ctx, run_tool

Event = Callable[[str, dict], None]


@dataclass
class Answer:
    text: str
    tools_used: list[dict] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    reviewed_by: str = ""
    steps: int = 0
    skills: list[str] = field(default_factory=list)
    needs_team_id: bool = False


# --------------------------------------------------------------------------- tool output trimming


def compact(result: dict, limit: int) -> str:
    """JSON for the model, shortened by trimming the longest lists first (never cutting mid-value)."""
    text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= limit:
        return text
    data = json.loads(text)

    def lists(node, path=()):
        if isinstance(node, list):
            yield path, node
            for i, v in enumerate(node):
                yield from lists(v, (*path, i))
        elif isinstance(node, dict):
            for k, v in node.items():
                yield from lists(v, (*path, k))

    for _ in range(200):
        cands = [(len(json.dumps(lst)), lst) for _, lst in lists(data) if len(lst) > 3]
        if not cands:
            break
        _, longest = max(cands, key=lambda c: c[0])
        del longest[max(3, len(longest) * 2 // 3) :]
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if len(text) <= limit:
            return text[:-1] + ',"note":"list shortened to fit; ask for fewer/more specific results"}'
    return text[:limit] + "...(truncated)"


# --------------------------------------------------------------------------- number verification

_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")
_GROUPED = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?!\d|,\d)")
_SKIP = [
    re.compile(r"\b\d{1,2}:\d{2}\b"),  # times
    re.compile(r"\b(19|20)\d{2}(/\d{2,4})?\b"),  # years, seasons
    re.compile(r"\b(?:GW|gameweek|week|matchweek|MW)\s*\d+\b", re.I),
    re.compile(r"\b\d+\s*(?:st|nd|rd|th)\b"),  # ordinals
    re.compile(r"\b(?:top|last|next|first)\s+\d+\b", re.I),
    re.compile(r"\b\d+\s*(?:gameweeks|games|matches|weeks|days|hours|mins|minutes)\b", re.I),
    re.compile(r"\b\d-\d-\d(?:-\d)?\b"),  # formations
    re.compile(r"\[\d+\]"),
    re.compile(r"(?:/\s*|per\s*|p)90\b", re.I),  # "xG/90", "per 90"
]


def numbers_in(text: str) -> set[float]:
    return {float(m) for m in _NUM.findall(text or "")}


def _checkable(answer: str) -> list[str]:
    # Only normalize prose: compact JSON evidence can contain arrays like [12,345].
    text = _GROUPED.sub(lambda m: m[0].replace(",", ""), answer)
    for rx in _SKIP:
        text = rx.sub(" ", text)
    found = []
    for raw in _NUM.findall(text):
        v = float(raw)
        if "." in raw or abs(v) > 10:
            found.append(raw)
    return found


def unsupported_numbers(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer that appear nowhere in the evidence (tool results + question), allowing rounding."""
    known = numbers_in(evidence)
    bad = []
    for raw in _checkable(answer):
        v = float(raw)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10**-decimals + 1e-9
        if not any(abs(v - k) <= tol or abs(abs(v) - abs(k)) <= tol for k in known):
            bad.append(raw.lstrip("+"))
    return list(dict.fromkeys(bad))


# --------------------------------------------------------------------------- agent

FINAL_NUDGE = "Stop calling tools. Answer the user's question now using only the tool results above."
SCREENSHOT_NO_HISTORY = "Your screenshot shows your squad, but not your points or rank history."
REVIEW = """You check answers written by a smaller model. Below are the user's question, the raw tool results \
(the only trustworthy data) and the draft answer. These numbers in the draft were not found in the data: {bad}.
Rewrite the answer so every fact and number comes from the tool results (simple sums or differences of them are fine). \
Keep it short and keep the useful advice. Output only the final answer."""


def _standings(result: dict) -> str:
    view = result["view"]
    title = "Premier League" + (f" ({view})" if view != "overall" else "")
    lines = [
        f"**{title} {result['season']}**",
        "",
        "| # | Club | P | W | D | L | GF | GA | GD | Pts |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["table"]:
        lines.append(
            "| {pos} | {team} | {p} | {w} | {d} | {l} | {gf} | {ga} | {gd:+d} | {pts} |".format(**row)
        )
    return "\n".join(lines)


CHIP_SHORT = {"Wildcard": "WC", "Free Hit": "FH", "Bench Boost": "BB", "Triple Captain": "TC"}


def _scorecard(result: dict) -> str:
    weeks = result["weekly"]
    lines = [
        f"**GW{weeks[0]['gw']}-GW{weeks[-1]['gw']}: {result['net_points']} points** after transfer hits "
        f"({result['average_net_points']:.2f} per week).",
        "",
    ]
    if vs := result.get("vs_fpl_average"):
        lines.append(
            f"- Beat the FPL average in {vs['weeks_above']} of {vs['weeks_compared']} finished weeks "
            f"({vs['points_difference']:+d} points against the average in total)."
        )
    best = ", ".join(f"GW{gw}" for gw in result["best_gameweeks"])
    worst = ", ".join(f"GW{gw}" for gw in result.get("worst_gameweeks", []))
    line = f"- Best: {best} with {max(w['net'] for w in weeks)} points."
    if worst:
        line += f" Worst: {worst} with {min(w['net'] for w in weeks)}."
    lines.append(line)
    extras = []
    if "captain_points" in result:
        extras.append(f"Captains earned {result['captain_points']} points")
    if result.get("bench_points") is not None:
        extras.append(f"{result['bench_points']} points were left on the bench")
    if result.get("transfer_hits"):
        extras.append(f"hits cost {result['transfer_hits']} points")
    if extras:
        lines.append("- " + "; ".join(extras) + ".")
    gained = result["places_gained"]
    if gained is not None:
        direction = "up" if gained > 0 else "down"
        change = f"{direction} {abs(gained):,} places" if gained else "unchanged"
        lines.append(
            f"- Overall rank: {result['rank_before_period']:,} to {result['overall_rank']:,} ({change})."
        )
    lines.extend(
        [
            "",
            "| GW | Points | Average | Hits | Net | Bench | Captain | GW rank | Overall rank |",
            "|---:|---:|---:|---:|---:|---:|:---|---:|---:|",
        ]
    )

    def num(value) -> str:
        return f"{value:,}" if isinstance(value, int) else "-"

    for row in weeks:
        gw = f"{row['gw']} {CHIP_SHORT.get(row['chip'], row['chip'])}" if row.get("chip") else str(row["gw"])
        captain = f"{row['captain']} {row['captain_points']}" if row.get("captain") else "-"
        lines.append(
            f"| {gw} | {row['points']} | {num(row.get('average'))} | {row['hits']} | {row['net']} | "
            f"{num(row.get('bench_points'))} | {captain} | {num(row.get('gw_rank'))} | {num(row['overall_rank'])} |"
        )
    if transfers := result.get("transfers"):
        lines.extend(
            [
                "",
                "**Transfers** (points each player scored from that gameweek on)",
                "",
                "| GW | Out | In | Out pts | In pts | Gain |",
                "|---:|:---|:---|---:|---:|---:|",
            ]
        )
        for t in transfers:
            gw = f"{t['gw']} {CHIP_SHORT.get(t['chip'], t['chip'])}" if t.get("chip") else str(t["gw"])
            pts = t["points_since"]
            lines.append(f"| {gw} | {t['out']} | {t['in']} | {pts['out']} | {pts['in']} | {t['gain']:+d} |")
        lines.append(f"\nNet gain from these transfers: {sum(t['gain'] for t in transfers):+d} points.")
    if result["provisional_gameweeks"]:
        live = ", ".join(f"GW{gw}" for gw in result["provisional_gameweeks"])
        lines.extend(["", f"{live} is provisional. History ranks can differ from the live profile."])
    return "\n".join(lines)


def _form(card: dict) -> str:
    r = card.get("last_5") or {}
    if not r:
        return f"{card['name']}: no recent games"
    detail = f"{r['goals']}G {r['assists']}A, xGI {r['xgi']:.1f}"
    if "clean_sheets" in r:
        detail += f", {r['clean_sheets']} CS"
    if "defcon_hits" in r:
        detail += f", DEFCON {r['defcon_hits']}/{len(r['points'])}"
    points = ", ".join(str(p) for p in r["points"])
    total, starts = r["total"], r["starts"]
    return (
        f"{card['name']} {points} = {total} pt{'' if total == 1 else 's'} "
        f"({starts} start{'' if starts == 1 else 's'}, {detail})"
    )


def _run(card: dict) -> str:
    return f"{card['name']} {card.get('fixture_run') or '-'}"


def _compact_fixtures(text: str) -> str:
    """'BHA(H) 4, NFO(A) 3' -> 'BHA 4, nfo 3' (capitals home, lower case away)."""
    return re.sub(r"(\w+)\((H|A)\) (\d)", lambda m: f"{m[1] if m[2] == 'H' else m[1].lower()} {m[3]}", text)


def _short_flag(text: str) -> str:
    if m := re.match(r"Rotation risk: (\d+%) chance to start", text):
        return f"{m[1]} to start"
    if m := re.match(r"(\d+) yellow cards", text):
        return f"{m[1]} yellows, ban risk"
    if m := re.match(r"Tough fixtures: average FDR ([\d.]+)", text):
        return f"Tough run (FDR {m[1]})"
    if text.startswith("No fixture in "):
        return "Blank " + text.removeprefix("No fixture in ")
    if m := re.match(r"([^,:]+)(?:, (\d+)% chance to play)?", text):
        return f"{m[1]} {m[2]}%" if m[2] else m[1]
    return text


def _move_lines(i: int, m: dict, span: str, detail: str, shown: set[str]) -> list[str]:
    """One move: headline, reasons, fixtures and form. The sold player's side is shown once."""
    gain = m["team_gain"]
    lines = [
        "",
        f"{i}. **{m['out']['name']} → {m['in']['player']}**{detail}: "
        f"**{gain[span]:+.1f} pts** over {span}, {gain['next_gw']:+.1f} next gameweek.",
        f"   - For: {'; '.join(m['for']) or 'nothing beyond the projection'}.",
    ]
    if m["against"]:
        lines.append(f"   - Against: {'; '.join(m['against'])}.")
    out = m["out"]
    both = "fixture_run" in out and out["name"] not in shown
    lines.append(f"   - Fixtures (FDR): {_run(m['in'])}" + (f" | {_run(out)}" if both else ""))
    lines.append(f"   - Last 5: {_form(m['in'])}" + (f" | {_form(out)}" if both else ""))
    shown.add(out["name"])
    if m.get("alternatives"):
        lines.append(f"   - Alternatives: {'; '.join(m['alternatives'])}")
    return lines


def _transfer_report(result: dict) -> str:
    span = result["gameweeks"]
    lines = [
        f"**Transfer advice, {span}**: {result['free_transfers']} free transfers, "
        f"£{result['bank']:.1f}m in the bank.",
    ]
    if result.get("chips"):
        lines.extend(["", f"> **Chips:** {result['chips']}"])
    shown: set[str] = set()
    moves = result.get("suggested_moves") or []
    if moves:
        lines.extend(["", "**Suggested moves**"])
    for i, m in enumerate(moves, 1):
        lines.extend(_move_lines(i, m, span, f", {m['transfer']}, £{m['bank_after']:.1f}m left", shown))
    if result.get("suggestion"):
        lines.extend(["", result["suggestion"]])
    options = result.get("replacement_options") or []
    if options:
        lines.extend(["", "**Other replacements**" if moves else "**Replacement options**"])
    selling = {card["name"]: card for card in result.get("selling") or []}
    for i, m in enumerate(options, 1):
        name = m["move"].split(" -> ")[0]
        lines.extend(_move_lines(i, {**m, "out": selling.get(name, {"name": name})}, span, "", shown))
    lines.extend(
        [
            "",
            f"**Your squad**, weakest link first (xP over {span}; best swap = that one transfer on its own)",
            "",
            "| Player | Sell | xP | Fixtures (FDR) | Last 5 | Best swap | Flags |",
            "|:---|---:|---:|:---|---:|:---|:---|",
        ]
    )
    for row in result["squad"]:
        last5 = row["last_5_points"] if row["last_5_points"] is not None else "-"
        swap = row.get("best_swap", "-").removesuffix(" pts")
        flags = ", ".join(_short_flag(f) for f in row.get("flags", [])) or "-"
        lines.append(
            f"| {row['player']} | £{row['sell_price']:.1f}m | {row['xp']:.1f} | "
            f"{_compact_fixtures(row['fixtures']) or '-'} | {last5} | {swap} | {flags} |"
        )
    lines.extend(
        [
            "",
            "_Fixtures: capitals = home, lower case = away; FDR is FPL's 1 (easy) to 5 (hard) rating._",
            "",
            f"_{result['method']}_",
        ]
    )
    return "\n".join(lines)


def _chip_report(result: dict) -> str:
    lines = ["**Chips**", ""]
    lines.extend(f"- {line}" for line in result["advice"])
    if result.get("chips_available"):
        lines.extend(["", "Available:"])
        lines.extend(f"- {chip}: {window}" for chip, window in result["chips_available"].items())
    if squad := result.get("wildcard_squad"):
        lines.extend(
            [
                "",
                "**Wildcard squad**",
                f"- Out: {', '.join(squad['transfers_out']) or '-'}",
                f"- In: {', '.join(squad['transfers_in']) or '-'}",
                f"- XI: {', '.join(squad['starting_xi'])}",
                f"- Bench: {', '.join(squad['bench'])}; £{squad['bank_after']:.1f}m left",
            ]
        )
    weeks = result.get("gameweeks") or []
    if weeks and "bench_boost_gain" in weeks[0]:
        lines.extend(
            [
                "",
                "With your current squad, projected gain per gameweek:",
                "",
                "| GW | Bench Boost | Triple Captain | Free Hit | Doubles | Blanks |",
                "|---:|---:|:---|---:|:---|:---|",
            ]
        )
        for w in weeks:
            fh = w.get("free_hit_gain")
            lines.append(
                f"| {w['gameweek']} | {w['bench_boost_gain']:+.1f} | {w['triple_captain_gain']:+.1f} "
                f"({w['triple_captain_pick']}) | {'-' if fh is None else f'{fh:+.1f}'} | "
                f"{', '.join(w['teams_with_double']) or '-'} | {', '.join(w['teams_with_blank']) or '-'} |"
            )
    lines.extend(["", f"_{result['note']}_"])
    return "\n".join(lines)


def make_ctx(s: Settings, data) -> Ctx:
    """Tool context with the user's saved team id, imported my-team data and screenshot squad, if any."""
    try:
        acc = account.load(s.cache_dir, data)
    except Exception:
        acc = None
    try:
        squad = screenshot.load(s.cache_dir, data)
    except Exception:
        squad = None
    return Ctx(data, team_id=s.team_id or None, account=acc, squad=squad)


class Agent:
    def __init__(
        self,
        settings: Settings | None = None,
        data: Data | None = None,
        provider: ChatProvider | None = None,
        reviewer: ChatProvider | None = None,
        on_event: Event | None = None,
    ):
        self.s = settings or Settings.load()
        self.data = data or Data(HttpCache(self.s.cache_dir))
        self.ctx = make_ctx(self.s, self.data)
        self.provider = provider or ChatProvider(
            self.s.base_url,
            self.s.model,
            self.s.api_key,
            self.s.request_timeout,
            self.s.num_ctx,
            azure_reasoning_effort=self.s.azure_reasoning_effort,
        )
        if reviewer is None and self.s.escalate_model:
            reviewer = ChatProvider(
                self.s.escalate_base_url or self.s.base_url,
                self.s.escalate_model,
                self.s.reviewer_key,
                self.s.request_timeout,
                self.s.num_ctx,
                azure_reasoning_effort=self.s.azure_reasoning_effort,
            )
        self.reviewer = reviewer
        self.on_event = on_event or (lambda kind, payload: None)
        self.history: list[dict] = []  # final user/assistant turns only, to keep prompts small
        self._pending_question: str | None = None

    def reset(self) -> None:
        self.history.clear()
        self._pending_question = None
        self.ctx.team_id = self.s.team_id or None

    def tools_for(self, skills: list[str]) -> list[dict]:
        return [t.schema() for t in REGISTRY.values() if t.skill in skills]

    @property
    def pending_question(self) -> str | None:
        """The question waiting for a team id, if the last answer asked for one."""
        return self._pending_question

    def _ask_team_id(self, question: str) -> Answer:
        self._pending_question = question
        screenshot_note = f"{SCREENSHOT_NO_HISTORY} " if self._squad() else ""
        return Answer(
            f"{screenshot_note}What's your FPL team ID? {account.TEAM_ID_HELP}\n\n"
            "Enter the number or paste your Points URL to continue, or type `skip` to cancel. "
            "To save it for future chats, run `pl-agent connect --team-id <id>`.",
            skills=["core", "fpl"],
            needs_team_id=True,
        )

    def _squad(self) -> dict | None:
        """The squad read from a screenshot, until the deadline after it was read."""
        if self.ctx.squad and not screenshot.is_current(self.ctx.squad, self.data):
            self.ctx.squad = None
        return self.ctx.squad

    def read_screenshot(self, image: bytes) -> dict:
        """Read the user's squad from a screenshot and use it for 'my team' questions without a team id.

        A question waiting for a team id stops waiting; ask it again (``pending_question`` before
        this call) to answer it from the squad. Raises screenshot.ScreenshotError (a message for the
        user) or ProviderError."""
        self.on_event("tool_start", {"name": "read_screenshot", "args": {}})
        ok = False
        try:
            snap = screenshot.read(self.provider, self.data, image)
            ok = True
        finally:
            self.on_event("tool_end", {"name": "read_screenshot", "ok": ok, "chars": 0, "preview": ""})
        self.ctx.squad = snap
        self._pending_question = None
        return snap

    def ask(self, question: str, stream: bool = False) -> Answer:
        report = report_request(question)
        if report and report[0] == "league_table":
            return self._report(question, *report)
        if report:
            self._pending_question = None
        pending = self._pending_question
        supplied_id = account.team_id_from_text(question, reply=bool(pending))
        if (
            not pending
            and not supplied_id
            and re.search(r"\b(?:where|how|what)\b.*\b(?:team|fpl|entry) id\??$", question.strip(), re.I)
        ):
            return Answer(account.TEAM_ID_HELP)
        if pending:
            if question.strip().lower() in {"skip", "cancel"}:
                self._pending_question = None
                return Answer("Cancelled. You can still ask general FPL questions.")
            if not supplied_id:
                answer = self._ask_team_id(pending)
                answer.text = "Enter a positive team ID or your FPL Points page URL. " + answer.text
                return answer
            question = pending
            report = report_request(question)
            self._pending_question = None

        personal = bool(pending or report) or personal_fpl_question(question)
        team_id = supplied_id or self.ctx.team_id
        squad = None if team_id else self._squad()
        if personal and not team_id and (not squad or (report and report[0] == "fpl_history")):
            return self._ask_team_id(question)
        if personal and supplied_id and not self.ctx.team_id:
            self.ctx.team_id = supplied_id

        if report:
            name, args = report
            return self._report(question, name, {**args, **({"team_id": team_id} if team_id else {})})

        last_user = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), "")
        skills = route(question, last_user)
        if (personal or supplied_id) and "fpl" not in skills:
            skills.insert(1, "fpl")
        tools = self.tools_for(skills)
        self.on_event("route", {"skills": skills, "tools": [t["function"]["name"] for t in tools]})
        exact = bool(self.ctx.account and self.ctx.account.get("team_id") == team_id)
        squad_names = (
            [self.data.players()[p["element"]]["web_name"] for p in squad["picks"]] if squad else None
        )
        messages = [
            {"role": "system", "content": system_prompt(self.data, team_id, exact, squad_names)},
            *self.history[-6:],
        ]
        messages.append({"role": "user", "content": question})
        used: list[dict] = []
        seen: dict[str, str] = {}
        evidence = [question]
        reply = Reply()
        on_token = (lambda t: self.on_event("token", {"text": t})) if stream else None
        steps = 0
        for steps in range(1, self.s.max_steps + 1):
            self.on_event("thinking", {"step": steps})
            reply = self.provider.chat(messages, tools, on_token=on_token)
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                call.arguments = self._drop_invented_overrides(call.name, call.arguments, question)
                tool = REGISTRY.get(call.name)
                if tool and "team_id" in tool.params:
                    if team_id:
                        call.arguments["team_id"] = team_id
                    elif squad and tool.squad_ok:
                        call.arguments.pop("team_id", None)
                    elif "team_id" in tool.required or (
                        call.name == "plan_transfers" and not call.arguments.get("wildcard")
                    ):
                        return self._ask_team_id(question)
                    else:
                        call.arguments.pop("team_id", None)
            messages.append(reply.message())
            for call in reply.tool_calls:
                key = call.name + json.dumps(call.arguments, sort_keys=True)
                self.on_event("tool_start", {"name": call.name, "args": call.arguments})
                if key in seen:
                    out = seen[key]
                    ok = True
                else:
                    result = run_tool(self.ctx, call.name, call.arguments)
                    ok = "error" not in result
                    out = compact(result, self.s.tool_chars)
                    seen[key] = out
                    evidence.append(out)
                used.append({"name": call.name, "args": call.arguments, "ok": ok})
                self.on_event(
                    "tool_end", {"name": call.name, "ok": ok, "chars": len(out), "preview": out[:200]}
                )
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": out})
        else:
            messages.append({"role": "user", "content": FINAL_NUDGE})
            reply = self.provider.chat(messages, None, on_token=on_token)
        text = reply.content.strip() or "Sorry, I couldn't produce an answer. Try rephrasing the question."
        if stream:
            self.on_event("stream_end", {})

        answer = Answer(text, used, [], "", steps, skills)
        self._verify(answer, question, "\n".join(evidence))
        return self._remember(question, answer)

    def _report(self, question: str, name: str, args: dict) -> Answer:
        # Render factual tables directly: models can skip the tool or omit rows when summarising.
        skills = ["core", REGISTRY[name].skill]
        self.on_event("route", {"skills": skills, "tools": [name]})
        self.on_event("tool_start", {"name": name, "args": args})
        result = run_tool(self.ctx, name, args)
        ok = "error" not in result
        if ok:
            render = {
                "fpl_history": _scorecard,
                "transfer_advice": _transfer_report,
                "chip_advice": _chip_report,
            }.get(name, _standings)
            text = render(result)
            text += f"\n\n{result['source']} - {result['as_of']}"
        else:
            text = f"Couldn't load the report: {result['error']}"
        self.on_event("tool_end", {"name": name, "ok": ok, "chars": len(text), "preview": text[:200]})
        used = [{"name": name, "args": args, "ok": ok}]
        return self._remember(question, Answer(text, tools_used=used, steps=1, skills=skills))

    def _remember(self, question: str, answer: Answer) -> Answer:
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer.text}]
        return answer

    def _drop_invented_overrides(self, name: str, args: dict, question: str) -> dict:
        """Small models fill every optional field (e.g. bank=0). Keep override values only if the user said them."""
        tool = REGISTRY.get(name)
        if not tool or not tool.user_only or not isinstance(args, dict):
            return args
        said = numbers_in(" ".join([question, *(m["content"] for m in self.history if m["role"] == "user")]))
        out = {}
        for k, v in args.items():
            if k in tool.user_only:
                try:
                    if float(v) not in said:
                        continue
                except (TypeError, ValueError):
                    continue
            out[k] = v
        return out

    def _verify(self, answer: Answer, question: str, evidence: str) -> None:
        bad = unsupported_numbers(answer.text, evidence)
        if bad and self.reviewer is not None:
            self.on_event("review", {"model": self.reviewer.model, "numbers": bad})
            prompt = [
                {"role": "system", "content": REVIEW.format(bad=", ".join(bad))},
                {
                    "role": "user",
                    "content": f"Question:\n{question}\n\nTool results:\n{evidence[:24000]}\n\nDraft answer:\n{answer.text}",
                },
            ]
            try:
                revised = self.reviewer.chat(prompt).content.strip()
            except ProviderError as e:
                self.on_event("error", {"message": f"review failed: {e}"})
                revised = ""
            if revised:
                answer.text, answer.reviewed_by = revised, self.reviewer.model
                bad = unsupported_numbers(revised, evidence)
        answer.unsupported_numbers = bad
        if bad:
            answer.text += (
                f"\n\n_Note: I couldn't match {', '.join(bad[:6])} to the live data I fetched. "
                "Treat those figures with care._"
            )


def describe_skills() -> str:
    return "\n".join(f"{k}: {v}" for k, v in SKILLS.items())
