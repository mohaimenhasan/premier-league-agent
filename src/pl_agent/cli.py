"""Command line interface: ``pl-agent`` (alias ``premier-league-agent``)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pl_agent import __version__
from pl_agent.config import Settings

CONFIG_TEMPLATE = """# premier-league-agent config. Environment variables PL_AGENT_<NAME> override these.

# Any OpenAI-compatible chat API. Default: local Ollama.
base_url = "{base_url}"
model = "{model}"
api_key = "{api_key}"

# Optional stronger model that reviews answers whose numbers can't be matched to live data.
# Example (Ollama cloud): escalate_model = "gpt-oss:120b-cloud"
escalate_model = "{escalate_model}"
escalate_base_url = "{escalate_base_url}"
escalate_api_key = "{escalate_api_key}"

max_steps = {max_steps}
num_ctx = {num_ctx}
"""

HELP_CHAT = """Ask anything about the Premier League or FPL. Examples:
  who should I captain this week?
  best midfielders under 7m for the next 5 gameweeks
  should I sell Havertz?   |   when should I use my chips?   |   how has my team done lately?
  Arsenal's next 3 fixtures   |   league table   |   live scores   |   who's injured at Chelsea?
Quick reports: /transfers  /chips  /history  /table (paste your FPL team ID or Points URL when asked)
No team ID? /screenshot <file> reads your squad from a screenshot of your FPL team.
Type / for all commands, or /login to change provider or model."""

CHAT_COMMANDS = {
    "/login": "Change provider or model",
    "/model": "Show your current model",
    "/table": "Show the Premier League standings",
    "/history": "Show your last eight FPL gameweeks",
    "/transfers": "Suggest transfers for your FPL team, with the evidence",
    "/chips": "Plan your FPL chips",
    "/screenshot": "Read your FPL squad from a screenshot file",
    "/tools": "List football tools",
    "/reset": "Clear this conversation",
    "/help": "Show example questions",
    "/exit": "Exit chat",
    "/quit": "Exit chat (same as /exit)",
}


def _utf8() -> None:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def _data(s: Settings):
    from pl_agent.http import HttpCache
    from pl_agent.sources import Data

    return Data(HttpCache(s.cache_dir))


def _console():
    from rich.console import Console

    return Console(highlight=False)


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _login(s: Settings, *, session: bool, provider: str | None = None) -> bool:
    from pl_agent.onboarding import login

    if not _interactive():
        print("Run 'pl-agent login' in an interactive terminal.", file=sys.stderr)
        return False
    try:
        return login(s, _console(), session=session, provider=provider)
    except (KeyboardInterrupt, EOFError):
        print("\nSetup cancelled.")
        return False
    except OSError:
        print(f"Could not save settings to {s.config_path}. Check write permissions.", file=sys.stderr)
        return False


def cmd_login(s: Settings, args) -> int:
    return 0 if _login(s, session=False, provider=args.provider) else 1


def cmd_logout(s: Settings, args) -> int:
    from pl_agent.onboarding import logout

    return 0 if logout(s, _console()) else 1


# --------------------------------------------------------------------------- chat / ask


class Printer:
    """Turns agent events into terminal output (spinner, tool lines, streamed text)."""

    def __init__(self, console, verbose: bool = False):
        self.c = console
        self.verbose = verbose
        self.status = None
        self.markdown = None
        self.streamed = False

    def _spin(self, text: str) -> None:
        self._stop()
        self.status = self.c.status(text, spinner="dots")
        self.status.start()

    def _stop(self) -> None:
        if self.status:
            self.status.stop()
            self.status = None
        if self.markdown:
            self.markdown.close()
            self.markdown = None

    def __call__(self, kind: str, p: dict) -> None:
        if kind == "route" and self.verbose:
            self.c.print(f"[dim]skills: {', '.join(p['skills'])}[/]")
        elif kind == "thinking":
            self._spin("thinking..." if p["step"] == 1 else "reading the data...")
        elif kind == "tool_start":
            self._stop()
            args = ", ".join(f"{k}={v!r}" for k, v in p["args"].items())
            self.c.print(f"[dim]  > {p['name']}({args})[/]")
            self._spin("working it out...")
        elif kind == "tool_end":
            self._stop()
            if not p["ok"]:
                if p["preview"]:
                    self.c.print(f"[yellow]    {p['preview'][:160]}[/]")
            elif self.verbose:
                self.c.print(f"[dim]    {p['chars']} chars[/]")
        elif kind == "token":
            if self.markdown is None:
                from pl_agent.render import MarkdownStream

                self._stop()
                if not self.streamed:
                    self.streamed = True
                    self.c.print("[bold blue]agent>[/]")
                self.markdown = MarkdownStream(self.c)
            self.markdown.feed(p["text"])
        elif kind == "stream_end":
            self._stop()
        elif kind == "review":
            self._spin(f"double-checking numbers with {p['model']}...")
        elif kind == "error":
            self._stop()
            self.c.print(f"[red]{p['message']}[/]")

    def done(self) -> None:
        self._stop()


def _render(console, answer, streamed: bool) -> None:
    from rich.markdown import Markdown

    if streamed and not answer.reviewed_by and not answer.needs_team_id:
        if answer.unsupported_numbers:
            console.print(
                f"[yellow]Note: couldn't match {', '.join(answer.unsupported_numbers[:6])} to live data.[/]"
            )
        return
    if answer.reviewed_by:
        console.print(f"[dim](checked and revised by {answer.reviewed_by})[/]")
    console.print(Markdown(answer.text))


def _chat_prompt(console):
    if not (sys.stdin.isatty() and console.is_terminal) or console.is_dumb_terminal:
        return lambda: console.input("[bold green]you>[/] ")

    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.history import DummyHistory

    return PromptSession(
        HTML("<b><ansigreen>you&gt; </ansigreen></b>"),
        completer=WordCompleter(
            list(CHAT_COMMANDS), meta_dict=CHAT_COMMANDS, sentence=True, ignore_case=True
        ),
        history=DummyHistory(),
        reserve_space_for_menu=len(CHAT_COMMANDS),
    ).prompt


def _command_menu(console) -> str:
    while True:
        console.print("\n[bold]Chat commands[/]")
        width = max(len(c) for c in CHAT_COMMANDS)
        for number, (command, description) in enumerate(CHAT_COMMANDS.items(), 1):
            console.print(f"  {number:>2}. [bold cyan]{command:<{width}}[/]  {description}")
        choice = console.input("Number or command (Enter to return to chat): ").strip().lower()
        if not choice:
            return ""
        if choice.isdecimal() and 1 <= int(choice) <= len(CHAT_COMMANDS):
            return list(CHAT_COMMANDS)[int(choice) - 1]
        command = "/" + choice.removeprefix("/")
        if command in CHAT_COMMANDS:
            return command
        if choice != "/":
            console.print("Choose a command from the list.")


def cmd_chat(s: Settings, args) -> int:
    from pl_agent.agent import Agent
    from pl_agent.providers import ProviderError

    c = _console()
    printer = Printer(c, args.verbose)
    agent = Agent(s, _data(s), on_event=printer)
    c.print(f"[bold]Premier League Agent[/] {__version__}  [dim]model: {s.model} @ {s.base_url}[/]")
    c.print(f"[dim]{HELP_CHAT}[/]\n")
    read = _chat_prompt(c)
    while True:
        shot = None
        try:
            q = read().strip()
            if q.lower().startswith("/screenshot ") or q.lower() == "/screenshot":
                shot = q[len("/screenshot") :].strip()
            elif q.startswith("/"):
                q = q.lower()
                if q not in CHAT_COMMANDS:
                    if q != "/":
                        c.print("Unknown command. Choose one below.")
                    q = _command_menu(c)
                if q == "/screenshot":
                    shot = ""
            if shot is not None:
                shot = shot or c.input("Screenshot file (drag it here): ").strip()
        except (EOFError, KeyboardInterrupt):
            c.print()
            return 0
        if shot is not None:
            pending = agent.pending_question
            if not (shot and _read_screenshot(c, s, agent, shot) and pending):
                continue
            c.print(f"[dim]Back to your question: {pending}[/]")
            q = pending
        if not q:
            continue
        if q in ("/exit", "/quit", "exit", "quit"):
            return 0
        if q == "/reset":
            agent.reset()
            c.print("[dim]conversation cleared[/]")
            continue
        if q == "/help":
            c.print(HELP_CHAT)
            c.print("  ".join(CHAT_COMMANDS))
            continue
        if q == "/tools":
            _print_tools(c)
            continue
        if q == "/login":
            if _login(s, session=True):
                agent = Agent(s, agent.data, on_event=printer)
                c.print("[dim]Started a new chat. Previous messages were not sent to this provider.[/]")
            continue
        if q == "/model":
            c.print(
                f"{s.model} @ {s.base_url}" + (f"; reviewer {s.escalate_model}" if s.escalate_model else "")
            )
            continue
        if q == "/table":
            q = "Premier League table"
        elif q == "/history":
            q = "How did I do over the past 8 weeks?"
        elif q == "/transfers":
            q = "Transfer advice"
        elif q == "/chips":
            q = "Chip advice"
        printer.streamed = False
        try:
            answer = agent.ask(q, stream=not args.no_stream)
        except ProviderError as e:
            printer.done()
            c.print(f"[red]Model error:[/] {e}\n[dim]Run `pl-agent doctor` to check your setup.[/]")
            continue
        except KeyboardInterrupt:
            printer.done()
            c.print("[dim]interrupted[/]")
            continue
        printer.done()
        if not printer.streamed:
            c.print("[bold blue]agent>[/]")
        _render(c, answer, printer.streamed)
        if answer.needs_team_id and not agent.ctx.squad:
            c.print("[dim]No team ID to hand? Type /screenshot to read your squad from a screenshot.[/]")
        c.print()


def cmd_ask(s: Settings, args) -> int:
    from pl_agent.account import TEAM_ID_HELP
    from pl_agent.agent import SCREENSHOT_NO_HISTORY, Agent
    from pl_agent.providers import ProviderError

    question = " ".join(args.question)
    retry = f"{TEAM_ID_HELP} Run `pl-agent connect --team-id <id>` and repeat your question."

    def retry_for(agent) -> str:
        if agent.ctx.squad:
            return f"{SCREENSHOT_NO_HISTORY} {retry}"
        return f"{retry} Or read your squad from a screenshot: `pl-agent connect --screenshot team.png`."

    if args.json:
        agent = Agent(s, _data(s))
        try:
            a = agent.ask(question)
        except ProviderError as e:
            print(json.dumps({"error": str(e)}))
            return 2
        print(
            json.dumps(
                {
                    "answer": retry_for(agent) if a.needs_team_id else a.text,
                    **({"needs_team_id": True} if a.needs_team_id else {}),
                    "tools": a.tools_used,
                    "unsupported_numbers": a.unsupported_numbers,
                    "reviewed_by": a.reviewed_by,
                    "steps": a.steps,
                    "skills": a.skills,
                },
                ensure_ascii=False,
                indent=1,
            )
        )
        return 0
    c = _console()
    printer = Printer(c, args.verbose)
    agent = Agent(s, _data(s), on_event=printer)
    try:
        a = agent.ask(question, stream=args.stream)
        while a.needs_team_id:
            printer.done()
            if not _interactive():
                print(retry_for(agent))
                return 0
            _render(c, a, printer.streamed)
            printer.streamed = False
            reply = c.input("[bold green]Team ID or Points URL>[/] ")
            while reply.strip() == "/":
                c.print(f"{TEAM_ID_HELP} Enter your ID, paste a Points URL or type 'skip' to cancel.")
                reply = c.input("[bold green]Team ID or Points URL>[/] ")
            a = agent.ask(reply, stream=args.stream)
    except (EOFError, KeyboardInterrupt):
        printer.done()
        c.print()
        return 1
    except ProviderError as e:
        printer.done()
        c.print(f"[red]Model error:[/] {e}\n[dim]Run `pl-agent doctor` to check your setup.[/]")
        return 2
    printer.done()
    _render(c, a, printer.streamed)
    return 0


# --------------------------------------------------------------------------- tools


def _print_tools(c) -> None:
    from rich.table import Table

    from pl_agent.tools import REGISTRY

    t = Table("tool", "skill", "arguments", "what it does", show_lines=False, box=None, pad_edge=False)
    for tool in REGISTRY.values():
        params = ", ".join(k + ("*" if k in tool.required else "") for k in tool.params)
        t.add_row(f"[bold]{tool.name}[/]", tool.skill, params, tool.description.split(". ")[0])
    c.print(t)
    c.print("[dim]* required. Run one with: pl-agent tool NAME key=value ...[/]")


def _parse_kv(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"expected key=value, got {p!r}")
        k, v = p.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def cmd_tool(s: Settings, args) -> int:
    from pl_agent.agent import make_ctx
    from pl_agent.tools import REGISTRY, run_tool

    if args.name not in REGISTRY:
        print(f"unknown tool {args.name!r}. Run `pl-agent tools`.", file=sys.stderr)
        return 2
    params = json.loads(args.json_args) if args.json_args else _parse_kv(args.params)
    out = run_tool(make_ctx(s, _data(s)), args.name, params)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 1 if "error" in out else 0


def cmd_tools(s: Settings, args) -> int:
    if args.json:
        from pl_agent.tools import REGISTRY

        print(json.dumps([t.schema() for t in REGISTRY.values()], indent=1))
    else:
        _print_tools(_console())
    return 0


def cmd_mcp(s: Settings, args) -> int:
    from pl_agent.agent import make_ctx
    from pl_agent.mcp_server import serve

    serve(make_ctx(s, _data(s)))
    return 0


# --------------------------------------------------------------------------- check


def cmd_check(s: Settings, args) -> int:
    from pl_agent import checker as ck

    d = _data(s)
    if args.no_cache:
        import tempfile

        from pl_agent.http import HttpCache
        from pl_agent.sources import Data

        d = Data(HttpCache(Path(tempfile.mkdtemp(prefix="pl-agent-check-"))))
    results = ck.Checker(d, quick=args.quick).run()
    changes, since = None, None
    folder = Path(args.snapshot_dir) if args.snapshot_dir else s.cache_dir / "snapshots"
    if args.snapshot or args.diff:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        snap = ck.snapshot(d)
        prev = ck.latest_snapshot(folder, today) if folder.exists() else None
        if prev:
            since, old = prev
            changes = ck.diff(old, snap)
        if args.snapshot:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{today}.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    report = ck.report_markdown(results, changes, since)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    if args.json:
        print(ck.results_json(results, changes))
    else:
        c = _console()
        for r in results:
            mark = (
                "[green]ok  [/]" if r.ok else ("[red]FAIL[/]" if r.severity == "error" else "[yellow]warn[/]")
            )
            c.print(f"{mark} {r.name:<24} [dim]{r.seconds:>5.1f}s[/] {r.detail}")
        if changes is not None:
            c.print(
                f"\n[bold]Changes since {since}:[/] "
                + (", ".join(f"{len(v)} {k.replace('_', ' ')}" for k, v in changes.items()) or "none")
            )
        elif args.snapshot or args.diff:
            c.print("\n[dim]No earlier snapshot to diff against yet.[/]")
    failed = [r for r in results if not r.ok and (r.severity == "error" or args.strict)]
    return 1 if failed else 0


def cmd_backtest(s: Settings, args) -> int:
    from pl_agent.backtest import backtest

    rows = backtest(_data(s), args.gameweeks)
    if args.json:
        from dataclasses import asdict

        print(json.dumps([asdict(r) for r in rows], indent=1))
        return 0
    from rich.table import Table

    t = Table(
        "GW",
        "players",
        "MAE model",
        "MAE form",
        "corr model",
        "corr form",
        "top-20 model",
        "top-20 form",
        "top-20 best",
    )
    for r in rows:
        t.add_row(
            str(r.gameweek),
            str(r.players),
            f"{r.mae_model:.2f}",
            f"{r.mae_form:.2f}",
            f"{r.corr_model:.2f}",
            f"{r.corr_form:.2f}",
            f"{r.top20_model:.2f}",
            f"{r.top20_form:.2f}",
            f"{r.top20_best:.2f}",
        )
    c = _console()
    c.print(t)
    c.print(
        "[dim]Model rebuilt with only data from before each gameweek. top-20 = average actual points of the 20 "
        "players each method ranked highest. Form = average points over the last 4 gameweeks.[/]"
    )
    return 0


# --------------------------------------------------------------------------- doctor / config


def cmd_doctor(s: Settings, args) -> int:
    from pl_agent.providers import ChatProvider

    c = _console()
    ok_all = True

    def line(ok: bool, label: str, detail: str) -> None:
        nonlocal ok_all
        ok_all &= ok
        c.print(f"{'[green]ok  [/]' if ok else '[red]FAIL[/]'} {label:<22} {detail}")

    c.print(f"premier-league-agent {__version__}, Python {sys.version.split()[0]}")
    c.print(
        f"[dim]config: {s.config_path} ({'found' if s.config_path.exists() else 'not created; using defaults'})[/]"
    )
    d = _data(s)
    try:
        nxt = d.next_event()
        line(True, "FPL API", f"season {d.season_label()}, next GW {nxt['id'] if nxt else '-'}")
    except Exception as e:
        line(False, "FPL API", str(e))
    try:
        rows = d.pulse.standings(d.season()).data["tables"][0]["entries"]
        line(len(rows) == 20, "premierleague.com API", f"table has {len(rows)} teams")
    except Exception as e:
        line(False, "premierleague.com API", str(e))
    try:
        import pulp

        from pl_agent.optimizer import _solver

        _solver(5)
        line(True, "MILP solver", f"PuLP {pulp.__version__}")
    except Exception as e:
        line(False, "MILP solver", str(e))
    for label, url, model, key in (
        ("model", s.base_url, s.model, s.api_key),
        (
            "reviewer model",
            s.escalate_base_url or s.base_url,
            s.escalate_model,
            s.reviewer_key,
        ),
    ):
        if not model:
            c.print(f"[dim]--   {label:<22} not configured (optional)[/]")
            continue
        try:
            provider = ChatProvider(url, model, key, 15, azure_reasoning_effort=s.azure_reasoning_effort)
            line(True, label, f"{model} @ {url}: " + provider.ping())
        except Exception as e:
            line(False, label, f"{model} @ {url}: {type(e).__name__}: {e}")
    if args.live:
        from pl_agent.providers import ChatProvider as P

        p = P(
            s.base_url,
            s.model,
            s.api_key,
            s.request_timeout,
            s.num_ctx,
            azure_reasoning_effort=s.azure_reasoning_effort,
        )
        import time

        t = time.monotonic()
        try:
            r = p.chat([{"role": "user", "content": "Reply with just: ok"}])
            line(True, "model reply", f"{r.content[:40]!r} in {time.monotonic() - t:.1f}s")
        except Exception as e:
            line(False, "model reply", str(e))
    return 0 if ok_all else 1


def cmd_connect(s: Settings, args) -> int:
    from pl_agent import account, screenshot

    c = _console()
    d = _data(s)
    if args.how:
        c.print(account.HOW_TO)
        return 0
    if args.forget:
        removed = account.forget(s.cache_dir)
        shot = screenshot.forget(s.cache_dir)
        if s.team_id:
            s.save({"team_id": 0})
        extra = [
            what for what, done in (("imported my-team data", removed), ("screenshot squad", shot)) if done
        ]
        c.print("Forgot your team id" + (f" and {' and '.join(extra)}." if extra else "."))
        return 0
    if args.screenshot:
        from pl_agent.agent import Agent

        return 0 if _read_screenshot(c, s, Agent(s, d, on_event=Printer(c)), args.screenshot) else 1
    team_id = args.team_id or s.team_id
    if args.team_id:
        try:
            entry = d.fpl.entry(args.team_id).data
        except Exception as e:
            c.print(f"[red]Couldn't find FPL team {args.team_id}:[/] {e}\n{account.TEAM_ID_HELP}")
            return 1
        s.save({"team_id": args.team_id})
        name = f"{entry.get('player_first_name', '')} {entry.get('player_last_name', '')}".strip()
        c.print(
            f"[green]Connected[/] team {args.team_id}: [bold]{entry.get('name')}[/] ({name}). "
            "The agent will use it for 'my team' questions."
        )
    raw = None
    if args.import_file:
        raw = Path(args.import_file).read_text(encoding="utf-8-sig")
    elif args.paste:
        c.print("[dim]Paste the my-team JSON, then press Ctrl+D (Ctrl+Z then Enter on Windows):[/]")
        raw = sys.stdin.read()
    if raw is not None:
        if not team_id:
            c.print("[red]Give your team id too:[/] pl-agent connect --team-id <id> --import my-team.json")
            return 1
        try:
            snap = account.save(s.cache_dir, team_id, raw, d)
        except account.ImportErrorFPL as e:
            c.print(f"[red]Import failed:[/] {e}\n\n{account.HOW_TO}")
            return 1
        mt = snap["my_team"]
        ft = account.free_transfers(mt)
        players = d.players()
        c.print(
            f"[green]Imported[/] exact team data for GW{snap['valid_for_gameweek']}: bank "
            f"£{(mt['transfers'].get('bank') or 0) / 10:.1f}m, free transfers "
            f"{'unlimited' if ft is None else ft}, chips available: "
            f"{', '.join(account.chip_windows(mt)) or 'none'}."
        )
        c.print("Squad: " + ", ".join(players[p["element"]]["web_name"] for p in mt["picks"]))
        c.print(
            "[dim]Stored only on this computer; ignored after the next deadline. Re-import after transfers.[/]"
        )
        return 0
    if not args.team_id:
        snap = account.load(s.cache_dir, d)
        shot = screenshot.load(s.cache_dir, d)
        c.print(f"Team id: {s.team_id or 'not set'}")
        c.print(
            "my-team data: "
            + (
                f"imported {snap['imported_at']} (valid for GW{snap['valid_for_gameweek']})"
                if snap
                else "none (estimates are used)"
            )
        )
        c.print(
            "Screenshot squad: "
            + (f"read {shot['read_at']} (valid for GW{shot['valid_for_gameweek']})" if shot else "none")
        )
        c.print(
            "\n[bold]Connect:[/] pl-agent connect --team-id <id>\n"
            "[bold]Or read your squad from a screenshot:[/] pl-agent connect --screenshot team.png\n"
            "[bold]Exact data (selling prices, free transfers, chips):[/] pl-agent connect --how"
        )
    return 0


def _read_screenshot(c, s: Settings, agent, file: str) -> bool:
    """Read a squad from a screenshot file, save it for later chats and show what was read."""
    from rich.markdown import Markdown

    from pl_agent import screenshot
    from pl_agent.providers import ProviderError

    file = file.strip().strip("\"'")
    try:
        image = Path(file).expanduser().read_bytes()
    except OSError as e:
        c.print(f"[red]Couldn't open {file}:[/] {e.strerror or e}")
        return False
    try:
        snap = agent.read_screenshot(image)
    except screenshot.ScreenshotError as e:
        c.print(f"[red]{e}[/]")
        return False
    except ProviderError as e:
        c.print(f"[red]Model error:[/] {e}\n[dim]Reading screenshots needs a model that accepts images.[/]")
        return False
    finally:
        if callable(getattr(agent.on_event, "done", None)):
            agent.on_event.done()
    screenshot.save(s.cache_dir, snap)
    c.print(Markdown(screenshot.describe(snap, agent.data)))
    if s.team_id:
        c.print(
            f"[dim]Your team id {s.team_id} is set, so 'my team' questions use it instead. "
            "Run `pl-agent connect --forget` to use the screenshot.[/]"
        )
    return True


def cmd_config(s: Settings, args) -> int:
    if args.action == "path":
        print(s.config_path)
        return 0
    if args.action == "init":
        if s.config_path.exists() and not args.force:
            print(f"{s.config_path} already exists (use --force to overwrite)")
            return 1
        s.config_path.parent.mkdir(parents=True, exist_ok=True)
        vals = {
            k: getattr(s, k)
            for k in (
                "base_url",
                "model",
                "api_key",
                "escalate_model",
                "escalate_base_url",
                "escalate_api_key",
                "max_steps",
                "num_ctx",
            )
        }
        # A config template must not copy API keys from the user's environment.
        if not s.api_key.startswith("keyring:"):
            vals["api_key"] = "ollama" if s.api_key == "ollama" else ""
        vals["escalate_api_key"] = ""
        s.config_path.write_text(CONFIG_TEMPLATE.format(**vals), encoding="utf-8")
        print(f"wrote {s.config_path}")
        return 0
    if args.action == "set":
        if len(args.values) != 2:
            raise SystemExit("usage: pl-agent config set KEY VALUE")
        key, value = args.values
        if key not in Settings.__dataclass_fields__:
            raise SystemExit(f"unknown setting {key!r}")
        s.save({key: int(value) if value.isdigit() else value})
        print(f"{key} = " + ("[hidden]" if key.endswith("api_key") else value))
        return 0
    shown = {k: str(getattr(s, k)) for k in Settings.__dataclass_fields__}
    for k in ("api_key", "escalate_api_key"):
        if shown[k] and shown[k] not in ("ollama", ""):
            shown[k] = "[hidden]"
    print(json.dumps(shown, indent=1))
    return 0


# --------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pl-agent", description="An AI agent for everything Premier League and FPL, on live data."
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--model", help="override the model for this run")
    p.add_argument("--base-url", help="override the API base URL for this run")
    sub = p.add_subparsers(dest="cmd")

    lg = sub.add_parser("login", help="connect or switch your AI provider")
    lg.add_argument("provider", nargs="?", help="skip the menu, for example: pl-agent login groq")
    sub.add_parser("logout", help="remove saved AI provider keys and settings")

    c = sub.add_parser("chat", help="interactive chat (default)")
    c.add_argument("--no-stream", action="store_true")
    c.add_argument("-v", "--verbose", action="store_true")

    a = sub.add_parser("ask", help="ask one question and exit")
    a.add_argument("question", nargs="+")
    a.add_argument("--json", action="store_true", help="machine-readable output")
    a.add_argument("--stream", action="store_true")
    a.add_argument("-v", "--verbose", action="store_true")

    t = sub.add_parser("tool", help="run one data tool directly (no model), prints JSON")
    t.add_argument("name")
    t.add_argument("params", nargs="*", help="key=value arguments")
    t.add_argument("--json-args", help="arguments as a JSON object")

    ts = sub.add_parser("tools", help="list the data tools")
    ts.add_argument("--json", action="store_true")

    sub.add_parser("mcp", help="run as an MCP server over stdio (for Claude Desktop, VS Code, Cursor...)")

    ck = sub.add_parser("check", help="verify live data accuracy and consistency")
    ck.add_argument("--quick", action="store_true", help="skip the slower checks")
    ck.add_argument(
        "--snapshot", action="store_true", help="save today's snapshot and diff against the last one"
    )
    ck.add_argument("--diff", action="store_true", help="diff against the last snapshot without saving")
    ck.add_argument("--snapshot-dir", help="where snapshots live (default: cache dir/snapshots)")
    ck.add_argument("--report", help="write a markdown report to this file")
    ck.add_argument("--json", action="store_true")
    ck.add_argument("--strict", action="store_true", help="fail on warnings too")
    ck.add_argument("--no-cache", action="store_true", help="fetch everything fresh")

    dr = sub.add_parser("doctor", help="check APIs, solver and model connectivity")
    dr.add_argument("--live", action="store_true", help="also send a tiny prompt to the model")

    bt = sub.add_parser("backtest", help="score the points model on gameweeks already played")
    bt.add_argument("--gameweeks", type=int, default=6)
    bt.add_argument("--json", action="store_true")

    cn = sub.add_parser("connect", help="connect your FPL team (team id, optional exact my-team import)")
    cn.add_argument("--team-id", type=int, help="your FPL team id (number in your Points page URL)")
    cn.add_argument("--import", dest="import_file", help="my-team JSON exported from your signed-in browser")
    cn.add_argument("--paste", action="store_true", help="paste the my-team JSON on stdin")
    cn.add_argument("--how", action="store_true", help="show how to export my-team data")
    cn.add_argument(
        "--forget", action="store_true", help="remove your saved team id, imported data and screenshot"
    )
    cn.add_argument("--screenshot", help="read your squad from a screenshot of your FPL team (PNG or JPEG)")

    cf = sub.add_parser("config", help="show or edit settings")
    cf.add_argument("action", nargs="?", default="show", choices=["show", "path", "init", "set"])
    cf.add_argument("values", nargs="*")
    cf.add_argument("--force", action="store_true")
    return p


COMMANDS = {
    "login": cmd_login,
    "logout": cmd_logout,
    "chat": cmd_chat,
    "ask": cmd_ask,
    "tool": cmd_tool,
    "tools": cmd_tools,
    "mcp": cmd_mcp,
    "check": cmd_check,
    "backtest": cmd_backtest,
    "connect": cmd_connect,
    "doctor": cmd_doctor,
    "config": cmd_config,
}


def main(argv: list[str] | None = None) -> int:
    _utf8()
    parser = build_parser()
    if (sys.argv[1:] if argv is None else argv) == ["/"]:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    s = Settings.load()
    if args.model:
        s.model = args.model
    if args.base_url:
        s.base_url = args.base_url
    if not args.cmd:
        args = parser.parse_args([*(argv or sys.argv[1:]), "chat"])
    if args.cmd in ("chat", "ask", "doctor"):
        from pl_agent.onboarding import unlock

        can_prompt = args.cmd != "doctor" and not getattr(args, "json", False) and _interactive()
        if can_prompt and not (s.model_configured or args.model or args.base_url):
            if not _login(s, session=True):
                return 0
        elif s.api_key.startswith("keyring:"):
            from rich.console import Console

            if not unlock(s, Console(stderr=True)) and not (
                can_prompt and not args.base_url and _login(s, session=True)
            ):
                if getattr(args, "json", False):
                    print(json.dumps({"error": "Could not open saved API key. Run 'pl-agent login'."}))
                return 1
    return COMMANDS[args.cmd](s, args) or 0


if __name__ == "__main__":
    sys.exit(main())
