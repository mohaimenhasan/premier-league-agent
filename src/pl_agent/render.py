"""Format streamed Markdown answers for the terminal."""

from __future__ import annotations

import re

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


def split_finished(text: str) -> tuple[str, str]:
    """Split streamed Markdown into finished blocks and the block still being written.

    A block is finished once a blank line outside a code fence is followed by an unindented
    line. Indented lines may still belong to the block above (for example a list item).
    """
    lines = text.split("\n")
    fence = ""
    cut = 0
    for i, line in enumerate(lines[:-1]):
        if match := _FENCE.match(line):
            marker, rest = match.groups()
            if not fence:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not rest.strip():
                fence = ""
        elif not fence and not line.strip() and lines[i + 1][:1] not in ("", " ", "\t"):
            cut = i
    done = "\n".join(lines[:cut]).strip("\n")
    return (done, "\n".join(lines[cut + 1 :])) if done else ("", text)


class MarkdownStream:
    """Prints streamed text as formatted Markdown.

    Finished blocks are printed once. In a terminal the block still being written is
    redrawn in place, so partial tables and emphasis never show as raw symbols.
    """

    def __init__(self, console: Console):
        self.c = console
        self.pending = ""
        self.printed = False
        self.live: Live | None = None

    def feed(self, text: str) -> None:
        self.pending = (self.pending + text).replace("\r\n", "\n")
        done, self.pending = split_finished(self.pending)
        if done:
            self._print(done)
        if not self.c.is_interactive or not self.pending.strip():
            return
        if self.live is None:
            self.live = Live(console=self.c, transient=True, refresh_per_second=10)
            self.live.start()
        block = Markdown(self.pending.strip("\n"))
        self.live.update(Group(Text(), block) if self.printed else block)

    def close(self) -> None:
        if self.live is not None:
            self.live.stop()
            self.live = None
        if self.pending.strip():
            self._print(self.pending)
        self.pending = ""

    def _print(self, text: str) -> None:
        if self.printed:
            self.c.print()
        self.c.print(Markdown(text.strip("\n")))
        self.printed = True
