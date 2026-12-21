from io import StringIO

from rich.console import Console

from pl_agent.render import MarkdownStream, split_finished


def test_blocks_finish_at_blank_lines_outside_code_and_list_items():
    assert split_finished("Intro\n\n- item\n\n  more") == ("Intro", "- item\n\n  more")
    assert split_finished("```\na\n\nb\n```\n\nNext") == ("```\na\n\nb\n```", "Next")
    assert split_finished("```\na\n\nb") == ("", "```\na\n\nb")


def test_streamed_markdown_prints_without_raw_symbols():
    out = StringIO()
    stream = MarkdownStream(Console(file=out, width=60, force_terminal=False))
    for chunk in ["**Capt", "ain:** Haaland\n", "\n| GW | Pts |\n|---|---:|\n| 16 | 102 |\n"]:
        stream.feed(chunk)
    stream.close()
    text = out.getvalue()
    assert "Captain: Haaland" in text and "102" in text
    assert "**" not in text and "|---|---:|" not in text
