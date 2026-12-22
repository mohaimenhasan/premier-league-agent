import json

import pytest
from conftest import FakeData, player

from pl_agent import screenshot
from pl_agent.providers import Reply
from pl_agent.screenshot import NOT_A_SQUAD, UNCLEAR, ScreenshotError

PNG = b"\x89PNG\r\n\x1a\nfake"
SQUAD = [
    player(1, "Raya", 1, 1, 55),
    player(2, "Saliba", 1, 2, 60),
    player(3, "Saka", 1, 3, 100, selected_by_percent="40.0"),
    player(4, "Gvardiol", 2, 2, 60),
    player(5, "Foden", 2, 3, 80),
    player(6, "Haaland", 2, 4, 150),
    player(7, "Vicario", 3, 1, 50),
    player(8, "Van de Ven", 3, 2, 45),
    player(9, "Son", 3, 3, 90),
    player(10, "Dalot", 4, 2, 50),
    player(11, "B.Fernandes", 4, 3, 90),
    player(12, "Højlund", 4, 4, 60),
    player(13, "Murillo", 5, 2, 50),
    player(14, "Gibbs-White", 5, 3, 75),
    player(15, "Wood", 5, 4, 70, selected_by_percent="5.0"),
    # same names elsewhere: club and position have to decide
    player(16, "Wood", 3, 3, 45, selected_by_percent="30.0"),
    player(17, "Saka", 4, 2, 40, selected_by_percent="1.0"),
]
# pitch order as a screenshot shows it, with the cut-off names and club names a model reads
PITCH = [
    ("Raya", "Arsenal", "GKP"),
    ("Saliba", "Arsenal", "DEF"),
    ("Gvardiol", "Manchester City", "DEF"),
    ("Van de V...", "Tottenham Hotspur", "DEF"),
    ("Saka", "Arsenal", "MID"),
    ("Foden", "Manchester City", "MID"),
    ("B.Fernan…", "Manchester United", "MID"),
    ("Gibbs-Wh...", "Nottingham Forest", "MID"),
    ("Haaland", "Manchester City", "FWD"),
    ("Hojlund", "Manchester United", "FWD"),
    ("Wood", "Nottingham Forest", "FWD"),
    ("Dalot", "Manchester United", "DEF"),
    ("Vicario", "Tottenham Hotspur", "GKP"),
    ("Murillo", "Nottingham Forest", "DEF"),
    ("Son", "Tottenham Hotspur", "MID"),
]


@pytest.fixture
def data():
    return FakeData(players=SQUAD)


class FakeProvider:
    def __init__(self, text):
        self.text = text
        self.messages = None

    def chat(self, messages, tools=None, on_token=None, temperature=0.2):
        self.messages = messages
        return Reply(self.text)


def rows(pitch=PITCH, bench_from=11, **extra):
    out = []
    for i, (name, club, position) in enumerate(pitch):
        row = {"name": name, "club": club, "position": position, "bench": i >= bench_from}
        row["captain"], row["vice_captain"] = name == "Haaland", name == "Saka"
        out.append({**row, **extra.get(name, {})})
    return out


def read(data, found):
    provider = FakeProvider("Here you go:\n```json\n" + json.dumps(found) + "\n```")
    return screenshot.read(provider, data, PNG), provider


def test_reads_a_squad_from_cut_off_names_clubs_and_badges(data):
    snap, provider = read(data, {"players": rows(), "team_name": "kanes-cursor"})
    [message] = provider.messages
    assert message["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    names = [data.players()[p["element"]]["web_name"] for p in snap["picks"]]
    assert names[:11] == [
        "Raya",
        "Saliba",
        "Gvardiol",
        "Van de Ven",
        "Saka",
        "Foden",
        "B.Fernandes",
        "Gibbs-White",
        "Haaland",
        "Højlund",
        "Wood",
    ]
    assert names[11:] == ["Vicario", "Dalot", "Murillo", "Son"]  # FPL's bench starts with the keeper
    assert [p["element"] for p in snap["picks"] if p["is_captain"] or p["is_vice_captain"]] == [3, 6]
    assert snap["picks"][10]["element"] == 15  # Forest's forward, not the more-owned Spurs Wood
    assert snap["picks"][4]["element"] == 3  # Arsenal's Saka, not Man Utd's
    assert snap["bench_known"] and snap["team_name"] == "kanes-cursor"
    assert snap["valid_for_gameweek"] == 17 and snap["bank"] is None and snap["free_transfers"] is None

    text = screenshot.describe(snap, data)
    assert "- Starting XI: Raya, Saliba," in text and "Haaland (C)" in text and "Saka (V)" in text
    assert "- Bench: Vicario, Dalot, Murillo, Son" in text
    assert "so I'll assume £0.0m and 1 free transfer." in text


def test_the_transfers_page_gives_bank_free_transfers_and_selling_prices(data):
    prices = {"Saka": {"price": 9.7}, "Haaland": {"price": 15.4}}  # Haaland's is above today's price
    found = {"players": rows(bench_from=15, **prices), "bank": "£1.5m", "free_transfers": 2}
    snap, _ = read(data, found)
    selling = {p["element"]: p["selling_price"] for p in snap["picks"]}
    assert selling[3] == 97 and selling[6] is None
    assert snap["bank"] == 15 and snap["free_transfers"] == 2 and not snap["bench_known"]
    text = screenshot.describe(snap, data)
    assert "- Squad: Raya," in text and "- Bank: £1.5m" in text and "assume" not in text


@pytest.mark.parametrize(
    "found,message",
    [
        ({"players": []}, NOT_A_SQUAD),
        ("not json", UNCLEAR),
        ({"players": rows(PITCH[:11])}, "I could only see 11 of your 15 players"),
        ({"players": rows([*PITCH[:14], ("Zzyzx", "Arsenal", "MID")])}, "I couldn't match Zzyzx"),
        (
            {"players": rows([*PITCH[:12], ("Wood", "Tottenham Hotspur", "MID"), *PITCH[13:]])},
            "I read 1 goalkeepers, 5 defenders, 6 midfielders, 3 forwards",
        ),
    ],
)
def test_pictures_that_are_not_a_whole_squad_are_explained(data, found, message):
    text = found if isinstance(found, str) else json.dumps(found)
    with pytest.raises(ScreenshotError, match=message):
        screenshot.read(FakeProvider(text), data, PNG)


def test_only_pictures_are_sent(data):
    with pytest.raises(ScreenshotError, match="isn't a picture"):
        screenshot.read(FakeProvider("{}"), data, b"%PDF-1.7")


def test_a_saved_squad_lasts_until_the_next_deadline(data, tmp_path):
    snap, _ = read(data, {"players": rows()})
    screenshot.save(tmp_path, snap)
    assert screenshot.load(tmp_path, data) == snap
    data._events[16]["is_next"], data._events[17]["is_next"] = False, True  # GW17's deadline passes
    assert screenshot.load(tmp_path, data) is None
    assert screenshot.forget(tmp_path) and not screenshot.forget(tmp_path)
