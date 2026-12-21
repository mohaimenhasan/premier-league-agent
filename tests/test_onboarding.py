import io
import json
import sys
from argparse import Namespace

import httpx
import pytest
from keyring.errors import NoKeyringError
from rich.console import Console

from pl_agent import cli, onboarding
from pl_agent.config import Settings
from pl_agent.providers import CLAUDE, GEMINI, OPENAI


@pytest.fixture
def setup_cli(monkeypatch, tmp_path):
    for key in Settings.__dataclass_fields__:
        monkeypatch.delenv("PL_AGENT_" + key.upper(), raising=False)
    monkeypatch.setenv("PL_AGENT_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("PL_AGENT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_utf8", lambda: None)
    vault = {}
    monkeypatch.setattr(
        onboarding.keyring, "set_password", lambda service, name, key: vault.update({name: key})
    )
    monkeypatch.setattr(onboarding.keyring, "get_password", lambda service, name: vault.get(name))
    monkeypatch.setattr(onboarding.keyring, "delete_password", lambda service, name: vault.pop(name))
    monkeypatch.setattr(onboarding.getpass, "getpass", lambda prompt: "private-test-value")
    return vault


@pytest.mark.parametrize(
    "choice,provider,base,model",
    [
        ("1", "openai", OPENAI, "gpt-5.4-mini"),
        ("2", "claude", CLAUDE, "claude-haiku-4-5-20251001"),
        ("3", "gemini", GEMINI, "gemini-3.5-flash-lite"),
    ],
)
def test_cloud_login_first_run_and_returning_user(
    setup_cli, monkeypatch, capsys, choice, provider, base, model
):
    def respond(client, request, **kwargs):
        assert str(request.url) == base + "/models"
        assert request.headers["authorization"] == "Bearer private-test-value"
        if base == CLAUDE:
            assert "anthropic-version" in request.headers
        return httpx.Response(200, request=request, json={"data": [{"id": model}]})

    monkeypatch.setattr(httpx.Client, "send", respond)
    settings = Settings.load()
    settings.save({"team_id": 55, "max_steps": 4})
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"{choice}\n/exit\n"))
    assert cli.main(["chat"]) == 0
    assert setup_cli == {provider: "private-test-value"}
    saved = Settings.load()
    assert saved.team_id == 55 and saved.max_steps == 4
    assert saved.base_url == base and saved.model == model
    assert "private-test-value" not in settings.config_path.read_text()
    assert "private-test-value" not in capsys.readouterr().out

    monkeypatch.setattr(sys, "stdin", io.StringIO("/exit\n"))
    assert cli.main(["chat"]) == 0
    assert "Choose 1-4" not in capsys.readouterr().out
    assert onboarding.unlock(saved, Console()) and saved.api_key == "private-test-value"
    assert cli.main(["logout"]) == 0
    assert not setup_cli and not Settings.load().model_configured
    assert Settings.load().team_id == 55


def test_invalid_key_not_saved_or_echoed_and_can_choose_local(setup_cli, monkeypatch, capsys):
    def respond(client, request, **kwargs):
        if request.url.path == "/api/tags":
            assert "authorization" not in request.headers
            return httpx.Response(200, request=request, json={"models": [{"name": "local:4b"}]})
        return httpx.Response(401, request=request, text="Rejected private-test-value")

    monkeypatch.setattr(httpx.Client, "send", respond)
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n4\n"))
    assert cli.main(["login"]) == 0
    output = capsys.readouterr().out
    assert "Access denied" in output and "private-test-value" not in output
    assert not setup_cli and Settings.load().model == "local:4b"


def test_no_password_store_uses_session_only(setup_cli, monkeypatch, capsys):
    def unavailable(*args):
        raise NoKeyringError()

    monkeypatch.setattr(onboarding.keyring, "set_password", unavailable)
    monkeypatch.setattr(onboarding, "_choose_model", lambda *args: "test-model")
    monkeypatch.setattr(sys, "stdin", io.StringIO("2\n"))
    settings = Settings.load()
    assert onboarding.login(settings, Console(), session=True)
    assert "session only" in capsys.readouterr().out
    assert settings.api_key == "private-test-value"
    assert not settings.config_path.exists()


def test_new_endpoint_cannot_receive_saved_key(setup_cli):
    settings = Settings(api_key="keyring:openai", base_url=GEMINI)
    setup_cli["openai"] = "private-test-value"
    assert not onboarding.unlock(settings, Console())
    assert settings.reviewer_key != "private-test-value"
    settings.api_key, settings.escalate_base_url = "private-test-value", OPENAI
    assert settings.reviewer_key == ""


def test_noninteractive_requests_never_read_credentials(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert cli.main(["ask", "--json", "Plan my transfers"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["needs_team_id"] and "/entry/" in answer["answer"]
    monkeypatch.setattr(cli, "_interactive", lambda: False)
    assert cli.main(["ask", "Rate my team"]) == 0
    assert "pl-agent connect" in capsys.readouterr().out
    assert not Settings.load().config_path.exists()


def test_unavailable_saved_key_can_be_replaced_interactively(setup_cli, monkeypatch, capsys):
    Settings.load().save({"api_key": "keyring:openai", "base_url": OPENAI})
    assert cli.main(["ask", "--json", "hello"]) == 1
    assert "login" in json.loads(capsys.readouterr().out)["error"]
    monkeypatch.setattr(onboarding, "_choose_model", lambda *args: "test-model")
    monkeypatch.setattr(sys, "stdin", io.StringIO("3\n/exit\n"))
    assert cli.main(["chat"]) == 0
    assert Settings.load().base_url == GEMINI
    assert setup_cli == {"gemini": "private-test-value"}


def test_existing_model_override_skips_setup(setup_cli, monkeypatch, capsys):
    monkeypatch.setenv("PL_AGENT_MODEL", "custom-local")
    monkeypatch.setattr(sys, "stdin", io.StringIO("/exit\n"))
    assert cli.main(["chat"]) == 0
    output = capsys.readouterr().out
    assert "custom-local" in output and "Choose 1-4" not in output
    assert not Settings.load().config_path.exists()


def test_interactive_ask_prompts_until_cancelled(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("0\nskip\n"))
    args = Namespace(question=["Who should I captain?"], verbose=False, json=False, stream=False)
    assert cli.cmd_ask(Settings.load(), args) == 0
    output = capsys.readouterr().out
    assert output.count("Team ID or Points URL>") == 2 and "Cancelled" in output
