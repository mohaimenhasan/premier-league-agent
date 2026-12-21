import io
import json
import sys
from argparse import Namespace

import httpx
import pytest
from keyring.errors import NoKeyringError
from rich.console import Console

from pl_agent import azure_auth, cli, onboarding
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
    seen = []

    def respond(client, request, **kwargs):
        seen.append((request.method, str(request.url)))
        assert request.headers["authorization"] == "Bearer private-test-value"
        if request.method == "POST":
            assert json.loads(request.content)["model"] == model
            return httpx.Response(200, request=request, json={"choices": [{"message": {"content": "ok"}}]})
        if base == CLAUDE:
            assert "anthropic-version" in request.headers
        return httpx.Response(200, request=request, json={"data": [{"id": model}]})

    monkeypatch.setattr(httpx.Client, "send", respond)
    settings = Settings.load()
    settings.save({"team_id": 55, "max_steps": 4})
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"1\n{choice}\n1\n/exit\n"))
    assert cli.main(["chat"]) == 0
    assert seen == [("GET", base + "/models"), ("POST", base + "/chat/completions")]
    assert setup_cli == {provider: "private-test-value"}
    saved = Settings.load()
    assert saved.team_id == 55 and saved.max_steps == 4
    assert saved.base_url == base and saved.model == model
    assert "private-test-value" not in settings.config_path.read_text()
    assert "private-test-value" not in capsys.readouterr().out

    monkeypatch.setattr(sys, "stdin", io.StringIO("/exit\n"))
    assert cli.main(["chat"]) == 0
    assert "Choose your AI" not in capsys.readouterr().out
    assert onboarding.unlock(saved, Console()) and saved.api_key == "private-test-value"
    assert cli.main(["logout"]) == 0
    assert not setup_cli and not Settings.load().model_configured
    assert Settings.load().team_id == 55


def test_custom_endpoint_on_azure_binds_key_to_that_address(setup_cli, monkeypatch, capsys):
    seen = []

    def respond(client, request, **kwargs):
        seen.append((str(request.url), request.headers["authorization"], json.loads(request.content)))
        return httpx.Response(
            200,
            request=request,
            json={
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            },
        )

    monkeypatch.setattr(httpx.Client, "send", respond)
    pasted = (
        "https://my-res.openai.azure.com/openai/deployments/my-fpl/chat/completions?api-version=2025-01-01"
    )
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(f"1\nazure\nhttp://my-res.openai.azure.com\n{pasted}\n\n/exit\n")
    )
    assert cli.main(["chat"]) == 0
    output = capsys.readouterr().out
    assert "Use an https:// address" in output and "private-test-value" not in output
    url, auth, body = seen[0]
    assert url == "https://my-res.openai.azure.com/openai/v1/responses"
    assert auth == "Bearer private-test-value"
    assert body["model"] == "my-fpl" and "temperature" not in body
    assert body["tools"][0]["name"] == "gameweek_info"

    saved = Settings.load()
    assert (saved.base_url, saved.model, saved.api_key) == (
        "https://my-res.openai.azure.com/openai/v1",
        "my-fpl",
        "keyring:azure",
    )
    assert json.loads(setup_cli["azure"]) == {
        "endpoint": "https://my-res.openai.azure.com/openai/v1",
        "key": "private-test-value",
    }
    assert "private-test-value" not in saved.config_path.read_text()
    assert onboarding.unlock(saved, Console()) and saved.api_key == "private-test-value"

    for elsewhere in ("https://other.openai.azure.com/openai/v1", "https://example.com/v1"):
        stolen = Settings(api_key="keyring:azure", base_url=elsewhere)
        assert not onboarding.unlock(stolen, Console()) and stolen.api_key == "keyring:azure"
    assert "different endpoint" in capsys.readouterr().out

    assert cli.main(["logout"]) == 0 and not setup_cli


def test_custom_local_endpoint_needs_no_key(setup_cli, monkeypatch, capsys):
    seen = []

    def respond(client, request, **kwargs):
        seen.append((request.method, str(request.url), dict(request.headers), request.content))
        if request.method == "GET":
            return httpx.Response(404, request=request, json={})
        return httpx.Response(200, request=request, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx.Client, "send", respond)
    monkeypatch.setattr(onboarding.getpass, "getpass", lambda prompt: "")
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("3\nhttp://localhost:1234/v1/chat/completions\nllama-3.2\n/exit\n")
    )
    assert cli.main(["chat"]) == 0
    assert "doesn't list its models" in capsys.readouterr().out
    (_, models_url, _, _), (_, url, headers, content) = seen[:2]
    assert models_url == "http://localhost:1234/v1/models"
    assert url == "http://localhost:1234/v1/chat/completions"
    assert "authorization" not in headers and json.loads(content)["model"] == "llama-3.2"
    saved = Settings.load()
    assert (saved.base_url, saved.model, saved.api_key) == ("http://localhost:1234/v1", "llama-3.2", "")
    assert not setup_cli
    capsys.readouterr()

    monkeypatch.setattr(sys, "stdin", io.StringIO("/exit\n"))
    assert cli.main(["chat"]) == 0
    assert "Choose your AI" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "text,expected",
    [
        ("https://openrouter.ai/api/v1/", ("https://openrouter.ai/api/v1", "")),
        ("http://192.168.1.20:8000/v1", ("http://192.168.1.20:8000/v1", "")),
        ("http://my-box.local/v1", ("http://my-box.local/v1", "")),
        ("https://my-res.openai.azure.com", ("https://my-res.openai.azure.com/openai/v1", "")),
        (
            "https://x.openai.azure.com/openai/deployments/dep-1/chat/completions?api-version=1",
            ("https://x.openai.azure.com/openai/v1", "dep-1"),
        ),
    ],
)
def test_endpoint_addresses_are_cleaned_up(text, expected):
    assert onboarding._parse_endpoint(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "my-resource",
        "ftp://example.com/v1",
        "http://example.com/v1",
        "https://user:pw@example.com/v1",
        "https://example.com/v1?api-key=abc",
        "https://example.com:notaport/v1",
    ],
)
def test_unsafe_or_unusable_endpoint_addresses_are_rejected(text):
    with pytest.raises(ValueError):
        onboarding._parse_endpoint(text)


def test_custom_endpoint_wrong_model_explains_and_saves_nothing(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(
        httpx.Client,
        "send",
        lambda client, request, **kwargs: httpx.Response(
            404, request=request, json={"error": {"code": "DeploymentNotFound"}}
        ),
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("3\nhttps://my-res.openai.azure.com\nwrong-name\n\n"))
    assert cli.main(["login"]) == 1
    output = " ".join(capsys.readouterr().out.split())
    assert "my-res.openai.azure.com doesn't recognise that model or address" in output
    assert "use your deployment name" in output
    assert not setup_cli and not Settings.load().config_path.exists()


def test_invalid_key_not_saved_or_echoed_and_can_choose_local(setup_cli, monkeypatch, capsys):
    def respond(client, request, **kwargs):
        if request.url.path == "/api/tags":
            assert "authorization" not in request.headers
            return httpx.Response(200, request=request, json={"models": [{"name": "local:4b"}]})
        return httpx.Response(401, request=request, text="Rejected private-test-value")

    monkeypatch.setattr(httpx.Client, "send", respond)
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n1\n\n4\n1\n"))
    assert cli.main(["login"]) == 0
    output = capsys.readouterr().out
    assert "The key was rejected" in output and "private-test-value" not in output
    assert not setup_cli and Settings.load().model == "local:4b"


def test_no_password_store_uses_session_only(setup_cli, monkeypatch, capsys):
    def unavailable(*args):
        raise NoKeyringError()

    monkeypatch.setattr(onboarding.keyring, "set_password", unavailable)
    monkeypatch.setattr(onboarding, "_choose_model", lambda *args: "test-model")
    monkeypatch.setattr(onboarding, "_check_chat", lambda *args: True)
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n2\n"))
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
    monkeypatch.setattr(onboarding, "_check_chat", lambda *args: True)
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n3\n/exit\n"))
    assert cli.main(["chat"]) == 0
    assert Settings.load().base_url == GEMINI
    assert setup_cli == {"gemini": "private-test-value"}


def test_existing_model_override_skips_setup(setup_cli, monkeypatch, capsys):
    monkeypatch.setenv("PL_AGENT_MODEL", "custom-local")
    monkeypatch.setattr(sys, "stdin", io.StringIO("/exit\n"))
    assert cli.main(["chat"]) == 0
    output = capsys.readouterr().out
    assert "custom-local" in output and "Choose your AI" not in output
    assert not Settings.load().config_path.exists()


def test_interactive_ask_prompts_until_cancelled(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("/\n0\nskip\n"))
    args = Namespace(question=["Who should I captain?"], verbose=False, json=False, stream=False)
    assert cli.cmd_ask(Settings.load(), args) == 0
    output = capsys.readouterr().out
    assert output.count("Team ID or Points URL>") == 3 and "Cancelled" in output


def test_login_with_a_provider_name_skips_the_menu(setup_cli, monkeypatch, capsys):
    def respond(client, request, **kwargs):
        if request.method == "POST":
            return httpx.Response(200, request=request, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(200, request=request, json={"data": [{"id": "models/gemini-3.5-flash-lite"}]})

    monkeypatch.setattr(httpx.Client, "send", respond)
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n"))
    assert cli.main(["login", "gem"]) == 0
    output = capsys.readouterr().out
    assert "Choose your AI" not in output and "Connected to Gemini using gemini-3.5-flash-lite" in output
    assert Settings.load().base_url == GEMINI and setup_cli == {"gemini": "private-test-value"}


def test_menu_is_grouped_and_names_that_match_nothing_are_explained(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n/\nnonsense\n\n\n"))
    assert cli.main(["login"]) == 1
    output = capsys.readouterr().out
    assert "Log in with an API key" in output and "Log in with a cloud provider" in output
    assert "Bring your own API key" in output and "Run locally" in output
    keyed, all_providers = output.split("All providers", 1)
    assert "Choose an API key provider" in keyed and "On your computer" not in keyed
    assert all(p.name in all_providers for p in onboarding.PROVIDERS.values())
    for heading in ("Popular", "On your computer", "More cloud providers", "Anything else"):
        assert heading in output
    assert output.index("Popular") < output.index("On your computer") < output.index("Anything else")
    assert "Type a number from 1 to" in output
    assert [onboarding.PROVIDERS[k].name for k in list(onboarding.PROVIDERS)[:4]] == [
        "OpenAI",
        "Claude",
        "Gemini",
        "Ollama",
    ]


def test_ambiguous_name_asks_which_one(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(
        onboarding,
        "PROVIDERS",
        {
            **onboarding.PROVIDERS,
            "openrouter": onboarding.Provider(
                "OpenRouter", "https://openrouter.ai/api/v1", "https://openrouter.ai/keys", ("m",)
            ),
        },
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("open\n\n"))
    assert cli.main(["login"]) == 1
    assert "Did you mean OpenAI, OpenRouter?" in capsys.readouterr().out


def test_slash_in_chat_runs_commands_locally_even_while_waiting_for_a_team(setup_cli, monkeypatch, capsys):
    monkeypatch.setenv("PL_AGENT_MODEL", "offline")
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **kw: pytest.fail("No network for commands"))
    monkeypatch.setattr(sys, "stdin", io.StringIO("How is my team doing?\n/\n2\n/\n\nskip\n/bad\n/exit\n"))
    assert cli.main(["chat"]) == 0
    output = capsys.readouterr().out
    assert output.count("Chat commands") == 3
    assert all(cmd in output for cmd in cli.CHAT_COMMANDS)
    assert output.count("offline @") == 2
    assert "Cancelled" in output and "Unknown command" in output


def test_slash_at_hidden_key_prompt_opens_providers_instead_of_sending_key(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(onboarding.getpass, "getpass", lambda prompt: "/")
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **kw: pytest.fail("No API key was provided"))
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\nopenai\n\n\n"))
    assert cli.main(["login"]) == 1
    assert "All providers" in capsys.readouterr().out
    assert not setup_cli and not Settings.load().config_path.exists()


def test_model_picker_ranks_chat_models_and_lets_enter_take_the_first(monkeypatch, capsys):
    names = ["text-embedding-3", "big-model-preview", "big-model", "tiny-flash", "whisper-1", "tiny-flash"]
    ranked = onboarding._rank_models(names)
    assert ranked == ["tiny-flash", "big-model", "big-model-preview"]

    console = Console()
    monkeypatch.setattr(console, "input", lambda prompt="": "")
    assert onboarding._pick_model(names, console) == "tiny-flash"
    output = capsys.readouterr().out
    assert "1. tiny-flash" in output and "embedding" not in output


def test_long_model_catalog_shows_a_short_list_and_searches_the_rest(monkeypatch, capsys):
    names = [f"vendor/model-{i:03}" for i in range(120)] + ["other/special"]
    answers = iter(["9", "zzz", "model-01", "2", "q"])
    prompts = []
    console = Console()

    def ask(prompt=""):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr(console, "input", ask)
    assert onboarding._pick_model(names, console) == "vendor/model-011"
    output = capsys.readouterr().out
    assert "Pick a number from the list" in output and "Nothing matches that" in output
    assert "vendor/model-099" not in output and "search 113 more" in prompts[0]

    monkeypatch.setattr(console, "input", lambda prompt="": "q")
    assert onboarding._pick_model(names, console) is None
    answers = iter(["special", "1"])
    monkeypatch.setattr(console, "input", lambda prompt="": next(answers))
    assert onboarding._pick_model(names, console) == "other/special"


def test_service_without_model_list_suggests_a_model_and_lets_you_type_another(monkeypatch):
    def respond(client, request, **kwargs):
        assert request.method == "GET"  # picking a model sends no chat message
        return httpx.Response(404, request=request, json={})

    monkeypatch.setattr(httpx.Client, "send", respond)
    provider = onboarding.Provider("X", "https://x.example/v1", "https://x.example/keys", ("m1", "m2"))
    console = Console()
    for typed, expected in (("", "m1"), ("m2", "m2"), ("q", None)):
        monkeypatch.setattr(console, "input", lambda prompt="", typed=typed: typed)
        assert onboarding._choose_model(provider, "private-test-value", console) == expected


def test_model_picker_does_not_force_a_recommended_or_single_result(monkeypatch, capsys):
    names = ["recommended", *[f"model-{i}" for i in range(12)]]
    monkeypatch.setattr(onboarding.ChatProvider, "available_models", lambda self: names)
    provider = onboarding.Provider("Example", "https://example.org/v1", "", ("recommended",))
    monkeypatch.setattr(sys, "stdin", io.StringIO("-11\n/\n13\n"))
    assert onboarding._choose_model(provider, "unused", Console()) == "model-9"
    output = capsys.readouterr().out
    assert "1. recommended" in output and "1. model-11" in output and "13. model-9" in output
    monkeypatch.setattr(sys, "stdin", io.StringIO("q\n"))
    assert onboarding._pick_model(["only"], Console()) is None


def test_custom_endpoint_offers_the_models_the_service_lists(setup_cli, monkeypatch, capsys):
    seen = []

    def respond(client, request, **kwargs):
        seen.append((request.method, request.url.path, request.headers["authorization"]))
        if request.method == "POST":
            assert json.loads(request.content)["model"] == "alpha-flash"
            return httpx.Response(200, request=request, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(
            200, request=request, json={"data": [{"id": "big-alpha"}, {"id": "alpha-flash"}]}
        )

    monkeypatch.setattr(httpx.Client, "send", respond)
    monkeypatch.setattr(sys, "stdin", io.StringIO("custom\nhttps://gateway.example.com/v1\n\n"))
    assert cli.main(["login"]) == 0
    output = capsys.readouterr().out
    assert "Step 1 of 3" in output and "Step 3 of 3" in output and "1. alpha-flash" in output
    assert seen == [
        ("GET", "/v1/models", "Bearer private-test-value"),
        ("POST", "/v1/chat/completions", "Bearer private-test-value"),
    ]
    assert Settings.load().model == "alpha-flash"


def test_azure_manual_setup_needs_a_key_and_going_back_saves_nothing(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(onboarding.getpass, "getpass", lambda prompt: "")
    monkeypatch.setattr(sys, "stdin", io.StringIO("azure\n2\nmy-res\n\n"))
    assert cli.main(["login"]) == 1
    assert "Keys and Endpoint" in capsys.readouterr().out
    assert not setup_cli and not Settings.load().config_path.exists()


@pytest.mark.parametrize("answer", ["", "1"])
def test_single_microsoft_deployment_requires_a_choice_before_testing(setup_cli, monkeypatch, capsys, answer):
    replies = iter(
        [
            {},
            [{"name": "Default", "state": "Enabled", "id": "00000000-0000-0000-0000-000000000001"}],
            [{"name": "demo", "kind": "OpenAI", "resourceGroup": "group"}],
            [
                {
                    "name": "football",
                    "properties": {"provisioningState": "Succeeded", "model": {"name": "gpt-4o"}},
                }
            ],
        ]
    )
    monkeypatch.setattr(azure_auth, "_az", lambda *a, **kw: next(replies))
    tested = []
    monkeypatch.setattr(onboarding, "_check_chat", lambda url, model, *a: tested.append(model) is None)
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"2\n1\n/\n{answer}\n\n\n"))
    assert cli.main(["login"]) == (0 if answer else 1)
    output = capsys.readouterr().out
    assert output.count("1. football (gpt-4o)") == 2
    assert tested == (["football"] if answer else [])
    assert Settings.load().model_configured == bool(answer)
    assert not setup_cli


def test_microsoft_sign_in_discovers_deployments_and_refreshes_without_saving_tokens(
    setup_cli, monkeypatch, capsys
):
    sub = "00000000-0000-0000-0000-000000000001"
    auth_calls = []
    requests = []
    clock = [1000]

    def fake_az(*args, interactive=False):
        if args == ("login",):
            assert interactive
            return {}
        if args == ("account", "list"):
            return [{"state": "Enabled", "id": sub, "name": "My Azure"}]
        assert args[args.index("--subscription") + 1] == sub
        if args[:3] == ("cognitiveservices", "account", "list"):
            return [
                {
                    "name": "res",
                    "kind": "AIServices",
                    "resourceGroup": "my-group",
                    "properties": {"customSubDomainName": "my-host"},
                }
            ]
        if args[:4] == ("cognitiveservices", "account", "deployment", "list"):
            return [
                {"name": n, "properties": {"provisioningState": "Succeeded"}} for n in ("first", "second")
            ]
        assert args[:2] == ("account", "get-access-token")
        auth_calls.append(args)
        return {"accessToken": f"fake-token-{len(auth_calls)}", "expires_on": clock[0] + 600}

    def respond(request):
        assert str(request.url) == "https://my-host.services.ai.azure.com/openai/v1/responses"
        assert json.loads(request.content)["model"] == "second"
        requests.append(request.headers["authorization"])
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            },
        )

    monkeypatch.setattr(azure_auth, "_az", fake_az)
    monkeypatch.setattr(azure_auth.time, "time", lambda: clock[0])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: respond(request))
    monkeypatch.setattr(onboarding.getpass, "getpass", lambda prompt: pytest.fail("Shouldn't ask for a key"))
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n2\n"))
    assert cli.main(["login", "azure"]) == 0
    saved = Settings.load()
    assert not setup_cli and saved.model == "second" and "fake-token" not in saved.config_path.read_text()
    provider = onboarding.ChatProvider(saved.base_url, saved.model, saved.api_key)
    provider.check_chat()
    provider.check_chat()
    clock[0] += 580
    provider.check_chat()
    assert requests == [
        "Bearer fake-token-1",
        "Bearer fake-token-2",
        "Bearer fake-token-2",
        "Bearer fake-token-3",
    ]
    other = onboarding.ChatProvider("https://other.openai.azure.com", saved.model, saved.api_key)
    with pytest.raises(onboarding.ProviderError, match="another address"):
        other.chat([{"role": "user", "content": "hi"}])
    assert len(auth_calls) == 3
    assert "fake-token" not in capsys.readouterr().out
    assert cli.main(["logout"]) == 0 and not Settings.load().model_configured


def test_no_azure_cli_allows_switching_to_key(setup_cli, monkeypatch, capsys):
    monkeypatch.setattr(azure_auth.shutil, "which", lambda name: None)
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n2\n\n\n"))
    assert cli.main(["login", "azure"]) == 1
    output = capsys.readouterr().out
    assert "Install it from" in output and "Step 1 of 3" in output
    assert not setup_cli and not Settings.load().config_path.exists()


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (401, {}, "didn't accept that key"),
        (402, {}, "needs credit"),
        (403, {}, "may lack permission"),
        (429, {}, "Usage limit reached"),
        (503, {}, "is having trouble (HTTP 503)"),
        (400, {"error": {"message": "bad value private-test-value"}}, "It said: bad value [hidden]"),
    ],
)
def test_connection_problems_are_explained_in_plain_words(monkeypatch, capsys, status, body, expected):
    monkeypatch.setattr(
        httpx.Client,
        "send",
        lambda client, request, **kwargs: httpx.Response(status, request=request, json=body),
    )
    assert not onboarding._check_chat("https://x.example/v1", "m", "private-test-value", Console())
    output = capsys.readouterr().out
    assert expected in output and "private-test-value" not in output


CLOUD = [key for key, p in onboarding.PROVIDERS.items() if p.keys_page]


@pytest.mark.parametrize("name", CLOUD)
def test_every_cloud_provider_connects_with_its_own_endpoint_and_key(setup_cli, monkeypatch, capsys, name):
    provider = onboarding.PROVIDERS[name]
    seen = []

    def respond(client, request, **kwargs):
        seen.append((request.method, str(request.url), request.headers["authorization"]))
        if request.method == "POST":
            return httpx.Response(200, request=request, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(200, request=request, json={"data": [{"id": provider.models[-1]}]})

    monkeypatch.setattr(httpx.Client, "send", respond)
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"{name}\n1\n"))
    assert cli.main(["login"]) == 0
    bearer = "Bearer private-test-value"
    assert seen == [
        ("GET", provider.url + "/models", bearer),
        ("POST", provider.url + "/chat/completions", bearer),
    ]
    saved = Settings.load()
    assert (saved.base_url, saved.model, saved.api_key) == (
        provider.url,
        provider.models[-1],
        f"keyring:{name}",
    )
    assert setup_cli == {name: "private-test-value"}
    assert provider.keys_page in capsys.readouterr().out.replace("\n", "")
    assert onboarding.unlock(saved, Console()) and saved.api_key == "private-test-value"
    # The saved key only ever goes to the provider it was created for.
    other = Settings(api_key=f"keyring:{name}", base_url="https://example.com/v1")
    assert not onboarding.unlock(other, Console())


def test_provider_table_is_safe_and_menu_groups_stay_together():
    providers = onboarding.PROVIDERS
    groups = [p.group for p in providers.values()]
    assert groups == sorted(groups, key=groups.index)  # each heading appears once, in one block
    assert len({p.name for p in providers.values()}) == len(providers)
    for key, p in providers.items():
        if p.keys_page:
            assert (
                p.url.startswith("https://")
                and not p.url.endswith("/")
                and p.keys_page.startswith("https://")
            )
            assert p.models, key
        assert p.own_endpoint == (not p.url), key
