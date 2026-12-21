"""First-run model selection. The config stores a provider reference, never the pasted key."""

from __future__ import annotations

import getpass
import ipaddress
import json
import os
import re
import warnings
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
import keyring
from keyring.errors import KeyringError
from rich.console import Console
from rich.markup import escape

from pl_agent import azure_auth
from pl_agent.config import Settings
from pl_agent.providers import (
    CLAUDE,
    DEEPSEEK,
    GEMINI,
    OPENAI,
    ChatProvider,
    ProviderError,
    azure_endpoint,
    canonical_url,
    host_of,
)

AZURE_PORTAL = "https://portal.azure.com"
POPULAR, LOCAL, MORE, OTHER = "Popular", "On your computer", "More cloud providers", "Anything else"


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    keys_page: str
    models: tuple[str, ...]  # preferred defaults, best first; all must support tool calls
    group: str = MORE
    note: str = ""
    tip: str = ""  # one extra line shown with the key link
    own_endpoint: bool = False  # the user supplies the address, so saved keys are tied to it


PROVIDERS = {
    "openai": Provider(
        "OpenAI",
        OPENAI,
        "https://platform.openai.com/api-keys",
        ("gpt-5.4-mini", "gpt-5.4-nano", "gpt-4.1-mini"),
        POPULAR,
        "GPT models",
    ),
    "claude": Provider(
        "Claude",
        CLAUDE,
        "https://platform.claude.com/keys/api-keys",
        ("claude-haiku-5-5", "claude-haiku-4-5-20251001", "claude-sonnet-4-6"),
        POPULAR,
        "by Anthropic",
    ),
    "gemini": Provider(
        "Gemini",
        GEMINI,
        "https://aistudio.google.com/apikey",
        ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"),
        POPULAR,
        "by Google, free tier available",
    ),
    "ollama": Provider(
        "Ollama", Settings.base_url, "", (Settings.model,), LOCAL, "runs on your computer, free, no key"
    ),
    "azure": Provider(
        "Azure OpenAI", "", "", (), MORE, "Azure resource or Foundry project", own_endpoint=True
    ),
    "openrouter": Provider(
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        "https://openrouter.ai/keys",
        ("openai/gpt-oss-20b", "qwen/qwen3.7-flash", "mistralai/mistral-nemo"),
        MORE,
        "one key, hundreds of models, free options",
    ),
    "groq": Provider(
        "Groq",
        "https://api.groq.com/openai/v1",
        "https://console.groq.com/keys",
        ("openai/gpt-oss-20b", "openai/gpt-oss-120b"),
        MORE,
        "very fast, free tier",
    ),
    "mistral": Provider(
        "Mistral",
        "https://api.mistral.ai/v1",
        "https://console.mistral.ai/api-keys",
        ("mistral-small-latest", "ministral-8b-2512", "ministral-3b-2512"),
        MORE,
        "European, pay as you go",
    ),
    "xai": Provider(
        "xAI Grok",
        "https://api.x.ai/v1",
        "https://console.x.ai/team/default/api-keys",
        ("grok-4.3", "grok-4.20-0309-non-reasoning", "grok-4.5"),
        MORE,
        "needs credits",
    ),
    "together": Provider(
        "Together AI",
        "https://api.together.ai/v1",
        "https://api.together.ai/settings/projects/~current/api-keys",
        ("MiniMaxAI/MiniMax-M3.1-Flash", "zai-org/GLM-5.3-Flash", "Qwen/Qwen3.5-9B"),
        MORE,
        "open models, needs a paid balance",
    ),
    "fireworks": Provider(
        "Fireworks AI",
        "https://api.fireworks.ai/inference/v1",
        "https://app.fireworks.ai/settings/users/api-keys",
        (
            "accounts/fireworks/models/deepseek-v4p1-flash-1017",
            "accounts/fireworks/models/glm-5p3-flash",
        ),
        MORE,
        "open models, fast, small starter credit",
    ),
    "cerebras": Provider(
        "Cerebras",
        "https://api.cerebras.ai/v1",
        "https://cloud.cerebras.ai",
        ("qwen-3.8-27b", "gpt-oss-120b"),
        MORE,
        "extremely fast, free trial credits",
        "Open the API Keys page after you sign in.",
    ),
    "huggingface": Provider(
        "Hugging Face",
        "https://router.huggingface.co/v1",
        "https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained",
        (
            "Qwen/Qwen4-35B-A3B",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "thinkingmachines/Inkling-2-Mini",
        ),
        MORE,
        "open models from many hosts",
        "Create the token with Inference Providers access, then copy it.",
    ),
    "nvidia": Provider(
        "NVIDIA",
        "https://integrate.api.nvidia.com/v1",
        "https://build.nvidia.com/explore/discover",
        ("nvidia/nemotron-3.5-lightning-30b-a3b", "qwen/qwen4-35b-a3b", "nvidia/nemotron-3.5-bolt-e4b"),
        MORE,
        "free prototyping credits",
        "Open any model, then choose Get API Key.",
    ),
    "deepseek": Provider(
        "DeepSeek",
        DEEPSEEK,
        "https://platform.deepseek.com/api_keys",
        ("deepseek-flash", "deepseek-v4-pro"),
        MORE,
        "low cost, needs a topped-up balance",
    ),
    "deepinfra": Provider(
        "DeepInfra",
        "https://api.deepinfra.com/v1/openai",
        "https://deepinfra.com/dash/keys",
        ("deepseek-ai/DeepSeek-V4-Flash-0731", "google/gemma-3-27b-it"),
        MORE,
        "open models, pay per use",
    ),
    "nebius": Provider(
        "Nebius",
        "https://api.tokenfactory.nebius.com/v1",
        "https://tokenfactory.nebius.com/project/api-keys",
        ("meta-llama/Meta-Llama-3.1-8B-Instruct-fast", "meta-llama/Meta-Llama-3.1-8B-Instruct"),
        MORE,
        "open models, needs a payment card",
    ),
    "custom": Provider(
        "Other address", "", "", (), OTHER, "any OpenAI-compatible service or server", own_endpoint=True
    ),
}


class _NoHiddenInput(Exception):
    pass


class _ShowProviders(Exception):
    """Leave a free-text prompt without treating / as a name, key or address."""


def _service(s: Settings) -> str:
    return f"premier-league-agent:{s.config_path.resolve()}"


def unlock(s: Settings, console: Console) -> bool:
    if not s.api_key.startswith("keyring:"):
        return True
    name = s.api_key.removeprefix("keyring:")
    provider = PROVIDERS.get(name)
    if not provider or (not provider.own_endpoint and provider.url != s.base_url.rstrip("/")):
        console.print("This key belongs to a different provider. Run 'pl-agent login' to switch.")
        return False
    try:
        key = keyring.get_password(_service(s), name)
    except (KeyringError, OSError):
        console.print("Unlock your computer's password store or run 'pl-agent login' to reconnect.")
        return False
    if key and provider.own_endpoint:
        try:
            saved = json.loads(key)
            key, endpoint = saved["key"], saved["endpoint"]
        except (ValueError, KeyError, TypeError):
            key = endpoint = ""
        if key and endpoint != canonical_url(s.base_url):
            console.print("This key belongs to a different endpoint. Run 'pl-agent login' to switch.")
            return False
    if not key:
        console.print("No saved API key found. Run 'pl-agent login' to reconnect.")
        return False
    s.api_key = key
    return True


# fmt: off
NOT_CHAT = (
    "embed", "whisper", "tts", "transcribe", "speech", "audio", "image", "dall-e", "imagen", "diffusion",
    "flux", "moderation", "guard", "rerank", "ocr", "video", "sora", "veo", "bge-", "clip", "classif",
)
FAST = (
    "flash", "mini", "nano", "small", "lite", "haiku", "instant", "turbo", "fast", "lightning",
    "3b", "4b", "7b", "8b",
)
# fmt: on
UNSTABLE = ("preview", "-exp", "beta", "legacy", "deprecated")


def _rank_models(names: list[str]) -> list[str]:
    """Chat-looking models first, quick and affordable ones at the top, previews at the bottom."""
    unique = list(dict.fromkeys(names))
    chat = [n for n in unique if not any(w in n.lower() for w in NOT_CHAT)] or unique

    def score(name: str) -> tuple[int, str]:
        low = name.lower()
        return sum(w in low for w in UNSTABLE) - sum(w in low for w in FAST), low

    return sorted(chat, key=score)


def _choose_model(provider: Provider, key: str, console: Console) -> str | None:
    client = ChatProvider(provider.url, provider.models[0], key, timeout=12)
    try:
        names = client.available_models()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (404, 405, 501) and provider.keys_page and provider.models:
            return _ask_model(provider, console)
        if status in (400, 401, 403):
            console.print("The key was rejected. Check you copied all of it, then try again.")
        elif status == 429:
            console.print("Usage limit reached. Check billing or try again later.")
        else:
            console.print(f"{provider.name} returned HTTP {status}. Try again later.")
        return None
    except httpx.RequestError:
        if provider.keys_page:
            console.print(f"Couldn't reach {provider.name}. Check your internet connection and try again.")
        else:
            console.print("Install and start Ollama from https://ollama.com/download, then try again.")
        return None
    except (KeyError, ValueError, TypeError, AttributeError):
        console.print(f"Couldn't read the list of models from {provider.name}.")
        return None
    finally:
        client.client.close()

    if not provider.keys_page and not names:
        console.print(f"Install a model first: ollama pull {Settings.model}")
        return None
    if not names:
        console.print("No models available. Check your API account permissions and billing.")
        return None
    recommended = next((m for m in provider.models if m in names), None)
    return _pick_model(names, console, recommended=recommended)


def _ask_model(provider: Provider, console: Console) -> str | None:
    """For services with no model list: suggest one and let the user type another."""
    default = provider.models[0]
    console.print(f"{provider.name} doesn't list its models. Here are some suggestions:")
    while True:
        for i, name in enumerate(provider.models, 1):
            console.print(f"  {i}. {name}", markup=False)
        answer = console.input("Enter for 1, a number or a model name (/ to list, q to go back): ").strip()
        if answer == "/":
            continue
        if answer.lower() in ("q", "back"):
            return None
        if answer.isdecimal():
            if 1 <= int(answer) <= len(provider.models):
                return provider.models[int(answer) - 1]
            console.print("Pick a number from the list.")
            continue
        return answer or default


def _pick_model(names: list[str], console: Console, *, recommended: str | None = None) -> str | None:
    """A short ranked list where Enter takes the first. Typing words searches the rest."""
    pool = _rank_models(names)
    if recommended is not None and recommended in pool:
        pool.remove(recommended)
        pool.insert(0, recommended)
    everything = list(dict.fromkeys([*pool, *names]))
    expanded = False
    console.print("\n[bold]Choose a model[/]  [dim]Press Enter to accept the first option.[/]")
    while True:
        shown = pool if expanded else pool[:8]
        for i, name in enumerate(shown, 1):
            note = "  (recommended)" if name == recommended else ""
            console.print(f"  {i}. {name}{note}", markup=False)
        more = len(pool) - len(shown)
        search = f"search {more} more" if more else "search by name"
        answer = console.input(f"Number or {search} (/ for all, q to go back): ").strip().lower()
        if answer == "/":
            pool, expanded = everything, True
            continue
        if answer in ("q", "back"):
            return None
        if not answer:
            return shown[0]
        if answer.isdecimal():
            if 1 <= int(answer) <= len(shown):
                return shown[int(answer) - 1]
            console.print("Pick a number from the list.")
            continue
        hits = [n for n in everything if answer in n.lower()]
        exact = [n for n in hits if n.lower() == answer]
        if exact:
            return exact[0]
        if hits:
            pool, expanded = hits, False
        else:
            console.print("Nothing matches that. Try a different word.")


def _private_host(host: str) -> bool:
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def _parse_endpoint(text: str, *, azure: bool = False) -> tuple[str, str]:
    """Return (base URL, suggested model name) or raise ValueError with a plain-language reason."""
    if azure and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", text):
        text = f"https://{text}.openai.azure.com"
    found = azure_endpoint(text)
    if found:  # resource endpoint, v1 URL or the target URI from a deployment page
        return found
    parts = urlsplit(text)
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("Start the address with https:// (or http:// for a server on your own network).")
    try:
        _ = parts.port
    except ValueError:
        raise ValueError("The port number in that address isn't valid.") from None
    if parts.username or parts.password:
        raise ValueError("Remove the username and password from the address. The API key is asked next.")
    if parts.query or parts.fragment:
        raise ValueError("Remove everything after ? or # in the address.")
    if parts.scheme == "http" and not _private_host(host):
        raise ValueError("Use an https:// address so your key isn't sent unencrypted.")
    if azure:
        raise ValueError("Use the Azure OpenAI or Foundry endpoint. For a gateway, choose Other address.")
    path = parts.path.rstrip("/").removesuffix("/chat/completions").rstrip("/")
    return f"{parts.scheme}://{parts.netloc}{path}", ""


def _plausible_key(key: str) -> bool:
    return key.isascii() and key.isprintable() and " " not in key


def _read_key(prompt: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass(prompt).strip()
        except getpass.GetPassWarning:
            raise _NoHiddenInput from None


def _prompt_key(console: Console, prompt: str) -> str:
    """Hidden entry that retries on anything that can't be a key. Empty means skip or go back."""
    while True:
        key = _read_key(prompt)
        if key == "/":
            raise _ShowProviders
        if not key or _plausible_key(key):
            return key
        console.print("That doesn't look like an API key. Copy only the key and try again.")


def _ask_key(console: Console, provider: Provider) -> str:
    """Walk through creating a cloud provider's key. Empty means go back."""
    link = f"[link={provider.keys_page}]{provider.keys_page}[/link]"
    tip = f" {escape(provider.tip)}" if provider.tip else ""
    console.print(
        f"\n[bold]{escape(provider.name)} needs an API key[/] "
        "[dim](a password-like code that lets this app use your account)[/]\n"
        f"  1. Open {link} and sign in\n"
        f"  2. Create a key and copy it (the key, not your password).{tip}\n"
        "  3. Paste it below and press Enter. It stays hidden and is saved in your computer's password store."
    )
    return _prompt_key(console, "API key (hidden; Enter to go back): ")


def _ask_name(console: Console, label: str, suggested: str) -> str | None:
    while True:
        hint = f"Enter for {escape(suggested)}" if suggested else "Enter to go back"
        name = console.input(f"{label} ({hint}): ").strip() or suggested
        if name == "/":
            raise _ShowProviders
        if not name:
            return None
        if name.isprintable() and not any(c.isspace() for c in name) and len(name) <= 200:
            return name
        console.print("Names can't contain spaces.")


def _try_list_models(url: str, key: str) -> list[str]:
    client = ChatProvider(url, "unused", key, timeout=12)
    try:
        return client.available_models()
    except (httpx.HTTPError, httpx.InvalidURL, KeyError, ValueError, TypeError, AttributeError):
        return []
    finally:
        client.client.close()


def _azure_target(console: Console) -> tuple[str, str, str] | None:
    while True:
        console.print(
            "\n[bold]Connect to Azure OpenAI[/]\n"
            "  1. Sign in with Microsoft  [dim]Find my deployments automatically (Azure CLI)[/]\n"
            "  2. I have an API key      [dim]Use an endpoint or project address[/]"
        )
        choice = console.input("Your choice (Enter to go back): ").strip().lower()
        if choice == "/":
            raise _ShowProviders
        if not choice or choice in ("q", "back"):
            return None
        if choice in ("2", "key", "api key"):
            return _guided_endpoint(console, azure=True)
        if choice in ("1", "sign in", "microsoft"):
            try:
                target = azure_auth.sign_in(console)
                if target:
                    return target
            except azure_auth.AzureLoginError as exc:
                console.print(str(exc), markup=False)
        else:
            console.print("Type 1 to sign in or 2 to use a key.")


def _guided_endpoint(console: Console, *, azure: bool) -> tuple[str, str, str] | None:
    """Walk through address, key and model. Returns (url, key, model); None means go back."""
    if azure:
        console.print(
            f"\n[bold]Azure OpenAI[/] needs three things from the Azure portal ([link={AZURE_PORTAL}]{AZURE_PORTAL}[/link]):\n"
            "  1. Endpoint: open your resource, then Keys and Endpoint\n"
            "  2. Key: on the same page, copy Key 1\n"
            "  3. Deployment name: the name you gave your model under Model deployments"
        )
        example, hint = (
            "https://my-resource.openai.azure.com",
            "paste the OpenAI endpoint, Foundry project URL or resource name",
        )
    else:
        console.print(
            "\n[bold]Any OpenAI-compatible service[/] (OpenRouter, LM Studio, vLLM, a company gateway...) needs:\n"
            "  1. Address: the web address of its API, usually ending in /v1\n"
            "  2. Key: only if the service uses one (press Enter if not)\n"
            "  3. Model: we'll show what the service offers, or you can type a name"
        )
        example, hint = "https://openrouter.ai/api/v1", "usually ends in /v1"
    console.print(f"\n[bold]Step 1 of 3: address[/]  [dim]{hint}[/]")
    while True:
        text = console.input("Address (Enter to go back): ").strip()
        if text == "/":
            raise _ShowProviders
        if not text:
            return None
        try:
            url, suggested = _parse_endpoint(text, azure=azure)
            if not azure and azure_endpoint(url):
                azure = True
                console.print("Azure detected. Use your resource key and deployment name.")
            break
        except ValueError as exc:
            console.print(f"{exc} Example: {example}", markup=False)

    console.print(
        "\n[bold]Step 2 of 3: key[/]  [dim]hidden as you paste, then saved in your computer's password store[/]"
    )
    key = _prompt_key(
        console, "Key 1 (hidden; Enter to go back): " if azure else "API key (hidden; Enter if none): "
    )
    if azure and not key:
        return None

    console.print("\n[bold]Step 3 of 3: model[/]")
    if azure:
        model = _ask_name(
            console, "Deployment name", suggested if re.fullmatch(r"[\w.\-]+", suggested) else ""
        )
    else:
        names = _try_list_models(url, key)
        if names:
            console.print("Here is what this service offers.")
            model = _pick_model(names, console)
        else:
            console.print(
                "This service doesn't list its models. Type the name it expects, for example gpt-4o-mini."
            )
            model = _ask_name(console, "Model name", "")
    return (url, key, model) if model else None


def _api_detail(response: httpx.Response, key: str) -> str:
    try:
        data = response.json()
        error = data.get("error", data) if isinstance(data, dict) else {}
        text = error.get("message") if isinstance(error, dict) else error
    except ValueError:
        text = response.text
    text = " ".join(str(text or "").split())
    return text.replace(key, "[hidden]")[:160] if key else text[:160]


def _check_chat(url: str, model: str, key: str, console: Console, effort: str = "") -> bool:
    """Send one tiny message so problems show up now, in plain words, instead of mid-chat."""
    client = ChatProvider(url, model, key, timeout=90, azure_reasoning_effort=effort)
    host = host_of(url)
    try:
        client.check_chat()
        return True
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if client.microsoft and code in (401, 403):
            message = "Check that your Microsoft account has access to use this Azure OpenAI deployment."
        elif code == 401:
            message = f"{host} didn't accept that key. Check you copied all of it, then try again."
        elif code == 402:
            message = f"{host} says your account needs credit. Add a payment method or top up on its website."
        elif code == 403:
            message = "Access denied. The key may lack permission, or your plan may not include this model."
        elif code == 404:
            message = f"{host} doesn't recognise that model or address. Check the spelling."
            if client.azure:
                message += " On Azure, use your deployment name, which is case-sensitive."
        elif code == 429:
            message = "Usage limit reached. Check your quota or billing, or try again in a minute."
        elif code >= 500:
            message = f"{host} is having trouble (HTTP {code}). Try again in a minute."
        else:
            detail = _api_detail(
                exc.response, exc.request.headers.get("Authorization", "").removeprefix("Bearer ") or key
            )
            message = f"{host} rejected the test message (HTTP {code})." + (
                f" It said: {detail}" if detail else ""
            )
    except (azure_auth.AzureLoginError, ProviderError) as exc:
        message = str(exc)
    except httpx.RequestError:
        message = f"Couldn't reach {host}. Check the address and your internet connection."
    except httpx.InvalidURL:
        message = "That address isn't valid."
    except (KeyError, IndexError, ValueError, TypeError, AttributeError):
        message = f"{host} didn't answer like an OpenAI-compatible chat service."
    finally:
        client.client.close()
    console.print(message, markup=False)
    return False


def login(s: Settings, console: Console, *, session: bool, provider: str | None = None) -> bool:
    """Choose a provider, validate access, then remember the connection."""
    try:
        return _login(s, console, session=session, preselect=provider)
    except _NoHiddenInput:
        console.print("Can't hide input here. Run 'pl-agent login' in a private terminal.")
        return False


def _print_menu(console: Console, choices: dict[str, str], *, key_only: bool) -> None:
    heading = "Choose an API key provider" if key_only else "All providers"
    console.print(f"\n[bold]{heading}[/]  [dim]Type a number or a name, like groq.[/]")
    width = max(len(PROVIDERS[name].name) for name in choices.values())
    group = ""
    for number, name in choices.items():
        provider = PROVIDERS[name]
        if provider.group != group:
            group = provider.group
            console.print(f"\n[bold cyan]{group}[/]")
        note = f"  [dim]{escape(provider.note)}[/]" if provider.note else ""
        console.print(f"  [bold]{number:>2}[/]  {escape(provider.name.ljust(width))}{note}")
    console.print()


def _match_provider(choice: str, choices: dict[str, str], console: Console) -> str | None:
    """Accept a menu number, a provider id or any unique part of its name (best matches first)."""
    if choice in choices:
        return choices[choice]
    tiers = (
        lambda key, p: key == choice,
        lambda key, p: key.startswith(choice) or p.name.lower().startswith(choice),
        lambda key, p: choice in key or choice in p.name.lower(),
    )
    hits: list[str] = []
    for tier in tiers if len(choice) >= 2 else ():
        hits = [key for key in choices.values() if tier(key, PROVIDERS[key])]
        if hits:
            break
    if len(hits) == 1:
        return hits[0]
    if hits:
        console.print("Did you mean " + ", ".join(PROVIDERS[key].name for key in hits) + "?", markup=False)
    else:
        console.print(f"Type a number from 1 to {len(choices)}, or a provider name.")
    return None


LOGIN_MENU = """
[bold]Choose your AI[/]
  [bold]1. Log in with an API key[/]       [dim]OpenAI, Claude, Gemini, Groq and more[/]
  [bold]2. Log in with a cloud provider[/] [dim]Sign in with Microsoft for Azure OpenAI[/]
  [bold]3. Bring your own API key[/]       [dim]Use a custom endpoint or gateway[/]
  [bold]4. Run locally[/]                  [dim]Ollama on this computer, no key needed[/]

[dim]Type a number, a provider name or / for all providers.[/]"""


def _connection(console: Console, name: str, *, key_only: bool) -> tuple[str, str, str] | None:
    provider = PROVIDERS[name]
    if name == "azure" and not key_only:
        return _azure_target(console)
    if provider.own_endpoint:
        return _guided_endpoint(console, azure=name == "azure")
    key = "ollama"
    if provider.keys_page:
        key = _ask_key(console, provider)
        if not key:
            return None
        console.print(f"Checking {provider.name}...")
    model = _choose_model(provider, key, console)
    return (provider.url, key, model) if model else None


def _login(s: Settings, console: Console, *, session: bool, preselect: str | None = None) -> bool:
    overrides = [k for k in ("PL_AGENT_API_KEY", "PL_AGENT_BASE_URL", "PL_AGENT_MODEL") if os.getenv(k)]
    if overrides:
        console.print(f"Clear {', '.join(overrides)} before switching providers. No settings changed.")
        return False
    console.print("[bold]Welcome to Premier League Agent[/]")
    console.print(
        "Cloud providers receive your questions and football data. API usage may cost extra "
        "even if you pay for a chat subscription."
    )
    all_choices = {str(i): name for i, name in enumerate(PROVIDERS, 1)}
    keyed = [name for name, p in PROVIDERS.items() if p.keys_page or name == "azure"]
    key_choices = {str(i): name for i, name in enumerate(keyed, 1)}
    menu = "home"
    pending = preselect
    while True:
        choices = key_choices if menu == "key" else all_choices
        if pending is not None:
            choice, pending = pending.strip().lower(), None
        elif menu == "home":
            console.print(LOGIN_MENU)
            choice = console.input("Your choice (Enter to cancel): ").strip().lower()
        else:
            _print_menu(console, choices, key_only=menu == "key")
            choice = console.input("Your choice (/ for all, Enter to go back): ").strip().lower()
        if choice == "/":
            menu = "all"
            continue
        if choice in ("", "q", "quit", "back"):
            if menu != "home":
                menu = "home"
                continue
            return False
        if menu == "home":
            if choice in ("1", "key", "api key"):
                menu = "key"
                continue
            if choice.isdecimal() and choice not in ("2", "3", "4"):
                console.print("Choose 1 to 4, or type / for all providers.")
                continue
            choice = {"2": "azure", "cloud": "azure", "3": "custom", "4": "ollama", "local": "ollama"}.get(
                choice, choice
            )
        name = _match_provider(choice, choices, console)
        if not name:
            continue
        try:
            target = _connection(console, name, key_only=menu == "key")
        except _ShowProviders:
            menu = "all"
            continue
        if target is None:
            continue
        url, key, model = target
        if name == "custom" and azure_endpoint(url):
            name = "azure"
        provider = PROVIDERS[name]
        if provider.keys_page or provider.own_endpoint:
            console.print(f"Testing the connection with one tiny message to {escape(model)}...")
            if not _check_chat(url, model, key, console, s.azure_reasoning_effort):
                continue
        reference = "" if provider.own_endpoint else "ollama"
        if name == "azure" and key.startswith(azure_auth.CLI_PREFIX):
            reference = key
        elif provider.keys_page or (provider.own_endpoint and key):
            secret = (
                json.dumps({"endpoint": canonical_url(url), "key": key}) if provider.own_endpoint else key
            )
            try:
                keyring.set_password(_service(s), name, secret)
                reference = f"keyring:{name}"
            except (KeyringError, OSError):
                console.print("Couldn't save the key securely. Nothing was written to your config.")
                if not session:
                    console.print("Start 'pl-agent' to use a key just for that session.")
                    return False
                console.print("Connected for this session only. You'll need the key again next time.")
                reference = None
        if reference is not None:
            s.save({"base_url": url, "model": model, "api_key": reference})
        s.base_url, s.model, s.api_key = url, model, key
        label = host_of(url) if provider.own_endpoint else provider.name
        console.print(f"[green]Connected to {escape(label)} using {escape(model)}.[/]")
        console.print("[dim]Switch any time with /login in chat, or run: pl-agent login[/]")
        return True


def logout(s: Settings, console: Console) -> bool:
    if any(os.getenv(f"PL_AGENT_{k}") for k in ("API_KEY", "BASE_URL", "MODEL")):
        console.print(
            "Environment settings are still active. Clear PL_AGENT_API_KEY, PL_AGENT_BASE_URL and PL_AGENT_MODEL first."
        )
        return False
    try:
        for name, provider in PROVIDERS.items():
            if (provider.keys_page or provider.own_endpoint) and keyring.get_password(_service(s), name):
                keyring.delete_password(_service(s), name)
    except keyring.errors.NoKeyringError:
        if s.api_key.startswith("keyring:"):
            console.print("Your password store is unavailable. Unlock it before signing out.")
            return False
    except (KeyringError, OSError):
        console.print("Couldn't clear saved keys. Unlock your password store and retry 'pl-agent logout'.")
        return False
    s.save({"base_url": None, "model": None, "api_key": None})
    console.print("Disconnected. Your FPL team and other settings haven't changed.")
    return True
