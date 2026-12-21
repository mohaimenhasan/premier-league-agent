"""First-run model selection. The config stores a provider reference, never the pasted key."""

from __future__ import annotations

import getpass
import os
import warnings
from dataclasses import dataclass

import httpx
import keyring
from keyring.errors import KeyringError
from rich.console import Console

from pl_agent.config import Settings
from pl_agent.providers import CLAUDE, GEMINI, OPENAI, ChatProvider


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    keys_page: str
    models: tuple[str, ...]


PROVIDERS = {
    "openai": Provider(
        "OpenAI",
        OPENAI,
        "https://platform.openai.com/api-keys",
        ("gpt-5.4-mini", "gpt-5.4-nano", "gpt-4.1-mini"),
    ),
    "claude": Provider(
        "Claude (Anthropic)",
        CLAUDE,
        "https://platform.claude.com/keys/api-keys",
        ("claude-haiku-5-5", "claude-haiku-4-5-20251001", "claude-sonnet-4-6"),
    ),
    "gemini": Provider(
        "Gemini (Google)",
        GEMINI,
        "https://aistudio.google.com/apikey",
        ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"),
    ),
    "ollama": Provider("Ollama (local, no key)", Settings.base_url, "", (Settings.model,)),
}


def _service(s: Settings) -> str:
    return f"premier-league-agent:{s.config_path.resolve()}"


def unlock(s: Settings, console: Console) -> bool:
    if not s.api_key.startswith("keyring:"):
        return True
    name = s.api_key.removeprefix("keyring:")
    if name not in PROVIDERS or PROVIDERS[name].url != s.base_url.rstrip("/"):
        console.print("This key belongs to a different provider. Run 'pl-agent login' to switch.")
        return False
    try:
        key = keyring.get_password(_service(s), name)
    except (KeyringError, OSError):
        console.print("Unlock your computer's password store or run 'pl-agent login' to reconnect.")
        return False
    if not key:
        console.print("No saved API key found. Run 'pl-agent login' to reconnect.")
        return False
    s.api_key = key
    return True


def _choose_model(provider: Provider, key: str, console: Console) -> str | None:
    client = ChatProvider(provider.url, provider.models[0], key, timeout=12)
    try:
        names = client.available_models()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (400, 401, 403):
            console.print("Access denied. Check the key and its permission to list models.")
        elif exc.response.status_code == 429:
            console.print("Usage limit reached. Check billing or try again later.")
        else:
            console.print(f"{provider.name} returned HTTP {exc.response.status_code}. Try again later.")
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
    for model in provider.models:
        if model in names:
            return model
    if not provider.keys_page and len(names) == 1:
        return names[0]
    if not names:
        console.print("No models available. Check your API account permissions and billing.")
        return None
    console.print("Choose a model that supports tools:")
    for i, name in enumerate(names, 1):
        console.print(f"  {i}. {name}", markup=False)
    while True:
        choice = console.input("Model number (Enter to go back): ").strip()
        if not choice:
            return None
        if choice in map(str, range(1, len(names) + 1)):
            return names[int(choice) - 1]
        console.print("Enter a number from the list.")


def login(s: Settings, console: Console, *, session: bool) -> bool:
    """Choose a provider, validate access, then remember the connection."""
    overrides = [k for k in ("PL_AGENT_API_KEY", "PL_AGENT_BASE_URL", "PL_AGENT_MODEL") if os.getenv(k)]
    if overrides:
        console.print(f"Clear {', '.join(overrides)} before switching providers. No settings changed.")
        return False
    console.print("[bold]Welcome to Premier League Agent[/]")
    console.print(
        "Use your own API key for cloud AI, or use a local model for free. Cloud providers receive "
        "your questions and football data. API usage may cost extra even if you pay for a chat subscription."
    )
    choices = {str(i): name for i, name in enumerate(PROVIDERS, 1)}
    while True:
        for number, name in choices.items():
            console.print(f"  {number}. {PROVIDERS[name].name}")
        choice = console.input("Choose 1-4, or press Enter to cancel: ").strip().lower()
        if choice in ("", "q", "quit"):
            return False
        name = choices.get(choice, choice)
        if name not in PROVIDERS:
            console.print("Type 1 for OpenAI, 2 for Claude, 3 for Gemini, or 4 for Ollama.")
            continue
        provider = PROVIDERS[name]
        key = "ollama"
        if provider.keys_page:
            console.print(
                f"Sign in to {provider.name} and create an API key here:\n"
                f"[link={provider.keys_page}]{provider.keys_page}[/link]\n"
                "Copy the key, not your password. Paste it below and press Enter. "
                "It won't show on screen. We'll save it in your computer's password store."
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                try:
                    key = getpass.getpass("API key (hidden; Enter to go back): ").strip()
                except getpass.GetPassWarning:
                    console.print("Can't hide input here. Run 'pl-agent login' in a private terminal.")
                    return False
            if not key:
                continue
            if not key.isascii() or not key.isprintable() or " " in key:
                console.print("That doesn't look like an API key. Copy only the key and try again.")
                continue
        console.print(f"Checking {provider.name} access...")
        model = _choose_model(provider, key, console)
        if not model:
            continue
        reference = "ollama"
        if provider.keys_page:
            try:
                keyring.set_password(_service(s), name, key)
                reference = f"keyring:{name}"
            except (KeyringError, OSError):
                console.print("Couldn't save the key securely. Nothing was written to your config.")
                if not session:
                    console.print("Start 'pl-agent' to use a key just for that session.")
                    return False
                console.print("Connected for this session only. You'll need the key again next time.")
                reference = None
        if reference:
            s.save({"base_url": provider.url, "model": model, "api_key": reference})
        s.base_url, s.model, s.api_key = provider.url, model, key
        console.print(f"Connected to {provider.name} ({model}).", markup=False)
        return True


def logout(s: Settings, console: Console) -> bool:
    if any(os.getenv(f"PL_AGENT_{k}") for k in ("API_KEY", "BASE_URL", "MODEL")):
        console.print(
            "Environment settings are still active. Clear PL_AGENT_API_KEY, PL_AGENT_BASE_URL and PL_AGENT_MODEL first."
        )
        return False
    try:
        for name, provider in PROVIDERS.items():
            if provider.keys_page and keyring.get_password(_service(s), name):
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
