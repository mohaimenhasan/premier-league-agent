"""Microsoft sign-in and deployment discovery through the official Azure CLI."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Generator

import httpx
from rich.console import Console

CLI_PREFIX = "azure-cli:"
_SUBSCRIPTION = re.compile(r"[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}")
_RESOURCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")


class AzureLoginError(Exception):
    pass


def _az(*args: str, interactive: bool = False) -> dict | list:
    executable = shutil.which("az")
    if not executable:
        raise AzureLoginError(
            "Microsoft sign-in needs the Azure CLI. Install it from https://learn.microsoft.com/cli/azure/install-azure-cli "
            "and restart your terminal, or choose 'I have an API key'."
        )
    try:
        result = subprocess.run(
            [executable, *args, "--only-show-errors", "--output", "none" if interactive else "json"],
            check=True,
            capture_output=not interactive,
            encoding="utf-8",
            timeout=300 if interactive else 60,
            env={**os.environ, "AZURE_CORE_LOGIN_EXPERIENCE_V2": "off"},
        )
        if interactive:
            return {}
        data = json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        raise AzureLoginError("Microsoft sign-in timed out. Run 'pl-agent login azure' again.") from None
    except (OSError, subprocess.CalledProcessError, ValueError):
        raise AzureLoginError(
            "Couldn't connect to Azure. Run 'pl-agent login azure' and check your account and access."
        ) from None
    if not isinstance(data, (dict, list)):
        raise AzureLoginError("Unexpected reply from Azure CLI. Check your installation.")
    return data


def _list(*args: str) -> list[dict]:
    rows = _az(*args)
    if not isinstance(rows, list) or any(not isinstance(r, dict) or not r.get("name") for r in rows):
        raise AzureLoginError("Azure CLI didn't return a list. Check your account and permissions.")
    return rows


def _pick(console: Console, label: str, options: list[str], *, auto: bool = True) -> int | None:
    if not options:
        raise AzureLoginError(f"No {label} found. Check your Azure account and permissions.")
    if auto and len(options) == 1:
        console.print(f"Using {label}: {options[0]}", markup=False)
        return 0
    while True:
        console.print(f"\n[bold]Choose a {label}[/]")
        for number, option in enumerate(options, 1):
            console.print(f"  {number}. {option}", markup=False)
        answer = console.input("Number (/ to list again, Enter to go back): ").strip()
        if answer.lower() in ("", "q", "back"):
            return None
        if answer == "/":
            continue
        if answer.isdecimal() and 1 <= int(answer) <= len(options):
            return int(answer) - 1
        console.print(f"Choose a number from 1 to {len(options)}.")


def sign_in(console: Console) -> tuple[str, str, str] | None:
    console.print("Sign in to Microsoft in the window that opens, then return here.")
    _az("login", interactive=True)
    subscriptions = [s for s in _list("account", "list") if s.get("state") == "Enabled"]
    index = _pick(console, "subscription", [s["name"] for s in subscriptions])
    if index is None:
        return None
    subscription = subscriptions[index].get("id") or ""
    if not _SUBSCRIPTION.fullmatch(subscription):
        raise AzureLoginError("Azure returned an invalid subscription ID.")
    scope = ("--subscription", subscription)
    console.print("Finding your Azure OpenAI resources...")
    resources = [
        r
        for r in _list("cognitiveservices", "account", "list", *scope)
        if r.get("kind") in ("AIServices", "OpenAI")
    ]
    index = _pick(console, "resource", [r["name"] for r in resources])
    if index is None:
        return None
    resource = resources[index]
    name, group = resource["name"], resource.get("resourceGroup") or ""
    domain = (resource.get("properties") or {}).get("customSubDomainName") or name
    if not (_RESOURCE.fullmatch(name) and _RESOURCE.fullmatch(domain) and re.fullmatch(r"[\w.()\-]+", group)):
        raise AzureLoginError("Unrecognised Azure resource. Use API key setup with the full address instead.")
    suffix = "services.ai.azure.com" if resource["kind"] == "AIServices" else "openai.azure.com"
    url = f"https://{domain.lower()}.{suffix}/openai/v1"
    deployments = _list(
        "cognitiveservices",
        "account",
        "deployment",
        "list",
        *scope,
        "--name",
        name,
        "--resource-group",
        group,
    )
    names = []
    labels = []
    for deployment in deployments:
        props = deployment.get("properties") or {}
        if props.get("provisioningState") != "Succeeded":
            continue
        name = deployment["name"]
        model = (props.get("model") or {}).get("name")
        names.append(name)
        labels.append(f"{name} ({model})" if model and model != name else name)
    index = _pick(console, "deployment", labels, auto=False)
    if index is None:
        return None
    return url, f"{CLI_PREFIX}{subscription}:{url}", names[index]


class AzureCliAuth(httpx.Auth):
    """The config stores only a subscription and address. Azure CLI manages the login."""

    def __init__(self, reference: str):
        self.subscription, _, self.endpoint = reference.removeprefix(CLI_PREFIX).partition(":")
        self._token = ""
        self._expires = 0

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        if not (
            _SUBSCRIPTION.fullmatch(self.subscription)
            and re.fullmatch(
                r"https://[a-z0-9-]+\.(?:openai|services\.ai)\.azure\.com/openai/v1", self.endpoint
            )
            and str(request.url).startswith(self.endpoint + "/")
        ):
            raise AzureLoginError(
                "This Microsoft sign-in belongs to another address. Run 'pl-agent login azure'."
            )
        if time.time() + 120 >= self._expires:
            data = _az(
                "account",
                "get-access-token",
                "--subscription",
                self.subscription,
                "--scope",
                "https://ai.azure.com/.default",
            )
            if not isinstance(data, dict) or not data.get("accessToken"):
                raise AzureLoginError("Microsoft sign-in expired. Run 'pl-agent login azure'.")
            self._token = data["accessToken"]
            try:
                self._expires = int(data.get("expires_on") or 0)
            except (TypeError, ValueError):
                raise AzureLoginError(
                    "Azure CLI returned an invalid token expiry. Update Azure CLI."
                ) from None
        request.headers["Authorization"] = f"Bearer {self._token}"
        yield request
