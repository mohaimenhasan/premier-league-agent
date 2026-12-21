"""Chat model providers.

Messages and tool calls use the OpenAI chat format internally. Two transports:

* OpenAI-compatible ``/chat/completions`` (OpenAI, OpenRouter, Groq, LM Studio,
  vLLM, llama.cpp server, Ollama's /v1 endpoint...).
* Ollama's native ``/api/chat``, used automatically when the base URL points at
  Ollama. It lets us set the context window (``num_ctx``; Ollama's default is
  small) and switch off "thinking", which is very slow on CPU-only machines.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    extra_content: dict | None = None

    def to_message(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": json.dumps(self.arguments)},
            **({"extra_content": self.extra_content} if self.extra_content else {}),
        }


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    def message(self) -> dict:
        m: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            m["tool_calls"] = [t.to_message() for t in self.tool_calls]
        return m


class ProviderError(Exception):
    pass


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else {}
    except json.JSONDecodeError:
        return {}


AZURE_SUFFIXES = (
    ".openai.azure.com",
    ".services.ai.azure.com",
    ".cognitiveservices.azure.com",
    ".openai.azure.us",
)


def host_of(url: str) -> str:
    return (urlsplit(url if "//" in url else "//" + url).hostname or "").lower()


def is_azure(url: str) -> bool:
    return host_of(url).endswith(AZURE_SUFFIXES)


def azure_endpoint(text: str) -> tuple[str, str] | None:
    """Turn what a user copies from Azure into (v1 base URL, deployment name or "").

    Accepts a resource endpoint, a v1 URL, or the full target URI shown on a deployment page.
    Only https URLs on Azure OpenAI hosts are accepted.
    """
    parts = urlsplit(text.strip())
    host = host_of(text)
    if parts.scheme != "https" or not host.endswith(AZURE_SUFFIXES):
        return None
    deployment = ""
    found = re.search(r"/openai/deployments/([^/?#]+)", parts.path)
    if found:
        deployment = unquote(found.group(1))
    return f"https://{host}/openai/v1", deployment


def canonical_url(url: str) -> str:
    azure = azure_endpoint(url) if is_azure(url) else None
    return azure[0] if azure else url.strip().rstrip("/")


def is_ollama(base_url: str) -> bool:
    return not is_azure(base_url) and (":11434" in base_url or "ollama" in base_url.lower())


OPENAI = "https://api.openai.com/v1"
CLAUDE = "https://api.anthropic.com/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai"
DEEPSEEK = "https://api.deepseek.com"


class ChatProvider:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 900.0,
        num_ctx: int = 16384,
        native_ollama: bool | None = None,
    ):
        self.azure = is_azure(base_url)
        self.base_url = canonical_url(base_url)
        self.model = model
        self.api_key = api_key
        self.num_ctx = num_ctx
        self.native = is_ollama(self.base_url) if native_ollama is None else native_ollama
        # Some hosted models only accept their default temperature.
        self.send_temperature = not self.azure and self.base_url not in (OPENAI, CLAUDE, GEMINI)
        headers = {"Content-Type": "application/json"}
        if api_key and not self.native:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0), headers=headers)

    # -- public ---------------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        on_token: Callable[[str], None] | None = None,
        temperature: float = 0.2,
    ) -> Reply:
        try:
            if self.native:
                return self._ollama(messages, tools, on_token, temperature)
            return self._openai(messages, tools, on_token, temperature)
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status in (401, 403):
                raise ProviderError("Access denied. Run 'pl-agent login' to check your API key.") from None
            if status == 429:
                raise ProviderError(
                    "Usage limit reached. Check your provider's billing or try later."
                ) from None
            body = e.response.text if e.response.is_stream_consumed else ""
            if self.api_key:
                body = body.replace(self.api_key, "[redacted]")
            raise ProviderError(f"{self.model} at {self.base_url}: HTTP {status}: {body[:500]}") from None
        except httpx.HTTPError as e:
            raise ProviderError(f"could not reach {self.base_url} ({type(e).__name__}: {e})") from None

    def available_models(self) -> list[str]:
        """Check access without sending a prompt or generating billable tokens."""
        if self.native:
            root = self.base_url.removesuffix("/v1")
            r = self.client.get(f"{root}/api/tags")
            r.raise_for_status()
            return [m["name"] for m in r.json()["models"]]
        headers = {"anthropic-version": "2023-06-01"} if self.base_url == CLAUDE else {}
        r = self.client.get(f"{self.base_url}/models", headers=headers)
        r.raise_for_status()
        data = r.json()
        items = data["data"] if isinstance(data, dict) else data  # some services return a bare list
        return [str(m.get("id") or m["name"]).removeprefix("models/") for m in items]

    def check_chat(self) -> None:
        """One tiny request that proves the URL, key and model name all work together."""
        send = self._ollama if self.native else self._openai
        send([{"role": "user", "content": "Reply with just: ok"}], None, None, 0)

    def ping(self) -> str:
        """Cheap connectivity check; returns a short description."""
        if self.azure:  # Azure's model list shows base models, not your deployment names
            self.check_chat()
            return f"ok (deployment {self.model} answered)"
        try:
            names = self.available_models()
        except httpx.HTTPStatusError as e:
            if e.response.status_code not in (404, 405, 501):
                raise
            self.check_chat()  # this service has no model list; a tiny chat proves the setup
            return f"ok (model {self.model} answered)"
        if self.native:
            ok = any(n == self.model or n.split(":")[0] == self.model for n in names) or self.model.endswith(
                "cloud"
            )
            return f"ollama ok, {len(names)} models; {self.model} {'installed' if ok else 'NOT installed (ollama pull ' + self.model + ')'}"
        return f"ok ({len(names)} models listed)"

    # -- OpenAI-compatible -------------------------------------------------------

    def _openai(self, messages, tools, on_token, temperature) -> Reply:
        try:
            return self._openai_request(messages, tools, on_token, temperature)
        except httpx.HTTPStatusError as e:
            rejected = e.response.status_code == 400 and "temperature" in e.response.text.lower()
            if not (self.send_temperature and rejected):
                raise
            self.send_temperature = False
            return self._openai_request(messages, tools, on_token, temperature)

    def _openai_request(self, messages, tools, on_token, temperature) -> Reply:
        body: dict = {"model": self.model, "messages": messages}
        if self.send_temperature:
            body["temperature"] = temperature
        if self.base_url == DEEPSEEK:  # thinking mode would need every earlier reasoning replayed with tools
            body["thinking"] = {"type": "disabled"}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        url = f"{self.base_url}/chat/completions"
        if not on_token:
            r = self.client.post(url, json=body)
            r.raise_for_status()
            data = r.json()
            msg = data["choices"][0]["message"]
            calls = [
                ToolCall(
                    c.get("id") or _id(),
                    c["function"]["name"],
                    _parse_args(c["function"].get("arguments")),
                    c.get("extra_content"),
                )
                for c in msg.get("tool_calls") or []
            ]
            return _fallback(Reply(msg.get("content") or "", calls, data.get("usage") or {}))
        body["stream"] = True
        content, parts, usage = [], {}, {}
        with self.client.stream("POST", url, json=body) as r:
            if r.is_error:
                r.read()
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                usage = chunk.get("usage") or usage
                for ch in chunk.get("choices", []):
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        content.append(delta["content"])
                        on_token(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        slot = parts.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                        slot["id"] = tc.get("id") or slot["id"]
                        # Gemini requires the original thought signature on the next tool turn.
                        if tc.get("extra_content"):
                            slot["extra_content"] = tc["extra_content"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["args"] += fn.get("arguments") or ""
        calls = [
            ToolCall(s["id"] or _id(), s["name"], _parse_args(s["args"]), s.get("extra_content"))
            for _, s in sorted(parts.items())
        ]
        return _fallback(Reply("".join(content), calls, usage))

    # -- Ollama native -----------------------------------------------------------

    def _ollama(self, messages, tools, on_token, temperature) -> Reply:
        root = self.base_url.removesuffix("/v1")
        body: dict = {
            "model": self.model,
            "messages": [_to_ollama(m) for m in messages],
            "stream": bool(on_token),
            "think": False,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx},
        }
        if tools:
            body["tools"] = tools
        url = f"{root}/api/chat"
        if not on_token:
            r = self.client.post(url, json=body)
            if r.status_code == 400 and "think" in r.text:
                body.pop("think")
                r = self.client.post(url, json=body)
            r.raise_for_status()
            return _from_ollama([r.json()])
        chunks = []
        for attempt in range(2):
            with self.client.stream("POST", url, json=body) as r:
                if r.status_code == 400 and attempt == 0:
                    r.read()
                    if "think" in r.text:
                        body.pop("think")
                        continue
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise ProviderError(chunk["error"])
                    text = (chunk.get("message") or {}).get("content")
                    if text:
                        on_token(text)
                    chunks.append(chunk)
            break
        return _from_ollama(chunks)


def _id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


def _to_ollama(m: dict) -> dict:
    out = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = [
            {
                "function": {
                    "name": c["function"]["name"],
                    "arguments": _parse_args(c["function"]["arguments"]),
                }
            }
            for c in m["tool_calls"]
        ]
    if m["role"] == "tool" and m.get("name"):
        out["tool_name"] = m["name"]
    return out


def _from_ollama(chunks: list[dict]) -> Reply:
    content, calls, usage = [], [], {}
    for ch in chunks:
        msg = ch.get("message") or {}
        if msg.get("content"):
            content.append(msg["content"])
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            calls.append(ToolCall(c.get("id") or _id(), fn.get("name", ""), _parse_args(fn.get("arguments"))))
        if ch.get("done"):
            usage = {
                "prompt_tokens": ch.get("prompt_eval_count", 0),
                "completion_tokens": ch.get("eval_count", 0),
                "seconds": round((ch.get("total_duration") or 0) / 1e9, 1),
            }
    return _fallback(Reply("".join(content), calls, usage))


_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _fallback(reply: Reply) -> Reply:
    """Small models sometimes write the tool call as text instead of using the API field."""
    reply.content = _THINK.sub("", reply.content).strip()
    if reply.tool_calls or not reply.content:
        return reply
    blobs = _TOOL_TAG.findall(reply.content)
    text = reply.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if not blobs and text.startswith("{") and text.endswith("}"):
        blobs = [text]
    calls = []
    for b in blobs:
        try:
            obj = json.loads(b)
        except json.JSONDecodeError:
            continue
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        args = obj.get("arguments", obj.get("parameters", {}))
        if name:
            calls.append(ToolCall(_id(), name, _parse_args(args)))
    if calls:
        reply.tool_calls, reply.content = calls, ""
    return reply
