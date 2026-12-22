"""Chat model providers.

Messages and tool calls use the OpenAI chat format internally.

* Azure OpenAI uses Responses so reasoning models can call functions.
* OpenAI-compatible ``/chat/completions`` (OpenAI, OpenRouter, Groq, LM Studio,
  vLLM, llama.cpp server, Ollama's /v1 endpoint...).
* Ollama's native ``/api/chat``, used automatically when the base URL points at
  Ollama. It lets us set the context window (``num_ctx``; Ollama's default is
  small) and switch off "thinking", which is very slow on CPU-only machines.

A user message may hold a picture (see ``image_message``); each API gets it in its own format.
"""

from __future__ import annotations

import base64
import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

import httpx

from pl_agent.azure_auth import CLI_PREFIX, AzureCliAuth, AzureLoginError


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
    response_items: list[dict] = field(default_factory=list, repr=False)

    def message(self) -> dict:
        m: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            m["tool_calls"] = [t.to_message() for t in self.tool_calls]
            if self.response_items:
                m["_response_items"] = self.response_items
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

    Accepts a resource or project endpoint, a v1 URL or the target URI from a deployment page.
    Only https URLs on Azure OpenAI hosts are accepted.
    """
    parts = urlsplit(text.strip())
    host = host_of(text)
    if parts.scheme != "https" or parts.username is not None or not host.endswith(AZURE_SUFFIXES):
        return None
    deployment = ""
    found = re.search(r"/openai/deployments/([^/?#]+)", parts.path)
    if found:
        deployment = unquote(found.group(1))
    project = re.match(r"^/api/projects/[A-Za-z0-9_-]+(?=/|$)", parts.path)
    if parts.path.startswith("/api/projects") and not project:
        raise ValueError("Paste the full Foundry project URL, including the project name.")
    prefix = project.group() if project else ""
    return f"https://{host}{prefix}/openai/v1", deployment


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
        azure_reasoning_effort: str = "",
    ):
        self.azure = is_azure(base_url)
        self.base_url = canonical_url(base_url)
        self.model = model
        self.api_key = api_key
        self.num_ctx = num_ctx
        self.native = is_ollama(self.base_url) if native_ollama is None else native_ollama
        # Some hosted models only accept their default temperature.
        self.send_temperature = not self.azure and self.base_url not in (OPENAI, CLAUDE, GEMINI)
        self._use_responses = self.azure
        self.azure_reasoning_effort = "" if azure_reasoning_effort == "auto" else azure_reasoning_effort
        headers = {"Content-Type": "application/json"}
        self.microsoft = api_key.startswith(CLI_PREFIX)
        auth = AzureCliAuth(api_key) if self.microsoft else None
        if api_key and not self.native and not self.microsoft:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0), headers=headers, auth=auth)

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
        except AzureLoginError as e:
            raise ProviderError(str(e)) from None
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if self.microsoft and status in (401, 403):
                raise ProviderError(
                    "Microsoft access denied. Check your Azure OpenAI permissions and run 'pl-agent login azure'."
                ) from None
            if status in (401, 403):
                raise ProviderError("Access denied. Run 'pl-agent login' to check your API key.") from None
            if status == 429:
                raise ProviderError(
                    "Usage limit reached. Check your provider's billing or try later."
                ) from None
            body = e.response.text if e.response.is_stream_consumed else ""
            credential = e.request.headers.get("Authorization", "").removeprefix("Bearer ") or self.api_key
            if credential:
                body = body.replace(credential, "[redacted]")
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
        tools = None
        if self.azure:
            # Azure may accept plain chat but reject the tool definitions sent on every turn.
            from pl_agent.tools import REGISTRY

            tools = [REGISTRY["gameweek_info"].schema()]
        send([{"role": "user", "content": "Reply with just: ok"}], tools, None, 0)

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
        if self._use_responses:
            try:
                return self._responses(messages, tools, on_token)
            except json.JSONDecodeError:
                raise ProviderError("Could not read the Azure response. Check the endpoint.") from None
            except httpx.HTTPStatusError as e:
                # Some older deployments only serve Chat Completions. Never replay
                # an in-progress Responses tool loop on a different protocol.
                if (
                    self.azure_reasoning_effort
                    or any("_response_items" in m for m in messages)
                    or not _responses_unsupported(e.response)
                ):
                    raise
                self._use_responses = False
        try:
            return self._openai_request(messages, tools, on_token, temperature)
        except httpx.HTTPStatusError as e:
            rejected = e.response.status_code == 400 and "temperature" in e.response.text.lower()
            if not (self.send_temperature and rejected):
                raise
            self.send_temperature = False
            return self._openai_request(messages, tools, on_token, temperature)

    def _responses(self, messages, tools, on_token) -> Reply:
        body = {
            "model": self.model,
            "input": _responses_input(messages),
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if self.azure_reasoning_effort:
            if self.azure_reasoning_effort not in ("minimal", "low", "medium", "high", "xhigh"):
                raise ProviderError(
                    "Choose an Azure reasoning effort supported by your deployment, e.g. medium."
                )
            body["reasoning"] = {"effort": self.azure_reasoning_effort}
        if tools:
            body["tools"] = [{"type": "function", "strict": False, **t["function"]} for t in tools]
        url = f"{self.base_url}/responses"
        if not on_token:
            r = self.client.post(url, json=body)
            r.raise_for_status()
            return _from_response(r.json())

        body["stream"] = True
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
                event = json.loads(payload)
                kind = event.get("type")
                if kind in ("response.output_text.delta", "response.refusal.delta"):
                    on_token(event["delta"])
                elif kind == "response.completed":
                    # The final event contains ordered reasoning, complete calls and usage.
                    return _from_response(event["response"])
                elif kind in ("response.failed", "response.incomplete", "error"):
                    raise ProviderError(
                        "Azure couldn't complete this response. Try again or check the deployment."
                    )
        raise ProviderError("The Azure response stream ended before the answer was complete.")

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


def _responses_unsupported(response: httpx.Response) -> bool:
    if response.status_code in (405, 501):
        return True
    if response.status_code not in (400, 404):
        return False
    detail = response.text.lower()
    return (
        "operationnotsupported" in detail
        or "model not supported" in detail
        or ("responses" in detail and ("not supported" in detail or "does not support" in detail))
    )


def _responses_input(messages: list[dict]) -> list[dict]:
    items = []
    for m in messages:
        if "_response_items" in m:
            # Replay encrypted reasoning and function calls together, in their original order.
            items.extend(m["_response_items"])
        elif m["role"] == "tool":
            items.append(
                {"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]}
            )
        elif isinstance(m["content"], list):
            items.append({"role": m["role"], "content": [_responses_part(p) for p in m["content"]]})
        else:
            items.append({"role": m["role"], "content": m["content"]})
    return items


def _responses_part(part: dict) -> dict:
    if part.get("type") == "image_url":
        return {"type": "input_image", "image_url": part["image_url"]["url"]}
    return {"type": "input_text", "text": part.get("text", "")}


def image_message(text: str, image: bytes, mime: str) -> dict:
    """A user message with one picture, in the OpenAI chat format every provider here accepts."""
    url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    return {
        "role": "user",
        "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}],
    }


def _from_response(data: dict) -> Reply:
    if data.get("status", "completed") != "completed" or not isinstance(data.get("output"), list):
        raise ProviderError("Azure didn't return a complete response. Check the deployment and try again.")
    text, calls = [], []
    for item in data["output"]:
        if item["type"] == "function_call":
            calls.append(ToolCall(item["call_id"], item["name"], _parse_args(item["arguments"])))
        elif item["type"] == "message":
            for part in item["content"]:
                if part["type"] == "output_text":
                    text.append(part["text"])
                elif part["type"] == "refusal":
                    text.append(part["refusal"])
    return Reply("".join(text), calls, data.get("usage") or {}, data["output"] if calls else [])


def _id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


def _to_ollama(m: dict) -> dict:
    content = m.get("content") or ""
    out = {"role": m["role"], "content": content}
    if isinstance(content, list):
        out["content"] = "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
        out["images"] = [
            p["image_url"]["url"].partition("base64,")[2] for p in content if p.get("type") == "image_url"
        ]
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
