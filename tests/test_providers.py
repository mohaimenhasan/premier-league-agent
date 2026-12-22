import json

import httpx
import pytest

from pl_agent.providers import (
    GEMINI,
    ChatProvider,
    ProviderError,
    Reply,
    ToolCall,
    _fallback,
    _to_ollama,
    azure_endpoint,
    image_message,
    is_ollama,
)


def provider_with(handler, base_url):
    p = ChatProvider(base_url, "m", "key")
    p.client = httpx.Client(transport=httpx.MockTransport(handler), headers=p.client.headers)
    return p


def test_model_list_can_be_a_bare_array_or_use_names():
    def handler(req):
        return httpx.Response(200, json=[{"id": "a/one"}, {"name": "models/two"}])

    assert provider_with(handler, "https://api.example.com/v1").available_models() == ["a/one", "two"]


def test_detects_ollama():
    assert is_ollama("http://localhost:11434/v1")
    assert not is_ollama("https://api.openai.com/v1")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("https://my-res.openai.azure.com/", ("https://my-res.openai.azure.com/openai/v1", "")),
        (
            "https://My-Res.services.ai.azure.com/openai/v1/",
            ("https://my-res.services.ai.azure.com/openai/v1", ""),
        ),
        (
            "https://my-res.services.ai.azure.com/api/projects/my-team",
            ("https://my-res.services.ai.azure.com/api/projects/my-team/openai/v1", ""),
        ),
        (
            "https://my-res.services.ai.azure.com/api/projects/my-team/openai/v1/responses",
            ("https://my-res.services.ai.azure.com/api/projects/my-team/openai/v1", ""),
        ),
        (
            "https://my-res.openai.azure.com/openai/deployments/fine%20tuned/chat/completions?api-version=2025-01-01",
            ("https://my-res.openai.azure.com/openai/v1", "fine tuned"),
        ),
        ("http://my-res.openai.azure.com", None),
        ("my-res", None),
        ("https://my-res.openai.azure.com.evil.example/openai/v1", None),
        ("https://my-res.openai.azure.com@evil.example/", None),
        ("https://api.openai.com/v1", None),
    ],
)
def test_azure_endpoint_accepts_what_users_copy_and_nothing_else(text, expected):
    assert azure_endpoint(text) == expected


def azure_reply(text):
    return {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
    }


def test_azure_uses_v1_path_without_temperature_and_never_ollama_protocol():
    seen = {}

    def handler(req):
        seen.update(url=str(req.url), body=json.loads(req.content), auth=req.headers["authorization"])
        return httpx.Response(200, json=azure_reply("ok"))

    p = provider_with(handler, "https://ollama-lab.openai.azure.com")
    assert p.azure and not p.native and not is_ollama(p.base_url)
    assert p.chat([{"role": "user", "content": "x"}]).content == "ok"
    assert seen["url"] == "https://ollama-lab.openai.azure.com/openai/v1/responses"
    assert seen["body"]["model"] == "m" and "temperature" not in seen["body"]
    assert "reasoning" not in seen["body"] and "reasoning_effort" not in seen["body"]
    assert seen["auth"] == "Bearer key"
    assert p.ping() == "ok (deployment m answered)"


@pytest.mark.parametrize("stream", [False, True])
def test_azure_responses_replays_reasoning_and_parallel_calls(stream):
    bodies = []
    tools = [{"type": "function", "function": {"name": "fixtures", "parameters": {"type": "object"}}}]
    output = [
        {"type": "reasoning", "id": "rs1", "summary": [], "encrypted_content": "opaque"},
        {
            "type": "function_call",
            "id": "fc1",
            "call_id": "a",
            "name": "fixtures",
            "arguments": '{"team":"ARS"}',
        },
        {
            "type": "function_call",
            "id": "fc2",
            "call_id": "b",
            "name": "fixtures",
            "arguments": '{"team":"AVL"}',
        },
    ]

    def handler(req):
        assert req.url.path == "/api/projects/team/openai/v1/responses"
        body = json.loads(req.content)
        bodies.append(body)
        assert body["store"] is False and "reasoning.encrypted_content" in body["include"]
        assert body["reasoning"] == {"effort": "high"} and "reasoning_effort" not in body
        assert body["tools"] == [{"type": "function", "strict": False, **tools[0]["function"]}]
        data = {"status": "completed", "output": output} if len(bodies) == 1 else azure_reply("done")
        if body.get("stream"):
            events = [{"type": "response.reasoning_summary_text.delta", "delta": "not chat text"}]
            if len(bodies) == 2:
                events.append({"type": "response.output_text.delta", "delta": "done"})
            events.append({"type": "response.completed", "response": data})
            return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))
        return httpx.Response(200, json=data)

    p = provider_with(handler, "https://example.services.ai.azure.com/api/projects/team")
    p.azure_reasoning_effort = "high"
    tokens = []
    callback = tokens.append if stream else None
    messages = [{"role": "user", "content": "fixtures"}]
    reply = p.chat(messages, tools, callback)
    assert [t.arguments for t in reply.tool_calls] == [{"team": "ARS"}, {"team": "AVL"}]
    messages.append(reply.message())
    for call in reply.tool_calls:
        messages.append({"role": "tool", "tool_call_id": call.id, "content": "stats"})
    assert p.chat(messages, tools, callback).content == "done"
    assert tokens == (["done"] if stream else [])
    assert bodies[1]["input"] == [
        messages[0],
        *output,
        {"type": "function_call_output", "call_id": "a", "output": "stats"},
        {"type": "function_call_output", "call_id": "b", "output": "stats"},
    ]


def test_chat_only_azure_deployment_uses_legacy_transport():
    paths = []

    def handler(req):
        paths.append(req.url.path)
        if req.url.path.endswith("/responses"):
            return httpx.Response(400, json={"error": {"code": "OperationNotSupported"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    p = provider_with(handler, "https://legacy.openai.azure.com")
    p.check_chat()
    assert p.chat([{"role": "user", "content": "hi"}]).content == "ok"
    assert paths == ["/openai/v1/responses", "/openai/v1/chat/completions", "/openai/v1/chat/completions"]


def test_incomplete_azure_stream_fails_instead_of_replaying_partial_answer():
    def handler(req):
        return httpx.Response(200, text='data: {"type":"response.output_text.delta","delta":"partial"}\n\n')

    p = provider_with(handler, "https://example.openai.azure.com")
    tokens = []
    with pytest.raises(ProviderError, match="stream ended"):
        p.chat([{"role": "user", "content": "hi"}], on_token=tokens.append)
    assert tokens == ["partial"]


def test_azure_unrelated_reasoning_error_is_not_retried():
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(400, json={"error": {"param": "reasoning_effort", "message": "Invalid effort"}})

    p = provider_with(handler, "https://example.openai.azure.com")
    with pytest.raises(ProviderError, match="Invalid effort"):
        p.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "t"}}])
    assert len(calls) == 1


def test_endpoint_that_rejects_temperature_is_retried_once_without_it():
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if "temperature" in body:
            error = {"error": {"message": "Unsupported value: 'temperature' does not support 0.2."}}
            return httpx.Response(400, json=error)
        if body.get("stream"):
            chunk = {"choices": [{"delta": {"content": "hi"}}]}
            return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    p = provider_with(handler, "https://gateway.example.com/v1")
    assert p.chat([{"role": "user", "content": "x"}], on_token=lambda t: None).content == "hi"
    assert p.chat([{"role": "user", "content": "x"}]).content == "hi"
    assert ["temperature" in b for b in bodies] == [True, False, False]


def test_deepseek_runs_with_thinking_off_and_other_hosts_are_untouched():
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    tools = [{"type": "function", "function": {"name": "t", "parameters": {}}}]
    deepseek = provider_with(handler, "https://api.deepseek.com/")
    deepseek.chat([{"role": "user", "content": "x"}], tools=tools)
    provider_with(handler, "https://gateway.example.com/v1").chat([{"role": "user", "content": "x"}])
    assert bodies[0]["thinking"] == {"type": "disabled"} and bodies[0]["tool_choice"] == "auto"
    assert "thinking" not in bodies[1]


def test_other_bad_requests_are_not_retried():
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(400, json={"error": {"message": "context too long"}})

    p = provider_with(handler, "https://gateway.example.com/v1")
    with pytest.raises(ProviderError, match="context too long"):
        p.chat([{"role": "user", "content": "x"}])
    assert len(calls) == 1


def test_openai_tool_calls_are_parsed():
    def handler(req):
        body = json.loads(req.content)
        assert body["tools"][0]["function"]["name"] == "fixtures"
        assert req.headers["authorization"] == "Bearer key"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "a",
                                    "function": {"name": "fixtures", "arguments": '{"team": "Arsenal"}'},
                                }
                            ],
                        }
                    }
                ]
            },
        )

    p = provider_with(handler, "https://api.example.com/v1")
    r = p.chat([{"role": "user", "content": "x"}], [{"type": "function", "function": {"name": "fixtures"}}])
    assert r.tool_calls[0].name == "fixtures" and r.tool_calls[0].arguments == {"team": "Arsenal"}


def test_openai_streaming_assembles_tool_call_deltas():
    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "a", "function": {"name": "fix", "arguments": '{"te'}}
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"name": "tures", "arguments": 'am": "ARS"}'}}
                        ]
                    }
                }
            ]
        },
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    p = provider_with(lambda req: httpx.Response(200, text=body), "https://api.example.com/v1")
    r = p.chat([{"role": "user", "content": "x"}], on_token=lambda t: None)
    assert r.tool_calls[0].name == "fixtures" and r.tool_calls[0].arguments == {"team": "ARS"}


def test_gemini_tool_signature_survives_both_transports():
    extra = {"google": {"thought_signature": "opaque-value"}}
    call = {
        "index": 0,
        "id": "a",
        "function": {"name": "fixtures", "arguments": "{}"},
        "extra_content": extra,
    }

    def handler(request):
        body = json.loads(request.content)
        assert "temperature" not in body
        message = {"tool_calls": [call]}
        if body.get("stream"):
            delta = {"choices": [{"delta": message}]}
            return httpx.Response(200, text=f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={"choices": [{"message": message}]})

    provider = provider_with(handler, GEMINI)
    for callback in (None, lambda text: None):
        reply = provider.chat([{"role": "user", "content": "Fixtures"}], on_token=callback)
        assert reply.message()["tool_calls"][0]["extra_content"] == extra


def test_ollama_native_sets_context_and_disables_thinking():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        assert req.url.path == "/api/chat"
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {"name": "league_table", "arguments": {}}}],
                },
                "done": True,
                "prompt_eval_count": 10,
            },
        )

    p = provider_with(handler, "http://localhost:11434/v1")
    r = p.chat(
        [{"role": "user", "content": "table"}], [{"type": "function", "function": {"name": "league_table"}}]
    )
    assert seen["think"] is False and seen["options"]["num_ctx"] == 16384
    assert r.tool_calls[0].name == "league_table"


def test_tool_messages_convert_to_ollama_format():
    m = Reply("", [ToolCall("a", "fixtures", {"team": "ARS"})]).message()
    o = _to_ollama(m)
    assert o["tool_calls"][0]["function"]["arguments"] == {"team": "ARS"}
    assert _to_ollama({"role": "tool", "name": "fixtures", "content": "{}"})["tool_name"] == "fixtures"


def test_a_picture_is_sent_in_each_apis_own_format():
    message = image_message("Who is this?", b"\x89PNG\r\n\x1a\nfake", "image/png")
    url = message["content"][1]["image_url"]["url"]
    assert url == "data:image/png;base64,iVBORw0KGgpmYWtl"
    bodies = {}

    def handler(req):
        bodies[req.url.path] = json.loads(req.content)
        if req.url.path.endswith("/responses"):
            return httpx.Response(200, json=azure_reply("ok"))
        if req.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "ok"}, "done": True})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    for base_url in (
        "https://res.openai.azure.com",
        "http://localhost:11434/v1",
        "https://api.example.com/v1",
    ):
        assert provider_with(handler, base_url).chat([message]).content == "ok"
    assert bodies["/openai/v1/responses"]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Who is this?"},
                {"type": "input_image", "image_url": url},
            ],
        }
    ]
    assert bodies["/api/chat"]["messages"] == [
        {"role": "user", "content": "Who is this?", "images": ["iVBORw0KGgpmYWtl"]}
    ]
    assert bodies["/v1/chat/completions"]["messages"] == [message]


def test_fallback_reads_tool_calls_written_as_text():
    r = _fallback(Reply('<tool_call>{"name": "live_scores", "arguments": {}}</tool_call>'))
    assert r.tool_calls[0].name == "live_scores" and r.content == ""
    r = _fallback(Reply('```json\n{"name": "fixtures", "arguments": {"team": "Spurs"}}\n```'))
    assert r.tool_calls[0].arguments == {"team": "Spurs"}
    r = _fallback(Reply("<think>hmm</think>Arsenal are top."))
    assert r.content == "Arsenal are top." and not r.tool_calls
