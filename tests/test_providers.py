import json

import httpx

from pl_agent.providers import GEMINI, ChatProvider, Reply, ToolCall, _fallback, _to_ollama, is_ollama


def provider_with(handler, base_url):
    p = ChatProvider(base_url, "m", "key")
    p.client = httpx.Client(transport=httpx.MockTransport(handler), headers=p.client.headers)
    return p


def test_detects_ollama():
    assert is_ollama("http://localhost:11434/v1")
    assert not is_ollama("https://api.openai.com/v1")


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


def test_fallback_reads_tool_calls_written_as_text():
    r = _fallback(Reply('<tool_call>{"name": "live_scores", "arguments": {}}</tool_call>'))
    assert r.tool_calls[0].name == "live_scores" and r.content == ""
    r = _fallback(Reply('```json\n{"name": "fixtures", "arguments": {"team": "Spurs"}}\n```'))
    assert r.tool_calls[0].arguments == {"team": "Spurs"}
    r = _fallback(Reply("<think>hmm</think>Arsenal are top."))
    assert r.content == "Arsenal are top." and not r.tool_calls
