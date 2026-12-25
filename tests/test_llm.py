import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from mustmeet import llm
from mustmeet.llm import GoogleModel, LLMError, OllamaModel, get_llm, http_post, read_json


@pytest.fixture
def ollama_server():
    """A tiny HTTP server that answers like Ollama's /api/chat."""

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if body["model"] == "missing":
                status, reply = 404, {"error": "model not found"}
            else:
                status, reply = 200, {"message": {"role": "assistant", "content": "Hi"}, "done": True}
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode() + b"\n")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()
    server.server_close()


def test_ollama_gets_the_prompt_and_the_shape_of_the_answer(ollama_server):
    url, requests = ollama_server
    assert OllamaModel("gemma4:e4b", url).generate("Hello", {"type": "object"}) == "Hi"
    assert requests[0]["messages"] == [{"role": "user", "content": "Hello"}]
    assert requests[0]["format"] == {"type": "object"}
    assert requests[0]["options"]["temperature"] == 0


def test_missing_model_says_how_to_install_it(ollama_server):
    with pytest.raises(LLMError, match="ollama pull missing"):
        OllamaModel("missing", ollama_server[0]).generate("Hello")


def test_ollama_not_running_gives_a_clear_error():
    with pytest.raises(LLMError, match="Could not reach Ollama"):
        OllamaModel("gemma4:e4b", "http://127.0.0.1:1").generate("Hello")


def google(handler):
    return GoogleModel("gemma-test", "secret-key", http_post(5, httpx.MockTransport(handler)))


def test_google_model_sends_the_prompt_and_drops_thoughts():
    def handler(request):
        assert request.url.path.endswith("/gemma-test:generateContent")
        assert request.headers["x-goog-api-key"] == "secret-key"
        assert "secret-key" not in str(request.url)
        assert json.loads(request.content)["contents"][0]["parts"][0]["text"] == "Hello"
        parts = [{"text": "thinking...", "thought": True}, {"text": "Hi"}]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]})

    assert google(handler).generate("Hello") == "Hi"


def test_google_model_without_an_answer_gives_empty_text():
    assert google(lambda request: httpx.Response(200, json={})).generate("Hello") == ""


@pytest.mark.parametrize("status, message", [(429, "busy"), (400, "check the key"), (500, "code 500")])
def test_google_errors_are_clear_and_do_not_show_the_key(status, message, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    with pytest.raises(LLMError, match=message) as error:
        google(lambda request: httpx.Response(status, text="secret-key")).generate("Hello")
    assert "secret-key" not in str(error.value)


def test_google_is_only_used_when_chosen(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert get_llm().is_local
    monkeypatch.setenv("LLM_PROVIDER", "google")
    assert not get_llm().is_local
    monkeypatch.delenv("GOOGLE_API_KEY")
    with pytest.raises(LLMError, match="GOOGLE_API_KEY"):
        get_llm()


def test_model_defaults_to_gemma_and_can_be_changed(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert get_llm().model == "gemma4:e4b"
    monkeypatch.setenv("OLLAMA_MODEL", "other")
    assert get_llm().model == "other"


def test_google_waits_when_the_free_plan_is_busy(monkeypatch):
    waits, replies = [], [429, 503, 200]
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    body = {"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]}
    assert google(lambda request: httpx.Response(replies.pop(0), json=body)).generate("Hello") == "Hi"
    assert waits == [10, 20]


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('Sure! {"a": {"b": 2}} Hope this helps.', {"a": {"b": 2}}),
        ('{"a": 1', None),
        ("no", None),
        ("", None),
    ],
)
def test_read_json(reply, expected):
    assert read_json(reply) == expected
