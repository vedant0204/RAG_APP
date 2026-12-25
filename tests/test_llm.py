import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from llm import GoogleModel, LLMError, OllamaModel, get_llm


@pytest.fixture
def ollama_server():
    """A tiny HTTP server that answers like Ollama's /api/generate."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["model"] == "missing":
                status, reply = 404, {"error": "model not found"}
            else:
                status, reply = 200, {"model": body["model"], "response": "Hi", "done": True}
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode() + b"\n")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_generate_returns_text(ollama_server):
    assert OllamaModel("gemma:2b", ollama_server).generate("Hello") == "Hi"


def test_missing_model_says_how_to_install_it(ollama_server):
    with pytest.raises(LLMError, match="ollama pull missing"):
        OllamaModel("missing", ollama_server).generate("Hello")


def test_ollama_not_running_gives_a_clear_error():
    with pytest.raises(LLMError, match="Could not reach Ollama"):
        OllamaModel("gemma:2b", "http://127.0.0.1:1").generate("Hello")


def google(handler):
    return GoogleModel("gemma-test", "secret-key", httpx.MockTransport(handler))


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


@pytest.mark.parametrize("status, message", [(429, "busy"), (400, "code 400")])
def test_google_errors_are_clear_and_do_not_show_the_key(status, message):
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
    assert get_llm().model == "gemma:2b"
    monkeypatch.setenv("OLLAMA_MODEL", "other")
    assert get_llm().model == "other"
