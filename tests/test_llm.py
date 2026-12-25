import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm import LLMError, OllamaModel, get_llm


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


def test_model_defaults_to_gemma_and_can_be_changed(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert get_llm().model == "gemma:2b"
    monkeypatch.setenv("OLLAMA_MODEL", "other")
    assert get_llm().model == "other"
