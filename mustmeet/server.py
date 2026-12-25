"""The app on your own computer: the website plus the full engine.

    python -m mustmeet

Listens on this computer only. The page sends the files here, and the progress
comes back as one JSON object per line.
"""

import argparse
import base64
import binascii
import json
import sys
import tempfile
import urllib.request
from datetime import date
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mustmeet import llm
from mustmeet.documents import DocumentError
from mustmeet.review import Review, run_quick, run_review
from mustmeet.website import build

MAX_REQUEST = 80_000_000  # bytes, for all files together


def message(review: Review, text: str, done: int, total: int) -> dict:
    return {"message": text, "done": done, "total": total, "review": review.to_dict()}


def installed_models() -> list[str]:
    """Models that Ollama has on this computer. Empty if Ollama is not running."""
    try:
        with urllib.request.urlopen(f"{llm.DEFAULT_OLLAMA_URL}/api/tags", timeout=2) as response:
            return [model["name"] for model in json.load(response)["models"]]
    except (OSError, ValueError, KeyError):
        return []


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".wasm": "application/wasm",
        ".woff2": "font/woff2",
    }

    def _allowed(self) -> bool:
        """Only this computer's own pages may use the server, not other websites."""
        names = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in names and (origin is None or origin.removeprefix("http://") in names):
            return True
        self.send_error(403)
        return False

    def do_GET(self) -> None:
        if not self._allowed():
            return
        if self.path != "/api/status":
            return super().do_GET()
        model = llm.get_llm()
        ready = not model.is_local or any(
            name == model.model or name == f"{model.model}:latest" for name in installed_models()
        )
        self._start("application/json")
        self._line({"model": model.model, "local": model.is_local, "ready": ready})

    def do_POST(self) -> None:
        if not self._allowed():
            return
        size = int(self.headers.get("Content-Length") or 0)
        if self.path != "/api/check" or not 0 < size <= MAX_REQUEST:
            return self.send_error(413 if size > MAX_REQUEST else 404)
        try:
            request = json.loads(self.rfile.read(size))
            files = [(file["name"], base64.b64decode(file["data"])) for file in request["files"]]
            tender, *company = files
            given = request.get("given") or {}
            if given.get("deadline"):
                date.fromisoformat(given["deadline"])
        except (ValueError, KeyError, TypeError, AttributeError, binascii.Error):
            return self.send_error(400)
        self._start("application/x-ndjson")
        try:
            if request.get("engine") == "quick":
                self._line(message(run_quick(tender, company, given), "Done", 1, 1))
            else:
                for step in run_review(tender, company, llm.get_llm(), given=given):
                    self._line(message(step.review, step.message, step.done, step.total))
        except (DocumentError, llm.LLMError) as error:
            self._line({"error": str(error)})
        except ConnectionError:
            pass  # the page was closed or the check was stopped
        except Exception as error:  # for example a failed download of the search models
            print(f"The check failed: {error!r}", file=sys.stderr)
            self._line({"error": "Something went wrong during the check. Please try again."})

    def _start(self, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _line(self, value: dict) -> None:
        self.wfile.write(json.dumps(value).encode() + b"\n")
        self.wfile.flush()

    def log_message(self, *args) -> None:
        pass


def make_server(folder: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=folder))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m mustmeet", description="Start MustMeet on this computer")
    parser.add_argument("--port", type=int, default=8420)
    port = parser.parse_args().port
    with tempfile.TemporaryDirectory() as folder:
        build(Path(folder), browser_engine=False)
        with make_server(folder, port) as server:
            print(f"MustMeet is running. Open http://localhost:{port} in your browser. Stop it with Ctrl+C.")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
