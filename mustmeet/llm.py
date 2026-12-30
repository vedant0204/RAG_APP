"""The language model, behind a small interface.

The rest of the app only needs an object with `model`, `is_local` and
`generate(prompt, schema)`, so tests can pass in a fake and the app can switch
between a model on this computer and one hosted by Google.
"""

import json
import os
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

DEFAULT_OLLAMA_MODEL = "gemma4:e4b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_GOOGLE_MODEL = "gemma-4-26b-a4b-it"
BUSY_WAITS = [10, 20, 40]  # seconds; the free plan allows a limited number of calls a minute
GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMError(Exception):
    """The model could not answer. The message is safe to show to the user."""


class LanguageModel(Protocol):
    model: str
    is_local: bool  # False if text from the documents leaves this computer

    def generate(self, prompt: str, schema: dict | None = None) -> str: ...


# Sends JSON to an address and returns the status code and the JSON in the reply.
# It raises ConnectionError if there is no reply. The browser version has its own.
Post = Callable[[str, dict, dict], tuple[int, dict]]


def http_post(timeout: float, transport=None) -> Post:
    import httpx  # not available in the browser

    client = httpx.Client(timeout=httpx.Timeout(timeout, connect=5), transport=transport)

    def post(url: str, body: dict, headers: dict) -> tuple[int, dict]:
        try:
            response = client.post(url, json=body, headers=headers)
        except httpx.TransportError as error:
            raise ConnectionError(str(error)) from error
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, {}

    return post


def read_json(reply: str) -> Any:
    """The JSON in a reply, also when the model wrapped it in other text. None if there is none."""
    reply = re.sub(r"```(?:json)?", "", reply)
    start = reply.find("{")
    if start < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(reply[start:])[0]
    except json.JSONDecodeError:
        return None


class OllamaModel:
    """A model running on this computer through Ollama."""

    is_local = True

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str | None = None,
        post: Post | None = None,
    ):
        self.model = model
        self._url = f"{(base_url or DEFAULT_OLLAMA_URL).rstrip('/')}/api/chat"
        # Without a graphics card one answer can take minutes.
        self._post = post or http_post(timeout=900)

    def generate(self, prompt: str, schema: dict | None = None) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            # Temperature 0 keeps results as repeatable as possible.
            "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 1200},
        }
        if schema:
            body["format"] = schema  # Ollama only lets the model write JSON of this shape
        try:
            status, reply = self._post(self._url, body, {})
        except ConnectionError as error:
            raise LLMError("Could not reach Ollama. Check that it is installed and running.") from error
        if status == 404:
            raise LLMError(f"The model '{self.model}' is not installed. Run: ollama pull {self.model}")
        if status >= 400:
            raise LLMError(f"Ollama returned an error (code {status}).")
        return reply["message"]["content"]


class GoogleModel:
    """A Gemma model hosted by Google on its free plan, for the online demo."""

    is_local = False

    def __init__(self, model: str, api_key: str, post: Post | None = None):
        self.model = model
        # The key goes in a header, never in the URL, so it cannot end up in logs.
        self._headers = {"x-goog-api-key": api_key}
        self._post = post or http_post(timeout=60)

    def generate(self, prompt: str, schema: dict | None = None) -> str:
        # The shape is already described in the prompt, so `schema` is not sent.
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "thinkingConfig": {"thinkingLevel": "minimal"},
            },
        }
        for wait in [*BUSY_WAITS, None]:
            try:
                status, reply = self._post(f"{GOOGLE_URL}/{self.model}:generateContent", body, self._headers)
            except ConnectionError as error:
                raise LLMError("Could not reach the online model. Please try again.") from error
            if status not in (429, 503) or wait is None:
                break
            time.sleep(wait)
        if status in (429, 503):
            raise LLMError("The free online model is busy right now. Please try again in a few minutes.")
        if status in (400, 401, 403):
            raise LLMError("Google did not accept the request. Please check the key.")
        if status >= 400:
            raise LLMError(f"The online model returned an error (code {status}).")

        candidates = reply.get("candidates") or [{}]
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts if not part.get("thought"))


def get_llm() -> LanguageModel:
    """Use Ollama, unless LLM_PROVIDER=google is set on purpose.

    Having a Google key on the machine is not enough: that would send
    documents to Google without the user asking for it.
    """
    if os.getenv("LLM_PROVIDER", "ollama").lower() == "google":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise LLMError("The online model is not set up: GOOGLE_API_KEY is missing.")
        return GoogleModel(os.getenv("GOOGLE_MODEL", DEFAULT_GOOGLE_MODEL), api_key)
    return OllamaModel(
        model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        base_url=os.getenv("OLLAMA_BASE_URL"),
    )
