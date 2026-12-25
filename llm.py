"""The language model, behind a small interface.

The rest of the app only needs an object with `model` and `generate(prompt)`,
so tests can pass in a fake and the app can switch between providers.
"""

import os
from typing import Protocol

import httpx
from langchain_ollama import OllamaLLM
from ollama import ResponseError

DEFAULT_OLLAMA_MODEL = "gemma:2b"
DEFAULT_GOOGLE_MODEL = "gemma-4-26b-a4b-it"
GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMError(Exception):
    """The model could not answer. The message is safe to show to the user."""


class LanguageModel(Protocol):
    model: str
    is_local: bool  # False if text from the documents leaves this computer

    def generate(self, prompt: str) -> str: ...


class OllamaModel:
    """A model running locally through Ollama."""

    is_local = True

    def __init__(self, model: str, base_url: str | None = None):
        self.model = model
        # Temperature 0 keeps answers as repeatable as possible.
        self._llm = OllamaLLM(model=model, base_url=base_url, temperature=0)

    def generate(self, prompt: str) -> str:
        try:
            return self._llm.invoke(prompt)
        except ResponseError as error:
            if error.status_code == 404:
                raise LLMError(
                    f"The model '{self.model}' is not installed. "
                    f"Run: ollama pull {self.model}"
                ) from error
            raise LLMError(f"Ollama returned an error: {error.error}") from error
        except (ConnectionError, httpx.TransportError) as error:
            raise LLMError(
                "Could not reach Ollama. Check that it is installed and running."
            ) from error


class GoogleModel:
    """A Gemma model hosted by Google, for the online demo."""

    is_local = False

    def __init__(self, model: str, api_key: str, transport: httpx.BaseTransport | None = None):
        self.model = model
        # The key goes in a header, never in the URL, so it cannot end up in logs.
        self._client = httpx.Client(
            headers={"x-goog-api-key": api_key}, timeout=60, transport=transport
        )

    def generate(self, prompt: str) -> str:
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "thinkingConfig": {"thinkingLevel": "minimal"},
            },
        }
        try:
            response = self._client.post(f"{GOOGLE_URL}/{self.model}:generateContent", json=body)
        except httpx.TransportError as error:
            raise LLMError("Could not reach the online model. Please try again.") from error
        if response.status_code == 429:
            raise LLMError("The free online model is busy right now. Please try again in a minute.")
        if response.is_error:
            raise LLMError(f"The online model returned an error (code {response.status_code}).")

        candidates = response.json().get("candidates") or [{}]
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
