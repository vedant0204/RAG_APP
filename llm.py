"""The language model, behind a small interface.

The rest of the app only needs an object with `generate(prompt) -> str`, so
tests can pass in a fake and other providers can be added here later.
"""

import os
from typing import Protocol

import httpx
from langchain_ollama import OllamaLLM
from ollama import ResponseError

DEFAULT_OLLAMA_MODEL = "gemma:2b"


class LLMError(Exception):
    """The model could not answer. The message is safe to show to the user."""


class LanguageModel(Protocol):
    def generate(self, prompt: str) -> str: ...


class OllamaModel:
    """A model running locally through Ollama."""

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


def get_llm() -> LanguageModel:
    return OllamaModel(
        model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        base_url=os.getenv("OLLAMA_BASE_URL"),
    )
