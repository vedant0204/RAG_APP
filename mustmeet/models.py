"""The two small search models. They run on the processor with ONNX and need no GPU."""

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

# Pinned to one version so that the downloaded models can never change.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def _load(model: str, revision: str) -> tuple[Tokenizer, onnxruntime.InferenceSession]:
    def download(name):
        return hf_hub_download(model, name, revision=revision)

    session = onnxruntime.InferenceSession(
        download("onnx/model.onnx"), providers=["CPUExecutionProvider"]
    )
    return Tokenizer.from_file(download("tokenizer.json")), session


def _inputs(encoded: list) -> dict[str, np.ndarray]:
    inputs = {
        "input_ids": [item.ids for item in encoded],
        "attention_mask": [item.attention_mask for item in encoded],
        "token_type_ids": [item.type_ids for item in encoded],
    }
    return {name: np.array(value, dtype=np.int64) for name, value in inputs.items()}


class Embedder:
    """Turns a text into numbers so that texts with a similar meaning are close together."""

    def __init__(self):
        self._tokenizer, self._session = _load(EMBED_MODEL, EMBED_REVISION)
        self._tokenizer.enable_truncation(max_length=256)
        self._tokenizer.enable_padding()

    def __call__(self, texts: list[str]) -> np.ndarray:
        """One row of length 1 per text, so that a dot product gives the similarity."""
        rows = []
        for start in range(0, len(texts), 32):
            inputs = _inputs(self._tokenizer.encode_batch(texts[start : start + 32]))
            tokens = self._session.run(None, inputs)[0]
            mask = inputs["attention_mask"][:, :, None]
            rows.append((tokens * mask).sum(axis=1) / mask.sum(axis=1))
        vectors = np.concatenate(rows)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class Reranker:
    """A cross-encoder: reads the requirement and a passage together and scores the match.

    More accurate than comparing two separate embeddings, but slower, so it is
    only used on a short list of candidates.
    """

    def __init__(self):
        self._tokenizer, self._session = _load(RERANK_MODEL, RERANK_REVISION)
        self._tokenizer.enable_truncation(max_length=512, strategy="only_second")
        self._tokenizer.enable_padding()

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        """One score per text; above 0 usually means the text is relevant."""
        encoded = self._tokenizer.encode_batch([(query, text) for text in texts])
        return self._session.run(None, _inputs(encoded))[0][:, 0].tolist()
