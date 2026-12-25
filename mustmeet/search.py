"""Finding the passages of the company's documents that deal with a requirement.

Meaning search and keyword search each make a list. The lists are merged, and a
more careful model re-orders the best of them.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from mustmeet.documents import Sentence

PASSAGE_SIZE = 700  # characters
CANDIDATES = 20  # passages taken from each search before re-ranking
TOP_PASSAGES = 4  # passages given to the language model

# Pinned to one version so that the downloaded models can never change.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def words(text: str) -> list[str]:
    """Lower-case words. Codes such as E-47 or FN-204 stay in one piece."""
    return re.findall(r"\w+(?:-\w+)*", text.lower())


def bm25_ranking(query: str, texts: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Positions of the texts that share words with the query, best first.

    BM25 gives a word more weight when it is rare across the texts, and less
    when the text is long.
    """
    counts = [Counter(words(text)) for text in texts]
    lengths = [count.total() for count in counts]
    average = sum(lengths) / len(lengths) if lengths else 0
    scores = [0.0] * len(texts)
    for word in set(words(query)):
        found_in = sum(word in count for count in counts)
        if not found_in:
            continue
        rarity = math.log(1 + (len(texts) - found_in + 0.5) / (found_in + 0.5))
        for i, count in enumerate(counts):
            times = count[word]
            scores[i] += (
                rarity * times * (k1 + 1) / (times + k1 * (1 - b + b * lengths[i] / average))
            ) if times else 0
    ranking = sorted(range(len(texts)), key=lambda i: -scores[i])
    return [i for i in ranking if scores[i] > 0]


def merge_rankings(*rankings: list, k: int = 60) -> list:
    """Reciprocal rank fusion: items near the top of several lists come first.

    It only uses positions, because cosine and BM25 scores are not comparable.
    """
    scores = Counter()
    for ranking in rankings:
        for position, item in enumerate(ranking, 1):
            scores[item] += 1 / (k + position)
    return [item for item, _ in scores.most_common()]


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


@dataclass
class Passage:
    """Neighbouring sentences under one heading of one file."""

    sentences: list[Sentence]

    @property
    def text(self) -> str:
        """What is searched. The file name and heading often hold the subject."""
        first = self.sentences[0]
        name = re.sub(r"[_\W]+", " ", PurePosixPath(first.file).stem)
        return f"{name}. {first.section}. " + " ".join(item.text for item in self.sentences)


def make_passages(sentences: list[Sentence], size: int = PASSAGE_SIZE) -> list[Passage]:
    passages: list[Passage] = []
    length = 0
    for sentence in sentences:
        last = passages[-1].sentences[-1] if passages else None
        same_place = last and (last.file, last.page, last.section) == (
            sentence.file,
            sentence.page,
            sentence.section,
        )
        if same_place and length + len(sentence.text) <= size:
            passages[-1].sentences.append(sentence)
            length += len(sentence.text)
        else:
            passages.append(Passage([sentence]))
            length = len(sentence.text)
    return passages


class EvidenceIndex:
    """The company's documents, ready to be searched. Kept in memory only."""

    def __init__(self, sentences: list[Sentence], embed=None, rerank=None):
        self.passages = make_passages(sentences)
        self._embed = embed or get_embedder()
        self._rerank = rerank or get_reranker()
        self._texts = [passage.text for passage in self.passages]
        self._vectors = self._embed(self._texts) if self._texts else None

    def search(self, query: str, top: int = TOP_PASSAGES) -> list[Passage]:
        if not self.passages:
            return []
        similarity = self._vectors @ self._embed([query])[0]
        by_meaning = np.argsort(-similarity)[:CANDIDATES].tolist()
        by_words = bm25_ranking(query, self._texts)[:CANDIDATES]
        candidates = merge_rankings(by_meaning, by_words)[:CANDIDATES]
        scores = self._rerank(query, [self._texts[i] for i in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        return [self.passages[candidates[i]] for i in order[:top]]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
