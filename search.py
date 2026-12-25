"""Keyword search, merging of result lists, and re-ranking."""

import math
import re
from collections import Counter

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

# Pinned to one version so that the downloaded model can never change.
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


class Reranker:
    """A cross-encoder: reads the question and a text together and scores the match.

    More accurate than comparing two separate embeddings, but slower, so it is
    only used on a short list of candidates.
    """

    def __init__(self):
        def download(name):
            return hf_hub_download(RERANK_MODEL, name, revision=RERANK_REVISION)

        self._tokenizer = Tokenizer.from_file(download("tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=512, strategy="only_second")
        self._tokenizer.enable_padding()
        self._session = onnxruntime.InferenceSession(
            download("onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )

    def scores(self, query: str, texts: list[str]) -> list[float]:
        """One score per text; above 0 usually means the text is relevant."""
        encoded = self._tokenizer.encode_batch([(query, text) for text in texts])
        inputs = {
            "input_ids": [item.ids for item in encoded],
            "attention_mask": [item.attention_mask for item in encoded],
            "token_type_ids": [item.type_ids for item in encoded],
        }
        arrays = {name: np.array(value, dtype=np.int64) for name, value in inputs.items()}
        return self._session.run(None, arrays)[0][:, 0].tolist()
