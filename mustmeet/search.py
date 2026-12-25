"""Finding the passages of the company's documents that deal with a requirement.

Meaning search and keyword search each make a list. The lists are merged, and a
more careful model re-orders the best of them. In the browser, where those
models are not available, WordIndex searches by words only.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

from mustmeet.documents import Sentence

PASSAGE_SIZE = 700  # characters
CANDIDATES = 20  # passages taken from each search before re-ranking
TOP_PASSAGES = 4  # passages given to the language model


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
        by_meaning = sorted(range(len(similarity)), key=lambda i: -similarity[i])[:CANDIDATES]
        by_words = bm25_ranking(query, self._texts)[:CANDIDATES]
        candidates = merge_rankings(by_meaning, by_words)[:CANDIDATES]
        scores = self._rerank(query, [self._texts[i] for i in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        return [self.passages[candidates[i]] for i in order[:top]]


_ENDINGS = re.compile(r"(ies|ing|ed|es|s|e|y)$")
_COMMON = set(
    "a an and any are as at be been by can for from has have in is it its must of on or our shall should"
    " that the their they this to was we were will with every each all not than more less least most".split()
)


def _stems(text: str) -> str:
    """The words that carry meaning, without endings: "insured" and "insures" both give "insur"."""
    kept = [word for word in words(text) if word not in _COMMON]
    return " ".join(_ENDINGS.sub("", word) if len(word) > 4 else word for word in kept)


class WordIndex:
    """Search by words only. Needs no model, so it also runs in the browser."""

    def __init__(self, sentences: list[Sentence]):
        self.sentences = sentences
        self.passages = make_passages(sentences)
        self._texts = [_stems(passage.text) for passage in self.passages]

    def search(self, query: str, top: int = TOP_PASSAGES) -> list[Passage]:
        return [self.passages[i] for i in bm25_ranking(_stems(query), self._texts)[:top]]

    def best_sentences(self, query: str, top: int = 2) -> list[Sentence]:
        """The sentences of the best passages that share the most telling words with the query."""
        sentences = [sentence for passage in self.search(query, 3) for sentence in passage.sentences]
        headers = {sentence.header for sentence in sentences}
        sentences = [sentence for sentence in sentences if sentence.text not in headers]
        texts = [_stems(f"{sentence.header} {sentence.text}") for sentence in sentences]
        return [sentences[i] for i in bm25_ranking(_stems(query), texts)[:top]]


@lru_cache(maxsize=1)
def get_embedder():
    from mustmeet.models import Embedder  # loaded only when needed: it is large

    return Embedder()


@lru_cache(maxsize=1)
def get_reranker():
    from mustmeet.models import Reranker

    return Reranker()
