"""Document loading, storage, retrieval and question answering."""

import hashlib
import io
import re
import threading
import uuid
import weakref
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import PurePosixPath

import chromadb
import docx
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from docx.table import Table
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from llm import LanguageModel
from search import Reranker, bm25_ranking, merge_rankings

SUPPORTED_TYPES = ["pdf", "txt", "md", "docx"]
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
MAX_CHUNKS = 1500  # per user, about 900,000 characters; limits memory and waiting time
TOP_K = 4  # chunks given to the model
CANDIDATES = 20  # chunks taken from each search before re-ranking
MIN_SIMILARITY = 0.2  # cosine similarity, for the "vector" mode
MIN_RERANK_SCORE = -3.5  # chosen on eval/tuning_questions.json

SUMMARY_CHUNKS = 6  # a summary reads the start of the document

# "rerank" is what the app uses. The others are kept to measure each step.
SEARCH_MODES = ["vector", "hybrid", "rerank"]

NO_DOCUMENTS = "Please upload a document first, then ask a question about it."
NOT_FOUND = (
    "I'm sorry, I couldn't find an answer in the uploaded documents. "
    "Try rephrasing your question or uploading a more detailed document."
)

# Chosen on eval/tuning_questions.json. A stricter prompt made gemma:2b say that
# the answer was missing when it was there.
PROMPT = """Read the text and answer the question in one short sentence.

{context}

Question: {question}
Answer:"""

SUMMARY_PROMPT = """Summarise the text below in three to five short sentences. Use only this text.

{context}

Summary:"""


class DocumentError(Exception):
    """A file could not be used. The message is safe to show to the user."""


# --- Small talk ---------------------------------------------------------

_SMALL_TALK = [
    (
        ["hi", "hello", "hey", "hi there", "hello there", "hey there"],
        "Hello. How may I assist you today?",
    ),
    (["how are you"], "I'm functioning smoothly. How can I help you today?"),
    (
        ["thanks", "thank you", "thanks a lot", "thank you very much", "many thanks"],
        "You're most welcome!",
    ),
    (["tell me a joke"], "Why do programmers hate nature? Too many bugs!"),
    (["do you sleep"], "I never sleep. I'm always on call for your questions!"),
    (["great job", "good job", "well done"], "Thank you! I strive to be helpful."),
    (
        ["are you real", "are you human", "are you a human"],
        "I'm not human, just an AI assistant that helps you understand documents.",
    ),
    (
        ["who are you", "what is your name", "whats your name"],
        "I'm a document assistant built to answer questions based on uploaded files.",
    ),
    (
        ["help", "help me", "what can you do"],
        "You may upload a document, and then ask any question related to its content.",
    ),
    (["bye", "goodbye", "bye bye"], "Goodbye. Feel free to return anytime."),
    (
        ["what is your purpose"],
        "My purpose is to assist you with questions about your documents. "
        "Just upload a file and ask away!",
    ),
]
SMALL_TALK = {phrase: reply for phrases, reply in _SMALL_TALK for phrase in phrases}


def _plain(message: str) -> str:
    """Lower case, without punctuation or extra spaces."""
    text = re.sub(r"['’]", "", message.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def small_talk_reply(message: str) -> str | None:
    """Return a canned reply only if the whole message is small talk."""
    return SMALL_TALK.get(_plain(message))


_THING = r"(it|this|(this|the|my) (document|file|pdf|text))"
_SUMMARY_REQUEST = re.compile(
    r"(please |can you |could you )*"
    rf"(summari[sz]e {_THING}"
    rf"|(give me |write )?(a |an |the )?(short |brief |quick )?(summary|overview)( of {_THING})?"
    rf"|(what is|whats) {_THING} about)( please)?"
)


def is_summary_request(message: str) -> bool:
    """True if the whole message asks for a summary, which search cannot answer."""
    return _SUMMARY_REQUEST.fullmatch(_plain(message)) is not None


# --- Loading files ------------------------------------------------------


def safe_file_name(name: str) -> str:
    """Drop folders and control characters from an uploaded file's name."""
    name = PurePosixPath(name.replace("\\", "/")).name
    name = "".join(char for char in name if char.isprintable()).strip()
    return name or "document"


def _decode(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


def _docx_text(content: bytes) -> str:
    parts = []
    for block in docx.Document(io.BytesIO(content)).iter_inner_content():
        if isinstance(block, Table):
            parts += [" | ".join(cell.text for cell in row.cells) for row in block.rows]
        else:
            parts.append(block.text)
    return "\n".join(parts)


def load_document(name: str, content: bytes) -> list[Document]:
    """Read a file's text. PDFs give one Document per page, numbered from 1."""
    name = safe_file_name(name)
    extension = PurePosixPath(name).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_TYPES:
        raise DocumentError(f"{name}: this file type is not supported.")

    try:
        if extension == "pdf":
            docs = [
                Document(page.extract_text(), metadata={"source": name, "page": number})
                for number, page in enumerate(PdfReader(io.BytesIO(content)).pages, 1)
            ]
        else:
            text = _docx_text(content) if extension == "docx" else _decode(content)
            docs = [Document(text, metadata={"source": name})]
    except Exception as error:  # the parsers raise many types for damaged files
        raise DocumentError(
            f"{name}: the file could not be read. It may be damaged or password-protected."
        ) from error

    docs = [doc for doc in docs if doc.page_content.strip()]
    if not docs:
        raise DocumentError(f"{name}: no text found. Scanned images are not supported.")
    return docs


# --- Embedding and storage ----------------------------------------------


class MiniLMEmbeddings(Embeddings):
    """all-MiniLM-L6-v2, using the ONNX copy that Chroma provides.

    This avoids installing PyTorch. The model is downloaded on first use.
    """

    def __init__(self):
        self._embed = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        self._embed(["warm up"])  # download and load now, while under the lock

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


_lock = threading.Lock()
_load_embeddings = lru_cache(maxsize=1)(MiniLMEmbeddings)
_load_reranker = lru_cache(maxsize=1)(Reranker)


@lru_cache(maxsize=1)
def _load_client():
    return chromadb.EphemeralClient(chromadb.Settings(anonymized_telemetry=False))


def get_embeddings() -> Embeddings:
    with _lock:
        return _load_embeddings()


def get_reranker() -> Reranker:
    with _lock:
        return _load_reranker()


def get_client():
    with _lock:
        return _load_client()


def with_file_name(chunk: Document) -> str:
    """The chunk's text with its file name in front.

    A page of a manual rarely repeats which product it is about, so without
    this, similar pages from two manuals cannot be told apart.
    """
    title = re.sub(r"[_\W]+", " ", PurePosixPath(chunk.metadata["source"]).stem).strip()
    return f"{title}\n{chunk.page_content}"


class DocumentStore:
    """One user's documents, kept in memory in their own Chroma collection."""

    def __init__(self):
        client = get_client()
        name = f"session-{uuid.uuid4().hex}"
        self._db = Chroma(
            client=client,
            collection_name=name,
            embedding_function=get_embeddings(),
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        self._reranker = get_reranker()
        self._chunks: list[Document] = []
        self._files: dict[str, str] = {}  # content hash -> file name
        # Free the memory once the user's session is gone.
        weakref.finalize(self, client.delete_collection, name)

    @property
    def file_names(self) -> list[str]:
        return list(self._files.values())

    def count(self) -> int:
        return len(self._chunks)

    def add_file(self, name: str, content: bytes) -> bool:
        """Index a file. Returns False if the same content is already indexed."""
        digest = hashlib.sha256(content).hexdigest()
        if digest in self._files:
            return False
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_documents(load_document(name, content))
        first = len(self._chunks)
        if first + len(chunks) > MAX_CHUNKS:
            raise DocumentError(
                f"{safe_file_name(name)}: too much text. One session can hold "
                "about 900,000 characters in total."
            )
        # Chroma only holds the vectors; each id is a position in self._chunks.
        self._db.add_texts(
            [with_file_name(chunk) for chunk in chunks],
            ids=[str(first + i) for i in range(len(chunks))],
        )
        self._chunks += chunks
        self._files[digest] = safe_file_name(name)
        return True

    def start_of_latest_file(self) -> list[Document]:
        source = self._chunks[-1].metadata["source"]
        return [c for c in self._chunks if c.metadata["source"] == source][:SUMMARY_CHUNKS]

    def search(self, query: str, mode: str = "rerank") -> list[Document]:
        """Return up to TOP_K chunks, best first, leaving out weak matches."""
        if not self._chunks:
            return []
        # Chroma returns cosine distance, which is 1 - cosine similarity.
        by_meaning = [
            (int(doc.id), 1 - distance)
            for doc, distance in self._db.similarity_search_with_score(query, k=CANDIDATES)
        ]
        if mode == "vector":
            best = [i for i, similarity in by_meaning if similarity >= MIN_SIMILARITY]
            return [self._chunks[i] for i in best[:TOP_K]]

        texts = [with_file_name(chunk) for chunk in self._chunks]
        by_words = bm25_ranking(query, texts)[:CANDIDATES]
        candidates = merge_rankings([i for i, _ in by_meaning], by_words)
        if mode == "rerank":
            scores = self._reranker.scores(query, [texts[i] for i in candidates])
            ranked = sorted(zip(scores, candidates), reverse=True)
            candidates = [i for score, i in ranked if score >= MIN_RERANK_SCORE]
        return [self._chunks[i] for i in candidates[:TOP_K]]


# --- Answering ----------------------------------------------------------


def source_label(chunk: Document) -> str:
    """For example "manual.pdf, page 3". Only PDFs have page numbers."""
    page = chunk.metadata.get("page")
    return chunk.metadata["source"] + (f", page {page}" if page else "")


@dataclass
class Answer:
    text: str
    chunks: list[Document] = field(default_factory=list)  # what the model was given

    @property
    def sources(self) -> list[str]:
        """Files given to the model, best first: "manual.pdf (pages 5, 2)"."""
        files: dict[str, list[int]] = {}
        for chunk in self.chunks:
            pages = files.setdefault(chunk.metadata["source"], [])
            page = chunk.metadata.get("page")
            if page and page not in pages:
                pages.append(page)
        return [
            f"{name} (page{'s' if len(pages) > 1 else ''} {', '.join(map(str, pages))})"
            if pages
            else name
            for name, pages in files.items()
        ]


def answer_question(query: str, store: DocumentStore, llm: LanguageModel) -> Answer:
    reply = small_talk_reply(query)
    if reply:
        return Answer(reply)
    if not store.file_names:
        return Answer(NO_DOCUMENTS)

    summary = is_summary_request(query)
    chunks = store.start_of_latest_file() if summary else store.search(query)
    if not chunks:
        return Answer(NOT_FOUND)

    context = "\n\n".join(f"[{source_label(chunk)}]\n{chunk.page_content}" for chunk in chunks)
    prompt = SUMMARY_PROMPT if summary else PROMPT
    text = llm.generate(prompt.format(context=context, question=query)).strip()
    if not text or re.match(r"(i don['’]t know|i do not know|not sure)\b", text, re.IGNORECASE):
        return Answer(NOT_FOUND)
    return Answer(text, chunks)
