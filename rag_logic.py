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

SUPPORTED_TYPES = ["pdf", "txt", "md", "docx"]
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K = 4
MIN_SIMILARITY = 0.2  # cosine similarity; weaker chunks never reach the model

NO_DOCUMENTS = "Please upload a document first, then ask a question about it."
NOT_FOUND = (
    "I'm sorry, I couldn't find an answer in the uploaded documents. "
    "Try rephrasing your question or uploading a more detailed document."
)

PROMPT = """Use the following pieces of context to answer the question at the end. \
If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}
Helpful Answer:"""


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


def small_talk_reply(message: str) -> str | None:
    """Return a canned reply only if the whole message is small talk."""
    text = re.sub(r"['’]", "", message.lower())
    text = " ".join(re.sub(r"[^\w\s]", " ", text).split())
    return SMALL_TALK.get(text)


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


@lru_cache(maxsize=1)
def _load_client():
    return chromadb.EphemeralClient(chromadb.Settings(anonymized_telemetry=False))


def get_embeddings() -> Embeddings:
    with _lock:
        return _load_embeddings()


def get_client():
    with _lock:
        return _load_client()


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
        self._files: dict[str, str] = {}  # content hash -> file name
        # Free the memory once the user's session is gone.
        weakref.finalize(self, client.delete_collection, name)

    @property
    def file_names(self) -> list[str]:
        return list(self._files.values())

    def count(self) -> int:
        return len(self._db.get(include=[])["ids"])

    def add_file(self, name: str, content: bytes) -> bool:
        """Index a file. Returns False if the same content is already indexed."""
        digest = hashlib.sha256(content).hexdigest()
        if digest in self._files:
            return False
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        self._db.add_documents(splitter.split_documents(load_document(name, content)))
        self._files[digest] = safe_file_name(name)
        return True

    def search(self, query: str) -> list[Document]:
        """Return up to TOP_K chunks, best first, leaving out weak matches."""
        results = self._db.similarity_search_with_score(query, k=TOP_K)
        # Chroma returns cosine distance, which is 1 - cosine similarity.
        return [doc for doc, distance in results if 1 - distance >= MIN_SIMILARITY]


# --- Answering ----------------------------------------------------------


@dataclass
class Answer:
    text: str
    chunks: list[Document] = field(default_factory=list)

    @property
    def sources(self) -> list[str]:
        """File names of the chunks given to the model, without repeats."""
        return list(dict.fromkeys(chunk.metadata["source"] for chunk in self.chunks))


def answer_question(query: str, store: DocumentStore, llm: LanguageModel) -> Answer:
    reply = small_talk_reply(query)
    if reply:
        return Answer(reply)
    if not store.file_names:
        return Answer(NO_DOCUMENTS)

    chunks = store.search(query)
    if not chunks:
        return Answer(NOT_FOUND)

    context = "\n\n".join(chunk.page_content for chunk in chunks)
    text = llm.generate(PROMPT.format(context=context, question=query)).strip()
    if text.lower().rstrip(".") in ("", "i don't know", "no information available", "not sure"):
        return Answer(NOT_FOUND)
    return Answer(text, chunks)
