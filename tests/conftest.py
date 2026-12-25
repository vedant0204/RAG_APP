import io
import re
import zlib

import docx
import pytest
from fpdf import FPDF
from langchain_core.embeddings import Embeddings

import rag_logic
from search import words


class WordEmbeddings(Embeddings):
    """Fast stand-in for MiniLM: texts sharing words get similar vectors."""

    def embed_query(self, text):
        vector = [0.0] * 512
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] += 1.0
        return vector if any(vector) else [1.0] * 512

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class WordReranker:
    """Fast stand-in for the re-ranking model: counts shared words."""

    def scores(self, query, texts):
        wanted = set(words(query))
        return [len(wanted & set(words(text))) * 10 - 5 for text in texts]


class FakeLLM:
    model = "fake"
    is_local = True

    def __init__(self, reply="A fake answer."):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(rag_logic, "get_embeddings", WordEmbeddings)
    monkeypatch.setattr(rag_logic, "get_reranker", WordReranker)


@pytest.fixture
def store(fake_models):
    return rag_logic.DocumentStore()


@pytest.fixture
def fake_llm():
    return FakeLLM()


def make_pdf(*pages):
    pdf = FPDF()
    pdf.set_font("Helvetica")
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, text=text)
    return bytes(pdf.output())


def make_docx(paragraph, table_rows=()):
    document = docx.Document()
    document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=0, cols=len(table_rows[0]))
        for row in table_rows:
            for cell, text in zip(table.add_row().cells, row):
                cell.text = text
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
