import io
import json
import re
import zlib

import docx
import numpy as np
import pytest
from fpdf import FPDF

from mustmeet import search


class WordEmbedder:
    """Fast stand-in for the embedding model: texts sharing words get similar vectors."""

    def __call__(self, texts):
        rows = np.zeros((len(texts), 512))
        for row, text in zip(rows, texts):
            for word in search.words(text):
                row[zlib.crc32(word.encode()) % 512] += 1
            row[0] += 1e-6
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class WordReranker:
    """Fast stand-in for the re-ranking model: counts shared words."""

    def __call__(self, query, texts):
        wanted = set(search.words(query))
        return [len(wanted & set(search.words(text))) for text in texts]


class FakeLLM:
    """Answers the four kinds of prompts. `verdicts` maps a word in the requirement to a reply."""

    model = "fake"
    is_local = True

    def __init__(self, verdicts=None, kinds=None, facts=None, answer=""):
        self.answer = answer
        self.verdicts, self.kinds, self.facts = verdicts or {}, kinds or {}, facts or {}
        self.prompts = []

    def generate(self, prompt, schema=None):
        self.prompts.append(prompt)
        if "Copy these facts" in prompt:
            return json.dumps(self.facts)
        if "Sort each numbered text" in prompt:
            texts = re.findall(r"^(\d+)\. (.*)$", prompt.split("Texts:")[-1], re.M)
            return json.dumps(
                {
                    "items": [
                        {
                            "number": int(number),
                            "kind": next((k for word, k in self.kinds.items() if word in text), "deliver"),
                            "title": f"Title {number}",
                        }
                        for number, text in texts
                    ]
                }
            )
        if "Quotes from the company's documents" in prompt:
            return json.dumps({"answer": self.answer})
        requirement = prompt.split("Requirement: ")[-1].split("\n")[0]
        for word, reply in self.verdicts.items():
            if word in requirement:
                return json.dumps(reply)
        return json.dumps({"needed": "", "sentences": [], "reason": "Nothing found.", "verdict": "missing"})


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(search, "get_embedder", WordEmbedder)
    monkeypatch.setattr(search, "get_reranker", WordReranker)


def make_pdf(*pages):
    pdf = FPDF()
    pdf.set_font("Helvetica")
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, text=text, align="L")
    return bytes(pdf.output())


def make_docx(*parts):
    """Each part is ("h", text), ("p", text), ("b", text) or ("t", rows)."""
    document = docx.Document()
    for kind, value in parts:
        if kind == "h":
            document.add_heading(value, 1)
        elif kind == "p":
            document.add_paragraph(value)
        elif kind == "b":
            document.add_paragraph(value, style="List Bullet")
        else:
            table = document.add_table(rows=0, cols=len(value[0]))
            for row in value:
                for cell, text in zip(table.add_row().cells, row):
                    cell.text = text
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
