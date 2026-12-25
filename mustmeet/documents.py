"""Reading files and splitting them into headings, paragraphs, bullets and sentences."""

import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

import docx
from docx.table import Table
from pypdf import PdfReader

SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]


class DocumentError(Exception):
    """A file could not be used. The message is safe to show to the user."""


@dataclass
class Block:
    """One heading, paragraph, bullet point or table row."""

    kind: str  # "heading", "text" or "bullet"
    text: str
    page: int | None  # None for files without pages
    section: str = ""  # the heading above it
    chapter: str = ""  # the main heading above that, such as "3 Conditions"
    ref: str = ""  # its own number in the document, such as 3.2.1
    marker: str = ""  # the bullet character


@dataclass
class Sentence:
    text: str
    file: str
    page: int | None
    section: str
    header: str = ""  # for a table row: the row with the column names


def safe_file_name(name: str) -> str:
    """Drop folders and control characters from an uploaded file's name."""
    name = PurePosixPath(name.replace("\\", "/")).name
    name = "".join(char for char in name if char.isprintable()).strip()
    return name or "document"


# --- Reading files ------------------------------------------------------


def _decode(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


def _docx_text(content: bytes) -> str:
    """Word text with Markdown marks for headings and bullets, one item per paragraph."""
    parts = []
    for block in docx.Document(io.BytesIO(content)).iter_inner_content():
        if isinstance(block, Table):
            parts += [" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows]
            continue
        style = (block.style.name or "").lower() if block.style else ""
        text = " ".join(block.text.split())
        if text and (style.startswith("heading") or style == "title"):
            text = f"# {text}"
        elif text and "list" in style:
            text = f"- {text}"
        parts.append(text)
    return "\n\n".join(parts)


def read_pages(name: str, content: bytes) -> list[tuple[int | None, str]]:
    """The text of a file as (page number, text). Only PDFs have page numbers."""
    name = safe_file_name(name)
    extension = PurePosixPath(name).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_TYPES:
        raise DocumentError(f"{name}: this file type is not supported.")
    try:
        if extension == "pdf":
            pages = [
                (number, page.extract_text())
                for number, page in enumerate(PdfReader(io.BytesIO(content)).pages, 1)
            ]
        else:
            pages = [(None, _docx_text(content) if extension == "docx" else _decode(content))]
    except Exception as error:  # the parsers raise many types for damaged files
        raise DocumentError(
            f"{name}: the file could not be read. It may be damaged or password-protected."
        ) from error
    if not any(text.strip() for _, text in pages):
        raise DocumentError(f"{name}: no text found. Scanned images are not supported.")
    return pages


# --- Structure ----------------------------------------------------------

BULLET = re.compile(
    r"^\s*([•●▪◦‣·\uf0b7\uf0a7\uf0fc*–-]|o(?=\s+\S)|\(?[a-z]\)|\(?[ivx]{1,4}\)|\(\d{1,2}\))\s+(?=\S)"
)
NUMBERED = re.compile(r"^\s*((?:[A-Z]\.)?\d{1,2}(?:\.\d{1,2}){0,4})[.)]?\s+(?=\S)")
SENTENCE_END = re.compile(r"[.!?;:]['\")\]]*$")
_OBLIGES = re.compile(r"\b(must|shall|should|will)\b", re.I)
_PAGE_LINE = re.compile(r"(^|\s)page \d+( of \d+)?$", re.I)
# A wrapped line or a date, such as "30 days after ..." or "14 October 2028"
_NOT_A_NUMBER = re.compile(
    r"(million|days?|hours?|minutes?|months?|years?|%|january|february|march|april|may|june|july"
    r"|august|september|october|november|december)\b",
    re.I,
)


def _running_lines(pages: list[tuple[int | None, str]]) -> set[str]:
    """Headers and footers: lines that come back on most pages, ignoring numbers.

    A line that could be a requirement is never one of them.
    """
    if len(pages) < 3:
        return set()
    counts = Counter()
    for _, text in pages:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        lines = [line for line in lines if not _OBLIGES.search(line)]
        counts.update({re.sub(r"\d+", "#", line) for line in lines[:4] + lines[-4:]})
    return {line for line, count in counts.items() if count >= max(3, len(pages) * 0.6)}


def _is_heading(text: str, numbered: bool) -> bool:
    if len(text) > 90 or SENTENCE_END.search(text) or "|" in text:
        return False
    if _OBLIGES.search(text) or len(re.findall(r"[^\W\d_]", text)) < len(text) * 0.5:
        return False
    return numbered or (text.isupper() and len(text) > 3)


def _in_numbered_list(blocks: list[Block], number: int) -> bool:
    """True if this number continues a list, or starts one after a line that ends with a colon."""
    for block in reversed(blocks):
        if block.kind == "heading":
            return False
        if number == 1:
            return block.text.endswith(":")
        if block.ref == str(number - 1):
            return True
    return False


def read_blocks(name: str, content: bytes) -> list[Block]:
    """Split a file into headings, paragraphs and bullets, in reading order."""
    pages = read_pages(name, content)
    running = _running_lines(pages)
    has_pages = pages[0][0] is not None
    blocks: list[Block] = []
    section = chapter = ""

    for page, text in pages:
        lines = [line.strip() for line in text.splitlines()]
        lines = [line for line in lines if re.sub(r"\d+", "#", line) not in running]
        lines = [line for line in lines if not re.fullmatch(r"\d{1,4}", line)]
        lines = [line for line in lines if len(line) > 90 or not _PAGE_LINE.search(line)]
        lengths = sorted(len(line) for line in lines if line)
        full = lengths[int(len(lengths) * 0.9)] if lengths else 0
        current: Block | None = None
        previous = ""
        first = True

        for line in lines:
            if not line:
                current, previous = None, ""
                continue
            line = " ".join(line.split())

            if line.startswith("#"):
                section = line.lstrip("# ").strip()
                if line.startswith(("# ", "## ")) or not chapter:
                    chapter = section
                blocks.append(Block("heading", section, page, section, chapter))
                current, previous, first = None, "", False
                continue

            # A sentence that runs over the page break
            if first and has_pages and blocks and blocks[-1].kind != "heading":
                if line[0].islower() and not BULLET.match(line) and not SENTENCE_END.search(blocks[-1].text):
                    current, previous = blocks[-1], "x" * full
            first = False

            bullet = BULLET.match(line)
            number = NUMBERED.match(line)
            if number and _NOT_A_NUMBER.match(line[number.end() :]):
                number = None
            sentence_done = SENTENCE_END.search(previous) and line[0].isupper()
            label = sentence_done and line.endswith(":") and len(line) < 40
            table_row = re.search(r"\d%?$", previous) and line[0].isupper()
            after_list = sentence_done and current is not None and current.kind == "bullet"
            wrapped = (
                current is not None
                and not bullet
                and not label
                and not after_list
                and not table_row
                and not (number and (len(previous) < 0.75 * full or SENTENCE_END.search(previous)))
                and (line[0].islower() or len(previous) >= 0.75 * full)
            )
            if wrapped:
                current.text += " " + line
            elif bullet:
                current = Block(
                    "bullet", line[bullet.end() :], page, section, chapter, marker=bullet.group(1)
                )
                blocks.append(current)
            else:
                body = line[number.end() :] if number else line
                ref = number.group(1) if number else ""
                # "2. Signed form" is a list item, not a heading, below "... must send:"
                in_list = ref.isdigit() and _in_numbered_list(blocks, int(ref))
                if not in_list and _is_heading(body, bool(number) or not blocks):
                    section = f"{ref} {body}".strip()
                    if "." not in ref or not chapter:
                        chapter = section
                    blocks.append(Block("heading", section, page, section, chapter, ref))
                    current, previous = None, ""
                    continue
                current = Block("text", body, page, section, chapter, ref)
                blocks.append(current)
            previous = line
    return blocks


_ABBREVIATIONS = r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bNo\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bArt\.)"
_SPLIT = re.compile(rf"(?<=[.!?;]){_ABBREVIATIONS}\s+(?=[A-Z0-9(\"'“])")


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SPLIT.split(text) if part.strip()]


def _table_headers(blocks: list[Block]) -> dict[int, str]:
    """For each table row, the first row of its table.

    A table looks like three or more short lines in a row that do not end like
    a sentence.
    """

    def is_row(block: Block) -> bool:
        return block.kind == "text" and not block.ref and not SENTENCE_END.search(block.text)

    headers: dict[int, str] = {}
    start = 0
    for end in range(len(blocks) + 1):
        if end < len(blocks) and is_row(blocks[end]) and blocks[end].page == blocks[start].page:
            continue
        rows = range(start, end)
        if len(rows) >= 3:
            headers.update({i: blocks[start].text for i in rows[1:]})
        start = end if end < len(blocks) and is_row(blocks[end]) else end + 1
    return headers


def read_sentences(name: str, content: bytes) -> list[Sentence]:
    """Every sentence of a file with its page and heading, for use as evidence."""
    name = safe_file_name(name)
    blocks = read_blocks(name, content)
    headers = _table_headers(blocks)
    return [
        Sentence(text, name, block.page, block.section, headers.get(i, ""))
        for i, block in enumerate(blocks)
        if block.kind != "heading" and not re.fullmatch(r"[|\s:-]+", block.text)
        for text in split_sentences(block.text)
    ]
