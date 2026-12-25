"""Reading files and splitting them into headings, paragraphs, bullets and sentences."""

import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import PurePosixPath
from xml.etree import ElementTree

from pypdf import PdfReader

SUPPORTED_TYPES = ["pdf", "docx", "xlsx", "txt", "md"]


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
    marker: str = ""  # the bullet character, or "#" and "##" for headings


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


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_X = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_RELATION = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
MAX_XML = 50_000_000  # bytes; a small file can unpack to something huge


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    if archive.getinfo(name).file_size > MAX_XML:
        raise ValueError("too large")
    return ElementTree.fromstring(archive.read(name))


def _docx_text(content: bytes) -> str:
    """Word text with Markdown marks for headings and bullets, one item per paragraph.

    A Word file is a zip archive with XML in it. Reading it directly avoids a
    package that does not run in the browser.
    """
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        body = _xml(archive, "word/document.xml").find(f"{_W}body")
        styles = {}
        if "word/styles.xml" in archive.namelist():
            for style in _xml(archive, "word/styles.xml").iter(f"{_W}style"):
                name = style.find(f"{_W}name")
                if name is not None:
                    styles[style.get(f"{_W}styleId")] = (name.get(f"{_W}val") or "").lower()

    def text_of(element) -> str:
        parts = []
        for node in element.iter():
            if node.tag == f"{_W}t":
                parts.append(node.text or "")
            elif node.tag in (f"{_W}tab", f"{_W}br"):
                parts.append(" ")
        return " ".join("".join(parts).split())

    lines = []

    def walk(element) -> None:
        for child in element:
            if child.tag == f"{_W}p":
                text = text_of(child)
                style = child.find(f"{_W}pPr/{_W}pStyle")
                name = styles.get(style.get(f"{_W}val"), "") if style is not None else ""
                if text and (name.startswith("heading") or name == "title"):
                    text = f"# {text}"
                elif text and ("list" in name or child.find(f"{_W}pPr/{_W}numPr") is not None):
                    text = f"- {text}"
                lines.append(text)
            elif child.tag == f"{_W}tbl":
                for row in child.iter(f"{_W}tr"):
                    lines.append(" | ".join(text_of(cell) for cell in row.findall(f"{_W}tc")))
            elif child.tag in (f"{_W}sdt", f"{_W}sdtContent"):
                walk(child)

    walk(body)
    return "\n\n".join(lines)


def _number_text(value: str, style: str) -> str:
    """A number the way Excel shows it: a date, a percentage, an amount of money or a plain number."""
    number = float(value)
    if re.search(r"[dmy]", re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", style), re.I) and 1 <= number < 100_000:
        day = date(1899, 12, 30) + timedelta(days=int(number))
        return f"{day.day} {day:%B %Y}"
    if "%" in style:
        return f"{round(number * 100, 2):g}%"
    text = f"{int(number):,}" if number == int(number) and abs(number) >= 10_000 else f"{round(number, 6):.15g}"
    money = re.search(r"[£$€]", re.sub(r"\[\$([^\]-]*)[^\]]*\]", r"\1", style))
    return f"{money[0]}{text}" if money else text


# The formats that Excel knows by number and does not write into the file
_FORMATS = {"9": "0%", "10": "0.00%", **dict.fromkeys(map(str, range(14, 18)), "d/m/y"), "22": "d/m/y"}


def _xlsx_text(content: bytes) -> str:
    """The visible sheets of an Excel file, each row as a Markdown table row."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = archive.namelist()
        shared, styles = [], []
        if "xl/sharedStrings.xml" in names:
            for item in _xml(archive, "xl/sharedStrings.xml").iter(f"{_X}si"):
                parts = [*item.findall(f"{_X}t"), *item.findall(f"{_X}r/{_X}t")]
                shared.append("".join(part.text or "" for part in parts))
        if "xl/styles.xml" in names:
            sheet = _xml(archive, "xl/styles.xml")
            formats = _FORMATS | {f.get("numFmtId"): f.get("formatCode", "") for f in sheet.iter(f"{_X}numFmt")}
            styles = [formats.get(f.get("numFmtId"), "") for f in sheet.iterfind(f"{_X}cellXfs/{_X}xf")]
        targets = {
            link.get("Id"): "xl/" + link.get("Target").removeprefix("/xl/")
            for link in _xml(archive, "xl/_rels/workbook.xml.rels")
        }

        def text_of(cell) -> str:
            value = cell.findtext(f"{_X}v") or ""
            kind = cell.get("t", "n")
            if kind == "s":
                value = shared[int(value)]
            elif kind == "inlineStr":
                value = "".join(part.text or "" for part in cell.iter(f"{_X}t"))
            elif kind == "b":
                value = "Yes" if value == "1" else "No"
            elif kind == "e":
                value = ""
            elif kind == "n" and value:
                value = _number_text(value, styles[int(cell.get("s", 0))] if styles else "")
            return " ".join(value.replace("|", "/").split())

        lines = []
        for sheet in _xml(archive, "xl/workbook.xml").iter(f"{_X}sheet"):
            if sheet.get("state", "visible") != "visible":
                continue
            lines.append(f"# {sheet.get('name')}")
            for row in _xml(archive, targets[sheet.get(_RELATION)]).iter(f"{_X}row"):
                cells = [text for cell in row.iter(f"{_X}c") if (text := text_of(cell))]
                if len(cells) > 1:
                    lines.append(f"| {' | '.join(cells)} |")
                elif cells:  # a line of its own is the title of the rows below it, or a note
                    title = len(cells[0]) < 80 and not re.search(r"[.?!:;]$", cells[0])
                    lines += ["", f"## {cells[0]}" if title else cells[0], ""]
    return "\n".join(lines)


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
            read = {"docx": _docx_text, "xlsx": _xlsx_text}.get(extension, _decode)
            pages = [(None, read(content))]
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
    if len(text) > 90 or SENTENCE_END.search(text) or "|" in text or "://" in text:
        return False
    if _OBLIGES.search(text) or len(re.findall(r"[^\W\d_]", text)) < len(text) * 0.5:
        return False
    return numbered or (text.isupper() and len(text) > 3)


def _short_titles(lines: list[str]) -> set[int]:
    """Positions of headings without a number in a PDF, such as "Hosting".

    A few words with a capital and no punctuation, after a finished sentence or
    a table row, and followed by a new sentence or a table.
    """
    found = set()
    filled = [i for i, line in enumerate(lines) if line]
    for before, here, after in zip(filled, filled[1:], filled[2:]):
        line = lines[here]
        if (
            len(line.split()) <= 6
            and line[0].isupper()
            and not re.search(r"[\d|:.,;!?]", line)
            and not _OBLIGES.search(line)
            and (SENTENCE_END.search(lines[before]) or re.search(r"\d%?$", lines[before]))
            and lines[after][0].isupper()
            and not re.search(r"\d%?$", lines[after])  # then these are column names
            and not BULLET.match(lines[after])
        ):
            found.add(here)
    return found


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
        titles = _short_titles(lines) if has_pages else set()
        lengths = sorted(len(line) for line in lines if line)
        full = lengths[int(len(lengths) * 0.9)] if lengths else 0
        current: Block | None = None
        previous = ""
        first = True

        for position, line in enumerate(lines):
            if not line:
                current, previous = None, ""
                continue
            line = " ".join(line.split())

            if line.count("|") >= 2 and line.startswith("|"):  # a Markdown table row
                if not re.fullmatch(r"[|\s:-]+", line):
                    blocks.append(Block("text", line.strip("| "), page, section, chapter))
                current, previous, first = None, "", False
                continue

            if line.startswith("#"):
                section = line.lstrip("# ").strip()
                if line.startswith(("# ", "## ")) or not chapter:
                    chapter = section
                level = line[: len(line) - len(line.lstrip("#"))]
                blocks.append(Block("heading", section, page, section, chapter, marker=level))
                current, previous, first = None, "", False
                continue

            if position in titles:
                section = line
                blocks.append(Block("heading", section, page, section, chapter or section))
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


def _table_headers(blocks: list[Block], sheet: bool = False) -> dict[int, str]:
    """For each table row, the row with the column names.

    In an Excel sheet that is the first row.

    A table looks like three or more short lines in a row that do not end like
    a sentence. The column names are the last line before the first number.
    """

    def is_row(block: Block) -> bool:
        return block.kind == "text" and not block.ref and not SENTENCE_END.search(block.text)

    headers: dict[int, str] = {}
    if sheet:
        first = ""
        for i, block in enumerate(blocks):
            if block.kind == "heading":
                first = "" if block.marker == "#" else first  # a new sheet
            elif " | " in block.text:
                headers[i] = first
                first = first or block.text
        return headers
    start = 0
    for end in range(len(blocks) + 1):
        if end < len(blocks) and is_row(blocks[end]) and blocks[end].page == blocks[start].page:
            continue
        rows = range(start, end)
        if len(rows) >= 3:
            first_number = next((i for i in rows[1:] if re.search(r"\d", blocks[i].text)), start + 1)
            headers.update({i: blocks[first_number - 1].text for i in rows if i >= first_number})
        start = end if end < len(blocks) and is_row(blocks[end]) else end + 1
    return headers


def read_sentences(name: str, content: bytes) -> list[Sentence]:
    """Every sentence of a file with its page and heading, for use as evidence."""
    name = safe_file_name(name)
    blocks = read_blocks(name, content)
    headers = _table_headers(blocks, sheet=name.lower().endswith(".xlsx"))
    return [
        Sentence(text, name, block.page, block.section, headers.get(i, ""))
        for i, block in enumerate(blocks)
        if block.kind != "heading" and not re.fullmatch(r"[|\s:-]+", block.text)
        for text in split_sentences(block.text)
    ]
