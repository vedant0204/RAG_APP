import io

import docx
import pytest
from conftest import make_docx, make_pdf

from mustmeet.documents import DocumentError, read_blocks, read_sentences, safe_file_name, split_sentences


def texts(blocks, kind=None):
    return [block.text for block in blocks if kind in (None, block.kind)]


def test_wrapped_lines_become_one_paragraph_with_its_page():
    long = "The Supplier must answer every call within thirty seconds and must record the time of each call in the ticket system."
    blocks = read_blocks("tender.pdf", make_pdf("Service desk", long))
    assert texts(blocks, "text") == [long]
    assert blocks[-1].page == 2


def test_numbered_headings_give_section_and_chapter():
    text = "3 Conditions\n\n3.1 Insurance\n\nThe Bidder must have cover.\n\n4 The service\n\n4.1.2 The Supplier must answer calls."
    blocks = read_blocks("t.txt", text.encode())
    cover = next(b for b in blocks if "cover" in b.text)
    calls = next(b for b in blocks if "calls" in b.text)
    assert (cover.section, cover.chapter) == ("3.1 Insurance", "3 Conditions")
    assert (calls.chapter, calls.ref) == ("4 The service", "4.1.2")


@pytest.mark.parametrize("line", ["14 October 2028", "30 days after the start", "5 million pounds", "1 https://example.org/a/long/address"])
def test_dates_and_amounts_are_not_headings(line):
    assert texts(read_blocks("t.txt", f"Intro\n\n{line}".encode()), "heading") == ["Intro"]


def test_bullets_are_separate_and_a_paragraph_after_them_is_not_glued_on():
    text = "The Bidder must have:\n• a licence;\n• five years of experience.\nThe manager must hold a certificate."
    blocks = read_blocks("t.txt", text.encode())
    assert texts(blocks, "bullet") == ["a licence;", "five years of experience."]
    assert texts(blocks)[-1] == "The manager must hold a certificate."


def test_repeated_headers_and_page_numbers_are_removed():
    pages = [f"Northmere tender 2027\nThe Supplier must do task {n}.\nConfidential   Page {n}" for n in range(1, 6)]
    found = " ".join(texts(read_blocks("t.pdf", make_pdf(*pages))))
    assert "Northmere" not in found and "Page" not in found
    assert "task 5" in found


def test_a_sentence_over_a_page_break_is_joined():
    blocks = read_blocks("t.pdf", make_pdf("Rules\n\nThe Supplier must keep all data in the", "country of the buyer at all times."))
    assert "The Supplier must keep all data in the country of the buyer at all times." in texts(blocks)


def test_word_files_keep_headings_bullets_and_table_rows():
    content = make_docx(("h", "Finances"), ("p", "Audited figures."), ("t", [("Year", "Turnover"), ("2025", "£4 million"), ("2026", "£5 million")]), ("b", "a point"))
    sentences = read_sentences("profile.docx", content)
    assert [s.text for s in sentences] == ["Audited figures.", "Year | Turnover", "2025 | £4 million", "2026 | £5 million", "a point"]
    assert sentences[3].header == "Year | Turnover"
    assert {s.section for s in sentences} == {"Finances"}


def test_table_rows_in_a_pdf_keep_the_header_with_valid_until():
    rows = "Insurance\n\nWe hold these policies.\nCover Limit Valid until\nPublic liability £10 million 30 September 2027\nIndemnity £2 million 30 June 2027"
    rows = [s for s in read_sentences("i.pdf", make_pdf(rows)) if "£" in s.text]
    assert [row.header for row in rows] == ["Cover Limit Valid until"] * 2


def test_sentences_are_not_split_after_abbreviations():
    assert split_sentences("Use a standard, e.g. ISO 9001. See Art. 5 for details.") == ["Use a standard, e.g. ISO 9001.", "See Art. 5 for details."]


@pytest.mark.parametrize(
    "name, content, message",
    [
        ("virus.exe", b"x", "not supported"),
        ("empty.txt", b"  \n ", "no text found"),
        ("broken.pdf", b"not a pdf", "could not be read"),
        ("scan.pdf", make_pdf(""), "no text found"),
    ],
)
def test_bad_files_give_a_clear_message(name, content, message):
    with pytest.raises(DocumentError, match=message):
        read_blocks(name, content)


def test_file_names_are_cleaned():
    assert safe_file_name("C:\\secret\\my\nfile.pdf") == "myfile.pdf"
    assert safe_file_name("../../etc/passwd.txt") == "passwd.txt"


def test_old_encodings_are_read():
    assert "£5" in read_blocks("t.txt", "Cover is £5 million.".encode("cp1252"))[0].text
    assert "£5" in read_blocks("t.txt", "Cover is £5 million.".encode("utf-16"))[0].text


def test_a_heading_above_a_pdf_table_is_not_a_column_name():
    text = (
        "Our papers are listed here.\nPapers and cover\nItem Detail Valid until\nISO 27001 Hosting 9 April 2028\n"
        "Cyber cover £3 million 31 October 2027\nPeople\nDana is our Data Protection Officer."
    )
    rows = read_sentences("s.pdf", make_pdf(text))
    assert [row.header for row in rows if "2028" in row.text or "2027" in row.text] == ["Item Detail Valid until"] * 2
    assert rows[-1].section == "People"


def test_markdown_table_rows_stay_apart():
    text = b"# Log\n\n| Date | Event |\n|---|---|\n| 20 May 2026 | Fire drill |\n| 18 November 2026 | Fire drill |"
    rows = read_sentences("log.md", text)
    assert [(row.text, row.header) for row in rows[1:]] == [
        ("20 May 2026 | Fire drill", "Date | Event"),
        ("18 November 2026 | Fire drill", "Date | Event"),
    ]


def test_word_lists_made_with_the_list_button_are_bullets():
    document = docx.Document()
    document.add_paragraph("The Bidder must send:")
    document.add_paragraph("a price list", style="List Bullet")
    document.add_heading("Next part", 1)
    file = io.BytesIO()
    document.save(file)
    assert [(b.kind, b.text) for b in read_blocks("a.docx", file.getvalue())] == [
        ("text", "The Bidder must send:"),
        ("bullet", "a price list"),
        ("heading", "Next part"),
    ]
