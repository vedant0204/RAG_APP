"""Excel files: questionnaires as the list of demands, registers as proof."""

import io
from datetime import date

import openpyxl
import pytest

from mustmeet.documents import DocumentError, read_blocks, read_sentences
from mustmeet.requirements import find_candidates, find_rest
from mustmeet.review import run_quick


def make_xlsx(**sheets):
    book = openpyxl.Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        sheet = book.create_sheet(name.replace("_", " "))
        for row in rows:
            sheet.append([value for value, _ in row] if row and isinstance(row[0], tuple) else row)
            for cell, item in zip(sheet[sheet.max_row], row):
                if isinstance(item, tuple):
                    cell.number_format = item[1]
    if "Lists" in sheets:
        book["Lists"].sheet_state = "hidden"
    file = io.BytesIO()
    book.save(file)
    return file.getvalue()


QUESTIONS = make_xlsx(
    Security_questions=[
        ["No.", "Question", "Your answer"],
        ["Access control"],
        ["1.1", "Do you use multi-factor authentication for all staff?", "Yes / No"],
        ["1.2", "How often do you review access rights? Please describe the process."],
        ["Insurance"],
        [2.1, "The Supplier must have cyber insurance of at least £5 million."],
        ["2.2", "This part is only for your information."],
    ],
    Lists=[["Do you see the hidden sheet with the choices?", "Yes"]],
)
REGISTER = make_xlsx(
    Insurance=[
        ["Policy", "Cover", "Valid until", "Own share"],
        ["Policies in force"],
        [("Cyber insurance", "General"), (3_000_000, '"£"#,##0'), (date(2027, 1, 31), "dd/mm/yyyy"), (0.25, "0%")],
        [("Liability insurance", "General"), (10_000_000, "[$£-809]#,##0"), (date(2028, 3, 1), "d mmm yy"), (12.5, "General")],
    ]
)


def test_each_question_is_one_requirement():
    blocks = read_blocks("q.xlsx", QUESTIONS)
    found = find_candidates(blocks)
    assert [(item.ref, item.section, item.text) for item in found] == [
        ("1.1", "Access control", "Do you use multi-factor authentication for all staff?"),
        ("1.2", "Access control", "How often do you review access rights? Please describe the process."),
        ("2.1", "Insurance", "The Supplier must have cyber insurance of at least £5 million."),
    ]
    assert [item["text"] for item in find_rest(blocks, found)] == ["This part is only for your information."]


def test_a_register_keeps_its_column_names_dates_and_amounts():
    rows = read_sentences("register.xlsx", REGISTER)
    assert [row.text for row in rows[1:]] == [
        "Cyber insurance | £3,000,000 | 31 January 2027 | 25%",
        "Liability insurance | £10,000,000 | 1 March 2028 | 12.5",
    ]
    assert {row.header for row in rows[1:]} == {"Policy | Cover | Valid until | Own share"}


def test_a_whole_check_with_excel_on_both_sides():
    review = run_quick(("q.xlsx", QUESTIONS), [("register.xlsx", REGISTER)]).to_dict()
    insurance = review["requirements"][2]
    assert insurance["verdict"] == "conflict"
    assert insurance["warning"] == "Asked: at least £5 million. Found: £3,000,000."
    assert [item["date"] for item in review["expiries"]] == ["2027-01-31", "2028-03-01"]


@pytest.mark.parametrize("content", [b"PK\x03\x04 broken", b"old .xls content"])
def test_damaged_files(content):
    with pytest.raises(DocumentError, match="could not be read"):
        read_blocks("a.xlsx", content)


def test_questions_in_running_text():
    text = "Do you have a security officer? Is this form long? Please describe your backup process. We hope you like it."
    found = find_candidates(read_blocks("q.txt", text.encode()))
    assert [item.text for item in found] == ["Do you have a security officer?", "Please describe your backup process."]
