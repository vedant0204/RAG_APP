from mustmeet.documents import Sentence, read_blocks
from mustmeet.quick import quick_facts
from mustmeet.review import run_quick
from mustmeet.search import WordIndex

TENDER = b"""# School cleaning

Buyer: Mill Lane School

Closing date: 1 March 2027

## 1 Conditions of participation

The Bidder must hold a valid fire safety certificate. The Bidder must have cleaned three schools.

## 2 The service

The Supplier must clean every room each day. The School will provide water.

## 3 How to bid

The bid must be signed.
"""
COMPANY = [("papers.md", b"Our fire safety certificate is valid until 5 January 2027. We cleaned four schools in 2026.")]


def test_the_quick_check_lists_sorts_and_points_but_never_says_proven():
    review = run_quick(("tender.md", TENDER), COMPANY).to_dict()
    rows = {row["text"]: row for row in review["requirements"]}
    assert [row["kind"] for row in rows.values()] == ["qualify", "qualify", "deliver", "submit"]
    certificate = rows["The Bidder must hold a valid fire safety certificate."]
    assert certificate["verdict"] == "conflict" and "5 January 2027" in certificate["warning"]
    schools = rows["The Bidder must have cleaned three schools."]
    assert schools["verdict"] == "check" and schools["quotes"][0]["text"].startswith("We cleaned four schools")
    assert not any(row["verdict"] == "met" for row in rows.values())
    assert [item["date"] for item in review["expiries"]] == ["2027-01-05"]
    assert review["dates"]["deadline"] == "2027-03-01" and review["finished"]


def test_facts_come_from_the_first_lines():
    facts = quick_facts(read_blocks("t.md", TENDER))
    assert (facts["title"], facts["buyer"], facts["deadline"]) == ("School cleaning", "Mill Lane School", "1 March 2027")


def test_a_table_of_contents_holds_no_facts():
    facts = quick_facts(read_blocks("t.md", b"# Tender\n\nContracting authority: who is the buyer? ..... 4\n\nBuyer: Mill Lane School"))
    assert facts["buyer"] == "Mill Lane School"


def test_a_typed_deadline_and_name_go_first():
    given = {"title": "Our name", "deadline": "2027-01-02"}
    review = run_quick(("tender.md", TENDER), COMPANY, given)
    assert (review.facts["title"], review.facts["deadline"], review.dates["deadline"]) == ("Our name", "2 January 2027", "2027-01-02")
    # The certificate ends on 5 January, so it is still valid on this earlier deadline.
    assert not any(row["warning"] for row in review.requirements if "certificate" in row["text"])


def test_word_search_ignores_endings_and_common_words():
    texts = ["The insurer covers fire.", "We are certified for food safety.", "The van is red."]
    index = WordIndex([Sentence(text, f"{i}.txt", None, "") for i, text in enumerate(texts)])
    assert index.best_sentences("must have certificates for safe food")[0].text == texts[1]
    assert index.best_sentences("the and of") == []
