import json

import pytest
from conftest import FakeLLM

from mustmeet.documents import Block, read_blocks
from mustmeet.requirements import find_candidates, find_facts, find_rest, short_title, sort_batch


def candidates(text):
    return find_candidates(read_blocks("t.txt", text.encode()))


def test_every_obligation_word_is_found_and_other_sentences_are_not():
    found = candidates("The city has 14 sites. The Supplier must answer calls. Staff shall wear a badge. The contract runs for four years. A plan is required to start.")
    assert [r.text for r in found] == ["The Supplier must answer calls.", "Staff shall wear a badge.", "A plan is required to start."]


def test_list_items_take_their_meaning_from_the_line_above():
    found = candidates("The Bidder must have:\n• a licence;\n• an office.\n\nAdvantageous:\n• a second office.\n\nBackground:\n• the city is old.")
    assert [(r.full_text, r.mandatory) for r in found] == [
        ("The Bidder must have: a licence;", True),
        ("The Bidder must have: an office.", True),
        ("Advantageous: a second office.", False),
    ]


def test_sentences_that_were_not_listed_can_be_read():
    blocks = read_blocks(
        "t.txt", b"The town has a pool. The Bidder must hold a licence. Vans are always electric.\n\nThank you."
    )
    rest = find_rest(blocks, find_candidates(blocks))
    assert [(r["text"], r["after"]) for r in rest] == [
        ("The town has a pool.", ""),
        ("Vans are always electric.", "R1"),
    ]


def test_a_numbered_list_with_labels_keeps_its_introduction():
    text = (
        "The candidate must send:\n\nThe checklist, dated and signed.\n\nPart A: signed documents:\n\n"
        "1. Cover letter\n\n2. Declaration of honour\n\nThe office is open on weekdays."
    )
    found = candidates(text)
    assert [r.text for r in found] == ["The checklist, dated and signed.", "Cover letter", "Declaration of honour"]
    assert {r.context for r in found} == {"The candidate must send:"}


@pytest.mark.parametrize(
    "text",
    [
        "Changes to the team require written approval.",
        "A price above the budget is a ground for rejection.",
        "This includes compliance with labour law.",
    ],
)
def test_requirements_without_must(text):
    assert len(candidates(text)) == 1


@pytest.mark.parametrize(
    "text, mandatory",
    [
        ("The Supplier must reply.", True),
        ("The Supplier should reply.", False),
        ("The Supplier will reply.", True),
        ("Transport will preferably be by train.", False),
        ("The Supplier must reply and should call.", True),
    ],
)
def test_mandatory_or_optional(text, mandatory):
    assert candidates(text)[0].mandatory is mandatory


def test_inner_list_is_joined_to_its_point():
    blocks = [
        Block("text", "The expert shall have:", 1),
        Block("bullet", "knowledge of:", 1, marker="•"),
        Block("bullet", "firewalls;", 1, marker="o"),
        Block("bullet", "backups.", 1, marker="o"),
        Block("bullet", "a degree.", 1, marker="•"),
    ]
    assert [r.text for r in find_candidates(blocks)] == ["knowledge of: firewalls; backups.", "a degree."]


def test_the_model_sorts_and_names_the_requirements():
    batch = candidates("The Bidder must have insurance. The Council shall pay.")
    sort_batch(batch, FakeLLM(kinds={"insurance": "qualify", "Council": "none"}))
    assert [(r.kind, r.title) for r in batch] == [("qualify", "Title 1"), ("none", "Title 2")]


@pytest.mark.parametrize(
    "reply",
    ["no json", "{}", '{"items": 3}', '{"items": [{"number": 9, "kind": "none"}, {"number": 1, "kind": "odd"}, 5]}'],
)
def test_a_bad_reply_never_loses_a_requirement(reply):
    batch = candidates("The Bidder must have insurance for all of the work that it does here.")

    class Broken(FakeLLM):
        def generate(self, prompt, schema=None):
            return reply

    sort_batch(batch, Broken())
    assert batch[0].kind == "deliver"
    assert batch[0].title == "Have insurance for all of the work that it does…"


def test_facts_that_are_not_in_the_tender_are_dropped():
    blocks = read_blocks("t.txt", b"Buyer: Northmere City Council\n\nBids by 26 February 2027")
    facts = find_facts(blocks, FakeLLM(facts={"buyer": "Northmere City Council", "deadline": "26 February 2027", "value": "£9 million"}))
    assert facts["buyer"] == "Northmere City Council"
    assert facts["deadline"] == "26 February 2027"
    assert facts["value"] == "" and facts["title"] == ""


def test_schema_and_prompt_agree():
    from mustmeet.requirements import KINDS, SORT_PROMPT, SORT_SCHEMA

    assert all(f'"{kind}"' in SORT_PROMPT for kind in KINDS)
    example = SORT_PROMPT.format(texts="").split("Reply with JSON only:\n")[1].split("\n")[0]
    assert set(json.loads(example)["items"][0]) == set(SORT_SCHEMA["properties"]["items"]["items"]["required"])


@pytest.mark.parametrize(
    "text, title",
    [
        ("The Supplier must have cyber insurance of at least £5 million.", "Have cyber insurance of at least £5 million"),
        ("The Supplier must not employ anyone younger than 16.", "Do not employ anyone younger than 16"),
        ("employer's liability insurance;", "Employer's liability insurance"),
    ],
)
def test_titles_without_a_model(text, title):
    assert short_title(text) == title


def test_one_title_for_a_whole_batch_is_not_used():
    batch = candidates("The Supplier must send a price list. The Supplier must send a signed form.")
    reply = json.dumps({"items": [{"number": n, "kind": "submit", "title": "Tender deadline"} for n in (1, 2)]})

    class Lazy:
        def generate(self, prompt, schema=None):
            return reply

    sort_batch(batch, Lazy())
    assert [item.title for item in batch] == ["Send a price list", "Send a signed form"]
