import gc

import pytest
from conftest import FakeLLM, make_docx, make_pdf

import rag_logic
from rag_logic import (
    NO_DOCUMENTS,
    NOT_FOUND,
    DocumentError,
    DocumentStore,
    answer_question,
    is_summary_request,
    load_document,
    safe_file_name,
    small_talk_reply,
)

REFUND = b"The refund window is thirty days after purchase."
BANANA = b"Bananas are a yellow fruit."


# --- Small talk ---


@pytest.mark.parametrize("message", ["hi", "Hello!", "  THANKS ", "Who are you?", "What’s your name?"])
def test_small_talk_gets_a_canned_reply(message):
    assert small_talk_reply(message)


@pytest.mark.parametrize(
    "message",
    [
        "How does this help patients?",
        "What does the hello world program print?",
        "Who says thanks in chapter 2?",
        "Hi, what is the refund window?",
        "What is the history of Rome?",
        "???",
    ],
)
def test_real_questions_are_not_small_talk(message):
    assert small_talk_reply(message) is None


def test_question_containing_help_reaches_the_model(store, fake_llm):
    store.add_file("a.txt", b"This treatment does help patients sleep.")
    answer = answer_question("How does this help patients?", store, fake_llm)
    assert answer.text == "A fake answer."
    assert len(fake_llm.prompts) == 1


# --- Loading files ---


@pytest.mark.parametrize(
    "name, content",
    [
        ("a.txt", b"hello text"),
        ("a.md", b"# Title\n\nhello text"),
        ("a.docx", make_docx("hello text")),
        ("a.pdf", make_pdf("hello text")),
        ("UPPER.TXT", b"hello text"),
    ],
)
def test_loads_every_supported_type(name, content):
    docs = load_document(name, content)
    assert "hello text" in docs[0].page_content
    assert docs[0].metadata["source"] == name


def test_pdf_page_numbers_survive_splitting(store):
    store.add_file("a.pdf", make_pdf("apples " * 300, "", "The refund window is thirty days."))
    best = store.search("refund window")[0]
    assert best.metadata == {"source": "a.pdf", "page": 3}


def test_docx_tables_are_read():
    content = make_docx("Prices", [("Item", "Cost"), ("Tea", "2 pounds")])
    assert "Tea | 2 pounds" in load_document("a.docx", content)[0].page_content


@pytest.mark.parametrize(
    "content", ["café".encode(), "café".encode("cp1252"), "café".encode("utf-16"), "\ufeffcafé".encode()]
)
def test_common_text_encodings(content):
    assert load_document("a.txt", content)[0].page_content == "café"


@pytest.mark.parametrize(
    "name, content",
    [
        ("a.exe", b"x"),
        ("empty.txt", b"  \n"),
        ("blank.pdf", make_pdf("")),
        ("broken.pdf", b"not a pdf"),
        ("broken.docx", b"not a docx"),
    ],
)
def test_unusable_files_give_a_clear_error(store, name, content):
    with pytest.raises(DocumentError, match=name):
        store.add_file(name, content)
    assert store.file_names == []


@pytest.mark.parametrize(
    "name, expected",
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\cv.pdf", "cv.pdf"),
        ("a\x00\nb.txt", "ab.txt"),
        ("..", ".."),
        ("", "document"),
    ],
)
def test_safe_file_name(name, expected):
    # Names are only labels: uploads are never written to disk.
    assert safe_file_name(name) == expected


# --- Storage ---


def test_same_file_is_indexed_once(store):
    assert store.add_file("a.txt", REFUND) is True
    count = store.count()
    assert store.add_file("a.txt", REFUND) is False
    assert store.count() == count == 1


def test_users_do_not_see_each_others_documents(store, fake_llm):
    other = DocumentStore()
    store.add_file("private.txt", REFUND)
    assert other.search("refund window") == []
    assert answer_question("refund window", other, fake_llm).text == NO_DOCUMENTS
    assert fake_llm.prompts == []


def test_documents_are_deleted_when_the_session_ends(fake_models):
    client = rag_logic.get_client()
    names = lambda: {collection.name for collection in client.list_collections()}
    gc.collect()
    before = names()
    store = DocumentStore()
    assert len(names() - before) == 1
    del store
    gc.collect()
    assert names() <= before


# --- Retrieval and answers ---


def test_search_returns_top_k_chunks(store):
    for i in range(8):
        store.add_file(f"{i}.txt", REFUND + f" Number {i}.".encode())
    assert len(store.search("refund window")) == rag_logic.TOP_K


def test_weak_chunks_do_not_reach_the_model(store, fake_llm):
    store.add_file("refund.txt", REFUND)
    store.add_file("fruit.txt", BANANA)
    answer = answer_question("Bananas yellow?", store, fake_llm)
    assert answer.sources == ["fruit.txt"]
    assert "yellow fruit" in fake_llm.prompts[0]
    assert "refund" not in fake_llm.prompts[0]


def test_sources_include_pdf_pages_and_repeat_nothing(store, fake_llm):
    pages = ["Nothing here.", "The refund window is thirty days.", "Refund window rules."]
    store.add_file("a.pdf", make_pdf(*pages))
    store.add_file("b.txt", b"The refund window for books is ten days.")
    answer = answer_question("refund window", store, fake_llm)
    assert len(answer.sources) == 2
    assert "b.txt" in answer.sources
    assert {"a.pdf (pages 2, 3)", "a.pdf (pages 3, 2)"} & set(answer.sources)
    assert "[a.pdf, page 2]" in fake_llm.prompts[0]


def test_file_name_separates_similar_documents(store):
    store.add_file("model_300.txt", b"Code C4: the cover is open.")
    store.add_file("model_500.txt", b"Code C4: a filter is missing.")
    assert store.search("Code C4 on model 500")[0].metadata["source"] == "model_500.txt"


@pytest.mark.parametrize("mode", rag_logic.SEARCH_MODES)
def test_every_search_mode_finds_the_text_and_handles_no_documents(store, mode):
    assert store.search("refund window", mode) == []
    store.add_file("refund.txt", REFUND)
    assert store.search("refund window", mode)[0].metadata["source"] == "refund.txt"


@pytest.mark.parametrize(
    "message",
    ["Summarise this document", "What is this document about?", "Give me an overview",
     "Can you summarize the PDF, please?", "summary"],
)
def test_summary_requests_are_recognised(message):
    assert is_summary_request(message)


@pytest.mark.parametrize(
    "message", ["What is the summary of findings in chapter 2?", "What is this fee about?", "Who is it?"]
)
def test_specific_questions_are_not_summary_requests(message):
    assert not is_summary_request(message)


def test_summary_uses_the_start_of_the_latest_file(store, fake_llm):
    store.add_file("fruit.txt", BANANA)
    store.add_file("refund.txt", REFUND)
    answer = answer_question("Summarise this document", store, fake_llm)
    assert answer.sources == ["refund.txt"]
    assert "Bananas" not in fake_llm.prompts[0]


def test_total_amount_of_text_is_limited(store, monkeypatch):
    monkeypatch.setattr(rag_logic, "MAX_CHUNKS", 2)
    store.add_file("a.txt", REFUND)
    with pytest.raises(DocumentError, match="too much text"):
        store.add_file("long.txt", b"word " * 300)
    assert store.file_names == ["a.txt"]


def test_unrelated_question_is_refused_without_calling_the_model(store, fake_llm):
    store.add_file("fruit.txt", BANANA)
    assert answer_question("Explain quantum gravity", store, fake_llm).text == NOT_FOUND
    assert fake_llm.prompts == []


@pytest.mark.parametrize("reply", ["", "I don't know.", "Not sure"])
def test_empty_model_answers_become_a_clear_message_without_sources(store, reply):
    store.add_file("fruit.txt", BANANA)
    answer = answer_question("Bananas yellow?", store, FakeLLM(reply))
    assert answer.text == NOT_FOUND
    assert answer.sources == []


def test_real_models_find_meaning_not_just_words():
    """Uses the real embedding and re-ranking models (downloaded on first run)."""
    store = DocumentStore()
    store.add_file("refund.txt", REFUND)
    store.add_file("fruit.txt", BANANA)
    chunks = store.search("How long do I have to get my money back?")
    assert [chunk.metadata["source"] for chunk in chunks] == ["refund.txt"]
