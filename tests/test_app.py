from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import llm

APP = str(Path(__file__).parent.parent / "app.py")
REFUND = b"The refund window is thirty days after purchase."


@pytest.fixture
def new_visitor(fake_embeddings, fake_llm, monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "get_llm", lambda: fake_llm)
    monkeypatch.chdir(tmp_path)  # an empty folder: no data/ or chroma/

    def start():
        return run(AppTest.from_file(APP, default_timeout=30))

    return start


def run(app):
    app.run()
    assert not app.exception
    return app


def upload(app, name="policy.txt", content=REFUND):
    app.file_uploader[0].upload(name, content)
    return run(app)


def ask(app, question):
    app.chat_input[0].set_value(question)
    return run(app)


def chat(app):
    return [(m.name, m.markdown[0].value) for m in app.chat_message]


def test_upload_then_ask(new_visitor, tmp_path):
    app = ask(upload(new_visitor()), "What is the refund window?")
    assert chat(app) == [
        ("user", "What is the refund window?"),
        ("assistant", "A fake answer.\n\n**Sources:** policy.txt"),
    ]
    assert list(tmp_path.iterdir()) == []  # nothing written to disk


def test_docx_can_be_uploaded(new_visitor):
    assert ".docx" in new_visitor().file_uploader[0].proto.type


def test_reruns_do_not_repeat_the_question_or_reindex_the_file(new_visitor, fake_llm):
    app = ask(upload(new_visitor()), "What is the refund window?")
    before = chat(app)
    run(run(app))
    assert chat(app) == before
    assert len(fake_llm.prompts) == 1
    assert app.session_state.store.count() == 1


def test_second_visitor_cannot_use_the_first_visitors_document(new_visitor, fake_llm):
    upload(new_visitor())
    second = ask(new_visitor(), "What is the refund window?")
    assert "upload a document first" in chat(second)[1][1]
    assert fake_llm.prompts == []


def test_html_and_images_in_messages_are_not_active(new_visitor, fake_llm):
    fake_llm.reply = "<script>alert(1)</script> ![x](https://example.com/x.png)"
    app = ask(upload(new_visitor()), "refund window <img src=x onerror=alert(1)>")
    for message in app.chat_message:
        assert message.markdown[0].allow_html is False
        assert "![" not in message.markdown[0].value


def test_bad_file_shows_an_error(new_visitor):
    app = upload(new_visitor(), "broken.pdf", b"not a pdf")
    assert "broken.pdf" in app.sidebar.error[0].value


def test_model_failure_shows_a_message_instead_of_crashing(new_visitor, fake_llm, monkeypatch):
    def fail(prompt):
        raise llm.LLMError("Could not reach Ollama.")

    monkeypatch.setattr(fake_llm, "generate", fail)
    app = ask(upload(new_visitor()), "What is the refund window?")
    assert chat(app)[1] == ("assistant", "Could not reach Ollama.")
