from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import llm
import rag_logic

APP = str(Path(__file__).parent.parent / "app.py")
REFUND = b"The refund window is thirty days after purchase."


@pytest.fixture
def new_visitor(fake_models, fake_llm, monkeypatch, tmp_path):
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


def click(app, label):
    next(button for button in app.button if button.label == label).click()
    return run(app)


def chat(app):
    return [(m.name, m.markdown[0].value) for m in app.chat_message]


def test_upload_then_ask(new_visitor, tmp_path):
    app = ask(upload(new_visitor()), "What is the refund window?")
    assert chat(app) == [
        ("user", "What is the refund window?"),
        ("assistant", "A fake answer."),
    ]
    assert app.expander[0].label == "Sources: policy.txt"
    assert REFUND.decode() in app.expander[0].code[0].value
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


def test_sample_document_and_example_question(new_visitor, fake_llm):
    app = new_visitor()
    click(app, "Use a sample document")
    assert app.session_state.store.file_names == ["sample_handbook.md"]
    click(app, "How many days of annual leave do staff get?")
    assert chat(app)[1] == ("assistant", "A fake answer.")
    assert "26 days" in fake_llm.prompts[0]


def test_clear_chat_keeps_the_documents(new_visitor):
    app = ask(upload(new_visitor()), "What is the refund window?")
    click(app, "Clear chat")
    assert chat(app) == []
    assert app.session_state.store.file_names == ["policy.txt"]


def test_privacy_warning_only_with_the_online_model(new_visitor, fake_llm):
    assert not new_visitor().warning
    fake_llm.is_local = False
    assert "Do not upload private documents" in new_visitor().warning[0].value


def test_missing_online_key_shows_a_message(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    app = run(AppTest.from_file(APP, default_timeout=30))
    assert "GOOGLE_API_KEY" in app.error[0].value


def test_bad_file_shows_an_error(new_visitor):
    app = upload(new_visitor(), "broken.pdf", b"not a pdf")
    assert "broken.pdf" in app.sidebar.error[0].value


def test_image_link_in_a_file_name_is_not_active(new_visitor):
    app = upload(new_visitor(), "![x](https:example.com).txt", b" ")
    assert "![" not in app.sidebar.error[0].value


def test_failed_model_download_shows_a_message(new_visitor, monkeypatch):
    def fail():
        raise OSError("no connection")

    monkeypatch.setattr(rag_logic, "get_embeddings", fail)
    assert "could not be loaded" in new_visitor().error[0].value


def test_model_failure_shows_a_message_instead_of_crashing(new_visitor, fake_llm, monkeypatch):
    def fail(prompt):
        raise llm.LLMError("Could not reach Ollama.")

    monkeypatch.setattr(fake_llm, "generate", fail)
    app = ask(upload(new_visitor()), "What is the refund window?")
    assert chat(app)[1] == ("assistant", "Could not reach Ollama.")
