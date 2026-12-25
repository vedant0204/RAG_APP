"""Runs the real app script with a stand-in model."""

import time

import pytest
from conftest import FakeLLM, make_pdf
from streamlit.testing.v1 import AppTest

from mustmeet import llm as llm_module

TENDER = make_pdf("Cleaning contract\n\n1 Conditions\n\n1.1 The Bidder must have liability insurance.")


@pytest.fixture
def app(fake_models, monkeypatch):
    monkeypatch.setattr(llm_module, "get_llm", lambda: FakeLLM())
    return AppTest.from_file("../app.py", default_timeout=20)


def button(app, label):
    return next(b for b in app.button if b.label == label)


def wait_for_the_check(app):
    for _ in range(100):
        if not app.session_state.job.thread.is_alive():
            return app.run()
        time.sleep(0.05)
    raise AssertionError("the check did not finish")


def test_start_page(app):
    app.run()
    assert not app.exception
    assert button(app, "Check this tender").disabled
    assert "do not leave" in app.caption[0].value


def test_finished_example_opens_without_a_model(app):
    app.run()
    button(app, "Open a finished example").click().run()
    assert not app.exception
    assert app.session_state.example["finished"]
    button(app, "New check").click().run()
    assert "example" not in app.session_state


def test_check_uploaded_files(app):
    app.run()
    app.file_uploader[0].set_value(("tender.pdf", TENDER, "application/pdf"))
    app.file_uploader[1].set_value([("a.txt", b"We have insurance.", "text/plain")])
    app.run()
    button(app, "Check this tender").click().run()
    wait_for_the_check(app)
    assert not app.exception and not app.error
    review = app.session_state.job.review
    assert review.finished and len(review.requirements) == 1


def test_a_file_that_is_not_a_tender_gives_a_message(app):
    app.run()
    app.file_uploader[0].set_value(("![x](http://evil).txt", b"Hello there.", "text/plain"))
    app.file_uploader[1].set_value([("a.txt", b"We have insurance.", "text/plain")])
    app.run()
    button(app, "Check this tender").click().run()
    wait_for_the_check(app)
    assert "no requirements found" in app.error[0].value
    assert "![" not in app.error[0].value.replace(r"!\[", "")


def test_online_model_warns_about_confidential_files(app, monkeypatch):
    online = FakeLLM()
    online.is_local = False
    monkeypatch.setattr(llm_module, "get_llm", lambda: online)
    app.run()
    assert "Do not upload confidential documents" in app.warning[0].value


def test_missing_key_still_shows_the_example(app, monkeypatch):
    def broken():
        raise llm_module.LLMError("The online model is not set up: GOOGLE_API_KEY is missing.")

    monkeypatch.setattr(llm_module, "get_llm", broken)
    app.run()
    assert "GOOGLE_API_KEY" in app.error[0].value
    assert not button(app, "Open a finished example").disabled
    assert button(app, "Run the example live").disabled
