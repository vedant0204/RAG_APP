"""The real app with the real embedding model and a real Ollama model.

This checks that the whole app works: the right text is found and the model
replies. It only reports whether the model's answer was correct, because a small
model can misread correct text. On the first run, gemma:2b said the router time
was not specified although that sentence was in its prompt.

Run with: RUN_OLLAMA_TESTS=1 pytest -m ollama -s
"""

import os
from pathlib import Path

import pytest
from conftest import make_docx, make_pdf
from streamlit.testing.v1 import AppTest

pytestmark = [
    pytest.mark.ollama,
    pytest.mark.skipif(
        os.getenv("RUN_OLLAMA_TESTS") != "1", reason="set RUN_OLLAMA_TESTS=1 to run"
    ),
]

FILES = [
    ("leave.txt", b"Annual leave: staff receive 25 days of paid holiday each year."),
    ("bread.md", b"# Bread recipe\n\nBake the bread in the oven at 230 degrees for 35 minutes."),
    ("library.docx", make_docx("The town library was opened in 1987 by the mayor.")),
    ("router.pdf", make_pdf("Router manual.", "Hold the reset button for 12 seconds to reset the router.")),
]
QUESTIONS = [
    ("How many days of paid holiday do staff receive?", "leave.txt", "25"),
    ("How many minutes should the bread bake?", "bread.md", "35"),
    ("When was the town library opened?", "library.docx", "1987"),
    ("How long do I hold the button to reset the router?", "router.pdf", "12"),
]


def test_real_app_replies_from_all_four_file_types():
    app = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=300)
    app.run()
    for name, content in FILES:
        app.file_uploader[0].upload(name, content).run()
        assert not app.exception
    assert app.session_state.store.file_names == [name for name, _ in FILES]

    correct = 0
    for question, source, expected in QUESTIONS:
        best = app.session_state.store.search(question)[0]
        assert best.metadata["source"] == source
        assert expected in best.page_content

        app.chat_input[0].set_value(question).run()
        assert not app.exception
        reply = app.chat_message[-1].markdown[0].value
        # Only replies written by the model carry a source line.
        text, _, sources = reply.partition("\n\n**Sources:** ")
        assert text.strip()
        assert source in sources
        found = expected in text
        correct += found
        print(f"\nQ: {question}\nA: {reply}\nContains '{expected}': {found}")
    print(f"\nModel answers containing the expected fact: {correct} of {len(QUESTIONS)}")
