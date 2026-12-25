import sys
from pathlib import Path

import streamlit as st

from llm import LLMError, get_llm
from rag_logic import (
    SUPPORTED_TYPES,
    DocumentError,
    DocumentStore,
    answer_question,
    source_label,
)

SAMPLE = Path(__file__).parent / "samples" / "sample_handbook.md"
SAMPLE_QUESTIONS = [
    "How many days of annual leave do staff get?",
    "Can nurses work from home?",
    "What is the car travel refund per kilometre?",
]

st.set_page_config(page_title="Sir Reads-a-Lot", page_icon=":material/menu_book:")


def safe(text):
    """Make untrusted text safe for st.markdown and similar.

    Streamlit already escapes HTML. This also stops images, which would let a
    document or file name make the browser contact another website.
    """
    return text.replace("![", r"!\[").replace("$", r"\$")


def show_message(message):
    with st.chat_message(message["role"]):
        st.markdown(safe(message["text"]))
        if message["excerpts"]:
            with st.expander(safe("Sources: " + "; ".join(message["sources"]))):
                for label, excerpt in message["excerpts"]:
                    st.caption(safe(label))
                    st.code(excerpt, language=None, wrap_lines=True)


def add_file(name, content):
    try:
        with st.spinner("Reading your document..."):
            store.add_file(name, content)
    except DocumentError as error:
        st.sidebar.error(safe(str(error)))


try:
    llm = get_llm()
except LLMError as error:
    st.error(str(error))
    st.stop()

# Each browser session gets its own documents and chat
if "store" not in st.session_state:
    with st.spinner("Getting ready. The first start downloads two small models..."):
        try:
            st.session_state.store = DocumentStore()
        except Exception as error:  # downloads can fail in many ways
            print(f"Could not load the search models: {error!r}", file=sys.stderr)
            st.error("The search models could not be loaded. Check the internet connection.")
            st.stop()
    st.session_state.messages = []
store = st.session_state.store

# --- Sidebar ---

with st.sidebar:
    st.header("Your documents")
    uploaded_file = st.file_uploader("Add a PDF, Word, text or Markdown file", SUPPORTED_TYPES)
    if uploaded_file:
        # Streamlit reruns this script on every action; add_file skips known files
        add_file(uploaded_file.name, uploaded_file.getvalue())
    if st.button("Use a sample document", disabled=SAMPLE.name in store.file_names):
        add_file(SAMPLE.name, SAMPLE.read_bytes())
        st.rerun()

    if store.file_names:
        st.caption("Ready to answer questions about:")
        for name in store.file_names:
            st.text(name)

    st.divider()
    if llm.is_local:
        st.caption(f"Answers come from {llm.model}, running on this computer.")
    else:
        st.warning(
            "Do not upload private documents. Parts of them are sent to Google "
            f"to answer your questions with {llm.model}, and Google may use them "
            "to improve its products."
        )
    if st.session_state.messages and st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# --- Chat ---

st.title("Sir Reads-a-Lot")
st.caption("Ask questions about your documents and see where each answer comes from.")

# chat_input returns the question once, so a rerun does not ask it again
query = st.chat_input("Ask about your documents")

if not st.session_state.messages and not query:
    if not store.file_names:
        st.info("Add a document in the sidebar to start, or use the sample document.")
    elif store.file_names == [SAMPLE.name]:
        st.write("Try one of these:")
        for question in SAMPLE_QUESTIONS:
            if st.button(question):
                query = question

for message in st.session_state.messages:
    show_message(message)

if query:
    question = {"role": "user", "text": query, "sources": [], "excerpts": []}
    show_message(question)
    reply = {"role": "assistant", "sources": [], "excerpts": []}
    try:
        with st.spinner("Thinking..."):
            answer = answer_question(query, store, llm)
        reply["text"] = answer.text
        reply["sources"] = answer.sources
        reply["excerpts"] = [
            (source_label(chunk), chunk.page_content) for chunk in answer.chunks
        ]
    except LLMError as error:
        reply["text"] = str(error)
    st.session_state.messages += [question, reply]
    st.rerun()  # draw the finished chat, without the example questions
