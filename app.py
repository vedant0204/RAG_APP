import streamlit as st

from llm import LLMError, get_llm
from rag_logic import SUPPORTED_TYPES, DocumentError, DocumentStore, answer_question

st.set_page_config(page_title="Sir Reads-a-Lot", layout="wide")

st.markdown("""
    <style>
        /* Page background and font */
        body {
            background-color: #1e1e1e;
            color: #ffffff;
        }

        /* Centered Title */
        .main-title {
            font-size: 48px;
            font-weight: bold;
            text-align: center;
            color: #f0f0f0;
            margin-top: 20px;
        }

        .subtitle {
            font-size: 18px;
            text-align: center;
            color: #cccccc;
            margin-bottom: 30px;
        }
    </style>
""", unsafe_allow_html=True)


def show_message(role, text):
    """Show untrusted text. HTML stays escaped, and images are not loaded."""
    text = text.replace("![", r"!\[").replace("$", r"\$")
    st.chat_message(role).markdown(text)


# Each browser session gets its own documents and chat
if "store" not in st.session_state:
    with st.spinner("Getting ready (the first start downloads a small model)..."):
        st.session_state.store = DocumentStore()
    st.session_state.messages = []
store = st.session_state.store

# Sidebar Upload
st.sidebar.title("Upload Your Document")
st.sidebar.markdown("Supported formats: " + ", ".join(f".{t}" for t in SUPPORTED_TYPES))

uploaded_file = st.sidebar.file_uploader(
    "Choose a file", type=SUPPORTED_TYPES, label_visibility="collapsed"
)

if uploaded_file:
    # Streamlit reruns this script on every action; add_file skips known files
    try:
        with st.spinner("Reading your document..."):
            store.add_file(uploaded_file.name, uploaded_file.getvalue())
    except DocumentError as error:
        st.sidebar.error(str(error))

if store.file_names:
    st.sidebar.success("Ready to answer questions about:")
    for name in store.file_names:
        st.sidebar.text(name)

# Title and Subtitle
st.markdown('<div class="main-title">Sir Reads-a-Lot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Your intelligent assistant for document-based queries</div>',
    unsafe_allow_html=True,
)

# Chat
for role, text in st.session_state.messages:
    show_message(role, text)

# chat_input returns the question once, so a rerun does not ask it again
query = st.chat_input("How can I assist you today?")
if query:
    show_message("user", query)
    try:
        with st.spinner("Thinking..."):
            answer = answer_question(query, store, get_llm())
        reply = answer.text
        if answer.sources:
            reply += "\n\n**Sources:** " + ", ".join(answer.sources)
    except LLMError as error:
        reply = str(error)
    show_message("assistant", reply)
    st.session_state.messages += [("user", query), ("assistant", reply)]
