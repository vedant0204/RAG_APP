# RAG Chatbot with LangChain and Gemma

This project is a Retrieval-Augmented Generation (RAG)-based application that allows users to upload various document formats (**PDF, TXT, DOCX, MD**) and ask natural language questions. The system retrieves relevant content from the documents and generates human-like answers using a **local LLM (Gemma)**.

---

## Features

- Upload support for `.pdf`, `.txt`, `.docx`, and `.md` files.
- Automatic text extraction, chunking, and vectorization of content.
- Local vector database (**ChromaDB**) for similarity-based retrieval.
- Each browser session has its own documents, kept in memory and never shared with other users.
- Embedding with **all-MiniLM-L6-v2** (the ONNX version provided by Chroma, so PyTorch is not needed).
- Answer generation using **Gemma 2B** model running locally via **Ollama**.
- Source document name is shown along with the generated answer.
- Predefined responses for greetings and casual interactions.
- Weakly related text is filtered out before it reaches the model, to reduce unrelated answers.

---

## Tech Stack

| Component         | Description                                 |
|------------------|---------------------------------------------|
| LLM              | Gemma 2B via Ollama (Local)                  |
| Embedding Model  | all-MiniLM-L6-v2 (ONNX, via Chroma)         |
| Vector Store     | Chroma (local, in memory)                    |
| Text Splitter    | RecursiveCharacterTextSplitter               |
| UI Framework     | Streamlit (for file upload and chat interface) |
| RAG Framework    | LangChain                                    |

---

## How It Works

### 1. Document Upload and Chunking

- User uploads a document via Streamlit.
- Document is parsed and split into overlapping text chunks (~800 characters with 200 overlap).

### 2. Embedding and Storage

- Each chunk is embedded using MiniLM and stored in ChromaDB.
- The same file is only processed once per session. Documents are gone when the session ends.
- PDF page numbers are stored with each chunk.

### 3. Query Handling

- User submits a natural language query.
- If the whole message is a friendly phrase (e.g., “hi”, “thanks”), a predefined reply is given.
- Otherwise, the same embedding model vectorizes the question.

### 4. Retrieval and Answer Generation

- Up to 4 of the most relevant chunks are retrieved based on cosine similarity.
- Only chunks with a similarity of at least 0.2 are passed to the local Gemma model. If there are none, the app says it could not find an answer.
- The system also displays the source file name(s) associated with the answer.

---

## Directory Structure

```
RAG_APP/
│
├── app.py                     # Streamlit frontend
├── rag_logic.py               # Document handling, search and QA logic
├── llm.py                     # Language model interface (Ollama)
├── tests/                     # Automated tests
├── .github/workflows/         # Runs the tests on GitHub
├── requirements.txt           # Python dependencies
├── requirements-dev.txt       # Extra dependencies for the tests
```

---

## Installation

You need Python 3.11 or newer and [Ollama](https://ollama.com/download).

### 1. Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install Requirements

```bash
pip install -r requirements.txt
```

### 3. Start Ollama and Pull Gemma

```bash
ollama pull gemma:2b
```

### 4. Start the App

```bash
streamlit run app.py
```

---

## Settings

These environment variables are optional:

| Variable          | Default                       |
|-------------------|-------------------------------|
| `OLLAMA_MODEL`    | `gemma:2b`                    |
| `OLLAMA_BASE_URL` | Ollama's default local address |

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake language model, so Ollama is not needed. To also test with the real model, start Ollama and run:

```bash
RUN_OLLAMA_TESTS=1 pytest -m ollama -s
```

---

## Offline Use

Internet is needed for setup: installing packages, pulling Gemma, and downloading the MiniLM model (about 80 MB) the first time the app starts. After that, documents, search and answers all stay on your machine, and no API keys are needed.
