# Sir Reads-a-Lot

Ask questions about your own documents and see the file, page and text behind each answer. It is a retrieval-augmented generation (RAG) app that can run entirely on your computer with an open Gemma model.

![A question about a PDF manual, answered with its source page](docs/answer.png)

## What it does

- Reads PDF, Word, Markdown and text files.
- Finds the right passage by meaning **and** by exact words, so codes such as `E-47` work too.
- Shows the file, the PDF page and the exact text the answer is based on.
- Says so when the documents do not contain the answer.
- Keeps each visitor's documents separate, in memory only. They are gone when the session ends.
- Runs locally with Ollama, or online with a Gemma model hosted by Google.

![The start screen with example questions](docs/start.png)

## How it works

```mermaid
flowchart TD
    subgraph Adding a document
        A[PDF, Word, Markdown or text] --> B[Split into chunks of about 800 characters]
        B --> C[(Chroma: MiniLM embeddings, one collection per visitor)]
        B --> D[Chunk text with file name and page]
    end
    subgraph Answering a question
        Q[Question] --> V[Search by meaning: top 20]
        Q --> K[Search by words, BM25: top 20]
        C --> V
        D --> K
        V --> M[Merge the two lists]
        K --> M
        M --> R[Re-rank with a cross-encoder]
        R -->|weak matches removed| P[Best 4 chunks and the question]
        R -->|nothing relevant| N[Say that no answer was found]
        P --> G[Gemma, local or hosted]
        G --> S[Answer with file, page and text]
    end
```

## Results

Measured on 41 fixed questions about nine fictional documents. The documents can answer 33 of the questions and cannot answer the other 8. Several documents are deliberately similar, such as manuals for two models of the same product.

**Search: is the right passage found?**

| Version | In the top 4 | Ranked first | Unanswerable questions stopped before the model |
|---|---|---|---|
| Before: meaning only | 29 / 33 | 22 / 33 | 1 / 8 |
| + file name added to each chunk | 31 / 33 | 27 / 33 | 1 / 8 |
| + word search (BM25) | **33 / 33** | 29 / 33 | 0 / 8 |
| + re-ranking (used by the app) | 31 / 33 | **31 / 33** | **4 / 8** |

Re-ranking also removes weak matches. That stops half of the unanswerable questions early, but it wrongly removed the right passage for two others.

**Answers: is the reply correct?**

| Version and model | Answerable | Correctly says "not in the documents" |
|---|---|---|
| Before, `gemma:2b` | 15 / 33 | 8 / 8 |
| Now, `gemma:2b` | **24 / 33** | **8 / 8** |
| Now, `gemma3:1b` | 28 / 33 | 4 / 8 |
| Now, `gemma3:4b` | **30 / 33** | 6 / 8 |

What this showed:

- Better search was not enough. With a strict "say I don't know" prompt, `gemma:2b` kept refusing even when the answer was in front of it. A simpler prompt worked better.
- `gemma3:1b` answers more questions than `gemma:2b` but invents facts, such as a price that is in no document.
- `gemma:2b` is the default because it never invented an answer to the unanswerable questions. `gemma3:4b` is the better choice if you can spare 3.3 GB of memory and check the sources.

How far to trust these numbers: the test set is small and was written for this project. Settings were chosen on 20 separate tuning questions, not on these. An answer counts as correct if it contains the expected fact, so a few counted answers also include a wrong extra detail. Scores can move by one between runs. All answers are in [`eval/results`](eval/results).

Run it yourself with `python eval/run.py`, and add `--answers` to include the language model.

## Run it on your computer

You need Python 3.11 or newer and [Ollama](https://ollama.com/download).

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull gemma:2b
streamlit run app.py
```

The first start downloads two small search models (about 170 MB in total). After setup, documents, search and answers all stay on your computer, and no API key is needed.

## Put it online

The app can run for free on [Streamlit Community Cloud](https://share.streamlit.io) with a Gemma model on Google's API:

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. On Streamlit Community Cloud, choose **Create app** and select this repository, the `main` branch and `app.py`.
3. Under **Advanced settings**, choose Python 3.12 and paste this into **Secrets**:

   ```toml
   LLM_PROVIDER = "google"
   GOOGLE_API_KEY = "your key"
   ```

In this mode, parts of the uploaded documents are sent to Google, and the app warns visitors about it. Never commit the key to the repository.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `google` |
| `OLLAMA_MODEL` | `gemma:2b` | Any model installed in Ollama |
| `OLLAMA_BASE_URL` | Ollama's local address | Where Ollama is running |
| `GOOGLE_API_KEY` | none | Needed when `LLM_PROVIDER` is `google` |
| `GOOGLE_MODEL` | `gemma-4-26b-a4b-it` | Hosted model |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake language model, so Ollama is not needed. GitHub Actions runs them on every pull request, plus one check of the whole app with a real model. To run that check yourself, start Ollama and use `RUN_OLLAMA_TESTS=1 pytest -m ollama -s`.

## Limits

- Scanned PDFs are not supported, because there is no text recognition.
- Each question is answered on its own; the app does not remember earlier questions in the chat.
- Summaries read only the first part of the latest document.
- One session can hold about 900,000 characters of text.
- Small models still make mistakes. Check the source text shown under each answer.

## Files

| Path | Purpose |
|---|---|
| `app.py` | Streamlit chat screen |
| `rag_logic.py` | Loading files, storing chunks, building answers |
| `search.py` | BM25, merging of results, re-ranking |
| `llm.py` | Language models: Ollama and Google |
| `eval/` | Test documents, questions and the measuring script |
| `tests/` | Automated tests |
