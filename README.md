# MustMeet

**Know what you can prove before you say yes.**

Tenders, customer security reviews, grant calls and supplier codes are all the same thing: a long list of demands. MustMeet finds each demand, looks for the proof in your own documents and shows the exact sentence and page. Where there is no proof, or the proof does not fit, it says so and builds an action plan.

![The front page: a storm of tender pages calms down, the 39 demands line up, a certificate that ends too early comes forward, and everything lands in the app](docs/story.webp)

It costs nothing to run. The quick check works inside the browser without any AI. The full check uses Gemma 4, an open model, on your own computer, so confidential files stay there.

This repository also holds [Anywhen](globe/README.md), a separate project: a globe that goes to any place and any time, from old empires to a stadium seen from above.

## What it does

| | |
|---|---|
| **Your files as they are** | PDF, Word, Excel and text. An Excel questionnaire becomes one requirement per question. |
| **One clear answer** | Go, go with changes, your call, or not ready. Fixed rules decide it, so it can be explained in one sentence. |
| **A map of all demands** | One block per requirement, coloured by status. Tall blocks are pass or fail. |
| **Proof, word for word** | The AI points at sentence numbers and code copies the sentence. The AI cannot write a quote. |
| **Dates and numbers by code** | £3 million of cover when £5 million is asked, or a certificate that ends before the deadline, is a conflict whatever the AI says. |
| **Action plan** | Owners, dates counted back from the deadline, a ready message to the colleague who can help, and a question to the buyer. |
| **Draft answers** | A short answer for each proven requirement, shown next to its source. |
| **Papers that run out** | Every certificate and insurance with an end date, set against the deadline and the start. |
| **Add proof and check again** | New files go in, decisions and notes stay. |
| **Excel export** | The full compliance matrix, with who decided each status. |

![The overview of a finished check: the bid is not ready, every requirement is a coloured block, and the most serious points come first](docs/result.png)

## Who uses it for what

| Job | Who has it | Sample in the app |
|---|---|---|
| Tender or RFP | Bid managers | An IT service desk for a city council, and campus catering |
| Customer security review | Software sales and security teams | A payroll software company and a bank |
| Grant or funding call | Charities and research offices | A village hall and an energy fund |
| Supplier code or audit | Factories and quality managers | A textile factory and a fashion group |
| Any other list of rules | Whoever has to sign it | Your own files |

All companies in the samples are invented. The website has a [case study](web/pages/case-study.html) about the problem, with three real bids that were thrown out over one detail. The [product brief](docs/product-brief.md) covers the users, the decisions behind the product and what is still unproven about the idea.

## How often it is right

The worst mistake is a wrong "Proven", because nobody looks at it again. So that is the main number.

| Test | Result with Gemma 4 E4B |
|---|---|
| Wrong "Proven" on real contracts, judged by other people | 4 of 80 |
| Existing proof found on the same contracts | 23 of 40 |
| Demands found in a real EU tender the rules had never seen | 23 of 29 |
| Status right at the first run, 4 sample cases with invented companies | 68 of 75 |

It is careful: it would rather say "Partly proven" than claim something that is not there. That is why it finds only 23 of 40 existing proofs on the contracts.

How this was measured, what went wrong and what the numbers do not show: [docs/evaluation.md](docs/evaluation.md).

## How it works

```mermaid
flowchart TD
    T[The list of demands: PDF, Word, Excel or text] --> R[Rules pick each sentence with a duty or condition]
    R --> K[Gemma 4 sorts them: pass/fail, commitment, to send, or no demand]
    R -->|not picked| X[Rest of the text, for a person to skim]
    C[Your documents] --> S[Numbered sentences]
    K --> H[Search by meaning and by words, then re-rank]
    S --> H
    H --> J[Gemma 4 chooses a status and points at sentence numbers]
    J --> D[Code copies the sentences, compares dates and numbers, rejects invalid answers]
    D --> M[Answer, map, action plan, draft answers, Excel]
    P[Person] -->|corrects| M
```

The website runs the same Python code. [Pyodide](https://pyodide.org) loads it inside the browser, so the quick check needs no server.

## Run it

You need Python 3.11 or newer. For the AI check you also need [Ollama](https://ollama.com/download) and about 10 GB of free disk space.

```bash
pip install -r requirements.txt
```

```bash
ollama pull gemma4:e4b
```

```bash
python -m mustmeet
```

Open the address it prints. The first AI check also downloads two small search models (about 170 MB). After that everything works offline. Without Ollama, the quick check and all samples still work.

## Put it online

GitHub Pages hosts the website for free, with the quick check inside it. In the repository, open **Settings > Pages** and choose **GitHub Actions** as the source. Then start **Actions > Website > Run workflow**. Later changes to `main` are published on their own.

To build it yourself:

```bash
python -m mustmeet.website dist
```

Some hosts refuse Word files. With `--no-word-files`, the samples use text files instead.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `google` |
| `OLLAMA_MODEL` | `gemma4:e4b` | Any model installed in Ollama |
| `OLLAMA_BASE_URL` | Ollama's local address | Where Ollama runs |
| `GOOGLE_API_KEY` | none | Needed for `google`. Keep it out of the code. |
| `GOOGLE_MODEL` | `gemma-4-26b-a4b-it` | Hosted model |

With `google`, text from the documents goes to Google, which may use it to improve its products on the free plan. This option is covered by automated tests with a simulated reply. It has not been tried with a real key.

## Tests

```bash
pip install -r requirements-dev.txt
```

```bash
pytest
```

```bash
node --test tests/rules.test.mjs
```

`tests/browser.mjs` opens the built website in a real browser, plays the moving story, checks that people who do not want movement get pictures, uploads files, runs a check, changes a decision, reloads and downloads the Excel file. GitHub runs all three on every pull request.

`tools/pictures.mjs` takes every picture of the website from the app itself. Run it after a change of the design.

## Limits

- Scanned PDFs do not work, because there is no text recognition.
- English only.
- The AI misjudges some requirements. Read the quote before you rely on a status.
- Checks are saved in one browser. There are no accounts and no shared work.
- No customer has used it yet.
- This is not legal advice.

## Files

| Path | Purpose |
|---|---|
| `web/` | The website and the app |
| `mustmeet/documents.py` | Reads files into paragraphs, lists, tables and sentences with pages |
| `mustmeet/requirements.py` | Finds and sorts the demands |
| `mustmeet/search.py` | Finds the passages that may contain proof |
| `mustmeet/evidence.py`, `numbers.py` | Status, quotes, dates and numbers |
| `mustmeet/answers.py` | Draft answers |
| `mustmeet/quick.py` | The check without AI |
| `mustmeet/review.py` | Runs one check from start to finish |
| `mustmeet/server.py`, `website.py` | The local program and the website build |
| `examples/` | Five invented cases with company documents |
| `eval/` | Answer keys, measuring scripts and results |

Moving story on the front page: three.js (MIT). Fonts: Host Grotesk and Source Serif 4 (SIL Open Font License). Excel export: write-excel-file (MIT). Browser engine: Pyodide (MPL 2.0) and pypdf (BSD).
