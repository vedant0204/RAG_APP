# How MustMeet is measured

Four questions matter to someone who relies on the matrix:

1. Does the app find the requirements? A missing row is invisible.
2. When it says "Proven", is that true? A wrong "Proven" can cost the contract, so this is the main number.
3. When there is proof, does it find it?
4. Is the quote the right one?

There are three main tests, because no single one answers all four fairly.

| Test | Who wrote the texts | Who wrote the answers | What it measures |
|---|---|---|---|
| A. Five sample cases | Invented for this project | The author of the code | The whole app, start to finish |
| B. Real EU tenders | EU bodies | The author of the code | Finding requirements |
| C. Contracts | Real companies | Other people (ContractNLI) | Verdicts and quotes |

"The author of the code" is an AI coding assistant working with the owner of this repository. No bid professional has checked the answer keys. That is the biggest weakness of tests A and B.

## Results

### A. Sample cases, first run

Model: Gemma 4 E4B. "Demands found" and "status right" are counted against the answer key. "Wrong Proven" counts only demands that are really not proven.

| Sample | Demands found | Status right | Wrong "Proven" | Right sentence |
|---|---|---|---|---|
| Council tender, IT service desk | 38 of 38 | 30 of 32 | 1 of 16 | 26 of 28 |
| Bank security review, payroll software | 17 of 17 | 14 of 15 | 0 of 6 | 14 of 14 |
| Energy grant, village hall | 16 of 16 | 14 of 14 | 0 of 3 | 13 of 13 |
| Supplier code, textile factory | 16 of 16 | 10 of 14 | 1 of 4 | 12 of 12 |
| University tender, catering | 23 of 23 | 20 of 20 | 0 of 10 | 19 of 19 |

The catering case was used for tuning, so it is not a test. Both wrong "Proven" were about time. In the supplier code case the model accepted an audit from 12 February 2026 for "in the last 12 months", with a deadline in April 2027. In the council case it accepted a plan that was "last tested in March 2024" for a yearly test, with a deadline in February 2027. Rules now count back from the deadline in both situations. The samples in the app come from later runs, so they do not show these two mistakes.

With the smaller E2B model, the council tender had 26 of 32 statuses right and 3 of 16 wrong "Proven". The larger 12B model did not finish it: Ollama stopped in the middle, on a machine of GitHub without a graphics card.

The full first and second scores, with every wrong answer and the model's reason, are in [`samples.json`](../eval/results/samples.json).

### B. Real EU tenders

Rules only, no model.

| Tender | Demands | Found at first look | Found after fixing the rules |
|---|---|---|---|
| European Schools: nursery and school supplies (BSGEE-2024-012) | 29 | 23 | 27 |
| European Commission: road safety observatory (EC-MOVE/2026/OP/0001) | 26 | 22 | 24 |
| European Maritime Safety Agency: equipment service (EMSA/2026/CPN/0010) | 27 | 19 | 27 |

### C. Contracts

120 questions from the test part of ContractNLI, 40 for each right answer (proven, contradicted, not mentioned).

| Model | Wrong "Proven" | Proof found | Right sentence | All answers right |
|---|---|---|---|---|
| Gemma 4 E2B | 19 of 80 | 27 of 40 | 46 of 65 | 59 of 120 |
| Gemma 4 E4B | 4 of 80 | 23 of 40 | 51 of 66 | 62 of 120 |

"All answers right" looks low because the app has more statuses than the data. "Partly proven" always counts as wrong here, even where it is a sensible answer.

On 60 questions from the development part, the 12B model had 44 right and 6 of 40 wrong "Proven". E4B had 35 right and 5 of 40. The larger model finds more, but it is not more careful, and it needs several times as long.

### D. The quick check without AI

On all 5 sample cases it found 110 of 110 demands. The right sentence was among the two it shows in 72 of 86 cases. It reported 13 conflicts from dates and numbers, and 12 of them were right. These cases were also used to build the rules, so expect less on your own files.

### E. The AI check inside the browser

There the search compares words only, because the two search models are too large for a web page.

| Sample | Status right, full search | Status right, words only | Wrong "Proven", words only |
|---|---|---|---|
| Bank security review, payroll software | 14 of 15 | 14 of 15 | 0 of 6 |
| Energy grant, village hall | 14 of 14 | 13 of 14 | 0 of 3 |
| Supplier code, textile factory | 11 of 14 | 11 of 14 | 0 of 4 |

The company files in these cases are short. With hundreds of pages the difference may be larger. That is not tested.

## Rules that keep the numbers honest

- The answer keys were written before the model or the rules ran on those texts.
- Prompts and rules were tuned on the university catering case and on the development part of ContractNLI. The other samples and the ContractNLI test part were run after that.
- The table shows the first run of each sample. Later runs are saved separately.
- For the real tenders, the published score is the first look. The misses were then used to improve the rules, so the later score is shown separately and is flattering.
- Every answer is saved in [`eval/results`](../eval/results), including the wrong ones.

## Ideas that were tested and dropped

**A second check of every "Proven".** The model saw only the requirement and the quote, and had to confirm the proof. On the catering tender it rejected 8 of 10 correct proofs. On contract questions it kept 2 of 6 correct and 1 of 5 wrong answers. It would have hidden most real proof to catch a few errors.

**A sceptical version of that check.** Told to look for a reason to say no, the model rejected all 7 answers it was shown. Five of them were correct.

## Run it yourself

With Ollama running:

```bash
python -m eval.run council_it --output eval/results/council_it.json
```

```bash
python -m eval.quick --output eval/results/quick.json
```

```bash
python -m eval.real_tenders --output eval/results/real_tenders.json
```

```bash
python -m eval.contracts test --per-label 40 --output eval/results/contracts.json
```

The same scripts run on GitHub under **Actions > Evaluation**. Results can differ by a few answers between machines.

ContractNLI: Yuta Koreeda and Christopher D. Manning, 2021, [stanfordnlp.github.io/contract-nli](https://stanfordnlp.github.io/contract-nli/), CC BY 4.0. The EU tenders come from [this collection](https://huggingface.co/datasets/tmskss/eu-tenders-with-questions-for-agentic-checklist-filling). Both are downloaded when the scripts run and are not copied here.
