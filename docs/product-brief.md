# Product brief: MustMeet

Status: working prototype. No customer has used it yet. Assumptions are marked, and the last section says how to test them.

## The problem

A public tender is often 30 to 100 pages. Somewhere in it are the conditions that decide whether a bid is read at all: an insurance limit, a certificate that must still be valid on the closing date, three references from the last five years. The buyer rejects a bid that fails one of them, whatever the rest of the bid says.

A bid manager usually handles this with a spreadsheet called a compliance matrix. One row per requirement, one column for the proof. Filling it means reading the tender line by line and then searching old bids, certificates and policies for each row. It is slow, it happens under a deadline, and the mistakes are expensive because they show up after the bid is sent.

Small and mid-size suppliers feel it most. They bid for the same contracts as large companies but often have no bid team.

## Who it is for

| Person | What they need to know | When |
|---|---|---|
| Bid manager at a supplier with 20 to 250 people | Is every requirement covered, and by which document? | The first two days after a tender arrives |
| Director who signs the bid | Is there anything that gets us rejected? | Before spending a week on writing |
| Expert who owns a policy or certificate | What exactly is missing from my document? | When the bid manager asks |

The first user is the bid manager. The other two receive what the bid manager exports.

## What it does

1. Reads the tender and lists each requirement with its page.
2. Sorts them into pass/fail conditions, service requirements and documents to hand in.
3. Looks for proof in the company's own files and shows the exact sentence and page.
4. Says whether an open pass/fail condition stands in the way of a bid.
5. Exports the matrix to Excel, where bid teams already work.

## Decisions and what they cost

| Decision | Why | What we give up |
|---|---|---|
| One job instead of a chat about any document | A bid manager does not know which question to ask. The list of requirements is the question. | People with other documents |
| A wrong "Proven" counts as the worst error | A false gap costs ten minutes of checking. A false "Proven" can cost the contract. | Some true proofs land in "Partly proven" or "Check by hand" |
| The model points to sentence numbers and never writes a quote | A quote must be word for word, or nobody can rely on it | The model cannot combine or shorten sentences |
| Rules find the requirements, the model only sorts them | Rules give the same list every time, and their misses can be studied | Requirements without a signal word are missed, so the rest of the tender stays readable in its own tab |
| Code compares dates | Small models are unreliable with dates, and expiry dates decide bids | Only common date formats are read |
| Fixed rules turn the matrix into the bid answer | A director will ask why, and the answer has to fit in one sentence | No weighting or win probability |
| Open model that runs on the user's computer | Tenders and company papers are confidential, and it costs nothing per check | Slower and less able than the largest hosted models |
| A person decides, and the export says who decided | The signature on the bid is a person's | No one-click bid |

## How we would know it works

| Measure | Why this one | Today |
|---|---|---|
| Share of "Proven" that is wrong | The error that loses contracts | Measured, see [evaluation](evaluation.md) |
| Requirements found on tenders the rules have not seen | A missing row is invisible to the user | Measured, see [evaluation](evaluation.md) |
| Statuses a person changes, per tender | Shows trust and where the model is weak | Visible in the export, not collected |
| Hours from tender to finished matrix | The value for the user | Not measured, needs real users |

## The market, briefly

Large proposal suites such as Loopio, Responsive and AutogenAI mainly help teams write and reuse answers. Newer tools such as Tender Aid and BidLens AI also read requirements, so extraction alone is not a difference worth claiming. What MustMeet bets on:

- It publishes its error rates, including the bad ones.
- It runs without sending documents to anyone.
- It is built around the pass/fail question, before the writing starts.

Loopio's 2026 survey of proposal teams reports about 33 hours per response at mid-size companies and an average win rate of 39%. These figures come from a search summary of [the report](https://link.loopio.com/hubfs/Content%20Pieces/FY26%20Trends%20Report/trends-report-2026-digital-Master.pdf). Open the original before quoting them.

## What we do not know yet

| Assumption | Cheapest test | It is wrong if |
|---|---|---|
| Small suppliers lose bids on formal points often enough to care | Interview five bid managers about their last three lost bids | Fewer than two mention one |
| They will accept a tool that is sometimes wrong if it shows its proof | Give three of them a finished matrix of their own tender and watch them check it | They redo the whole matrix by hand |
| Reading the tender is the slow part, not chasing colleagues for papers | Ask them to walk through the last matrix they made | Most of the time went into waiting |
| Running locally matters to the person who decides | Ask what happened the last time they wanted to use an online AI tool for work | Nobody had to ask for permission |

## Roadmap

**Now:** one tender, one company, matrix, proof, Excel.

**Next:** scanned PDFs, because many certificates are scans. A list of company documents that stays saved between tenders, with a warning before a certificate expires. Compare two versions of the same tender, because buyers publish corrections.

**Later:** shared work on one matrix, other languages, a first draft for the gaps.

**Not planned:** a win probability score. There is no data behind it, and it would distract from the pass/fail question.
