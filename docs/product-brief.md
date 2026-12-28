# Product brief: MustMeet

Status: working prototype. No customer has used it yet. Assumptions are marked, and the last section says how to test them.

## The problem

Companies are often handed a long list of demands and asked to say yes. A public tender, a bank's security requirements, the rules of a grant, a big customer's supplier code. Somewhere in the list are the points that decide everything: an insurance limit, a certificate that must still be valid on the closing date, a promise to report an incident within 24 hours.

The usual tool is a spreadsheet. Bid teams call it a compliance matrix: one row per requirement, one column for the proof. Filling it means reading the list line by line and then searching old bids, certificates and policies for each row. It is slow, it happens under a deadline, and mistakes show up after the answer is sent.

It really happens. Three bids that courts looked at:

| What was wrong | What happened |
|---|---|
| A supplier registration was not active on the day of the offer (CGS-ASP Security, US Department of State) | Excluded. The company lost at the [audit office](https://www.gao.gov/products/b-420497) and in [court](https://law.justia.com/cases/federal/district-courts/federal-claims/cofce/1:2022cv00237/45104/41/) in 2022 |
| Case studies were missing in the upload and came by email after the deadline (J B Leadbitter, Devon County Council) | Not considered. The [High Court](https://www.pinsentmasons.com/out-law/news/council-rejection-of-bungled-electronic-tender-was-fair-says-high-court) agreed with the council in 2009 |
| 3 of 133 prices were above the limit, one of them worth £600 a year (Optima Health, UK Department for Work and Pensions) | Excluded. Optima lost in 2024 and won at the [Court of Appeal](https://www.bailii.org/ew/cases/EWCA/Civ/2025/127.html) in February 2025, because the rules were not clear |

We found no trustworthy count of how many bids fail this way.

Small and mid-size companies feel it most. They face the same lists as large companies but often have no team for them.

## Who it is for

| Person | What they need to know | When |
|---|---|---|
| Bid manager at a supplier with 20 to 250 people | Is every requirement covered, and by which document? | The first two days after a tender arrives |
| Director who signs the bid | Is there anything that gets us rejected? | Before spending a week on writing |
| Expert who owns a policy or certificate | What exactly is missing from my document? | When the bid manager asks |

The first user is the bid manager, because tenders have hard deadlines and pass/fail rules, so the value is easiest to see there. The same engine then serves three neighbours with the same job:

| Next user | Their list | What is different |
|---|---|---|
| Security or sales engineer at a software company | A customer's security requirements | The same proof is reused for every customer, so saved company documents matter more |
| Fundraiser at a charity or research office | A grant call | Fewer demands, more papers to send |
| Quality manager in a factory | A supplier code or audit list | Proof is spread over registers and logs, and dates matter |

Samples for all four are in the app. Whether the neighbours want it is an assumption, see below.

## What it does

1. Reads the list and shows each requirement with its page.
2. Sorts them into pass/fail conditions, commitments and papers to send.
3. Looks for proof in the company's own files and shows the exact sentence and page.
4. Compares dates and numbers by code.
5. Gives one answer at the top: go, go with changes, your call, or not ready.
6. Turns the gaps into an action plan with owners, dates and ready messages.
7. Drafts answers for what is proven, and lists papers that are about to run out.
8. Exports the matrix to Excel, where these teams already work.

## Decisions and what they cost

| Decision | Why | What we give up |
|---|---|---|
| One job instead of a chat about any document | A bid manager does not know which question to ask. The list of requirements is the question. | People who only want to ask their files a question |
| A quick check without AI comes first | A visitor sees a result with their own files in seconds, with nothing to install and nothing leaving the browser | It can only point at sentences, so it never says "Proven" |
| A wrong "Proven" counts as the worst error | A false gap costs ten minutes of checking. A false "Proven" can cost the contract. | Some true proofs land in "Partly proven" or "Check by hand" |
| The model points to sentence numbers and never writes a quote | A quote must be word for word, or nobody can rely on it | The model cannot combine or shorten sentences |
| Rules find the requirements, the model only sorts them | Rules give the same list every time, and their misses can be studied | Requirements without a signal word are missed, so the rest of the tender stays readable in its own tab |
| Code compares dates and numbers | Small models are unreliable with both, and they decide bids | Only common formats and units are read |
| Drafts may only repeat facts from the quotes | An answer with an invented number is worse than an empty field | Short, plain answers, and each one still needs a reader |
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
- One engine covers several kinds of lists, so a company can use the same saved documents for tenders and security reviews.

Loopio's 2026 survey of 1,533 companies reports 33 hours per response on average (27 at small, 39 at the largest companies), an average win rate of 39%, and that half of the teams name capacity as a top problem. Loopio sells software to these teams. [Press release](https://www.businesswire.com/news/home/20260311267176/en/New-Loopio-Research-Finds-AI-Adoption-and-Leadership-Expectations-Are-Climbing-as-RFP-Revenue-Influence-Reaches-a-Five-Year-High), [report](https://link.loopio.com/hubfs/Content%20Pieces/FY26%20Trends%20Report/trends-report-2026-digital-Master.pdf).

The survey and the court cases were read as excerpts from a search tool, not as full documents. Open the originals before quoting them.

## What we do not know yet

| Assumption | Cheapest test | It is wrong if |
|---|---|---|
| Small suppliers lose bids on formal points often enough to care | Interview five bid managers about their last three lost bids | Fewer than two mention one |
| They will accept a tool that is sometimes wrong if it shows its proof | Give three of them a finished matrix of their own tender and watch them check it | They redo the whole matrix by hand |
| Reading the tender is the slow part, not chasing colleagues for papers | Ask them to walk through the last matrix they made | Most of the time went into waiting |
| Security, grant and audit teams have the same problem as bid teams | Show each sample to three people with that job | They say their list is short or their proof is already in one place |
| Running locally matters to the person who decides | Ask what happened the last time they wanted to use an online AI tool for work | Nobody had to ask for permission |

## Roadmap

**Now:** five kinds of lists, saved company documents, proof, action plan, draft answers, expiry dates, Excel.

**Next:** scanned PDFs, because many certificates are scans. Filling in the customer's own Excel questionnaire, because many security reviews arrive that way. Comparing two versions of the same list, because buyers publish corrections.

**Later:** shared work on one check, other languages.

**Not planned:** a win probability score. There is no data behind it, and it would distract from the pass/fail question.

## How it could make money

The software in this repository is free. If interviews confirm the need, these are the options worth testing, in this order:

| Option | Who pays | Why it might work | Main risk |
|---|---|---|---|
| Hosted version for teams, paid per month | Companies with several lists a month | Shared checks, saved documents, no installation | Confidential files leave the company, which removes one of today's advantages |
| Installed in the company's own network, paid per year | Larger and regulated companies | Files stay inside | Long buying process, needs support |
| Done-for-you check at a fixed price | Small companies with one important bid | No software to learn, and it teaches us what users need | Does not scale |

No price has been tested, so there is none here.
