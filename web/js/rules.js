// The fixed rules of the app: what a review means, what to do next and what goes
// into the Excel file. No screen code and no model here, so all of it is tested.

export const VERDICTS = {
  met: { label: "Proven", icon: "✓" },
  partly: { label: "Partly proven", icon: "~" },
  conflict: { label: "Conflict", icon: "✕" },
  missing: { label: "No evidence", icon: "–" },
  check: { label: "Check by hand", icon: "?" },
  todo: { label: "To send", icon: "↑" },
  done: { label: "Sent", icon: "✓" },
  waiting: { label: "Waiting", icon: "·" },
  none: { label: "Left out", icon: "" },
};
export const KINDS = { qualify: "Pass or fail", deliver: "Commitment", submit: "To send", none: "Left out" };

/** The jobs the app can do. They share one engine and differ in words and samples. */
export const CASES = {
  tender: {
    name: "Tender or RFP",
    about: "A public body or a company asks for bids.",
    asks: "The tender asks",
    list: "The tender",
    listHint: "The invitation to tender, RFP or specification",
    proof: "Insurance papers, certificates, case studies, policies, CVs",
    buyer: "Buyer",
    ready: "You can bid",
    notReady: "Not ready to bid",
    rejects: "The buyer rejects a bid that fails one of these. Fix them first, or decide not to bid.",
    sample: "council_it",
  },
  security: {
    name: "Customer security review",
    about: "A customer sends its security requirements before it signs.",
    asks: "The customer asks",
    list: "The security requirements",
    listHint: "The questionnaire, supplier policy or security schedule",
    proof: "ISO or SOC 2 papers, security policies, insurance, test reports",
    buyer: "Customer",
    ready: "You can answer",
    notReady: "Not ready to sign",
    rejects: "The customer does not sign while one of these is open.",
    sample: "bank_security",
  },
  grant: {
    name: "Grant or funding call",
    about: "A funder publishes rules for who can apply.",
    asks: "The funder asks",
    list: "The call for applications",
    listHint: "The call text or the guidance for applicants",
    proof: "Accounts, registration papers, project plan, reports",
    buyer: "Funder",
    ready: "You can apply",
    notReady: "Not ready to apply",
    rejects: "The funder rejects an application that fails one of these.",
    sample: "energy_grant",
  },
  audit: {
    name: "Supplier code or audit",
    about: "A big customer sends a code of conduct or an audit list.",
    asks: "The code asks",
    list: "The code of conduct",
    listHint: "The code, standard or audit checklist",
    proof: "Employee handbook, audit reports, environment data, safety logs",
    buyer: "Customer",
    ready: "You can confirm",
    notReady: "Not ready to confirm",
    rejects: "The customer does not order from a supplier that fails one of these.",
    sample: "supplier_code",
  },
  other: {
    name: "Any other list of rules",
    about: "A contract, a standard, a franchise manual, a licence.",
    asks: "The document asks",
    list: "The document with the rules",
    listHint: "Any document that says what someone must do",
    proof: "Everything that could prove it",
    buyer: "Issued by",
    ready: "You can go ahead",
    notReady: "Not ready",
    rejects: "One of these can stop everything. Fix them first.",
    sample: null,
  },
};

// --- Rules -----------------------------------------------------------------

/** The review with the decisions people made on top of what the model said. */
export function applyDecisions(review, decisions = {}) {
  const added = {}; // sentences that a person turned into a requirement
  for (const item of review.rest || [])
    if ((decisions[item.id]?.verdict || "none") !== "none")
      (added[item.after] ||= []).push({ ...item, title: item.text, context: "", mandatory: true, kind: "none", verdict: "none", reason: "", warning: "", quotes: [] });
  const rows = [...(added[""] || []), ...review.requirements.flatMap((row) => [row, ...(added[row.id] || [])])];
  return rows.map((row) => {
    const mine = decisions[row.id] || {};
    let verdict = mine.verdict || row.verdict;
    let kind = mine.kind || (row.kind === "none" ? "deliver" : row.kind);
    if (verdict === "none") kind = "none";
    else if (kind === "submit" && !["todo", "done"].includes(verdict)) verdict = "todo";
    else if (kind !== "submit" && ["todo", "done"].includes(verdict)) verdict = "check";
    return {
      ...row,
      kind,
      verdict,
      owner: mine.owner || "",
      note: mine.note || "",
      due: mine.due || "",
      answer: mine.answer ?? row.answer ?? "",
      changed: verdict !== row.verdict || (kind !== row.kind && kind !== "none"),
    };
  });
}

/** Why a row has its status. A rule that overruled the AI goes first and alone. */
export const whyOf = (row) => row.warning || row.reason;

/** The sentences that are still not in the list. */
export const restOf = (review, decisions = {}) => (review.rest || []).filter((item) => (decisions[item.id]?.verdict || "none") === "none");

const must = (row) => row.mandatory;

/** Can we go ahead? Fixed rules, not the model, so that everyone can check them. */
export function decide(rows, finished = true, words = CASES.tender) {
  const conditions = rows.filter((r) => r.kind === "qualify" && must(r));
  const services = rows.filter((r) => r.kind === "deliver" && must(r));
  const failed = conditions.filter((r) => ["conflict", "missing"].includes(r.verdict));
  const unclear = conditions.filter((r) => ["partly", "check"].includes(r.verdict));
  const promises = services.filter((r) => ["conflict", "partly", "missing", "check"].includes(r.verdict));
  const n = (list, one, many) => `${list.length} ${list.length === 1 ? one : many}`;
  if (!finished) {
    const waiting = rows.filter((r) => r.verdict === "waiting");
    const started = rows.some((r) => ["qualify", "deliver"].includes(r.kind) && r.verdict !== "waiting");
    const text = started && waiting.length ? `${n(waiting, "requirement", "requirements")} to go.` : "Each requirement gets a block. The colour shows the result.";
    return { level: "busy", title: "Reading and checking", text, rows: [] };
  }
  if (failed.length)
    return {
      level: "stop",
      title: `${words.notReady}: ${n(failed, "pass/fail condition is", "pass/fail conditions are")} not proven`,
      text: words.rejects,
      rows: failed,
    };
  if (unclear.length)
    return {
      level: "unclear",
      title: `Your call: ${n(unclear, "pass/fail condition needs", "pass/fail conditions need")} a person to decide`,
      text: "The documents show only part of the proof.",
      rows: unclear,
    };
  if (promises.length)
    return {
      level: "change",
      title: `${words.ready} once ${n(promises, "commitment has", "commitments have")} an answer`,
      text: "Every pass/fail condition in the list is proven. Decide what you will change or promise.",
      rows: promises,
    };
  return { level: "go", title: `${words.ready}: no blockers found`, text: "Every mandatory requirement in the list has proof. Read the quotes, and the rest of the text, before you sign.", rows: [] };
}

/** What must happen before the deadline, most serious first. */
export function actionList(rows) {
  const weight = (r) =>
    (r.kind === "qualify" ? 0 : 10) + (must(r) ? 0 : 20) + { conflict: 0, missing: 1, partly: 2, check: 3 }[r.verdict];
  return rows
    .filter((r) => r.kind !== "none" && ["conflict", "missing", "partly", "check"].includes(r.verdict))
    .sort((a, b) => weight(a) - weight(b));
}

export const place = (item) =>
  [item.page ? `page ${item.page}` : "", item.section ? item.section : ""].filter(Boolean).join(", ");

// --- Dates -----------------------------------------------------------------

const DAY = 86_400_000;
export const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60_000).toISOString().slice(0, 10);
export const daysBetween = (from, to) => Math.round((Date.parse(to) - Date.parse(from)) / DAY);
export const addDays = (day, days) => new Date(Date.parse(day) + days * DAY).toISOString().slice(0, 10);
export const showDate = (day) => (day ? new Date(`${day}T12:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }) : "");

/** Papers with an end date, set against the dates of the tender. */
export function expiryList(review) {
  const { deadline, start } = review.dates || {};
  return (review.expiries || []).map((paper) => {
    const level = deadline && paper.date < deadline ? "bad" : start && paper.date < start ? "soon" : start && paper.date < addDays(start, 365) ? "year" : "good";
    const effect = {
      bad: "Ends before the deadline",
      soon: "Ends before the start",
      year: "Ends in the first year",
      good: deadline ? "Long enough" : "",
    }[level];
    return { ...paper, level, effect };
  });
}

/** A date to finish a task: conditions 10 days before the deadline, other points 5, papers to send 2. */
export function suggestedDue(row, deadline, now = today()) {
  if (!deadline) return "";
  const day = addDays(deadline, row.kind === "qualify" ? -10 : row.kind === "submit" ? -2 : -5);
  return day < now && deadline >= now ? now : day;
}

// --- Texts to copy ---------------------------------------------------------

const where = (quote) => [quote.file, place(quote)].filter(Boolean).join(", ");
const asked = (row) => `${row.context} ${row.text}`.trim();
const clauseOf = (row) => (row.ref ? `clause ${row.ref}` : row.page ? `page ${row.page}` : "the list");

/** A message to the colleague who can close the gap. */
export function colleagueMessage(row, review) {
  const due = row.due || suggestedDue(row, review.dates?.deadline);
  return [
    `Hi${row.owner ? ` ${row.owner}` : ""},`,
    `We are working on "${review.facts.title || review.tender}". It asks for this (${clauseOf(row)}):`,
    `"${asked(row)}"`,
    row.quotes.length ? `What we have now: ${row.quotes.map((quote) => `"${quote.text}" (${where(quote)})`).join(" ")}` : "I found nothing about this in our documents.",
    row.warning || (row.verdict !== "missing" && row.reason) ? `The problem: ${whyOf(row)}` : "",
    `Can you send me proof, or tell me what we can promise?${due ? ` I need it by ${showDate(due)}.` : ""}`,
  ].filter(Boolean).join("\n\n");
}

/** A question to the other side, for a requirement that is hard to meet as written. */
export function buyerQuestion(row) {
  return [
    `Question about ${clauseOf(row)}: "${asked(row)}"`,
    row.quotes.length ? `Our position today: "${row.quotes[0].text}"` : "",
    "Would you accept this, or a written plan to meet the requirement by an agreed date?",
  ].filter(Boolean).join("\n\n");
}

/** The answer to one requirement: a person's text, the draft, or the plain quote. */
export function answerFor(row) {
  if (row.answer) return row.answer;
  if (row.verdict === "met" && row.quotes.length) return row.quotes.map((quote) => `"${quote.text}" (${where(quote)})`).join(" ");
  return "";
}

/** All answers as one text, in the order of the document. */
export function answerDocument(rows, review) {
  const lines = rows.filter((row) => ["qualify", "deliver"].includes(row.kind)).map((row) =>
    [`${row.id}${row.ref ? `, clause ${row.ref}` : ""}: ${asked(row)}`, `Answer: ${answerFor(row) || "[still open]"}`].join("\n"));
  return [`Answers to "${review.facts.title || review.tender}"`, ...lines].join("\n\n");
}

// --- Excel -----------------------------------------------------------------

const FILLS = { met: "#D9F0E1", done: "#D9F0E1", partly: "#FCEFC7", check: "#E6E3F5", conflict: "#F9D5D3", missing: "#F9D5D3", todo: "#E3EAF1" };

/** Three sheets: summary, the full compliance matrix, and the actions. */
export function excelSheets(review, decisions, words = CASES.tender) {
  const rows = applyDecisions(review, decisions);
  const kept = rows.filter((r) => r.kind !== "none");
  const signal = decide(rows, review.finished, words);
  const head = (names) => names.map((value) => ({ value, fontWeight: "bold", backgroundColor: "#0D2B45", textColor: "#FFFFFF", wrap: true }));
  const cell = (value, extra = {}) => ({ value: value || "", type: String, wrap: true, alignVertical: "top", ...extra });
  const clause = (r) => r.ref || r.section;
  const count = (v) => ({ value: kept.filter((r) => r.verdict === v).length, type: Number, align: "left" });
  const f = review.facts;
  const summary = [
    [cell(f.title || review.tender, { fontWeight: "bold", fontSize: 16 }), cell("")],
    [cell(signal.title, { fontWeight: "bold" }), cell(signal.text)],
    ...[[words.buyer, f.buyer], ["Reference", f.reference], ["Deadline", f.deadline], ["Start", f.start], ["Value", f.value]].map(([k, v]) => [cell(k), cell(v || "not found")]),
    ...["met", "partly", "conflict", "missing", "check", "todo"].map((v) => [cell(VERDICTS[v].label), count(v)]),
    [cell("Checked with"), cell(`${review.model}, ${review.created.slice(0, 10)}`)],
    [cell("Please note"), cell("The first status comes from software. A person must confirm each one before anything is sent.")],
  ];
  const matrix = [
    head(["ID", "Clause", "Page", "Requirement (exact words)", "Type", "Mandatory", "Status", "Decided by", "Evidence (exact words)", "Where", "Reason", "Answer", "Owner", "Note"]),
    ...kept.map((r) => [
      cell(r.id), cell(clause(r)), cell(r.page ? String(r.page) : ""), cell(`${r.context} ${r.text}`.trim()), cell(KINDS[r.kind]),
      cell(r.mandatory ? "Yes" : "No"), cell(VERDICTS[r.verdict].label, { backgroundColor: FILLS[r.verdict], fontWeight: "bold" }),
      cell(r.changed ? "Person" : r.kind === "submit" ? "" : "Software, not confirmed"),
      cell(r.quotes.map((q) => `“${q.text}”`).join("\n")), cell(r.quotes.map((q) => [q.file, place(q)].filter(Boolean).join(", ")).join("\n")),
      cell(whyOf(r)), cell(answerFor(r)), cell(r.owner), cell(r.note),
    ]),
  ];
  const actions = [
    head(["ID", "What is missing", "Status", "Why", "Type", "Mandatory", "Owner", "Due", "Note"]),
    ...actionList(rows).map((r) => [
      cell(r.id), cell(r.title), cell(VERDICTS[r.verdict].label, { backgroundColor: FILLS[r.verdict], fontWeight: "bold" }),
      cell(whyOf(r)), cell(KINDS[r.kind]), cell(r.mandatory ? "Yes" : "No"), cell(r.owner), cell(showDate(r.due || suggestedDue(r, review.dates?.deadline))), cell(r.note),
    ]),
  ];
  const widths = (list) => list.map((width) => ({ width }));
  return [
    { sheet: "Summary", data: summary, columns: widths([44, 70]) },
    { sheet: "Requirements", data: matrix, stickyRowsCount: 1, orientation: "landscape", columns: widths([6, 18, 6, 50, 13, 11, 15, 16, 50, 34, 44, 50, 16, 30]) },
    { sheet: "Actions", data: actions, stickyRowsCount: 1, orientation: "landscape", columns: widths([6, 40, 15, 60, 13, 11, 18, 14, 40]) },
  ];
}
