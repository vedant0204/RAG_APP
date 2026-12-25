// The review screen: turns one review (plain JSON from mustmeet/review.py) into
// the map, the matrix and the detail panel. Used by the online example and by
// the Streamlit app, so there is one screen to maintain.
//
// Text from documents is always added with textContent, never as HTML.

export const VERDICTS = {
  met: { label: "Proven", icon: "✓" },
  partly: { label: "Partly proven", icon: "~" },
  conflict: { label: "Conflict", icon: "✕" },
  missing: { label: "No evidence", icon: "–" },
  check: { label: "Check by hand", icon: "?" },
  todo: { label: "To hand in", icon: "↑" },
  done: { label: "Handed in", icon: "✓" },
  waiting: { label: "Waiting", icon: "·" },
  none: { label: "Left out", icon: "" },
};
export const KINDS = { qualify: "Pass or fail", deliver: "Service", submit: "Bid document", none: "Left out" };

// --- Rules -----------------------------------------------------------------

/** The review with the decisions people made on top of what the model said. */
export function applyDecisions(review, decisions = {}) {
  const added = {}; // sentences of the tender that a person turned into a requirement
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
      changed: verdict !== row.verdict || (kind !== row.kind && kind !== "none"),
    };
  });
}

/** The sentences of the tender that are still not in the list. */
export const restOf = (review, decisions = {}) => (review.rest || []).filter((item) => (decisions[item.id]?.verdict || "none") === "none");

const must = (row) => row.mandatory;

/** Can we bid? Fixed rules, not the model, so that everyone can check them. */
export function bidSignal(rows, finished = true) {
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
      title: `Not ready to bid: ${n(failed, "pass/fail condition is", "pass/fail conditions are")} not proven`,
      text: "The buyer rejects a bid that fails one of these. Fix them first, or decide not to bid.",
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
      title: `You can bid. ${n(promises, "service requirement needs", "service requirements need")} an answer first`,
      text: "All pass/fail conditions are proven. Decide what you will change or promise.",
      rows: promises,
    };
  return { level: "go", title: "No blockers found", text: "Every mandatory requirement in the list has proof. Check the quotes, and the rest of the tender, before you sign.", rows: [] };
}

/** What must happen before the bid goes out, most serious first. */
export function actionList(rows) {
  const weight = (r) =>
    (r.kind === "qualify" ? 0 : 10) + (must(r) ? 0 : 20) + { conflict: 0, missing: 1, partly: 2, check: 3 }[r.verdict];
  return rows
    .filter((r) => r.kind !== "none" && ["conflict", "missing", "partly", "check"].includes(r.verdict))
    .sort((a, b) => weight(a) - weight(b));
}

export const place = (item) =>
  [item.page ? `page ${item.page}` : "", item.section ? item.section : ""].filter(Boolean).join(", ");

// --- Excel -----------------------------------------------------------------

const FILLS = { met: "#D9F0E1", done: "#D9F0E1", partly: "#FCEFC7", check: "#E6E3F5", conflict: "#F9D5D3", missing: "#F9D5D3", todo: "#E3EAF1" };

/** Three sheets: summary, the full compliance matrix, and the actions. */
export function excelSheets(review, decisions) {
  const rows = applyDecisions(review, decisions);
  const kept = rows.filter((r) => r.kind !== "none");
  const signal = bidSignal(rows, review.finished);
  const head = (names) => names.map((value) => ({ value, fontWeight: "bold", backgroundColor: "#0D2B45", textColor: "#FFFFFF", wrap: true }));
  const cell = (value, extra = {}) => ({ value: value || "", type: String, wrap: true, alignVertical: "top", ...extra });
  const clause = (r) => r.ref || r.section;
  const count = (v) => ({ value: kept.filter((r) => r.verdict === v).length, type: Number, align: "left" });
  const f = review.facts;
  const summary = [
    [cell(f.title || review.tender, { fontWeight: "bold", fontSize: 16 }), cell("")],
    [cell(signal.title, { fontWeight: "bold" }), cell(signal.text)],
    ...[["Buyer", f.buyer], ["Reference", f.reference], ["Bid deadline", f.deadline], ["Contract start", f.start], ["Value", f.value]].map(([k, v]) => [cell(k), cell(v || "not found")]),
    ...["met", "partly", "conflict", "missing", "check", "todo"].map((v) => [cell(VERDICTS[v].label), count(v)]),
    [cell("Checked with"), cell(`${review.model}, ${review.created.slice(0, 10)}`)],
    [cell("Please note"), cell("An AI model made the first judgement. A person must confirm each status before the bid is sent.")],
  ];
  const matrix = [
    head(["ID", "Clause", "Page", "Requirement (exact words)", "Type", "Mandatory", "Status", "Decided by", "Evidence (exact words)", "Where", "Reason", "Owner", "Note"]),
    ...kept.map((r) => [
      cell(r.id), cell(clause(r)), cell(r.page ? String(r.page) : ""), cell(`${r.context} ${r.text}`.trim()), cell(KINDS[r.kind]),
      cell(r.mandatory ? "Yes" : "No"), cell(VERDICTS[r.verdict].label, { backgroundColor: FILLS[r.verdict], fontWeight: "bold" }),
      cell(r.changed ? "Person" : r.kind === "submit" ? "" : "AI, not confirmed"),
      cell(r.quotes.map((q) => `“${q.text}”`).join("\n")), cell(r.quotes.map((q) => [q.file, place(q)].filter(Boolean).join(", ")).join("\n")),
      cell([r.reason, r.warning].filter(Boolean).join(" ")), cell(r.owner), cell(r.note),
    ]),
  ];
  const actions = [
    head(["ID", "What is missing", "Status", "Why", "Type", "Mandatory", "Owner", "Note"]),
    ...actionList(rows).map((r) => [
      cell(r.id), cell(r.title), cell(VERDICTS[r.verdict].label, { backgroundColor: FILLS[r.verdict], fontWeight: "bold" }),
      cell([r.warning, r.reason].filter(Boolean).join(" ")), cell(KINDS[r.kind]), cell(r.mandatory ? "Yes" : "No"), cell(r.owner), cell(r.note),
    ]),
  ];
  const widths = (list) => list.map((width) => ({ width }));
  return [
    { sheet: "Summary", data: summary, columns: widths([44, 70]) },
    { sheet: "Compliance matrix", data: matrix, stickyRowsCount: 1, orientation: "landscape", columns: widths([6, 18, 6, 50, 13, 11, 15, 16, 50, 34, 44, 16, 30]) },
    { sheet: "Actions before bidding", data: actions, stickyRowsCount: 1, orientation: "landscape", columns: widths([6, 40, 15, 60, 13, 11, 18, 40]) },
  ];
}

// --- Screen ----------------------------------------------------------------

/** Make an element. Strings become text, so document content cannot add markup. */
function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (key === "value") el.value = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

const badge = (verdict) => h("span", { class: `badge v-${verdict}` }, h("i", { "aria-hidden": "true" }, VERDICTS[verdict].icon), VERDICTS[verdict].label);

const TABS = [
  ["blockers", "To fix", (rows) => actionList(rows)],
  ["qualify", "Pass or fail", (rows) => rows.filter((r) => r.kind === "qualify")],
  ["deliver", "Service", (rows) => rows.filter((r) => r.kind === "deliver")],
  ["submit", "Bid documents", (rows) => rows.filter((r) => r.kind === "submit")],
  ["none", "Left out", (rows) => rows.filter((r) => r.kind === "none")],
  ["rest", "Rest of tender", (rows, rest) => rest],
];

/** Draws the review into `root`. Call it again with new data to update it. */
export function mountReview(root, review, { storage = globalThis.localStorage, writeExcel = globalThis.writeXlsxFile } = {}) {
  const key = `mustmeet:${review.tender}:${review.created}`;
  if (root._review?.key !== key) {
    root._review = { key, tab: null, selected: null, filter: null, decisions: {} };
    try {
      root._review.decisions = JSON.parse(storage?.getItem(key) || "{}");
    } catch {
      /* storage can be switched off or damaged */
    }
  }
  const state = root._review;
  const { decisions } = state;

  function decide(id, change) {
    decisions[id] = { ...decisions[id], ...change };
    try {
      storage?.setItem(key, JSON.stringify(decisions));
    } catch {
      /* the decision still counts until the page is closed */
    }
  }

  function select(id, scroll) {
    state.selected = id;
    draw();
    if (scroll && matchMedia("(max-width: 900px)").matches) root.querySelector(".detail")?.scrollIntoView({ block: "start" });
  }

  function header(rows, signal) {
    const f = review.facts;
    const facts = [["Buyer", f.buyer], ["Bid deadline", f.deadline], ["Contract start", f.start], ["Value", f.value]].filter(([, v]) => v);
    return h("header", { class: `top level-${signal.level}` },
      h("div", { class: "tender" },
        h("p", { class: "name" }, f.title || review.tender, f.reference ? h("span", {}, f.reference) : null),
        h("dl", {}, facts.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))))),
      h("h2", {}, signal.title),
      h("p", { class: "why" }, signal.text),
      map(rows),
      legend(rows));
  }

  // Each block is one requirement, in the order of the tender.
  function map(rows) {
    const groups = [];
    const kept = rows.filter((r) => r.kind !== "none");
    for (const row of kept) {
      if (groups.at(-1)?.name !== row.chapter) groups.push({ name: row.chapter, rows: [] });
      groups.at(-1).rows.push(row);
    }
    return h("div", { class: `map${kept.length > 50 ? " many" : ""}`, role: "group", "aria-label": "Map of the tender. Each block is one requirement." },
      groups.map((group) => h("div", { class: "group", style: `--n:${group.rows.length}` },
        h("div", { class: "cells" }, group.rows.map((r) => h("button", {
          type: "button",
          class: `cell v-${r.verdict} ${r.kind}${r.mandatory ? "" : " optional"}${state.filter && state.filter !== r.verdict ? " dim" : ""}`,
          "aria-pressed": String(state.selected === r.id),
          "aria-label": `${r.title}: ${VERDICTS[r.verdict].label}`,
          title: `${r.title}\n${VERDICTS[r.verdict].label}`,
          onclick: () => { state.tab = r.kind; state.filter = null; select(r.id, true); },
        }, VERDICTS[r.verdict].icon))),
        h("span", {}, group.name || "Start"))));
  }

  function legend(rows) {
    const order = ["met", "partly", "conflict", "missing", "check", "todo", "done", "waiting"];
    return h("div", { class: "legend" },
      order.map((v) => [v, rows.filter((r) => r.verdict === v).length]).filter(([, n]) => n).map(([v, n]) =>
        h("button", { type: "button", "aria-pressed": String(state.filter === v), onclick: () => { state.filter = state.filter === v ? null : v; draw(); } },
          h("i", { class: `dot v-${v}`, "aria-hidden": "true" }, VERDICTS[v].icon), h("b", {}, String(n)), VERDICTS[v].label)),
      h("span", { class: "hint" }, "Tall blocks are pass or fail. Outlined blocks are optional."));
  }

  function list(rows) {
    if (!rows.length) return h("p", { class: "empty" }, review.finished ? "Nothing here." : "This fills up while the check runs.");
    return h("ol", { class: "rows" }, rows.map((r) =>
      h("li", {}, h("button", { type: "button", class: "row", "aria-pressed": String(state.selected === r.id), onclick: () => select(r.id, true) },
        h("span", { class: "id" }, r.after === undefined ? r.id : "Added"),
        h("span", { class: "what" }, h("b", {}, r.title), h("span", {}, r.warning || r.reason || r.text)),
        h("span", { class: "state" }, badge(r.verdict), h("small", {}, r.changed ? "Changed by you" : r.kind !== "none" && !r.mandatory ? "Optional" : "", r.owner ? ` ${r.owner}` : ""))))));
  }

  // Everything that is not in the list. Missing a requirement is the worst mistake, so it can be checked.
  function restList(rest) {
    const pages = [];
    for (const item of rest) {
      if (pages.at(-1)?.page !== item.page) pages.push({ page: item.page, items: [] });
      pages.at(-1).items.push(item);
    }
    return h("div", { class: "rows rest", tabindex: 0 },
      h("p", { class: "note" }, "The app did not see a requirement in these sentences. Skim them and add what it missed."),
      pages.map(({ page, items }) => h("section", {}, page ? h("h4", {}, `Page ${page}`) : null,
        items.map((item) => h("div", { class: "line" }, h("p", {}, item.text),
          h("button", { type: "button", "aria-label": `Add to the list: ${item.text}`, onclick: () => { decide(item.id, { verdict: "check" }); state.tab = "deliver"; select(item.id, true); } }, "Add"))))));
  }

  function detail(row) {
    if (!row) return h("aside", { class: "detail" }, h("p", { class: "empty" }, "Choose a requirement to see the proof."));
    const options = row.kind === "submit" ? ["todo", "done", "none"] : ["met", "partly", "conflict", "missing", "check", "none"];
    if (!options.includes(row.verdict)) options.unshift(row.verdict);
    const field = (label, control) => h("label", {}, h("span", {}, label), control);
    return h("aside", { class: "detail", "aria-label": "Selected requirement" },
      h("div", { class: "detail-head" }, h("h3", {}, row.title), badge(row.verdict)),
      h("section", { class: "source" },
        h("h4", {}, "The tender asks"),
        h("blockquote", {}, row.context ? h("span", {}, `${row.context} `) : null, row.text),
        h("cite", {}, [review.tender, place(row), row.ref ? `clause ${row.ref}` : ""].filter(Boolean).join(", "))),
      ["submit", "none"].includes(row.kind) ? null : h("section", { class: "source proof" },
        h("h4", {}, "Your documents say"),
        row.quotes.length
          ? row.quotes.map((q) => h("div", {}, h("blockquote", {}, q.header ? h("span", { class: "header" }, q.header) : null, q.text), h("cite", {}, [q.file, place(q)].filter(Boolean).join(", "))))
          : h("p", { class: "nothing" }, row.verdict === "waiting" ? "Not checked yet." : row.after !== undefined || row.verdict === "check" || row.changed ? "The app has no quote for this one. Check it by hand." : "Nothing about this in the documents you added.")),
      row.reason || row.warning ? h("section", { class: "reason" }, h("h4", {}, "Why"), row.warning ? h("p", { class: "warning" }, row.warning) : null, h("p", {}, row.reason)) : null,
      row.kind === "none" ? h("p", { class: "nothing" }, "The model thinks the bidder does not have to do anything for this sentence. Put it back if you disagree.") : null,
      h("section", { class: "decide" },
        h("h4", {}, "Your decision"),
        field("Status", h("select", { id: `status-${row.id}`, onchange: (e) => { decide(row.id, { verdict: e.target.value }); draw(); } },
          options.map((v) => h("option", { value: v, selected: v === row.verdict }, v === "none" ? "Not a requirement" : VERDICTS[v].label)))),
        row.kind === "none" ? null : field("Type", h("select", { id: `kind-${row.id}`, onchange: (e) => { decide(row.id, { kind: e.target.value }); if (state.tab !== "blockers") state.tab = e.target.value; draw(); } },
          ["qualify", "deliver", "submit"].map((k) => h("option", { value: k, selected: k === row.kind }, KINDS[k])))),
        field("Owner", h("input", { id: `owner-${row.id}`, value: row.owner, maxlength: 60, placeholder: "Name", onchange: (e) => { decide(row.id, { owner: e.target.value.trim() }); draw(); } })),
        field("Note", h("textarea", { id: `note-${row.id}`, rows: 2, maxlength: 500, value: row.note, placeholder: "For example: ask the broker for a higher limit", onchange: (e) => { decide(row.id, { note: e.target.value.trim() }); draw(); } }))));
  }

  async function exportExcel(button) {
    button.disabled = true;
    try {
      const name = (review.facts.reference || review.tender).replace(/[^\w-]+/g, "_");
      await writeExcel(excelSheets(review, decisions), { fontFamily: "Calibri", fontSize: 11 }).toFile(`compliance-matrix_${name}.xlsx`);
    } finally {
      button.disabled = false;
    }
  }

  function draw() {
    const active = root.activeElement?.id || (root.getRootNode().activeElement || {}).id;
    const rows = applyDecisions(review, decisions);
    const signal = bidSignal(rows, review.finished);
    const tabs = TABS.map(([id, label, pick]) => [id, label, pick(rows, restOf(review, decisions))]);
    if (!state.tab || !tabs.some(([id]) => id === state.tab)) state.tab = "blockers";
    let shown = tabs.find(([id]) => id === state.tab)[2];
    if (state.filter) shown = rows.filter((r) => r.verdict === state.filter && r.kind !== "none");
    const reading = state.tab === "rest" && !state.filter;
    if (!rows.some((r) => r.id === state.selected)) state.selected = reading ? null : shown[0]?.id;
    const scroll = root.querySelector(".rows")?.scrollTop || 0;
    root.replaceChildren(
      header(rows, signal),
      h("div", { class: "bar" },
        h("div", { class: "tabs", role: "group", "aria-label": "Show" }, tabs.map(([id, label, found]) =>
          h("button", { type: "button", "aria-pressed": String(!state.filter && state.tab === id), onclick: () => { state.tab = id; state.filter = null; state.selected = found[0]?.id ?? state.selected; draw(); } }, label, h("b", {}, String(found.length))))),
        writeExcel && review.finished ? h("button", { type: "button", class: "export", onclick: (e) => exportExcel(e.currentTarget) }, "Download Excel matrix") : null),
      h("div", { class: `work${reading ? " wide" : ""}` },
        h("div", { class: "list" }, reading ? restList(shown) : list(shown)),
        reading ? null : detail(rows.find((r) => r.id === state.selected))),
      h("p", { class: "foot" }, `Checked with ${review.model} against ${review.evidence.length} company ${review.evidence.length === 1 ? "document" : "documents"}. Quotes are copied from your files by the app, not written by the model. A person must confirm each status before the bid is sent.`));
    const newRows = root.querySelector(".rows");
    if (newRows) newRows.scrollTop = scroll;
    if (active) root.querySelector(`#${CSS.escape(active)}`)?.focus();
  }

  // Do not redraw under someone who is typing; wait until they leave the field.
  const field = root.getRootNode().activeElement;
  if (field?.matches?.(".decide *") && root.contains(field)) field.addEventListener("focusout", () => setTimeout(draw), { once: true });
  else draw();
}
