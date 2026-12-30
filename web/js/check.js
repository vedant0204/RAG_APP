// One finished check: overview, requirements, evidence, action plan, answers, rest of the text.
import { countdown, dayOf, deleteCheck, nameOf, saveCheck } from "./app.js";
import { badge, copy, countVerdicts, h, plural, saveFile, svg, toast } from "./dom.js";
import { prepareAgain } from "./new.js";
import {
  actionList, addDays, answerDocument, answerFor, applyDecisions, buyerQuestion, CASES, colleagueMessage,
  decide, excelSheets, expiryList, KINDS, place, restOf, showDate, suggestedDue, VERDICTS, whyOf,
} from "./rules.js";

const VIEWS = { overview: "Overview", requirements: "Requirements", evidence: "Evidence", actions: "Action plan", answers: "Draft answers", rest: "Rest of the text" };
const memory = {}; // filters and the open requirement of each check

export function checkPage(app, check, view, selected) {
  const { review } = check;
  const words = CASES[check.job];
  const state = (memory[check.id] ||= { filter: "all", search: "", row: null });
  const rows = applyDecisions(review, check.decisions);
  const kept = rows.filter((row) => row.kind !== "none");
  const quick = !review.requirements.some((row) => ["met", "partly", "missing"].includes(row.verdict));
  if (!VIEWS[view]) view = "overview";

  const change = (id, values, redraw = true) => {
    check.decisions = { ...check.decisions, [id]: { ...check.decisions[id], ...values } };
    saveCheck(check);
    if (redraw) redrawKeepingFocus(app);
  };
  const open = (row) => `#check-${check.id}-requirements-${row.id}`;
  const context = { app, check, review, words, rows, kept, state, quick, change, open };
  const counts = { requirements: kept.length, actions: actionList(rows).length, rest: restOf(review, check.decisions).length, evidence: review.evidence.length };
  const left = countdown(check);
  queueMicrotask(() => {
    const tabs = document.querySelector(".tabs");
    if (tabs) tabs.scrollLeft = tabs.querySelector("[aria-current]").offsetLeft - tabs.offsetLeft - 60;
  });

  return h("div", { class: `page check view-${view}` },
    h("header", { class: "checkhead" },
      h("div", {}, h("p", {}, [words.name, check.sample ? "sample with an invented company" : ""].filter(Boolean).join(", ")), h("h1", {}, nameOf(check))),
      h("div", { class: "row" }, left ? h("span", { class: `left ${left.level}` }, h("b", {}, left.text), h("small", {}, showDate(review.dates.deadline))) : null,
        h("button", { type: "button", class: "button plain", onclick: () => prepareAgain(app, check) }, "Add proof"),
        h("button", { type: "button", class: "button", onclick: (e) => exportExcel(e.currentTarget, context) }, "Download Excel"))),
    h("nav", { class: "tabs", "aria-label": "Parts of this check" }, Object.entries(VIEWS).map(([id, label]) =>
      h("a", { href: `#check-${check.id}-${id}`, "aria-current": id === view ? "page" : null }, label, counts[id] ? h("small", {}, String(counts[id])) : null))),
    quick && view !== "rest" ? h("p", { class: "banner" }, h("b", {}, "This was a quick check without AI. "), "The sentences share words with the requirement. They are places to look, not proof. Read them and set the status, or run the AI check.") : null,
    { overview, requirements, evidence, actions, answers, rest }[view](context, selected));
}

function redrawKeepingFocus(app) {
  const id = document.activeElement?.id;
  const list = document.querySelector(".rows")?.scrollTop;
  app.draw();
  const rows = document.querySelector(".rows");
  if (rows && list) rows.scrollTop = list;
  if (id) document.getElementById(id)?.focus({ preventScroll: true });
}

async function exportExcel(button, { review, check, words }) {
  button.disabled = true;
  try {
    const name = (review.facts.reference || review.tender).replace(/[^\w-]+/g, "_");
    const file = globalThis.writeXlsxFile(excelSheets(review, check.decisions, words), { fontFamily: "Calibri", fontSize: 11 });
    await saveFile(`mustmeet_${name}.xlsx`, await file.toBlob());
  } catch {
    toast("The Excel file could not be made.");
  } finally {
    button.disabled = false;
  }
}

// --- Overview --------------------------------------------------------------

function overview({ app, check, review, words, rows, kept, open, change, state }) {
  const signal = decide(rows, review.finished, words);
  const f = review.facts;
  const facts = [[words.buyer, f.buyer], ["Reference", f.reference], ["Deadline", f.deadline], ["Start", f.start], ["Value", f.value]].filter(([, value]) => value);
  const first = actionList(rows);
  const papers = expiryList(review).filter((paper) => ["bad", "soon"].includes(paper.level));
  const later = expiryList(review).filter((paper) => paper.level === "year").length;
  const send = kept.filter((row) => row.kind === "submit");
  return h("div", { class: "overview" },
    h("section", { class: `signal level-${signal.level}` }, h("h2", {}, signal.title), h("p", {}, signal.text)),
    h("dl", { class: "facts" }, facts.map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, value)))),
    h("section", {}, h("h2", {}, "Every requirement on one map"), map(kept, open),
      h("div", { class: "legend" }, countVerdicts(rows).map(([verdict, count]) =>
        h("a", { href: `#check-${check.id}-requirements`, onclick: () => { state.filter = verdict; } }, h("i", { class: `dot v-${verdict}`, "aria-hidden": "true" }, VERDICTS[verdict].icon), h("b", {}, String(count)), VERDICTS[verdict].label)),
        h("span", {}, "Tall: pass or fail. Outlined: optional."))),
    h("div", { class: "two" },
      h("section", {}, h("h2", {}, "Fix first"), first.length
        ? h("ol", { class: "short" }, first.slice(0, 6).map((row) => h("li", {}, h("a", { href: open(row) }, badge(row.verdict), h("b", {}, row.title), h("span", {}, whyOf(row))))))
        : h("p", { class: "empty" }, "Nothing is open."),
        first.length > 6 ? h("a", { class: "more", href: `#check-${check.id}-actions` }, `See all ${first.length} points`) : null),
      h("div", {},
        papers.length || later ? h("section", {}, h("h2", {}, "Papers that run out"), papers.length ? h("ul", { class: "short" }, papers.map((paper) => h("li", {}, h("a", { href: `#check-${check.id}-evidence` }, h("span", { class: `flag ${paper.level}` }, showDate(paper.date)), h("b", {}, paper.text), h("span", {}, paper.effect))))) : null,
          later ? h("a", { class: "more", href: `#check-${check.id}-evidence` }, `${plural(later, "paper")} to renew in the first year`) : null) : null,
        send.length ? h("section", {}, h("h2", {}, `To send (${send.filter((row) => row.verdict === "done").length} of ${send.length} done)`), h("ul", { class: "ticks" }, send.map((row) => h("li", {}, h("label", { class: "tick" },
          h("input", { type: "checkbox", id: `send-${row.id}`, checked: row.verdict === "done", onchange: (e) => change(row.id, { verdict: e.target.checked ? "done" : "todo" }) }), h("span", {}, row.text)))))) : null)),
    h("p", { class: "foot" }, `Checked with ${review.model} against ${plural(review.evidence.length, "document")}. Quotes are copied from the files by the app. A person must confirm each status before anything is sent.`,
      check.sample ? null : h("button", { type: "button", class: "text", onclick: event => {
        const button = event.currentTarget; // the first click asks, the second one deletes
        if (!button.dataset.sure) { button.dataset.sure = "yes"; button.textContent = "Click again to delete it for good"; return; }
        deleteCheck(check); app.go("home");
      } }, "Delete this check")));
}

/** Each block is one requirement, in the order of the document. */
function map(kept, open) {
  const groups = [];
  for (const row of kept) {
    if (groups.at(-1)?.name !== row.chapter) groups.push({ name: row.chapter, rows: [] });
    groups.at(-1).rows.push(row);
  }
  return h("div", { class: `map${kept.length > 50 ? " many" : ""}` }, groups.map((group) => h("div", { class: "part", style: `--n:${group.rows.length}` },
    h("div", { class: "cells" }, group.rows.map((row) => h("a", { href: open(row), class: `cell v-${row.verdict} ${row.kind}${row.mandatory ? "" : " optional"}`, "aria-label": `${row.title}: ${VERDICTS[row.verdict].label}`, title: `${row.title}\n${VERDICTS[row.verdict].label}` }, VERDICTS[row.verdict].icon))),
    h("span", {}, group.name || "Start"))));
}

// --- Requirements ----------------------------------------------------------

function requirements(context, selected) {
  const { app, rows, kept, state, open, check } = context;
  if (selected) state.row = selected;
  const filters = [["all", "All", kept], ["qualify", "Pass or fail", kept.filter((r) => r.kind === "qualify")], ["deliver", "Commitments", kept.filter((r) => r.kind === "deliver")], ["submit", "To send", kept.filter((r) => r.kind === "submit")],
    ...countVerdicts(rows).filter(([verdict]) => !["todo", "done"].includes(verdict)).map(([verdict]) => [verdict, VERDICTS[verdict].label, kept.filter((r) => r.verdict === verdict)]),
    ["none", "Left out", rows.filter((r) => r.kind === "none")]].filter(([, , found]) => found.length);
  let active = filters.find(([id]) => id === state.filter) || filters[0];
  if (selected && !active[2].some((row) => row.id === selected)) active = rows.find((r) => r.id === selected)?.kind === "none" ? filters.at(-1) : filters[0];
  state.filter = active[0];
  const text = state.search.toLowerCase();
  const shown = active[2].filter((row) => !text || `${row.title} ${row.context} ${row.text} ${row.owner}`.toLowerCase().includes(text));
  const row = shown.find((item) => item.id === state.row) || shown[0];
  queueMicrotask(() => {
    if (!selected) return;
    const list = document.querySelector(".rows");
    const item = list?.querySelector("[aria-current]");
    // Only the list moves. On a small screen the proof is below the list, so the page goes there.
    if (item) list.scrollTop += item.getBoundingClientRect().top - list.getBoundingClientRect().top - 90;
    if (matchMedia("(max-width: 1080px)").matches) document.querySelector(".detail")?.scrollIntoView({ block: "start" });
  });
  return h("div", { class: "requirements" },
    h("div", { class: "filters" },
      h("div", { role: "group", "aria-label": "Show" }, filters.map(([id, label, found]) => h("button", { type: "button", "aria-pressed": String(id === active[0]), onclick: () => { Object.assign(state, { filter: id, row: null }); goto(app, check); } },
        VERDICTS[id] ? h("i", { class: `dot v-${id}`, "aria-hidden": "true" }) : null, label, h("small", {}, String(found.length))))),
      h("input", { id: "search", type: "search", placeholder: "Search", "aria-label": "Search requirements", value: state.search, oninput: (e) => { state.search = e.target.value; redrawKeepingFocus(app); } })),
    h("div", { class: "split" },
      shown.length ? h("ol", { class: "rows" }, shown.map((item) => h("li", {}, h("a", { class: "item", href: open(item), "aria-current": item === row ? "true" : null },
        h("span", { class: "id" }, item.after === undefined ? item.id : "Added"), h("span", { class: "what" }, h("b", {}, item.title), h("span", {}, whyOf(item) || item.text)),
        h("span", { class: "state" }, badge(item.verdict), history(item, check), item.owner ? h("small", {}, item.owner) : null))))) : h("p", { class: "empty" }, "Nothing matches."),
      row ? detail(row, context) : h("div", {})));
}
const goto = (app, check) => app.go(`check-${check.id}-requirements`);

function history(row, check) {
  const before = check.before?.[row.id];
  if (row.changed) return h("small", {}, "Set by you");
  if (before && before !== row.verdict && before !== "none") return h("small", {}, `Was: ${VERDICTS[before].label}`);
  return row.kind !== "none" && !row.mandatory ? h("small", {}, "Optional") : null;
}

function detail(row, { review, words, quick, change, state }) {
  const options = row.kind === "submit" ? ["todo", "done", "none"] : ["met", "partly", "conflict", "missing", "check", "none"];
  if (!options.includes(row.verdict)) options.unshift(row.verdict);
  const field = (label, control) => h("label", { class: "field" }, h("span", {}, label), control);
  const source = (title, text, cite, cls, lead) => h("figure", { class: `paper ${cls}` }, h("figcaption", {}, title), h("blockquote", {}, lead ? h("span", {}, `${lead} `) : null, h("mark", {}, text)), h("cite", {}, cite));
  const judged = !["submit", "none"].includes(row.kind);
  return h("aside", { class: "detail", "aria-label": "Selected requirement" },
    h("div", { class: "detailhead" }, h("h2", {}, row.title), badge(row.verdict)),
    source(words.asks, row.text, [review.tender, place(row), row.ref ? `clause ${row.ref}` : ""].filter(Boolean).join(", "), "asks", row.context),
    judged ? row.quotes.length
      ? row.quotes.map((quote, i) => source(i ? "and" : "Your documents say", quote.text, [quote.file, place(quote)].filter(Boolean).join(", "), "says", quote.header))
      : h("p", { class: "nothing" }, row.verdict === "missing" && !row.changed ? "Nothing about this in the documents you added." : "The app has no quote for this one. Check it by hand.") : null,
    row.warning ? h("p", { class: "warning" }, row.warning) : null,
    row.reason ? h("p", { class: "reason" }, row.warning && !quick ? h("b", {}, "The AI wrote: ") : null, row.reason) : null,
    row.kind === "none" ? h("p", { class: "nothing" }, "The software thinks you do not have to do anything for this sentence. Put it back if you disagree.") : null,
    judged && row.verdict !== "met" ? h("div", { class: "row" }, h("button", { type: "button", class: "button plain", onclick: () => copy(colleagueMessage(row, review), "Message copied") }, "Copy message to a colleague"),
      row.verdict === "conflict" ? h("button", { type: "button", class: "button plain", onclick: () => copy(buyerQuestion(row), "Question copied") }, `Copy question to the ${words.buyer === "Issued by" ? "issuer" : words.buyer.toLowerCase()}`) : null) : null,
    judged && answerFor(row) ? h("div", { class: "draft" }, h("h3", {}, "Draft answer"), h("p", {}, answerFor(row)), h("button", { type: "button", class: "text", onclick: () => copy(answerFor(row), "Answer copied") }, "Copy")) : null,
    h("div", { class: "decision" }, h("h3", {}, "Your decision"),
      field("Status", h("select", { id: `status-${row.id}`, onchange: (e) => change(row.id, { verdict: e.target.value }) }, options.map((v) => h("option", { value: v, selected: v === row.verdict }, v === "none" ? "Not a requirement" : VERDICTS[v].label)))),
      row.kind === "none" ? null : field("Type", h("select", { id: `kind-${row.id}`, onchange: (e) => { if (KINDS[state.filter]) state.filter = "all"; change(row.id, { kind: e.target.value }); } }, ["qualify", "deliver", "submit"].map((k) => h("option", { value: k, selected: k === row.kind }, KINDS[k])))),
      field("Owner", h("input", { id: `owner-${row.id}`, value: row.owner, maxlength: 60, placeholder: "Name", onchange: (e) => change(row.id, { owner: e.target.value.trim() }) })),
      field("Note", h("textarea", { id: `note-${row.id}`, rows: 2, maxlength: 500, value: row.note, onchange: (e) => change(row.id, { note: e.target.value.trim() }) }))));
}

// --- Evidence --------------------------------------------------------------

function evidence({ check, review, kept, open, app }) {
  const files = review.evidence.map((file) => ({ ...file, rows: kept.filter((row) => row.quotes.some((quote) => quote.file === file.name)) })).sort((a, b) => b.rows.length - a.rows.length);
  const papers = expiryList(review);
  return h("div", {},
    h("section", {}, h("h2", {}, "What each document proves"),
      h("div", { class: "table docs", role: "table", "aria-label": "Documents" },
        h("div", { class: "head", role: "row" }, ["Document", "Sentences read", "Used for"].map((text) => h("span", { role: "columnheader" }, text))),
        files.map((file) => h("div", { class: "line", role: "row" }, h("b", { role: "cell" }, file.name), h("span", { role: "cell" }, String(file.sentences)),
          h("span", { role: "cell", class: "uses" }, file.rows.length ? file.rows.map((row) => h("a", { href: open(row), class: `v-${row.verdict}`, title: `${row.title}: ${VERDICTS[row.verdict].label}` }, h("i", { "aria-hidden": "true" }), row.title)) : h("small", {}, "Not used. It may be the wrong file, or a scan without text."))))),
      h("p", {}, h("button", { type: "button", class: "button plain", onclick: () => prepareAgain(app, check) }, "Add proof and check again"))),
    papers.length ? h("section", {}, h("h2", {}, "When your papers run out"), timeline(papers, review.dates, dayOf(check)),
      h("div", { class: "table papers", role: "table", "aria-label": "Papers with an end date" },
        h("div", { class: "head", role: "row" }, ["Ends on", "Paper", "Effect"].map((text) => h("span", { role: "columnheader" }, text))),
        papers.map((paper) => h("div", { class: "line", role: "row" }, h("b", { role: "cell" }, showDate(paper.date)), h("span", { role: "cell" }, paper.text, h("small", {}, paper.file)), h("span", { role: "cell", class: `flag ${paper.level}` }, paper.effect))))) : null);
}

function timeline(papers, dates, now) {
  const marks = [["Today", now], ["Deadline", dates?.deadline], ["Start", dates?.start]].filter(([, day]) => day);
  const all = [...marks.map(([, day]) => day), ...papers.map((paper) => paper.date)].map(Date.parse);
  const from = Math.min(...all) - 20 * 86_400_000;
  const to = Math.min(Math.max(...all), Date.parse(addDays(marks.at(-1)[1], 900))) + 60 * 86_400_000;
  const x = (day) => 1000 * Math.min(1, (Date.parse(day) - from) / (to - from));
  const height = 58 + papers.length * 26;
  const picture = svg("svg", { viewBox: `0 0 1000 ${height}`, class: "timeline", role: "img", "aria-label": "Papers on a time line. The table below has the same dates." });
  let last = -200;
  for (const [label, day] of marks) {
    const at = x(day);
    const low = at - last < 90;
    picture.append(svg("line", { x1: at, x2: at, y1: low ? 40 : 22, y2: height, class: "mark" }), svg("text", { x: at + (at > 900 ? -6 : 0), y: low ? 34 : 16, "text-anchor": at > 900 ? "end" : at < 40 ? "start" : "middle" }, label));
    last = at;
  }
  papers.forEach((paper, i) => {
    const y = 58 + i * 26;
    picture.append(svg("line", { x1: 0, x2: x(paper.date), y1: y, y2: y, class: `life ${paper.level}` }), svg("circle", { cx: x(paper.date), cy: y, r: 6, class: paper.level }, svg("title", {}, `${paper.text}: ${showDate(paper.date)}`)));
  });
  return picture;
}

// --- Action plan -----------------------------------------------------------

function actions({ review, check, rows, kept, change, open, words }) {
  const deadline = review.dates?.deadline;
  const list = actionList(rows);
  const groups = [["Can stop everything", "Pass or fail conditions that are not proven", list.filter((r) => r.kind === "qualify" && r.mandatory)], ["Needs an answer", "Commitments you cannot prove yet", list.filter((r) => r.kind === "deliver" && r.mandatory)],
    ["Optional", "Better to have, but not required", list.filter((r) => !r.mandatory)], ["To send", "Papers and instructions", kept.filter((r) => r.kind === "submit" && r.verdict !== "done")]].filter(([, , found]) => found.length);
  if (!groups.length) return h("p", { class: "empty" }, "Nothing left to do. Read the quotes once more before you sign.");
  return h("div", {},
    h("p", { class: "lead" }, deadline ? `Dates are counted back from the deadline, ${showDate(deadline)}: conditions 10 days before, other points 5, papers to send 2.` : "No deadline was found, so there are no suggested dates."),
    groups.map(([title, hint, found]) => h("section", {}, h("h2", {}, title, h("small", {}, hint)),
      h("ul", { class: "tasks" }, found.map((row) => h("li", {},
        h("div", { class: "task" }, badge(row.verdict), h("a", { href: open(row) }, row.title), h("p", {}, row.kind === "submit" ? row.text : whyOf(row))),
        h("label", { class: "field" }, h("span", {}, "Owner"), h("input", { id: `task-owner-${row.id}`, value: row.owner, placeholder: "Name", maxlength: 60, onchange: (e) => change(row.id, { owner: e.target.value.trim() }) })),
        h("label", { class: "field" }, h("span", {}, "Due"), h("input", { id: `task-due-${row.id}`, type: "date", value: row.due || suggestedDue(row, deadline, dayOf(check)), onchange: (e) => change(row.id, { due: e.target.value }) })),
        h("div", { class: "taskbuttons" },
          row.kind === "submit" ? h("button", { type: "button", class: "text", onclick: () => change(row.id, { verdict: "done" }) }, "Mark as sent")
            : [h("button", { type: "button", class: "text", onclick: () => copy(colleagueMessage(row, review), "Message copied") }, "Copy message"),
               row.verdict === "conflict" ? h("button", { type: "button", class: "text", onclick: () => copy(buyerQuestion(row), "Question copied") }, "Copy question") : null,
               h("button", { type: "button", class: "text", onclick: () => change(row.id, { verdict: "met" }) }, "Mark as solved")])))))));
}

// --- Draft answers ---------------------------------------------------------

function answers({ check, review, rows, change, open }) {
  const asked = rows.filter((row) => ["qualify", "deliver"].includes(row.kind));
  const ready = asked.filter((row) => answerFor(row)).length;
  return h("div", {},
    h("div", { class: "answerhead" }, h("p", { class: "lead" }, `${ready} of ${asked.length} answers have a draft. Compare each draft with the sentence below it, then edit it. Your changes are saved as you type.`),
      h("button", { type: "button", class: "button", onclick: () => copy(answerDocument(applyDecisions(review, check.decisions), review), "All answers copied") }, "Copy all answers")),
    h("ol", { class: "answers" }, asked.map((row) => h("li", {},
      h("div", {}, h("a", { href: open(row) }, row.ref ? `Clause ${row.ref}` : row.id), badge(row.verdict), h("p", {}, row.context ? `${row.context} ${row.text}` : row.text)),
      h("div", { class: "write" }, h("textarea", { id: `answer-${row.id}`, rows: 3, "aria-label": `Answer to ${row.title}`, value: answerFor(row), placeholder: row.verdict === "missing" ? "No proof in your documents yet." : "Write the answer. Say what you will change and by when.", oninput: (e) => change(row.id, { answer: e.target.value }, false) }),
        row.quotes.map((quote) => h("p", { class: "from" }, h("b", {}, "From your documents: "), [quote.header, quote.text].filter(Boolean).join(" | "), h("cite", {}, ` (${[quote.file, place(quote)].filter(Boolean).join(", ")})`))))))));
}

// --- Rest of the text ------------------------------------------------------

function rest({ app, check, review, change }) {
  const pages = [];
  for (const item of restOf(review, check.decisions)) {
    if (pages.at(-1)?.page !== item.page) pages.push({ page: item.page, items: [] });
    pages.at(-1).items.push(item);
  }
  return h("div", { class: "rest" },
    h("p", { class: "lead" }, "The app saw no requirement in these sentences. A missed requirement is the most expensive mistake, so skim them once and add what it missed."),
    pages.map(({ page, items }) => h("section", {}, page ? h("h2", {}, `Page ${page}`) : null, items.map((item) =>
      h("div", { class: "sentence" }, h("p", {}, item.text), h("button", { type: "button", class: "text", "aria-label": `Add to the list: ${item.text}`, onclick: () => { change(item.id, { verdict: "check" }, false); app.go(`check-${check.id}-requirements-${item.id}`); } }, "Add"))))));
}
