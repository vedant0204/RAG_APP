// The workspace: navigation, dashboard, document library and the list of checks.
import { checkPage } from "./check.js";
import { h, plural, statusBar, toast } from "./dom.js";
import { findEngine, warmUp } from "./engine.js";
import { newPage } from "./new.js";
import { actionList, applyDecisions, CASES, daysBetween, decide, expiryList, showDate, today } from "./rules.js";
import { readAll, remove, save } from "./store.js";

const SAMPLES = [
  { id: "tender", job: "tender", file: "council_it" },
  { id: "security", job: "security", file: "bank_security" },
  { id: "grant", job: "grant", file: "energy_grant" },
  { id: "audit", job: "audit", file: "supplier_code" },
  { id: "catering", job: "tender", file: "university_catering" },
];

/** Everything the screens share. */
export const app = { checks: [], library: [], server: null, preview: Boolean(globalThis.claude?.use), draw, go };

export function go(route) {
  if (location.hash === `#${route}`) draw();
  else location.hash = route;
}

export function saveCheck(check) {
  // The review of a sample is part of the website; only the decisions are saved.
  // Files have their own record, so that saving a note stays fast.
  const { review, files, ...rest } = check;
  return save("checks", check.sample ? rest : { ...rest, review });
}

export function saveCheckFiles(check) {
  return save("checks", { id: `files-${check.id}`, files: check.files });
}

export function deleteCheck(check) {
  remove("checks", check.id);
  remove("checks", `files-${check.id}`);
  app.checks = app.checks.filter((other) => other !== check);
}

const rowsOf = (check) => applyDecisions(check.review, check.decisions);
export const nameOf = (check) => check.review.facts.title || check.review.tender;
/** Samples stay on the day they were made, so that their countdown keeps its meaning. */
export const dayOf = (check) => (check.sample ? check.review.created.slice(0, 10) : today());

export function countdown(check) {
  const deadline = check.review.dates?.deadline;
  if (!deadline) return null;
  const days = daysBetween(dayOf(check), deadline);
  return { days, text: days < 0 ? "Deadline passed" : days === 0 ? "Due today" : `${plural(days, "day")} left`, level: days < 0 ? "past" : days <= 14 ? "near" : "" };
}

function sidebar(route) {
  const link = (to, text, extra) => h("a", { href: `#${to}`, "aria-current": route === to || (to.startsWith("check-") && route.startsWith(to)) ? "page" : null, class: extra?.class }, text, extra?.after);
  const own = app.checks.filter((check) => !check.sample);
  const item = (check) => link(`check-${check.id}`, h("span", {}, nameOf(check)), { class: "check", after: h("i", { class: `level-${decide(rowsOf(check), true, CASES[check.job]).level}`, "aria-hidden": "true" }) });
  document.querySelector("#side").replaceChildren(...[
    h("a", { class: "brand", href: "index.html" }, h("img", { src: "icon.svg", alt: "", width: 28, height: 28 }), "MustMeet"),
    h("a", { class: "button mark", href: "#new" }, "New check"),
    h("div", { class: "links" }, link("home", "Dashboard"), link("library", "Company documents")),
    own.length ? h("div", { class: "group" }, h("h2", {}, "Your checks"), own.map(item)) : null,
    h("div", { class: "group" }, h("h2", {}, "Finished samples"), app.checks.filter((check) => check.sample).map(item)),
    h("div", { class: "links low" }, h("a", { href: "guide.html" }, "How to use it"), h("a", { href: "index.html" }, "About MustMeet")),
  ].filter(Boolean));
}

// --- Dashboard -------------------------------------------------------------

function dashboard() {
  const own = app.checks.filter((check) => !check.sample);
  const shown = own.length ? own : app.checks;
  const open = shown.flatMap((check) => actionList(rowsOf(check)));
  const stopped = shown.filter((check) => decide(rowsOf(check), true, CASES[check.job]).level === "stop");
  const papers = shown.flatMap((check) => expiryList(check.review).filter((paper) => ["bad", "soon"].includes(paper.level)).map((paper) => ({ ...paper, check }))).sort((a, b) => a.date.localeCompare(b.date));
  const next = shown.map((check) => ({ check, left: countdown(check) })).filter(({ left }) => left && left.days >= 0).sort((a, b) => a.left.days - b.left.days)[0];
  const figure = (value, label, note) => h("div", {}, h("dd", {}, String(value)), h("dt", {}, label), note ? h("small", {}, note) : null);
  return h("div", { class: "page" },
    h("header", { class: "title" }, h("h1", {}, "Dashboard"), h("a", { class: "button", href: "#new" }, "New check")),
    own.length ? null : h("section", { class: "start" },
      h("div", {}, h("h2", {}, "Start with your own documents"),
        h("p", {}, "Add the document with the requirements and the papers of your company. The quick check takes a few seconds and your files stay in this browser."),
        h("div", { class: "row" }, h("a", { class: "button", href: "#new" }, "Check your documents"), h("a", { class: "button plain", href: "#check-tender" }, "Look at a finished sample"))),
      h("ol", {}, ["Choose the job, for example a tender or a security review.", "Add the files.", "Read the answer, fix the gaps, copy the draft answers."].map((text) => h("li", {}, text)))),
    h("section", {},
      h("h2", {}, own.length ? "All your checks" : "What it looks like with five checks (invented companies)"),
      h("dl", { class: "figures" },
        figure(next ? next.left.days : "–", "days to the next deadline", next ? nameOf(next.check) : ""),
        figure(stopped.length, stopped.length === 1 ? "check is blocked" : "checks are blocked", "A pass/fail condition is not proven"),
        figure(open.length, open.length === 1 ? "open point" : "open points", "Conflicts, gaps and things to read"),
        figure(papers.length, papers.length === 1 ? "paper runs out" : "papers run out", "Before the deadline or the start")),
      h("div", { class: "table checks", role: "table", "aria-label": "Checks" },
        h("div", { class: "head", role: "row" }, ["Check", "Deadline", "Requirements", "Answer"].map((text) => h("span", { role: "columnheader" }, text))),
        shown.map(checkRow))),
    papers.length ? h("section", {}, h("h2", {}, "Papers to renew"),
      h("div", { class: "table papers", role: "table", "aria-label": "Papers to renew" },
        h("div", { class: "head", role: "row" }, ["Ends on", "Paper", "Effect", "Check"].map((text) => h("span", { role: "columnheader" }, text))),
        papers.map((paper) => h("a", { class: "line", role: "row", href: `#check-${paper.check.id}-evidence` },
          h("b", { role: "cell" }, showDate(paper.date)), h("span", { role: "cell" }, paper.text, h("small", {}, paper.file)),
          h("span", { role: "cell", class: `flag ${paper.level}` }, paper.effect), h("span", { role: "cell" }, nameOf(paper.check)))))) : null);
}

function checkRow(check) {
  const rows = rowsOf(check);
  const signal = decide(rows, true, CASES[check.job]);
  const left = countdown(check);
  const open = actionList(rows).length;
  return h("a", { class: "line", role: "row", href: `#check-${check.id}` },
    h("span", { role: "cell" }, h("b", {}, nameOf(check)), h("small", {}, [CASES[check.job].name, check.review.facts.buyer].filter(Boolean).join(", "))),
    h("span", { role: "cell" }, showDate(check.review.dates?.deadline) || "No date found", left ? h("small", { class: left.level }, left.text) : null),
    h("span", { role: "cell" }, statusBar(rows), h("small", {}, `${plural(rows.filter((r) => r.kind !== "none").length, "requirement")}, ${open} open`)),
    h("span", { role: "cell", class: `answer level-${signal.level}` }, h("i", { "aria-hidden": "true" }), { stop: "Blocked", unclear: "Your call", change: "Go, with changes", go: "Go" }[signal.level]));
}

// --- Company documents -----------------------------------------------------

const size = (bytes) => (bytes > 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1000))} KB`);

function library() {
  return h("div", { class: "page" },
    h("header", { class: "title" }, h("h1", {}, "Company documents")),
    h("p", { class: "lead" }, "Papers you use again and again: certificates, insurance, policies, case studies. Keep them here once and every new check can use them. They stay in this browser and are not uploaded."),
    h("label", { class: "drop" }, h("b", {}, "Add documents"), h("span", {}, "PDF, Word, Excel or text"),
      h("input", { type: "file", multiple: true, accept: ".pdf,.docx,.xlsx,.txt,.md", onchange: async (event) => { await keepFiles([...event.target.files]); draw(); toast("Saved in this browser"); } })),
    app.library.length
      ? h("div", { class: "table files", role: "table", "aria-label": "Company documents" },
          h("div", { class: "head", role: "row" }, ["Document", "Size", "Added", ""].map((text) => h("span", { role: "columnheader" }, text))),
          app.library.map((file) => h("div", { class: "line", role: "row" }, h("b", { role: "cell" }, file.name), h("span", { role: "cell" }, size(file.bytes.length)), h("span", { role: "cell" }, showDate(file.added)),
            h("span", { role: "cell" }, h("button", { type: "button", class: "text", onclick: () => { remove("library", file.name); app.library = app.library.filter((other) => other !== file); draw(); } }, "Remove")))))
      : h("p", { class: "empty" }, "No documents yet."));
}

export async function keepFiles(files) {
  for (const file of files) {
    const item = { name: file.name, bytes: file.bytes || new Uint8Array(await file.arrayBuffer()), added: today() };
    app.library = [...app.library.filter((other) => other.name !== item.name), item];
    save("library", item);
  }
}

// --- Start -----------------------------------------------------------------

let shown = "";
function draw() {
  const route = location.hash.slice(1) || "home";
  const main = document.querySelector("#main");
  const [, id, view, row] = route.match(/^check-([a-z0-9]+)(?:-([a-z]+))?(?:-(\w+))?$/) || [];
  const check = app.checks.find((item) => item.id === id);
  sidebar(route);
  const screen = check ? checkPage(app, check, view || "overview", row) : route.startsWith("new") ? newPage(app, route) : route === "library" ? library() : dashboard();
  main.replaceChildren(screen);
  const place = route.split("-").slice(0, 3).join("-");
  if (shown !== place) {
    scrollTo(0, 0);
    if (shown) main.focus({ preventScroll: true });
  }
  shown = place;
  document.title = `${check ? nameOf(check) : { new: "New check", library: "Company documents" }[route] || "Dashboard"} | MustMeet`;
}

async function start() {
  const [server, saved, files, ...samples] = await Promise.all([
    findEngine(),
    readAll("checks"),
    readAll("library"),
    ...SAMPLES.map(({ file }) => fetch(`samples/${file}.json`).then((reply) => (reply.ok ? reply.json() : null), () => null)),
  ]);
  app.server = server;
  app.library = files;
  const records = Object.fromEntries(saved.map((item) => [item.id, item]));
  const decisions = Object.fromEntries(saved.filter((check) => check.sample).map((check) => [check.id, check.decisions]));
  app.checks = [
    ...saved.filter((check) => check.review).map((check) => ({ ...check, files: records[`files-${check.id}`]?.files || [] })).sort((a, b) => b.review.created.localeCompare(a.review.created)),
    ...SAMPLES.flatMap((sample, i) => (samples[i] ? [{ ...sample, sample: true, review: samples[i], decisions: decisions[sample.id] || {} }] : [])),
  ];
  addEventListener("hashchange", draw);
  draw();
  if (location.hash.startsWith("#new")) warmUp();
}
start();
