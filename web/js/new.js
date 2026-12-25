// The form that starts a check, and the screen while it runs.
import { h, plural, statusBar } from "./dom.js";
import { startCheck, warmUp } from "./engine.js";
import { applyDecisions, CASES } from "./rules.js";
import { keepFiles, saveCheck, saveCheckFiles } from "./app.js";

const TYPES = ".pdf,.docx,.xlsx,.txt,.md";
const MODEL = "gemma4:e4b";
const form = { job: "tender", list: null, papers: [], library: new Set(), engine: "quick", keep: false, error: "", title: "", deadline: "", url: "http://localhost:11434", model: MODEL, key: "", from: null };
let running = null;

const read = async (file) => ({ name: file.name, bytes: new Uint8Array(await file.arrayBuffer()) });
const accepted = (file) => TYPES.split(",").some((type) => file.name.toLowerCase().endsWith(type));

/** Start again with the files of an earlier check. */
export async function prepareAgain(app, check) {
  const files = check.sample ? await sampleFiles(check.file) : check.files;
  Object.assign(form, { job: check.job, list: files[0], papers: files.slice(1), library: new Set(), error: "", title: "", deadline: "", ...check.given, from: check });
  app.go("new-again");
}

async function sampleFiles(name) {
  const names = await fetch("samples/files.json").then((reply) => reply.json());
  const load = async (path, file) => {
    const reply = await fetch(path);
    if (!reply.ok) throw new Error(`${path}: ${reply.status}`);
    return { name: file, bytes: new Uint8Array(await reply.arrayBuffer()) };
  };
  return Promise.all([load(`samples/${name}/tender.pdf`, "tender.pdf"), ...names[name].map((file) => load(`samples/${name}/company/${encodeURIComponent(file)}`, file))]);
}

export function newPage(app, route) {
  if (running) return progress(app);
  if (route === "new" && form.from) Object.assign(form, { from: null, list: null, papers: [], title: "", deadline: "" });
  warmUp();
  const words = CASES[form.job];
  const papers = form.papers.length + form.library.size;
  const drop = (title, hint, multiple, onfiles) =>
    h("label", {
      class: "drop",
      ondragover: (e) => { e.preventDefault(); e.currentTarget.classList.add("over"); },
      ondragleave: (e) => e.currentTarget.classList.remove("over"),
      ondrop: (e) => { e.preventDefault(); take([...e.dataTransfer.files], onfiles); },
    }, h("b", {}, title), h("span", {}, hint), h("em", {}, multiple ? "Choose files" : "Choose a file", h("small", {}, `or drop ${multiple ? "them" : "it"} here. PDF, Word, Excel or text`)),
      h("input", { type: "file", accept: TYPES, multiple, onchange: (e) => take([...e.target.files], onfiles) }));
  const take = async (files, onfiles) => {
    const good = files.filter(accepted);
    form.error = good.length < files.length ? "Only PDF, Word (.docx), Excel (.xlsx), text and Markdown files work. Save old .doc and .xls files in the new format first." : "";
    onfiles(await Promise.all(good.map(read)));
    app.draw();
  };
  const chip = (name, onremove, note) => h("li", {}, h("span", {}, name, note ? h("small", {}, note) : null), h("button", { type: "button", "aria-label": `Remove ${name}`, onclick: () => { onremove(); app.draw(); } }, "×"));

  return h("div", { class: "page new" },
    h("header", { class: "title" }, h("h1", {}, form.from ? "Add proof and check again" : "New check")),
    form.from ? h("p", { class: "lead" }, "The files of the last check are still here. Add what was missing. Your decisions, owners and notes stay.") : null,
    h("section", {}, h("h2", {}, h("span", {}, "1"), "What are you checking?"),
      h("div", { class: "jobs", role: "radiogroup", "aria-label": "Kind of check" }, Object.entries(CASES).map(([id, job]) =>
        h("button", { type: "button", role: "radio", "aria-checked": String(form.job === id), onclick: () => { form.job = id; app.draw(); } }, h("b", {}, job.name), h("span", {}, job.about))))),
    h("section", {}, h("h2", {}, h("span", {}, "2"), "Add the files"),
      words.sample && !form.list && !papers ? h("p", { class: "hintline" }, "No files at hand? ", h("button", { type: "button", class: "text", onclick: async () => {
        const [list, ...rest] = await sampleFiles(words.sample);
        Object.assign(form, { list, papers: rest, error: "" });
        app.draw();
      } }, "Fill in the sample files")) : null,
      h("div", { class: "drops" },
        h("div", {}, form.list
          ? h("div", { class: "chosen" }, h("b", {}, words.list), h("ul", {}, chip(form.list.name, () => (form.list = null))))
          : drop(words.list, words.listHint, false, ([file]) => file && (form.list = file))),
        h("div", {}, drop("Your documents", words.proof, true, (files) => (form.papers = [...form.papers.filter((old) => !files.some((file) => file.name === old.name)), ...files])),
          papers ? h("ul", { class: "chips" }, form.papers.map((file) => chip(file.name, () => (form.papers = form.papers.filter((other) => other !== file)))),
            [...form.library].map((name) => chip(name, () => form.library.delete(name), "saved"))) : null,
          app.library.some((file) => !form.library.has(file.name)) ? h("p", { class: "hintline" }, "Saved documents: ",
            h("button", { type: "button", class: "text", onclick: () => { app.library.forEach((file) => form.library.add(file.name)); app.draw(); } }, `Use all ${app.library.length}`)) : null,
          form.papers.length ? h("label", { class: "tick" }, h("input", { type: "checkbox", checked: form.keep, onchange: (e) => (form.keep = e.target.checked) }), "Keep these documents in this browser for the next check") : null)),
      h("div", { class: "given" },
        h("label", { class: "field" }, h("span", {}, "Deadline"), h("input", { id: "given-deadline", type: "date", value: form.deadline, onchange: (e) => (form.deadline = e.target.value) })),
        h("label", { class: "field" }, h("span", {}, "Name of this check"), h("input", { id: "given-title", value: form.title, maxlength: 90, oninput: (e) => (form.title = e.target.value) })),
        h("p", {}, "Optional. Leave them empty to take them from the document. Certificates and insurance are compared with the deadline."))),
    h("section", {}, h("h2", {}, h("span", {}, "3"), "How should it check?"), engines(app)),
    form.error ? h("p", { class: "error", role: "alert" }, form.error) : null,
    h("div", { class: "row submit" },
      h("button", { type: "button", class: "button big", disabled: !form.list || !papers || !engineReady(app), onclick: () => begin(app) }, form.engine === "quick" ? "Start the quick check" : "Start the AI check"),
      !form.list ? h("span", {}, `Add ${words.list.toLowerCase()} first.`) : !papers ? h("span", {}, "Add at least one of your own documents.") : null));
}

const engineReady = (app) => form.engine === "quick" || (app.server ? app.server.ready : form.engine === "google" ? form.key.trim() : form.engine === "ollama");

function engines(app) {
  const option = (id, title, text, note, more, disabled) =>
    h("div", { class: `engine${form.engine === id ? " on" : ""}${disabled ? " off" : ""}` },
      h("label", {}, h("input", { type: "radio", name: "engine", checked: form.engine === id, disabled, onchange: () => { form.engine = id; app.draw(); } }),
        h("span", {}, h("b", {}, title), h("span", {}, text), h("small", {}, note))),
      form.engine === id ? more : null);
  const field = (label, name, extra) => h("label", { class: "field" }, h("span", {}, label), h("input", { value: form[name], oninput: (e) => { form[name] = e.target.value; toggle(); }, ...extra }));
  const toggle = () => document.querySelector(".submit .button")?.toggleAttribute("disabled", !form.list || !(form.papers.length + form.library.size) || !engineReady(app));
  const quick = option("quick", "Quick check", "Lists every requirement, shows sentences that may prove it, compares numbers and finds papers that expire too early. It never says “Proven”.", "No AI. A few seconds. Your files stay in this browser.");
  if (app.server) {
    const { model, local, ready } = app.server;
    return h("div", { class: "engines" }, quick, option("server", "AI check", "Reads the best passages for each requirement, decides whether they prove it, says why, and drafts the answer.",
      ready ? `${model}${local ? " on this computer. Your files stay here. Expect 10 to 35 seconds for each requirement without a graphics card." : " at Google. Do not use it for confidential files."}` : `Not ready. Start Ollama and run: ollama pull ${model}`, null, !ready));
  }
  const off = app.preview ? "Not possible inside this preview. Use the website or run the app on your computer." : null;
  return h("div", { class: "engines" }, quick,
    option("ollama", "AI check with Ollama", "An open model on your own computer reads the passages, decides, says why and drafts the answer.", off || "Free and private. Ollama must allow this website, see the guide.",
      h("div", { class: "fields" }, field("Address", "url"), field("Model", "model"), h("a", { href: "guide.html#ai" }, "Set up Ollama in 3 steps")), Boolean(off)),
    option("google", "AI check with your Google key", "The same check with an open Gemma model at Google. Faster than most laptops.", off || "Your text goes to Google. On the free plan Google may use it to improve its products, so do not use it for confidential files.",
      h("div", { class: "fields" }, field("Google AI Studio key", "key", { type: "password", autocomplete: "off", placeholder: "Stays in this tab and is never saved" })), Boolean(off)));
}

async function begin(app) {
  const files = [form.list, ...form.papers, ...app.library.filter((file) => form.library.has(file.name) && !form.papers.some((other) => other.name === file.name)).map(({ name, bytes }) => ({ name, bytes }))];
  if (form.keep) keepFiles(form.papers);
  const engine = form.engine === "google" ? { kind: "google", model: "gemma-4-26b-a4b-it", key: form.key.trim() } : { kind: form.engine === "server" ? "ai" : form.engine, url: form.url.trim(), model: form.model.trim() };
  const { job, from } = form;
  const given = { title: form.title.trim(), deadline: form.deadline };
  running = { job, step: null, engine: form.engine };
  form.error = "";
  const work = startCheck(files, engine, given, (step) => {
    if (!running) return;
    running.step = step;
    if (location.hash.startsWith("#new")) app.draw();
  });
  running.stop = work.stop;
  app.draw();
  try {
    const review = await work.done;
    const own = from && !from.sample;
    const check = {
      id: own ? from.id : `c${Date.now().toString(36)}`,
      job, review, files, given,
      decisions: from ? keepDecisions(from) : {},
      before: from ? Object.fromEntries(applyDecisions(from.review, from.decisions).map((row) => [row.id, row.verdict])) : null,
    };
    app.checks = [check, ...app.checks.filter((other) => other.id !== check.id)];
    saveCheck(check);
    saveCheckFiles(check);
    Object.assign(form, { list: null, papers: [], library: new Set(), from: null, keep: false, title: "", deadline: "" });
    running = null;
    if (location.hash.startsWith("#new")) app.go(`check-${check.id}`);
    else app.draw();
  } catch (error) {
    running = null;
    form.error = error.message === "stopped" ? "" : error.message;
    if (location.hash.startsWith("#new")) app.draw();
  }
}

/** New proof can change a status, so only what people wrote is kept, not the old "still open" statuses. */
function keepDecisions(check) {
  const kept = {};
  for (const [id, mine] of Object.entries(check.decisions)) {
    const { verdict, ...rest } = mine;
    kept[id] = ["met", "none", "done"].includes(verdict) || id.startsWith("S") ? mine : rest;
  }
  return kept;
}

function progress(app) {
  const { step, engine } = running;
  const rows = step ? applyDecisions(step.review, {}).filter((row) => row.kind !== "none") : [];
  const share = step ? Math.round((100 * step.done) / step.total) : 0;
  return h("div", { class: "page running" },
    h("h1", {}, engine === "quick" ? "Reading your files" : "Checking"),
    h("p", { class: "lead", role: "status" }, step ? step.message : "Starting the engine. The first time takes a few seconds."),
    h("div", { class: "meter", role: "progressbar", "aria-valuenow": share, "aria-valuemin": 0, "aria-valuemax": 100, "aria-label": "Progress" }, h("i", { style: `width:${Math.max(3, share)}%` })),
    rows.length ? h("section", {}, statusBar(rows), h("p", {}, `${plural(rows.length, "requirement")} found so far. You can keep using the app in the meantime.`)) : null,
    h("button", { type: "button", class: "button plain", onclick: () => running?.stop() }, "Stop"));
}
