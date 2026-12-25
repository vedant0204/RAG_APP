// Small helpers for the screens.
import { VERDICTS } from "./rules.js";

/** Make an element. Strings become text, so document content cannot add markup. */
export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (key === "value") el.value = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

export function svg(tag, props, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(props || {})) el.setAttribute(key, value);
  el.append(...children.flat());
  return el;
}

export const badge = (verdict) => h("span", { class: `badge v-${verdict}` }, h("i", { "aria-hidden": "true" }, VERDICTS[verdict].icon), VERDICTS[verdict].label);

const ORDER = ["met", "done", "partly", "check", "conflict", "missing", "todo", "waiting"];
export const countVerdicts = (rows) =>
  ORDER.map((verdict) => [verdict, rows.filter((row) => row.verdict === verdict && row.kind !== "none").length]).filter(([, count]) => count);

/** One bar for all requirements, split by status. */
export function statusBar(rows) {
  const counts = countVerdicts(rows);
  return h("span", { class: "statusbar", role: "img", "aria-label": counts.map(([v, n]) => `${n} ${VERDICTS[v].label}`).join(", ") },
    counts.map(([verdict, count]) => h("i", { class: `v-${verdict}`, style: `flex-grow:${count}`, title: `${count} ${VERDICTS[verdict].label}` })));
}

let timer;
/** A short message at the bottom of the screen. */
export function toast(text) {
  const box = document.querySelector("#toast");
  box.textContent = text;
  box.classList.add("on");
  clearTimeout(timer);
  timer = setTimeout(() => box.classList.remove("on"), 2600);
}

export async function copy(text, what = "Copied") {
  try {
    await navigator.clipboard.writeText(text);
    toast(what);
  } catch {
    const area = h("textarea", { value: text, class: "offscreen" });
    document.body.append(area);
    area.select();
    toast(document.execCommand("copy") ? what : "Your browser blocked copying.");
    area.remove();
  }
}

export async function saveFile(name, blob) {
  // Inside a Claude artifact, files are saved through the page around it.
  if (globalThis.claude?.use) {
    const downloads = await globalThis.claude.use("downloads");
    if (!downloads) return toast("Saving files is not possible in this preview.");
    try {
      await downloads.save({ filename: name, data: blob });
    } catch {
      toast("The file was not saved.");
    }
    return;
  }
  const link = h("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}

export const plural = (count, one, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
