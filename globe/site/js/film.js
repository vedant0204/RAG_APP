// The words and buttons of a film: what the player shows on the globe, told step by step at the foot of the screen.
import { ScenePlayer } from "./scene.js";
const $ = (s, el = document) => el.querySelector(s), esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const I = { back: '<path d="m14.5 6-6 6 6 6"/>', next: '<path d="m9.5 6 6 6-6 6"/>', x: '<path d="m7 7 10 10M17 7 7 17"/>' }, icon = (k) => `<svg viewBox="0 0 24 24" aria-hidden="true">${I[k]}</svg>`;
export const PLAY = '<svg viewBox="0 0 24 24" aria-hidden="true"><path class="p1" d="M8 5v14M16 5v14"/><path class="p2" d="M8 5.5v13l10.5-6.5z"/></svg>';

export class Film extends EventTarget {
  constructor(G, el, canvas) { super(); this.el = el; this.player = new ScenePlayer(G, { canvas }); G.extras.push(this.player); this.G = G; this.#wire(); }
  get scene() { return this.player.scene; }
  get on() { return !this.el.hidden; }
  async open(id) {
    const turn = (this.turn = (this.turn || 0) + 1), opened = this.player.open(id); this.el.hidden = false; this.el.innerHTML = '<div class="cap"><p class="date">Opening the story</p></div>'; document.body.classList.add("film"); const s = await opened.then(() => this.player.scene); if (turn !== this.turn || !s) return;
    this.el.innerHTML = `<div class="cap" aria-live="polite"><p class="date"></p><h2></h2><p class="say"></p></div>
<div class="reel"><button type="button" data-f="back" aria-label="Step back">${icon("back")}</button><b class="count"></b><button type="button" class="on" data-f="next">Next${icon("next")}</button><button type="button" class="word" data-f="again">See it again</button><span class="how">Drag to look around, scroll to come closer</span><button type="button" class="word" data-f="about">Sources</button><button type="button" data-f="close" aria-label="Leave the story">${icon("x")}</button></div>`;
    this.#step(); this.player.play(); this.#state(); this.dispatchEvent(new Event("open"));
  }
  close() { if (!this.on) return; this.turn++; this.player.close(); this.el.hidden = true; this.el.innerHTML = ""; document.body.classList.remove("film"); this.dispatchEvent(new Event("close")); }
  toggle() { const p = this.player; if (!p.scene) return; if (p.playing) p.pause(); else if (p.step >= p.scene.steps.length - 1 && p.t >= 1) { p.go(0); p.play(); } else p.play(); }
  #step() {
    const s = this.scene, n = this.player.step, x = s?.steps[n]; if (!x) return; const cap = $(".cap", this.el); if (!cap?.querySelector("h2")) return; $(".date", cap).textContent = x.date || ""; $("h2", cap).textContent = n === 0 && !x.title ? s.title : x.title || ""; $(".say", cap).textContent = x.say || ""; cap.style.animation = "none"; void cap.offsetWidth; cap.style.animation = "";
    $(".count", this.el).textContent = `${n + 1} of ${s.steps.length}`; $("[data-f=back]", this.el).disabled = n === 0; $("[data-f=next]", this.el).disabled = n === s.steps.length - 1; this.dispatchEvent(new CustomEvent("step", { detail: { step: n, year: this.player.year } }));
  }
  #state() {}
  frame() {}
  #wire() {
    this.player.addEventListener("step", () => this.#step()); this.player.addEventListener("state", () => this.#state()); this.player.addEventListener("end", () => { this.#state(); this.dispatchEvent(new Event("end")); });
    this.el.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; const p = this.player, f = b.dataset.f; if (f === "again") p.go(p.step); else if (f === "back") p.back(); else if (f === "next") p.next(); else if (f === "play") this.toggle(); else if (f === "close") this.close(); else if (f === "about") this.dispatchEvent(new Event("about")); });
  }
}
