// The public pages: the moving story at the top, and the finished checks.
import { h, statusBar } from "./dom.js";
import { applyDecisions, CASES, decide, whyOf } from "./rules.js";

// The scene needs WebGL and a person who does not mind movement. Everybody else gets pictures.
const story = document.querySelector("#story");
if (story && !matchMedia("(prefers-reduced-motion: reduce)").matches && document.createElement("canvas").getContext("webgl2")) {
  story.classList.add("on");
  document.documentElement.classList.add("storm");
  const pictures = () => { story.classList.remove("on", "ready"); document.documentElement.classList.remove("storm"); story.querySelectorAll("[style]").forEach((el) => el.removeAttribute("style")); };
  import("./story.js").then(({ startStory }) => startStory(story)).then((scene) => { story.classList.add("ready"); scene.play(pictures); })
    .catch((error) => { console.warn("The moving story did not start:", error); pictures(); });
}

// --- Finished checks -------------------------------------------------------

const JOBS = [
  { id: "tender", job: "tender", file: "council_it", who: "Bid managers, sales teams and small firms that sell to public bodies", pain: "A council asks for almost 40 things on four pages. One missing certificate can throw the bid out before anybody reads the price.", company: "An IT service company" },
  { id: "security", job: "security", file: "bank_security", who: "Software companies that sell to banks, hospitals and other careful customers", pain: "The deal is agreed, then the security team sends its list. Every week without an answer is a week without the contract.", company: "A payroll software company" },
  { id: "grant", job: "grant", file: "energy_grant", who: "Charities, schools, community groups and research teams", pain: "One formal point can sink an application, and the volunteers who wrote it hear about it weeks later.", company: "A village hall" },
  { id: "audit", job: "audit", file: "supplier_code", who: "Factories, farms and service firms with big customers", pain: "Each customer has its own code of conduct. The proof is spread over a handbook, a safety log and a report from last year.", company: "A textile factory" },
  { id: "catering", job: "tender", file: "university_catering", who: "A second tender, from another trade", pain: "A caterer bids for a university campus. One kitchen is rated 4 where 5 is asked, and the insurance ends before the deadline.", company: "A catering company" },
];

const cases = document.querySelector("#cases");
const jobs = document.querySelector("#jobs");
if (cases || jobs) {
  const reviews = await Promise.all(JOBS.map(({ file }) => fetch(`samples/${file}.json`).then((reply) => reply.json(), () => null)));
  JOBS.forEach((item, i) => {
    const review = reviews[i];
    if (!review) return;
    const rows = applyDecisions(review, {});
    const signal = decide(rows, true, CASES[item.job]);
    const asked = rows.filter((row) => row.kind !== "none").length;
    if (cases) {
      cases.append(h("a", { href: `app.html#check-${item.id}` },
        h("span", {}, h("b", {}, i === 4 ? "Catering contract" : CASES[item.job].name), h("small", {}, `${item.company} answers ${review.facts.buyer}`)),
        h("span", {}, statusBar(rows), h("small", {}, `${asked} demands`)),
        h("span", { class: `end level-${signal.level}` }, signal.title)));
    }
    if (jobs) {
      const words = CASES[item.job];
      jobs.append(h("section", { id: item.id },
        h("div", {}, h("h2", {}, i === 4 ? "Tender, second example" : words.name), h("p", { class: "who" }, item.who), h("p", {}, item.pain),
          h("dl", {}, h("div", {}, h("dt", {}, "You add"), h("dd", {}, words.listHint)), h("div", {}, h("dt", {}, "And your proof"), h("dd", {}, words.proof)))),
        h("a", { class: "example", href: `app.html#check-${item.id}` }, h("small", {}, `${item.company} answers ${review.facts.buyer}`), h("b", { class: `level-${signal.level}` }, signal.title), statusBar(rows),
          h("ul", {}, rows.filter((row) => row.warning || ["conflict", "missing"].includes(row.verdict)).slice(0, 3).map((row) => h("li", { class: `v-${row.verdict}` }, h("i", { "aria-hidden": "true" }), h("span", {}, h("strong", {}, row.title), " ", whyOf(row))))),
          h("em", {}, "Open this check"))));
    }
  });
}
