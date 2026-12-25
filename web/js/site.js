// The public pages: the moving example at the top, and the finished checks.
import { h, statusBar } from "./dom.js";
import { applyDecisions, CASES, decide } from "./rules.js";

// Real sentences from the sample documents in examples/, and what a check says about them.
const EXAMPLES = [
  {
    tab: "Tender", link: "app.html#check-tender",
    asks: { file: "Invitation to Tender", by: "Northmere City Council", place: "page 2, clause 3.2", before: "The Bidder must hold a valid ISO/IEC 27001 certificate that covers managed IT services.", mark: "The Bidder must hold a valid Cyber Essentials Plus certificate on the bid deadline", after: "The Bidder must have had an average turnover of at least £3 million a year." },
    says: { file: "certificate_register.pdf", by: "Your company", place: "page 1", rows: [["Certificate", "Valid until"], ["ISO/IEC 27001:2022", "14 October 2028"], ["Cyber Essentials Plus", "31 January 2027"], ["ISO 14001:2015", "22 May 2028"]], hit: 2 },
    verdict: "conflict", text: "Ends 26 days before the deadline",
  },
  {
    tab: "Security review", link: "app.html#check-security",
    asks: { file: "Supplier Security Requirements", by: "Harrow Vale Bank", place: "page 2, clause 4.3.2", before: "The Supplier must be able to restore the service within four hours after a failure.", mark: "The Supplier must inform the Bank about a security incident within 24 hours.", after: "The Supplier must fix critical vulnerabilities within seven days." },
    says: { file: "security_overview.pdf", by: "Your company", place: "page 1", before: "We have not had a reportable data breach since the company started in 2016.", mark: "If an incident affects a customer, we inform that customer within 48 hours." },
    verdict: "conflict", text: "24 hours asked, 48 hours found",
  },
  {
    tab: "Grant", link: "app.html#check-grant",
    asks: { file: "Community Energy Fund", by: "Calder Reach Foundation", place: "page 1, clause 3.1", mark: "The project must cut the building's energy use by at least 30%.", after: "An independent energy assessor must have confirmed the expected saving." },
    says: { file: "energy_report.pdf", by: "Your charity", place: "page 1", before: "With roof insulation, new windows and a heat pump it will use about 35,400 kWh.", mark: "That is a saving of 42%." },
    verdict: "met", text: "30% asked, 42% found",
  },
  {
    tab: "Supplier code", link: "app.html#check-audit",
    asks: { file: "Supplier Code of Conduct 2027", by: "Marlowe & Finch plc", place: "page 1, clause 4.2", before: "Waste water from dyeing must be tested at least every three months.", mark: "At least half of the electricity must come from renewable sources by the end of 2027.", after: "The Supplier must report its greenhouse gas emissions every year." },
    says: { file: "environment_report.pdf", by: "Your factory", place: "page 1", before: "In 2026 we used 2.1 million kWh of electricity.", mark: "38% came from the solar panels on our roof and from a green electricity contract." },
    verdict: "conflict", text: "Half is asked, 38% found",
  },
];

function sheet(el, page) {
  el.replaceChildren(
    h("header", {}, h("b", {}, page.file), h("span", {}, page.by)),
    page.rows
      ? h("table", {}, page.rows.map((cells, i) => h("tr", { class: i === 0 ? "th" : "" }, cells.map((cell) => h("td", {}, i === page.hit ? h("mark", {}, cell) : cell)))))
      : h("div", {}, page.before ? h("p", {}, page.before) : null, h("p", { class: "key" }, h("mark", {}, page.mark)), page.after ? h("p", {}, page.after) : null),
    h("footer", {}, page.place));
}

const demo = document.querySelector("#demo");
if (demo) {
  const tabs = demo.querySelector(".demotabs");
  let timer;
  const show = (index) => {
    const example = EXAMPLES[index];
    tabs.replaceChildren(...EXAMPLES.map((item, i) => h("button", { type: "button", "aria-pressed": String(i === index), onclick: () => { clearInterval(timer); show(i); tabs.children[i].focus(); } }, item.tab)));
    sheet(demo.querySelector(".asks"), example.asks);
    sheet(demo.querySelector(".says"), example.says);
    demo.querySelector(".result").replaceChildren(h("a", { class: `verdict v-${example.verdict}`, href: example.link }, h("b", {}, { met: "Proven", conflict: "Conflict" }[example.verdict]), h("span", {}, example.text)));
    const desk = demo.querySelector(".desk");
    desk.classList.remove("play");
    void desk.offsetWidth; // start the animation again
    desk.classList.add("play");
  };
  show(0);
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
    let next = 0;
    const start = () => { clearInterval(timer); timer = setInterval(() => show((next = (next + 1) % EXAMPLES.length)), 6500); };
    start();
    demo.addEventListener("pointerenter", () => clearInterval(timer));
    demo.addEventListener("focusin", () => clearInterval(timer));
  }
}

// --- Finished checks -------------------------------------------------------

const JOBS = [
  { id: "tender", job: "tender", file: "council_it", who: "Bid managers, sales teams and small firms that sell to public bodies", pain: "A council asks for 38 things on four pages. Four of them can throw the bid out before anybody reads the price.", company: "An IT service company" },
  { id: "security", job: "security", file: "bank_security", who: "Software companies that sell to banks, hospitals and other careful customers", pain: "The deal is agreed, then the security team sends its list. Every week without an answer is a week without the contract.", company: "A payroll software company" },
  { id: "grant", job: "grant", file: "energy_grant", who: "Charities, schools, community groups and research teams", pain: "Funders reject applications on formal points. Volunteers find that out after three weekends of writing.", company: "A village hall" },
  { id: "audit", job: "audit", file: "supplier_code", who: "Factories, farms and service firms with big customers", pain: "Each customer has its own code of conduct. The proof is spread over a handbook, a safety log and a report from last year.", company: "A textile factory" },
  { id: "catering", job: "tender", file: "university_catering", who: "A second tender, from another trade", pain: "A caterer bids for a university campus. One old hygiene rating and one insurance date decide everything.", company: "A catering company" },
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
          h("ul", {}, rows.filter((row) => row.warning || ["conflict", "missing"].includes(row.verdict)).slice(0, 3).map((row) => h("li", { class: `v-${row.verdict}` }, h("i", { "aria-hidden": "true" }), h("span", {}, h("strong", {}, row.title), " ", row.warning || row.reason)))),
          h("em", {}, "Open this check"))));
    }
  });
}
