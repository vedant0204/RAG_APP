// Run: node --test tests/review.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { actionList, applyDecisions, bidSignal, excelSheets, restOf } from "../static/review.js";

const row = (id, verdict, extra = {}) => ({
  id, verdict, kind: "qualify", mandatory: true, title: id, text: id, context: "", page: 1, section: "", chapter: "", ref: "", reason: "", warning: "", quotes: [], ...extra,
});
const review = (...requirements) => ({ tender: "t.pdf", evidence: [], model: "m", created: "2027-01-01T00:00:00", facts: {}, finished: true, requirements });

test("one failed pass/fail condition stops the bid", () => {
  const signal = bidSignal([row("a", "met"), row("b", "missing"), row("c", "conflict", { mandatory: false })]);
  assert.equal(signal.level, "stop");
  assert.equal(signal.title, "Not ready to bid: 1 pass/fail condition is not proven");
  assert.deepEqual(signal.rows.map((r) => r.id), ["b"]);
});

test("an unclear condition is a decision for a person", () => {
  assert.equal(bidSignal([row("a", "partly")]).level, "unclear");
  assert.equal(bidSignal([row("a", "check")]).level, "unclear");
});

test("open service requirements do not stop the bid", () => {
  assert.equal(bidSignal([row("a", "met"), row("b", "conflict", { kind: "deliver" })]).level, "change");
});

test("optional requirements and bid documents never block", () => {
  const rows = [row("a", "met"), row("b", "missing", { mandatory: false }), row("c", "todo", { kind: "submit" })];
  assert.equal(bidSignal(rows).level, "go");
});

test("no signal before the check is finished", () => {
  const signal = bidSignal([row("a", "missing"), row("b", "waiting")], false);
  assert.equal(signal.level, "busy");
  assert.equal(signal.text, "1 requirement to go.");
});

test("a person can overrule the model, leave a sentence out and put one back", () => {
  const rows = applyDecisions(review(row("a", "missing"), row("b", "missing"), row("c", "none", { kind: "none" })), {
    a: { verdict: "met", owner: "Sam" },
    b: { verdict: "none" },
    c: { verdict: "check" },
  });
  assert.deepEqual(rows.map((r) => [r.verdict, r.kind, r.changed]), [["met", "qualify", true], ["none", "none", true], ["check", "deliver", true]]);
  assert.equal(rows[0].owner, "Sam");
  assert.equal(bidSignal(rows).level, "change");
});

test("a wrong type can be corrected, and the bid signal follows", () => {
  const one = review(row("a", "missing", { kind: "deliver" }), row("b", "todo", { kind: "submit" }));
  assert.equal(bidSignal(applyDecisions(one)).level, "change");
  const rows = applyDecisions(one, { a: { kind: "qualify" }, b: { kind: "deliver" } });
  assert.equal(bidSignal(rows).level, "stop");
  assert.deepEqual(rows.map((r) => [r.kind, r.verdict, r.changed]), [["qualify", "missing", true], ["deliver", "check", true]]);
  assert.equal(applyDecisions(one, { a: { kind: "submit" } })[0].verdict, "todo");
});

test("a sentence the app missed can be added in its place", () => {
  const one = { ...review(row("R1", "met"), row("R2", "met")), rest: [{ id: "S1", text: "Vans are electric.", after: "R1" }, { id: "S2", text: "Welcome.", after: "" }] };
  assert.deepEqual(applyDecisions(one).map((r) => r.id), ["R1", "R2"]);
  const decisions = { S1: { verdict: "check" } };
  const rows = applyDecisions(one, decisions);
  assert.deepEqual(rows.map((r) => [r.id, r.kind, r.verdict]), [["R1", "qualify", "met"], ["S1", "deliver", "check"], ["R2", "qualify", "met"]]);
  assert.equal(rows[1].changed, true);
  assert.deepEqual(restOf(one, decisions).map((r) => r.id), ["S2"]);
  assert.equal(excelSheets(one, decisions)[1].data.length, 4);
});

test("actions start with the conditions that can lose the bid", () => {
  const rows = [row("service", "conflict", { kind: "deliver" }), row("optional", "missing", { mandatory: false }), row("half", "partly"), row("fail", "conflict"), row("fine", "met")];
  assert.deepEqual(actionList(rows).map((r) => r.id), ["fail", "half", "service", "optional"]);
});

test("the Excel file says who decided", () => {
  const [summary, matrix, actions] = excelSheets(review(row("a", "missing"), row("b", "met"), row("c", "none", { kind: "none" })), { a: { verdict: "met" } });
  assert.equal(matrix.data.length, 3); // header and two rows; left-out sentences are not exported
  assert.equal(matrix.data[1][7].value, "Person");
  assert.equal(matrix.data[2][7].value, "AI, not confirmed");
  assert.equal(actions.data.length, 1);
  assert.match(summary.data[1][0].value, /No blockers/);
});

test("the example on the web page is a finished review", () => {
  const example = JSON.parse(readFileSync(new URL("../static/example.json", import.meta.url)));
  assert.equal(example.finished, true);
  assert.ok(example.requirements.every((r) => r.verdict !== "waiting"));
  assert.ok(excelSheets(example, {}).length === 3);
});
