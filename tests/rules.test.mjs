// Run: node --test tests/rules.test.mjs
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { actionList, answerDocument, applyDecisions, buyerQuestion, CASES, colleagueMessage, decide, excelSheets, expiryList, restOf, suggestedDue, whyOf } from "../web/js/rules.js";

const row = (id, verdict, extra = {}) => ({
  id, verdict, kind: "qualify", mandatory: true, title: id, text: id, context: "", page: 1, section: "", chapter: "", ref: "", reason: "", warning: "", quotes: [], ...extra,
});
const review = (...requirements) => ({ tender: "t.pdf", evidence: [], model: "m", created: "2027-01-01T00:00:00", facts: {}, finished: true, requirements });

test("one failed pass/fail condition stops the bid", () => {
  const signal = decide([row("a", "met"), row("b", "missing"), row("c", "conflict", { mandatory: false })]);
  assert.equal(signal.level, "stop");
  assert.equal(signal.title, "Not ready to bid: 1 pass/fail condition is not proven");
  assert.deepEqual(signal.rows.map((r) => r.id), ["b"]);
});

test("an unclear condition is a decision for a person", () => {
  assert.equal(decide([row("a", "partly")]).level, "unclear");
  assert.equal(decide([row("a", "check")]).level, "unclear");
});

test("open service requirements do not stop the bid", () => {
  assert.equal(decide([row("a", "met"), row("b", "conflict", { kind: "deliver" })]).level, "change");
});

test("optional requirements and bid documents never block", () => {
  const rows = [row("a", "met"), row("b", "missing", { mandatory: false }), row("c", "todo", { kind: "submit" })];
  assert.equal(decide(rows).level, "go");
});

test("no signal before the check is finished", () => {
  const signal = decide([row("a", "missing"), row("b", "waiting")], false);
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
  assert.equal(decide(rows).level, "change");
});

test("a wrong type can be corrected, and the bid signal follows", () => {
  const one = review(row("a", "missing", { kind: "deliver" }), row("b", "todo", { kind: "submit" }));
  assert.equal(decide(applyDecisions(one)).level, "change");
  const rows = applyDecisions(one, { a: { kind: "qualify" }, b: { kind: "deliver" } });
  assert.equal(decide(rows).level, "stop");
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
  assert.equal(matrix.data[2][7].value, "Software, not confirmed");
  assert.equal(actions.data.length, 1);
  assert.match(summary.data[1][0].value, /no blockers/);
});

test("the words follow the job", () => {
  assert.match(decide([row("a", "missing")], true, CASES.grant).title, /^Not ready to apply: 1/);
  assert.match(decide([row("a", "met")], true, CASES.audit).title, /^You can confirm/);
});

test("papers are set against the deadline and the start", () => {
  const paper = (date) => ({ date, text: "x", file: "a", page: 1 });
  const list = expiryList({ dates: { deadline: "2027-03-01", start: "2027-06-01" }, expiries: [paper("2027-02-28"), paper("2027-05-01"), paper("2027-12-01"), paper("2029-01-01")] });
  assert.deepEqual(list.map((p) => [p.level, p.effect]), [["bad", "Ends before the deadline"], ["soon", "Ends before the start"], ["year", "Ends in the first year"], ["good", "Long enough"]]);
  assert.deepEqual(expiryList({}), []);
});

test("tasks are due before the deadline, but never in the past while there is time", () => {
  assert.equal(suggestedDue({ kind: "qualify" }, "2027-03-20", "2027-01-01"), "2027-03-10");
  assert.equal(suggestedDue({ kind: "submit" }, "2027-03-20", "2027-01-01"), "2027-03-18");
  assert.equal(suggestedDue({ kind: "qualify" }, "2027-03-20", "2027-03-15"), "2027-03-15");
  assert.equal(suggestedDue({ kind: "qualify" }, ""), "");
});

test("messages name the clause, the quote and the date", () => {
  const quotes = [{ text: "Cyber cover £3 million", file: "ins.pdf", page: 2, section: "" }];
  const one = { ...review(row("a", "conflict", { text: "Cover of £5 million", ref: "3.2", quotes, reason: "Too low." })), dates: { deadline: "2099-03-20" }, facts: { title: "Payroll" } };
  const [task] = applyDecisions(one, { a: { owner: "Dana" } });
  const text = colleagueMessage(task, one);
  for (const part of ["Hi Dana", "clause 3.2", "£3 million", "ins.pdf, page 2", "Too low.", "10 Mar 2099"]) assert.ok(text.includes(part), part);
  assert.match(buyerQuestion(task), /clause 3\.2.*£5 million/);
});

test("the answer document marks what is still open", () => {
  const one = { ...review(row("a", "met", { answer: "We do." }), row("b", "missing"), row("c", "todo", { kind: "submit" })), facts: {} };
  const text = answerDocument(applyDecisions(one, {}), one);
  assert.match(text, /Answer: We do\./);
  assert.match(text, /b: b\nAnswer: \[still open\]/);
  assert.ok(!text.includes("c: c"));
  assert.match(answerDocument(applyDecisions(one, { b: { answer: "Mine" } }), one), /Answer: Mine/);
});

test("every sample is a finished check with the words of its job", () => {
  const samples = readdirSync(new URL("../web/samples/", import.meta.url));
  for (const file of samples) {
    const sample = JSON.parse(readFileSync(new URL(`../web/samples/${file}`, import.meta.url)));
    assert.equal(sample.finished, true, file);
    assert.ok(sample.requirements.every((r) => r.verdict !== "waiting"), file);
    assert.equal(excelSheets(sample, {}).length, 3);
  }
  for (const { sample } of Object.values(CASES)) if (sample) assert.ok(samples.includes(`${sample}.json`), sample);
});

test("a rule that overruled the AI is the only reason that is shown", () => {
  assert.equal(whyOf({ warning: "Expires too early.", reason: "It is valid." }), "Expires too early.");
  assert.equal(whyOf({ warning: "", reason: "It is valid." }), "It is valid.");
});
