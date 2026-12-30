// Opens the built website in a real browser and checks a set of files with it.
// Needs playwright-core and Chrome:
//   python -m mustmeet.website dist && node tests/browser.mjs dist
import assert from "node:assert/strict";
import { createReadStream, existsSync, readdirSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import playwright from "playwright-core";

const site = process.argv[2];
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".json": "application/json", ".svg": "image/svg+xml" };
const server = createServer((request, response) => {
  const file = join(site, normalize(decodeURIComponent(new URL(request.url, "http://x").pathname)));
  if (!existsSync(file)) return response.writeHead(404).end();
  response.writeHead(200, { "Content-Type": TYPES[extname(file)] || "application/octet-stream" });
  createReadStream(file).pipe(response);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const address = `http://127.0.0.1:${server.address().port}`;

// The moving story needs WebGL. These switches let a machine without a graphics card draw it.
const args = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"];
const browser = await playwright.chromium.launch({ args, ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: "chrome" }) });
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));

// Every page opens and fits a phone.
await page.setViewportSize({ width: 375, height: 800 });
for (const name of [...readdirSync(site).filter((file) => file.endsWith(".html")), "app.html#new", "app.html#check-tender", "app.html#check-tender-requirements", "app.html#check-tender-evidence", "app.html#check-tender-actions", "app.html#check-tender-answers", "app.html#check-tender-rest"]) {
  await page.goto("about:blank");
  await page.goto(`${address}/${name}`);
  await page.waitForSelector("h1");
  const wider = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  assert.ok(wider <= 0, `${name} is ${wider}px too wide on a phone`);
}

// The story moves with the page, and people who do not want movement get pictures.
await page.goto(`${address}/index.html`);
await page.waitForSelector("#story.ready canvas", { timeout: 60_000 });
await page.evaluate(() => { const story = document.querySelector("#story"); scrollTo(0, story.offsetTop + story.offsetHeight - innerHeight); });
await page.waitForFunction(() => getComputedStyle(document.querySelector("#story .chapter:last-of-type")).opacity === "1");
const calm = await browser.newPage({ reducedMotion: "reduce" });
await calm.goto(`${address}/index.html`);
await calm.waitForSelector("#cases a");
assert.equal(await calm.locator("#story.on").count(), 0);
assert.match(await calm.locator("#story .chapter").nth(1).evaluate((el) => getComputedStyle(el).backgroundImage), /story-1\.webp/);
await calm.close();

// A person uploads files and gets a result, without any server.
await page.setViewportSize({ width: 1280, height: 900 });
await page.goto("about:blank");
await page.goto(`${address}/app.html#new`);
await page.getByRole("radio", { name: /Customer security review/ }).click();
const folder = join(site, "samples", "bank_security");
await page.locator("input[type=file]").first().setInputFiles(join(folder, "tender.pdf"));
await page.getByText("tender.pdf").waitFor();
await page.locator("input[type=file]").last().setInputFiles(readdirSync(join(folder, "company")).map((file) => join(folder, "company", file)));
await page.getByText("operations_handbook.md").waitFor();
await page.getByLabel("Name of this check").fill("Bank review, spring");
await page.getByRole("button", { name: "Start the quick check" }).click();
await page.getByText("This was a quick check without AI.").waitFor({ timeout: 90_000 });
assert.equal(await page.locator("h1").innerText(), "Bank review, spring");
assert.match(await page.locator("main").innerText(), /Asked: at least £5 million\. Found: £3 million\./);

// A decision is still there after the page was closed.
await page.getByRole("link", { name: /^Requirements/ }).click();
await page.locator(".rows").getByRole("link", { name: /cyber insurance/ }).click();
await page.locator(".detail h2", { hasText: "cyber insurance" }).waitFor(); // the page changes a moment after the click
await page.getByLabel("Owner").fill("Dana");
await page.getByLabel("Owner").press("Tab");
await page.getByLabel("Status").selectOption("met");
await page.waitForTimeout(500); // the browser writes to disk in the background
await page.reload();
assert.equal(await page.getByLabel("Owner").inputValue(), "Dana");
assert.equal(await page.getByLabel("Status").inputValue(), "met");

const download = page.waitForEvent("download");
await page.getByRole("button", { name: "Download Excel" }).click();
assert.match((await download).suggestedFilename(), /^mustmeet_.*\.xlsx$/);

assert.deepEqual(errors, []);
await browser.close();
server.close();
console.log("The website works in a real browser.");
