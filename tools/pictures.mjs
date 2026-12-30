// Takes every picture of the website from the app and the moving story themselves.
// Run it after a change of the design, then build the website again:
//   python -m mustmeet.website dist && node tools/pictures.mjs dist && python -m mustmeet.website dist
// Needs playwright-core, Chrome (or CHROME=path) and ffmpeg.
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, normalize } from "node:path";
import playwright from "playwright-core";

const site = process.argv[2], only = process.argv[3]?.split(","), web = new URL("../web/", import.meta.url).pathname, work = mkdtempSync(join(tmpdir(), "pictures-"));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".webp": "image/webp", ".woff2": "font/woff2" };
const server = createServer((request, response) => {
  const file = join(site, normalize(new URL(request.url, "http://x").pathname));
  if (!existsSync(file)) return response.writeHead(404).end();
  response.writeHead(200, { "Content-Type": TYPES[extname(file)] || "application/octet-stream" }).end(readFileSync(file));
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const address = `http://127.0.0.1:${server.address().port}`;
const browser = await playwright.chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: "chrome" }), args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });

function keep(name, quality) {
  execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", join(work, `${name}.png`), "-c:v", "libwebp", "-quality", String(quality), join(web, "img", `${name}.webp`)]);
  copyFileSync(join(web, "img", `${name}.webp`), join(site, "img", `${name}.webp`));
}

async function app(name, route, { width = 1400, height, scale = 2, left = 0, before } = {}) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale });
  await page.goto(`${address}/app.html${route}`);
  await page.waitForSelector("h1");
  await page.waitForTimeout(600);
  const found = before ? await before(page) : null;
  await page.evaluate(() => scrollTo(0, 0));
  await page.waitForTimeout(300);
  await page.screenshot({ path: join(work, `${name}.png`), clip: { x: left, y: 0, width: width - left, height }, omitBackground: true });
  await page.close();
  if (name === "result") copyFileSync(join(work, "result.png"), new URL("../docs/result.png", import.meta.url).pathname); else keep(name, 84);
  return found;
}

async function story(run, viewport) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1, reducedMotion: "reduce" });
  page.on("pageerror", (error) => console.log(error.message));
  await page.goto(`${address}/index.html`);
  await page.addStyleTag({ content: ".chapter, .nav, .pass { display: none !important } .on .stage canvas { opacity: 1 !important; transition: none !important }" });
  await page.evaluate(async () => { const root = document.querySelector("#story"); root.classList.add("on"); globalThis.scene = await (await import("./js/story.js")).startStory(root); });
  const still = async (name, at, quality, onlySky) => { await page.evaluate(([a, sky]) => scene.still(a, 26, sky), [at, onlySky]); await page.screenshot({ path: join(work, `${name}.png`) }); keep(name, quality); };
  await run(still);
  await page.close();
}

const steps = {
  // The skies come first, because the app uses them.
  sky: () => story(async (still) => { await still("sky-storm", 0, 80, true); await still("sky-day", 1.9, 80, true); }, { width: 1800, height: 900 }),
  app: () => Promise.all([
    app("new", "#new", { height: 800, left: 252, before: async (page) => { await page.click("text=Fill in the sample files"); await page.waitForTimeout(500); } }),
    app("map", "#check-tender", { height: 760, left: 252 }),
    app("proof", "#check-security-requirements-R4", { height: 800, left: 252 }),
    app("plan", "#check-security-actions", { height: 760, left: 252 }),
    app("result", "#check-tender", { height: 860, scale: 1.5 }),
    app("answers", "#check-security-answers", { height: 760, left: 252 }),
    // The last scene: the same screen without and with its map, and where each block of the map is.
    (async () => {
      const frame = "html { background: linear-gradient(transparent, transparent) } body { border-radius: 18px; height: 900px; overflow: hidden }", size = { width: 1440, height: 900, scale: 1.5 };
      const cells = await app("story-app", "#check-tender", { ...size, before: async (page) => {
        await page.addStyleTag({ content: `${frame} .cell { visibility: hidden }` });
        return page.$$eval(".cell", (all) => all.map((cell) => { const box = cell.getBoundingClientRect(); return [box.x, box.y, box.width, box.height].map((n) => Math.round(n * 10) / 10); }));
      } });
      await app("story-app-done", "#check-tender", { ...size, before: (page) => page.addStyleTag({ content: frame }) });
      const facts = JSON.stringify({ image: "img/story-app.webp", done: "img/story-app-done.webp", width: size.width, height: size.height, cells });
      for (const folder of [web, site]) writeFileSync(join(folder, "img", "story.json"), facts);
    })(),
  ]),
  // The still version of the story, for people who do not want movement.
  story: () => story(async (still) => { for (let n = 0; n < 5; n++) await still(`story-${n}`, n, 78); }, { width: 1600, height: 1000 }),
};
for (const [name, step] of Object.entries(steps)) if (!only || only.includes(name)) { await step(); console.log(name, "done"); }
await browser.close();
server.close();
