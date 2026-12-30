// Starts a Chrome that can draw 3D without a graphics card. Set CHROME to use your own.
import { existsSync } from "node:fs"; import { createRequire } from "node:module";
const need = createRequire(import.meta.url), first = (...names) => { for (const n of names) try { return need(n); } catch {} throw new Error("Run: npm install --no-save --ignore-scripts playwright-core"); };
const own = process.env.CHROME || ["/opt/pw-browsers/chromium", "/usr/bin/google-chrome"].find(existsSync);
export const launch = () => first("playwright-core", "playwright").chromium.launch({ ...(own ? { executablePath: own } : { channel: "chrome" }), args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
