// Takes full-page screenshots of every tab of the running web app into <repo>/screenshots/.
//
//   1) python test_workflow/server.py            (terminal 1)
//   2) cd test_workflow/web && npm run dev       (terminal 2)
//   3) cd test_workflow/web && npm i --no-save puppeteer-core && node scripts/screenshots.mjs
//
// Uses your installed Chrome (override with CHROME=/path/to/chrome). The app URL can be changed with APP_URL.
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "screenshots");
const URL = process.env.APP_URL ?? "http://localhost:5173/";
const CHROME =
  process.env.CHROME ??
  (process.platform === "darwin"
    ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    : process.platform === "win32"
      ? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"
      : "/usr/bin/google-chrome");

mkdirSync(OUT, { recursive: true });
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 2 });

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const shot = async (name) => {
  await pause(1200);
  await page.screenshot({ path: join(OUT, `${name}.png`), fullPage: true });
  console.log("saved", `${name}.png`);
};
const click = async (selector, text) => {
  const handle = await page.evaluateHandle(
    (sel, label) => [...document.querySelectorAll(sel)].find((el) => !label || el.textContent.includes(label)),
    selector,
    text,
  );
  const element = handle.asElement();
  if (!element) throw new Error(`not found: ${selector} ${text ?? ""}`);
  await element.click();
};

await page.goto(URL, { waitUntil: "networkidle0" });

// 1. Асистент: порожній стан, список збережених відповідей, відкрита відповідь
await click("button.tab", "Асистент");
await shot("assistant_start");
await click("button.ghost", "Збережені відповіді");
await shot("saved_answers");
await click(".saved-list li button");
await pause(1500);
await shot("assistant");

// 2. Як це працює
await click("button.tab", "Як це працює");
await pause(2500);
await shot("how_it_works");

// 3. Результати
await click("button.tab", "Результати");
await pause(1500);
await shot("results");

await browser.close();
