// 実ブラウザのCanvasを量子化済みRGBで比較し、保存から次の描画機会までを測る。
import { createRequire } from "node:module";
import { readFile, writeFile, rename } from "node:fs/promises";
import assert from "node:assert/strict";
import path from "node:path";
const [url, source, goldenPath, modules, output] = process.argv.slice(2);
const require = createRequire(import.meta.url);
const { chromium } = require(path.resolve(modules, "playwright-core"));
const golden = JSON.parse(await readFile(goldenPath));
const scene = JSON.parse(await readFile(source));
const browser = await chromium.launch({
  executablePath: process.env.HS || undefined,
  headless: true,
  args: ["--autoplay-policy=no-user-gesture-required"],
});
try {
  const page = await browser.newPage({ viewport: { width: 1100, height: 780 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.addInitScript(() => {
    window.displayed = [];
    const makeGain = AudioContext.prototype.createGain;
    AudioContext.prototype.createGain = function () {
      const node = makeGain.call(this);
      window.observedGain = node;
      return node;
    };
    const NativeSocket = window.WebSocket;
    window.WebSocket = class extends NativeSocket {
      constructor(...args) {
        super(...args);
        window.previewSocket = this;
      }
    };
    document.addEventListener("DOMContentLoaded", () => {
      const c = document.querySelector("canvas");
      c.addEventListener("framepaint", () => {
        // 用途は表示観測だけで、再生時計やレンダリングをテスト側から駆動しない。
        window.displayed.push({
          n: +c.dataset.frame,
          g: +c.dataset.generation,
          t: performance.timeOrigin + performance.now(),
          audio: document.querySelector("audio").currentTime,
        });
      });
    });
  });
  await page.goto(url);
  await page.waitForFunction(() => document.querySelector("canvas").dataset.frame === "0");
  async function pixels() {
    return page.evaluate(async () => {
      const c = document.querySelector("canvas");
      const rgba = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      const rgb = new Uint8Array(c.width * c.height * 3);
      for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
        rgb[j] = rgba[i];
        rgb[j + 1] = rgba[i + 1];
        rgb[j + 2] = rgba[i + 2];
      }
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", rgb));
      return Array.from(digest, (x) => x.toString(16).padStart(2, "0")).join("");
    });
  }
  async function seek(i) {
    await page.locator("#scrub").evaluate((c, n) => {
      c.value = n;
      c.dispatchEvent(new Event("input"));
    }, i);
    await page.waitForFunction((n) => +document.querySelector("canvas").dataset.frame === n, i);
  }
  for (const [i, hash] of Object.entries(golden.frames)) {
    await seek(Number(i));
    assert.equal(await pixels(), hash, "本番RGB frame " + i);
  }
  await page.selectOption("#quality", "draft");
  await page.waitForFunction(
    (w) => document.querySelector("canvas").width === w,
    golden.draftWidth,
  );
  await seek(0);
  assert.equal(await pixels(), golden.draft);
  await page.selectOption("#quality", "scene");
  await page.waitForFunction((w) => document.querySelector("canvas").width === w, golden.width);
  await page.selectOption("#shot", String(scene.shots[1].start));
  await page.waitForFunction(
    (i) => +document.querySelector("canvas").dataset.frame === i,
    scene.shots[1].start,
  );
  await seek(0);
  await page.evaluate(() => (window.displayed = []));
  await page.click("#play");
  await page.waitForFunction(() => window.displayed.at(-1)?.n >= 96, null, { timeout: 12000 });
  await page.click("#play");
  const paints = await page.evaluate(() => window.displayed);
  const seq = paints.filter((x) => x.n >= 3 && x.n <= 95);
  const unique = new Set(seq.map((x) => x.n));
  const fps = ((unique.size - 1) * 1000) / (seq.at(-1).t - seq[0].t);
  const drift = Math.max(
    ...seq.map((x) => Math.abs(x.n - (x.audio - (scene.audio?.offsetSeconds || 0)) * scene.fps)),
  );
  assert.ok(fps >= 24, JSON.stringify({ fps, unique: unique.size, drift }));
  if (scene.audio) assert.ok(drift < 2, "音声マスターとのずれ " + drift);
  const latencies = [];
  async function edit(i) {
    const previous = await page.locator("canvas").getAttribute("data-generation");
    // 保存された世代の色を画素でも確認し、古い世代に新しい番号を付けた実装を検出する。
    const bg = i % 2 ? [0.05, 0.33, 0.11] : [0.4, 0.05, 0.3];
    scene.background = bg;
    const tmp = source + ".tmp";
    await writeFile(tmp, JSON.stringify(scene));
    const expected = bg.map((c) => Math.round((1.055 * c ** (1 / 2.4) - 0.055) * 255));
    const wait = page.evaluate(
      ({ previous, expected }) =>
        new Promise((resolve, reject) => {
          const c = document.querySelector("canvas"),
            timeout = setTimeout(() => {
              c.removeEventListener("framepaint", onPaint);
              reject(Error("再読み込みのタイムアウト"));
            }, 5000);
          function onPaint() {
            if (c.dataset.generation === previous) return;
            const sample = c.getContext("2d").getImageData(0, 0, c.width, 1).data;
            let matched = false;
            for (let j = 0; j < sample.length; j += 4)
              if (expected.every((v, k) => Math.abs(sample[j + k] - v) <= 1)) {
                matched = true;
                break;
              }
            if (!matched) return;
            c.removeEventListener("framepaint", onPaint);
            clearTimeout(timeout);
            requestAnimationFrame(() => resolve(performance.timeOrigin + performance.now()));
          }
          c.addEventListener("framepaint", onPaint);
        }),
      { previous, expected },
    );
    const start = Date.now();
    await rename(tmp, source);
    const elapsed = (await wait) - start;
    latencies.push(elapsed);
  }
  for (let i = 0; i < 10; i++) await edit(i);
  await page.click("#play");
  for (let i = 10; i < 20; i++) await edit(i);
  if (scene.audio) {
    scene.audio.volume = 2;
    await writeFile(source + ".tmp", JSON.stringify(scene));
    await rename(source + ".tmp", source);
    await page.waitForFunction(() => window.observedGain?.gain.value === 2);
    assert.equal(await page.locator("audio").evaluate((a) => a.paused), false);
  }
  await page.click("#play");
  assert.ok(Math.max(...latencies) < 200, "保存→表示ms " + JSON.stringify(latencies));
  await page.screenshot({ path: output });
  await page.route("**/frame?**", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 110));
    await route.continue();
  });
  await seek(0);
  await page.evaluate(() => (window.displayed = []));
  await page.click("#play");
  await page.waitForFunction(() => window.displayed.filter((v) => v.n > 0).length >= 4, null, {
    timeout: 4000,
  });
  await page.click("#play");
  const slowFrames = await page.evaluate(() => window.displayed.map((v) => v.n));
  assert.ok(slowFrames.at(-1) > slowFrames.length, "遅い回線では音声時刻に合わせてコマを飛ばす");
  await page.unrouteAll({ behavior: "wait" });
  if (scene.audio) {
    const delayed = await browser.newPage();
    let release;
    const hold = new Promise((resolve) => (release = resolve));
    await delayed.route("**/audio?**", async (route) => {
      await hold;
      await route.continue();
    });
    await delayed.goto(url, { waitUntil: "domcontentloaded" });
    await delayed.waitForSelector('canvas[data-frame="0"]');
    await delayed.click("#play");
    await delayed.locator("#scrub").evaluate((el) => {
      el.value = 70;
      el.dispatchEvent(new Event("input"));
    });
    release();
    await delayed.waitForSelector('canvas[data-frame="70"]');
    await delayed.waitForFunction(() => document.querySelector("audio").readyState >= 1);
    assert.equal(await delayed.locator("#play").innerText(), "再生");
    assert.ok(await delayed.locator("audio").evaluate((a) => a.paused));
    await delayed.unrouteAll({ behavior: "wait" });
    await delayed.close();
  }
  const disabled = await page.evaluate(
    () =>
      new Promise((resolve) => {
        window.previewSocket.addEventListener(
          "close",
          () => {
            const ids = ["play", "scrub", "shot", "quality"];
            document.getElementById("scrub").dispatchEvent(new Event("input"));
            resolve(ids.every((id) => document.getElementById(id).disabled));
          },
          { once: true },
        );
        window.previewSocket.close();
      }),
  );
  assert.ok(disabled);
  await page.waitForFunction(() => !document.getElementById("scrub").disabled);
  assert.deepEqual(errors, []);
  console.log(
    JSON.stringify({
      productionFrames: Object.keys(golden.frames),
      draftMatch: true,
      uniqueFrames: unique.size,
      fps,
      maxAudioDriftFrames: drift,
      saveToPaintMs: latencies,
      maximumMs: Math.max(...latencies),
    }),
  );
} finally {
  await browser.close();
}
