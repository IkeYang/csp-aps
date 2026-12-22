/** Local Playwright end-to-end checks. Pass a directory containing the extracted screening package. */
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const source = path.resolve(process.argv[2] || "results/hami_v4/delivery/briefing");
const audit = path.resolve(process.argv[3] || "results/hami_v4/validation/briefing");
const report = { screen: [], chapters: [], pairs: [], errors: [], remote: [] };
const file = (f) => path.join(source, f);
const sha = (p) => crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
const grab = (p, name, fullPage = false) => p.screenshot({ path: path.join(audit, name + ".png"), fullPage });
async function main() {
  fs.mkdirSync(audit, { recursive: true });
  const b = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
  });
  try {
    const p = await b.newPage({
      viewport: { width: 1536, height: 932 },
      locale: "zh-CN",
      acceptDownloads: true,
      offline: true,
    });
    p.on("pageerror", (err) => report.errors.push(err.message));
    p.on("request", (req) => {
      if (!req.url().startsWith("file:") && !req.url().startsWith("data:")) report.remote.push(req.url());
    });
    p.on("console", (m) => {
      if (m.type() === "error") report.errors.push(m.text().slice(0, 200));
    });
    p.setDefaultTimeout(10000);
    await p.goto(pathToFileURL(file("index.html")).href);
    await p.waitForFunction(() => document.querySelector("video").readyState >= 2);
    assert.equal(await p.locator("video").evaluate((v) => v.duration), 100);
    report.page_sha = sha(file("index.html"));
    report.mp4_sha = sha(file("云散之前-同云对照.mp4"));
    assert.equal(report.mp4_sha, JSON.parse(fs.readFileSync(file("来源.json"))).output);
    await grab(p, "web", true);
    const click = (s) => p.locator(s).first().click();
    const seek = async (t) => {
      await p.evaluate((t) => {
        const v = document.querySelector("video");
        v.pause();
        v.currentTime = t;
      }, t);
      await p.waitForFunction(
        (t) =>
          Math.abs(document.querySelector("video").currentTime - t) < 1e-4 &&
          !document.querySelector("video").seeking,
        t,
      );
    };
    const read = () =>
      p.evaluate(() => ({
        video: video.currentTime,
        paused: video.paused,
        idx: ix,
        sec,
        pair,
        zoom,
        locked,
        m: metric,
        frame,
        mode: document.getElementById("mode").innerText,
        left: Array.from(document.querySelectorAll("#point strong"), (x) => x.textContent),
        online: Array.from(document.querySelectorAll("#detail .line:first-child span"), (x) => x.textContent),
        bad: Array.from(document.querySelectorAll("#detail .line:nth-child(7) span.bad"), (x) => x.textContent),
      }));
    await click("#start");
    await p.waitForFunction(() => video.currentTime > 0.33);
    await click("#toggle");
    assert((await read()).paused);
    await click("#mute");
    assert(await p.evaluate(() => video.muted));
    await click("#mute");
    assert(!(await p.evaluate(() => video.muted)));
    await click("#expand");
    await p.waitForFunction(() => document.fullscreenElement?.id === "theater");
    await click("#expand");
    await p.waitForFunction(() => !document.fullscreenElement);
    await p.locator("#progress").press("ArrowRight");
    await p.waitForFunction(() => !video.seeking);
    const n = await p.locator(".chbtn").count();
    assert.equal(n, 11);
    for (let k = 0; k < n; k++) {
      await p.locator(".chbtn").nth(k).click();
      await p.waitForFunction((k) => !video.seeking && ix === k, k);
      const s = await read();
      assert.equal(s.idx, k);
      assert.equal(s.locked, true);
      report.chapters.push(s);
    }
    await click("#prev");
    assert.equal((await read()).idx, 9);
    await click("#next");
    assert.equal((await read()).idx, 10);
    const cases = [
      [32, 75, 1],
      [52.25, 112, 0],
      [57.25, 112, 1],
      [76, 112, 2],
      [90, 112, 3],
    ];
    for (let [at, when, duo] of cases) {
      await seek(at);
      let s = await read();
      assert.equal(s.sec, when);
      assert.equal(s.pair, duo);
      if (duo === 3) {
        assert.equal(await p.locator("#invdata .bad").count(), 2);
        assert.match(await p.locator("#invdata").innerText(), /564.212/);
      }
    }
    await seek(58);
    await click("#zoom");
    await p.evaluate(() => window.scrollTo(0, 0));
    await grab(p, "same-cell", true);
    assert.deepEqual((await read()).left, ["−1.86", "+126.17"]);
    assert.equal((await read()).zoom, true);
    await p.locator("#seek").press("ArrowRight");
    assert.equal((await read()).sec, 113);
    const box = await p.locator("#chart").boundingBox();
    await p.locator("#seek").scrollIntoViewIfNeeded();
    const current = await p.locator("#seek").boundingBox();
    await p.mouse.click(current.x + 52 + 0.1 * (box.width - 76), current.y + 56);
    assert.equal((await read()).sec, 112);
    await click("#zoom");
    assert.equal((await read()).zoom, false);
    for (let it = 0; it < 4; it++) {
      await p.locator("#modes button").nth(it).click();
      await click("[data-sec='112']");
      let s = await read();
      report.pairs.push(s);
      assert.equal(s.pair, it);
      assert.deepEqual(
        s.left,
        [
          ["+10.82", "−1.86"],
          ["−1.86", "+126.17"],
          ["+462.37", "+126.17"],
          ["−1.77", "+193.71"],
        ][it],
      );
      assert(s.paused && !s.locked);
      for (let k = 1; k <= 9; k++) {
        await p.selectOption("#metric", String(k));
        assert.equal((await read()).m, k);
      }
      await click("#zoom");
      assert((await read()).zoom);
      await click("#zoom");
    }
    await click("[data-sec='98']");
    assert.deepEqual((await read()).online, ["13,731", "13,481"]);
    await p.locator("#modes button").nth(1).click();
    await click("[data-sec='83']");
    assert.deepEqual((await read()).online, ["13,731", "13,606"]);
    await p.locator("#seek").press("ArrowLeft");
    assert.deepEqual((await read()).online, ["13,731", "13,731"]);
    await click("[data-sec='163']");
    assert.deepEqual((await read()).bad, ["569.07"]);
    await click("#follow");
    assert.equal((await read()).sec, 112);
    assert((await read()).locked);
    const compare = await p.evaluate(() => {
      let peakError = 0,
        n = 0;
      for (const [k, points] of Object.entries(D.tracks)) {
        for (let j = 0; j < points.length; j++) {
          if (points[j][0] === points[j + 1]?.[0]) continue;
          if (point(+k, points[j][0]) !== points[j]) throw Error("时间切片不一致");
          peakError = Math.max(peakError, Math.abs(points[j][6] - (0.95 * points[j][5] - points[j][4])));
          n++;
        }
      }
      return { n, peakError };
    });
    assert(compare.peakError < 1e-7);
    report.timepoints = compare;
    const [dl] = await Promise.all([p.waitForEvent("download"), click(".down")]);
    assert.equal(dl.suggestedFilename(), "同格读数.csv");
    assert.equal(sha(await dl.path()), sha(file("同格读数.csv")));
    report.csv_sha = sha(file("同格读数.csv"));
    await p.selectOption("#metric", "6");
    await seek(86);
    await p.locator("summary").click();
    for (let [w, h] of [
      [1920, 1080],
      [1536, 914],
      [1366, 768],
      [1280, 720],
      [1024, 768],
      [768, 1024],
      [440, 910],
      [390, 844],
      [360, 780],
      [320, 740],
    ]) {
      await p.setViewportSize({ width: w, height: h });
      await p.evaluate(() => window.scrollTo(0, 0));
      await p.waitForTimeout(65);
      const overflow = await p.evaluate(() => [
        document.documentElement.scrollWidth - window.innerWidth,
        ...[
          ...document.querySelectorAll(
            ".inspector,.readout, .line,.chapter,.chbtn,.invbody,.plot,.chartblock,#milestones button",
          ),
        ]
          .filter((el) => el.scrollWidth > el.clientWidth + 2)
          .map((el) => [el.className, el.innerText.slice(0, 22), el.scrollWidth - el.clientWidth]),
      ]);
      console.log(w, JSON.stringify(overflow));
      report.screen.push({ w, h, overflow });
      if (w === 390) await grab(p, "phone", true);
      if (w === 1366) await grab(p, "inventory", true);
    }
    await p.setViewportSize({ width: 1280, height: 800 });
    await seek(99.35);
    await p.evaluate(() => video.play());
    await p.waitForFunction(() => video.ended);
    assert.equal((await read()).sec, 360);
    assert(await p.locator("#start").isVisible());
    await click("#start");
    await p.waitForFunction(() => !video.paused && video.currentTime < 1.0);
    await p.evaluate(() => video.pause());
    assert(!report.screen.some((s) => s.overflow.length > 1 || s.overflow[0] !== 0));
    assert.deepEqual(report.errors, []);
    assert.deepEqual(report.remote, []);
    report.passed = true;
  } finally {
    fs.writeFileSync(path.join(audit, "browser.json"), JSON.stringify(report, null, 2));
    await b.close();
  }
}
main().catch((e) => {
  console.error(e.message, e.stack?.split("\n").slice(0, 5), report.errors);
  process.exitCode = 1;
});
