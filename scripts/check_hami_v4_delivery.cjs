/** Verify the unpacked demo without a server or any network. Pass its extracted directory as argument. */
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { pathToFileURL, fileURLToPath } = require("node:url");
const { createHash } = require("node:crypto");
const { chromium } = require("playwright");
const root = path.resolve(process.env.HAMI_V4_OUT || "results/hami_v4");
const folder = path.resolve(process.argv[2] || path.join(root, "delivery/demo"));
const dest = path.resolve(process.argv[3] || path.join(root, "validation/bundles"));
const read = (...args) => JSON.parse(fs.readFileSync(path.join(folder, ...args), "utf8"));
const url = (file, q = "") => pathToFileURL(path.join(folder, file)).href + q;
const hash = (file) =>
  new Promise((resolve, reject) => {
    const h = createHash("sha256");
    fs.createReadStream(file)
      .on("data", (x) => h.update(x))
      .on("error", reject)
      .on("end", () => resolve(h.digest("hex")));
  });
async function verifyFiles(results) {
  const lines = fs.readFileSync(path.join(folder, "SHA256SUMS"), "utf8").trimEnd().split("\n");
  const refs = new Set();
  for (const line of lines) {
    const f = line.slice(66),
      p = path.resolve(folder, f);
    assert.ok(p.startsWith(folder + path.sep) && !refs.has(f));
    refs.add(f);
    assert.equal(await hash(p), line.slice(0, 64), f);
  }
  const html = Array.from(refs).filter((v) => v.endsWith(".html"));
  assert.equal(html.filter((v) => v.endsWith("replay.html")).length, 25);
  results.checkedFiles = refs.size;
  results.html = html.length;
  return { html, refs };
}
async function main() {
  const results = {
    views: [],
    reports: [],
    errors: [],
    links: 0,
    version: read("release.json").version,
  };
  fs.mkdirSync(dest, { recursive: true });
  const { html, refs } = await verifyFiles(results);
  const ids = read("release.json").experiments;
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    headless: true,
    args: [
      "--enable-unsafe-swiftshader",
      "--use-angle=swiftshader",
      "--disable-dev-shm-usage",
      "--disable-gpu-compositing",
    ],
  });
  const ctx = await browser.newContext({
    offline: true,
    viewport: { width: 1540, height: 960 },
    locale: "zh-CN",
    reducedMotion: "reduce",
  });
  ctx.on("request", (req) => {
    if (!/^(file|blob|data):/.test(req.url())) results.errors.push("external " + req.url());
  });
  const p = await ctx.newPage();
  p.setDefaultTimeout(75000);
  p.on("pageerror", (e) => {
    results.errors.push(e.message);
    console.error(e.message);
  });
  async function links() {
    const urls = await p.evaluate(() => Array.from(document.links, (el) => el.href));
    for (const link of urls) {
      const u = new URL(link);
      assert.equal(u.protocol, "file:", link);
      const f = path.relative(folder, fileURLToPath(u));
      assert(refs.has(f), f + " missing in checksum manifest");
      if (u.hash && f === path.relative(folder, fileURLToPath(new URL(p.url()))))
        assert(
          await p.evaluate((id) => !!document.getElementById(id), decodeURIComponent(u.hash.slice(1))),
          link,
        );
      results.links++;
    }
  }
  const shot = async (n) => p.screenshot({ path: path.join(dest, n + ".png"), timeout: 80000 });
  const ready = async (id) =>
    p.waitForFunction(
      (id) =>
        typeof S !== "undefined" &&
        S.id === id &&
        S.f != null &&
        document.querySelector("#cover").hidden &&
        !S.busy,
      id,
    );
  const save = () => fs.writeFileSync(path.join(dest, "offline.json"), JSON.stringify(results, null, 2));
  try {
    for (const name of html.filter((v) => !v.endsWith("replay.html"))) {
      await p.goto(url(name));
      await p.evaluate(async () => {
        await Promise.all([...document.images].map((i) => i.decode()));
      });
      const meta = await p.evaluate(() => ({
        images: document.images.length,
        pages: document.querySelectorAll("article").length,
        disclaimer: document.body.innerText.includes("未经哈密厂方核准"),
        width: document.documentElement.scrollWidth,
      }));
      assert(meta.disclaimer, name);
      assert(meta.images > 0, name);
      if (name === "report.html") {
        assert.equal(meta.pages, read("evidence/report-layout.json").boxes.length);
        assert(meta.pages >= 27);
      }
      if (name === "index.html") {
        assert.equal(await p.locator("#runs tbody tr").count(), 13);
        assert.equal(await p.locator("#afd tbody tr").count(), 6);
        await shot("index-desktop");
        for (const width of [1440, 1024, 768, 390, 350]) {
          await p.setViewportSize({ width, height: 844 });
          const geometry = await p.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
          assert(geometry[0] <= geometry[1] + 1, "overflow at " + width);
          if (width === 390) await shot("index-mobile");
        }
        await p.setViewportSize({ width: 1540, height: 960 });
        await p.locator("#afd").scrollIntoViewIfNeeded();
        await shot("index-afd");
      }
      await links();
      results.reports.push({ name, ...meta });
    }
    for (const file of html.filter((v) => v.endsWith("replay.html"))) {
      const sub = path.dirname(file),
        key = path.basename(sub);
      const m = read(sub, "manifest.json"),
        r = read(sub, "result.json");
      const isStudy = sub.startsWith("afd/");
      if (!isStudy) assert.equal(m.id, ids.find((i) => i.name === key).id, key);
      if (isStudy) {
        const mode = sub.split("/")[1];
        const entry = read("evidence/afd-batch", mode + ".json").rows.find((v) => v.scenario === key);
        assert.equal(entry.run_id, m.id);
        assert.equal(entry.scene_sha, m.files["scene.json"]);
        assert.equal(entry.refinement_seal, r.seal);
      }
      await p.goto(url(file, isStudy ? "?view=static" : "?view=compare"));
      await ready(m.id);
      const a = await p.evaluate(() => ({
        run: S.id,
        sha: S.sig,
        scenario: S.s.scenario.id,
        mirrors: S.s.kks.length,
        review: S.review.seal,
        reviewSha: S.review.scene_sha,
        valid: S.review.stats.aps.passed,
        checks: S.review.records.length,
        on: S.s.static.online,
        code: S.s.cfg.scenario,
        inherited: S.s.static.fixed_from?.id,
        rendering: document.querySelector("#field").width,
        ledger: Object.keys(S.s.branches),
        notice: S.s.notice,
        offline: offline && !navigator.onLine,
        usedTime: current().t,
        hiddenRun: !document.querySelector("#run").getClientRects().length,
      }));
      assert(a.offline && a.hiddenRun && a.rendering > 80);
      assert.equal(a.mirrors, 14500);
      assert.equal(a.sha, m.files["scene.json"]);
      assert.equal(a.scenario, m.scenario_id);
      assert.equal(a.code, m.code);
      assert.equal(a.notice, m.notice);
      assert.equal(a.review, r.seal);
      assert.equal(a.reviewSha, a.sha);
      assert.equal(a.valid, r.stats.aps.passed);
      assert.equal(a.checks, r.records.length);
      assert.equal(a.ledger.length, m.pacing || m.motion ? 4 : 3);
      const text = await p.locator("#content").innerText();
      if (isStudy) {
        assert(text.includes("768×192"));
        assert.equal(a.inherited, m.fixed_from?.id);
        if (sub === "afd/fixed/S1-P3") assert(!a.valid && text.includes("-259.745"));
        if (sub === "afd/sweep/S1-P3") assert(a.valid && text.includes("7.079"));
      } else if (key === "W-all") assert(text.includes("不计收益") && !a.valid);
      else if (key === "T" || key === "M") {
        const motion = key === "M";
        await p.click(motion ? "#slewHere" : "#paceHere");
        await p.waitForFunction(() => S.dual && $("sync").value === "timing");
        assert.match(await p.innerText("#nowBadge"), motion ? /32.725/ : /565.077/);
        assert.match(await p.innerText("#futureBadge"), motion ? /0.347/ : /564.311/);
        await shot("offline-" + key);
        if (motion) {
          await p.click("#decisionMore");
          assert.match(await p.innerText("#slewCell"), /32.3736/);
          await p.click("#slewBack");
        }
      } else if (key === "G") {
        await p.click("#refinedMore");
        assert.equal(await p.locator(".stepCell.clear").count(), 15);
        await shot("offline-G");
      } else if (key === "B") {
        assert(text.includes("0.5237"));
        await p.click("#close");
        await p.click("#afdMore");
        await p.waitForSelector("#afdMarker");
        assert.equal(await p.locator("#afdSlider").getAttribute("max"), "47");
        assert.equal(await p.locator("#afApply").count(), 0);
        await p.goto(url(file, "?t=112&branch=hold&view=risk&issue=75"));
        await ready(m.id);
        const before = await p.locator("#inspect").innerText();
        assert(before.includes("-1.857"));
        await p.selectOption("#branch", "aps");
        const after = await p.locator("#inspect").innerText();
        assert(after.includes("126.174"));
        results.bRisk = { before, after };
        await shot("offline-B");
      }
      await links();
      results.views.push({ file, ...a });
      console.log(file, a.run, a.valid);
      save();
    }
    assert.equal(results.views.length, 25);
    assert.deepEqual(results.errors, []);
    results.passed = true;
    save();
    console.log("断网验收完成", results.checkedFiles, results.links, results.views.length);
  } catch (e) {
    results.errors.push([e.message, p.url()]);
    save();
    await shot("diagnose-offline");
    throw e;
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exit(1);
});
