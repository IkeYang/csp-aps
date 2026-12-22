/** Validate rolling request timing, the four replay clocks and individual mirror identities on the running app. */
const assert = require("node:assert/strict");
const path = require("node:path"),
  fs = require("node:fs");
const { createHash } = require("node:crypto");
const { gunzipSync } = require("node:zlib");
const { chromium } = require("playwright");
const root = path.resolve(process.env.HAMI_V4_OUT || "results/hami_v4");
const dest = path.join(root, "validation", "paced", "browser");
const file = (...names) => path.join(dest, ...names);
const read = (...names) => JSON.parse(fs.readFileSync(path.join(root, ...names), "utf8"));
const sha = (b) => createHash("sha256").update(b).digest("hex");
const base = "http://localhost:" + Number(process.argv[2] || 8765);
const info = read("validation", "execution", "checked.json").cases.G;
const pair = read("validation", "execution", "browser", "paired.json");
const paced = read("validation", "paced", "G", "checked.json").trials.w11;
const timing = require("../cases/hami_v4/release.json").timed.T;
const pace = (id, name) => read("pacing", info.run, id, name, "result.json");
const first = pace(paced.trial, paced.pace);
const csvMembers = (r) => {
  const b = fs.readFileSync(path.join(root, "pacing", r.run, r.trial, r.pace, "members.csv.gz"));
  assert.equal(sha(b), r.files["members.csv.gz"]);
  return gunzipSync(b)
    .toString("utf8")
    .trim()
    .split(/\r?\n/)
    .slice(1)
    .map((row) => {
      const [run, trial, code, sig, seal, ...rest] = row.split(",");
      assert.deepEqual(
        [run, trial, code, sig, seal],
        [info.run, r.trial, r.pace, info.scene_sha, r.reference],
      );
      return rest;
    });
};
const recent = (trial) =>
  fs
    .readdirSync(path.join(root, "pacing", info.run, trial))
    .sort()
    .filter((f) => fs.existsSync(path.join(root, "pacing", info.run, trial, f, "result.json")))
    .at(-1);
const evidence = { run: info.run, sha: info.scene_sha, checks: [], errors: [] };
function log(test, data = {}) {
  console.log(test, JSON.stringify(data));
  evidence.checks.push({ test, ...data });
  fs.writeFileSync(file("results.json"), JSON.stringify(evidence, null, 2));
}
async function main() {
  fs.mkdirSync(dest, { recursive: true });
  const b = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    headless: true,
    args: [
      "--enable-unsafe-swiftshader",
      "--use-angle=swiftshader",
      "--disable-dev-shm-usage",
      "--disable-gpu-compositing",
    ],
  });
  try {
    const p = await b.newPage({
      viewport: { width: 1600, height: 950 },
      locale: "zh-CN",
      acceptDownloads: true,
      reducedMotion: "reduce",
    });
    p.setDefaultTimeout(75000);
    p.on("pageerror", (e) => {
      console.error(e.message);
      evidence.errors.push(e.message);
    });
    p.on("request", (r) => {
      if (![base, "data:", "blob:"].some((v) => r.url().startsWith(v)))
        evidence.errors.push("external " + r.url());
    });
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
    const click = (sel) => p.locator(sel).first().click(),
      content = () => p.locator("#content").innerText();
    const get = async (sel) => {
      const [download] = await Promise.all([p.waitForEvent("download"), click(sel)]);
      const filePath = file(download.suggestedFilename());
      await download.saveAs(filePath);
      return fs.readFileSync(filePath);
    };
    const shot = async (n) => p.screenshot({ path: file(n + ".png") });

    await p.goto(base + "/?run=" + info.run + "&view=pace&trial=" + first.trial + "&pace=" + first.pace);
    await ready(info.run);
    await p.waitForSelector("#paceIssue");
    assert.equal(await p.inputValue("#paceIssue"), "75");
    assert.match(await content(), /565.0774/);
    assert.match(await content(), /564.7841/);
    assert.equal(await p.locator("#paceIssue option").count(), 24);
    await shot("pace");
    for (const k of ["w8", "e8", "online", "gap", "mw"]) {
      await click('[data-pace-key="' + k + '"]');
      for (const t of [94, 112, 149]) {
        await p.locator("#paceTime").evaluate((el, t) => {
          el.value = t;
          el.dispatchEvent(new Event("input"));
        }, t);
        for (const [id, name] of [
          ["#paceOld", "before"],
          ["#paceNew", "after"],
        ]) {
          const num = Number((await p.locator(id).innerText()).replace(/,/g, "").split(" ")[0]);
          assert.ok(
            Math.abs(num - first.graph[name][k][t]) <= 0.000501,
            [num, k, t, first.graph[name][k][t]].join(" "),
          );
        }
      }
    }
    await click("#paceScale");
    assert.equal(await p.getAttribute("#paceTime", "max"), "360");
    for (const d of first.decisions) {
      await p.selectOption("#paceIssue", "" + d.issue);
      assert.equal(await p.locator("#paceChoice tbody tr").count(), d.considered + 1);
    }
    await p.selectOption("#paceIssue", "75");
    await p.locator("#paceReason").evaluate((el) => el.scrollIntoView({ block: "center" }));
    await shot("choice");
    const lines = [];
    for (const [id, count] of [
      ["#paceDecision", first.decisions.length],
      ["#pacePlan", first.candidates.length],
      ["#paceSamples", first.samples.length],
      ["#paceCSV", 722],
    ]) {
      const s = (await get(id)).toString("utf8").trim().split(/\r?\n/);
      assert.equal(s.length - 1, count);
      assert.ok(
        s
          .slice(1)
          .every((x) => x.includes(info.scene_sha) && x.includes(first.seal) && x.includes(first.trial)),
      );
      lines.push(count);
    }
    const data = await get(".paceView a[download]");
    assert.equal(sha(data), first.files["members.csv.gz"]);
    assert.equal(csvMembers(first).length, 500);
    log("时机对照、24 次发布、五种曲线和逐镜下载", {
      trial: first.trial,
      pace: first.pace,
      rows: lines,
      members: 500,
    });
    await p.setViewportSize({ width: 412, height: 850 });
    const size = await p.locator("#content").evaluate((e) => [e.scrollWidth, e.clientWidth]);
    assert.ok(size[0] <= size[1] + 1, "overflow " + size);
    await shot("compact");
    await p.setViewportSize({ width: 1600, height: 950 });
    await click("#paceTimeline");
    await ready(timing);
    await p.waitForSelector("#stage.timing");
    const inspect = async () =>
      p.evaluate(() => {
        const s = S.s,
          q = [s.branches.fixed, s.branches.aps].map((tr) => {
            const f = T.frame(s, at(tr, S.sec));
            const d = [0, f.hot, f.spot, f.fd.length - 1].map((i) => {
              const [v, line] = pointValue(s, f.r, i);
              return Math.max(Math.abs(v - f.fd[i]), Math.abs(line - v - f.margin[i]));
            });
            return {
              t: f.r.t,
              online: f.c.count,
              w8: f.r.temp[0][7],
              done: tr.commands.filter((c) => c.effective <= f.r.t).length,
              error: Math.max(...d),
            };
          });
        return {
          clocks: q,
          badges: [$("nowBadge").innerText, $("futureBadge").innerText],
          sig: S.sig,
          run: s.id,
          link: s.pacing.pace_sha,
        };
      });
    const peak = await inspect();
    assert.equal(peak.link, first.seal);
    assert.equal(peak.sig, read("runs", timing, "manifest.json").files["scene.json"]);
    assert.deepEqual(
      peak.clocks.map((x) => x.t),
      [148.5, 148.5],
    );
    assert(peak.badges[0].includes("565.077") && peak.badges[1].includes("564.311"));
    await shot("timing");
    const tested = [];
    for (const t of [0, 82.75, 83, 94, 98, 105, 112, 120, 128, 143, 148.5, 150, 154.25, 158, 360]) {
      await p.evaluate((t) => go(t), t);
      const o = await inspect();
      for (let j = 0; j < 2; j++) {
        const x = o.clocks[j],
          old = j === 0;
        assert.ok(x.error <= 1e-8, "point error " + x.error);
        assert.equal(x.t, t);
        assert.ok(o.badges[j].includes(x.w8.toFixed(3)));
        if (Number.isInteger(t)) assert.equal(x.online, first.graph[old ? "before" : "after"].online[t]);
      }
      tested.push(o.clocks);
      if (t === 94) await shot("batches");
      if (t === 112) {
        await p.evaluate(() => camTo("5", true));
        await shot("receiver");
      }
    }
    await p.evaluate(() => {
      go(148.5);
      compare();
    });
    await click("#refinedMore");
    assert.equal(await p.locator("[data-track]").count(), 4);
    for (const name of ["hold", "conservative", "aps", "fixed"]) {
      await click('[data-track="' + name + '"]');
      assert.equal(await p.locator(".stepCell").count(), 15);
    }
    await shot("fixed");
    await click("#close");
    await p.setViewportSize({ width: 412, height: 850 });
    await shot("mobile");
    await p.setViewportSize({ width: 1600, height: 950 });
    log("三维同步与分批热图、四策略加密复核", { peak, tested, refined: 60 });
    await p.goto(base + "/?run=" + info.run + "&view=execution&trial=" + pair.first);
    await ready(info.run);
    await p.waitForSelector("#exPace");
    assert.equal(await p.inputValue("#exPast"), pair.first);
    const calls = [];
    p.on("response", async (r) => {
      if (["/twin/pace", "/twin/timeline"].includes(new URL(r.url()).pathname))
        calls.push((await r.json()).job);
    });
    await click("#exPace");
    await p.waitForSelector("#paceIssue", { timeout: 120000 });
    const v = pace(pair.first, recent(pair.first)),
      ref = pace(pair.second, recent(pair.second));
    assert.equal(v.params.capacity, 17);
    assert.equal(v.scene_sha, info.scene_sha);
    assert.notEqual(v.trial, ref.trial);
    assert.notEqual(v.seal, ref.seal);
    assert.ok((await content()).includes(v.pace));
    for (const k of [
      "candidates",
      "comparison_allowed",
      "dt",
      "gain_mwh",
      "graph",
      "guard",
      "horizon",
      "inventory",
      "mirrors",
      "original",
      "outcome",
      "packets",
      "params",
      "period",
      "requests",
      "samples",
      "timed_out",
    ])
      assert.deepEqual(v[k], ref[k], k);
    const decisions = (r) => r.decisions.map(({ elapsed_s, ...x }) => x);
    assert.deepEqual(decisions(v), decisions(ref));
    assert.deepEqual(csvMembers(v), csvMembers(ref));
    log("浏览器与命令行重算 17 面批次，核对动作、预测、累计热量与每一面镜", {
      web: v.pace,
      cli: ref.pace,
      webTrial: v.trial,
      cliTrial: ref.trial,
      packets: v.packets.length,
      members: csvMembers(v).length,
      requests: v.requests,
      peak: v.outcome.peak,
    });
    await click("#paceTimeline");
    await p.waitForFunction(
      (h) =>
        !S.busy &&
        S.s?.pacing?.pace_sha === h &&
        document.getElementById("stage").classList.contains("timing"),
      v.seal,
      { timeout: 150000 },
    );
    const newScene = await inspect();
    assert.notEqual(newScene.run, timing);
    assert.equal(newScene.sig, read("runs", newScene.run, "manifest.json").files["scene.json"]);
    log("生成独立三维对照，核对重排摘要", { calls, newScene });
    assert.deepEqual(evidence.errors, []);
    log("浏览器复核通过");
  } finally {
    await b.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exit(1);
});
