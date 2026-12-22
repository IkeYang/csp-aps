/** Inspect the sampled normal, active mirrors and one physical cell in live and sealed replays. */
const assert = require("node:assert/strict");
const path = require("node:path"),
  fs = require("node:fs");
const { createHash } = require("node:crypto");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");
const root = path.resolve(process.env.HAMI_V4_OUT || "results/hami_v4");
const id = process.argv[3] || require("../cases/hami_v4/release.json").timed.M;
const base = "http://localhost:" + Number(process.argv[2] || 8765);
const folder = path.join(root, "validation", "slew", id);
const dest = path.join(folder, "browser");
fs.mkdirSync(dest, { recursive: true });
const file = (...k) => path.join(dest, ...k);
const read = (...k) => JSON.parse(fs.readFileSync(path.join(...k), "utf8"));
const expected = read(folder, "checked.json");
const meta = read(root, "runs", id, "manifest.json");
const sha = (x) => createHash("sha256").update(x).digest("hex");
const state = { run: id, source: expected.original, sha: expected.scene_sha, errors: [], checks: [] };
const log = (test, more = {}) => {
  state.checks.push({ test, ...more });
  console.log(test, more);
  save();
};
const save = () => fs.writeFileSync(file("results.json"), JSON.stringify(state, null, 2));
function witnesses() {
  const bytes = fs.readFileSync(path.join(folder, "witness.csv"));
  assert.equal(sha(bytes), expected.files["witness.csv"]);
  const [header, ...rows] = bytes
    .toString("utf8")
    .trim()
    .split(/\r?\n/)
    .map((x) => x.split(","));
  return rows.map((row) => Object.fromEntries(row.map((q, j) => [header[j], q])));
}
async function main() {
  assert.equal(expected.scene_sha, meta.files["scene.json"]);
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: [
      "--enable-unsafe-swiftshader",
      "--use-angle=swiftshader",
      "--disable-dev-shm-usage",
      "--disable-gpu-compositing",
    ],
  });
  try {
    const desktop = { width: 1600, height: 950 };
    const p = await browser.newPage({
      viewport: desktop,
      locale: "zh-CN",
      acceptDownloads: true,
      reducedMotion: "reduce",
    });
    p.setDefaultTimeout(55000);
    p.on("pageerror", (e) => state.errors.push(e.message));
    p.on("console", (e) => {
      if (e.type() === "error") {
        console.error(e.text());
        state.errors.push(e.text());
      }
    });
    p.on("request", (r) => {
      if (![base, "data:", "blob:", "file:"].some((k) => r.url().startsWith(k)))
        state.errors.push("外部 " + r.url());
    });
    const click = (sel) => p.locator(sel).first().click();
    const shot = (name) => p.screenshot({ path: file(name + ".png") });
    const ready = async (run) =>
      p.waitForFunction(
        (x) => typeof S !== "undefined" && S.id === x && S.f != null && $("cover").hidden && !S.busy,
        run,
      );
    const inspect = () =>
      p.evaluate(() => {
        const s = S.s;
        const out = ["fixed", "aps"].map((k) => {
          const f = T.frame(s, at(s.branches[k], S.f.r.t)),
            v = Slew.sample(f, true),
            i = s.motion.indices[0];
          const test = T.contributions(f, T.spotOf(s, f.spot)).reduce((n, q) => n + q.q, 0);
          return {
            k,
            t: f.r.t,
            z: f.c.pose[i * 2 + 1],
            left: f.r.left,
            online: f.c.count,
            normal: T.mirror(f, i).normal,
            error: Math.abs(f.fd[f.spot] - test),
            ...v,
          };
        });
        return {
          out,
          badges: [$("nowBadge").innerText, $("futureBadge").innerText],
          sha: S.sig,
          src: s.motion.source_sha,
          kks: s.motion.kks,
          dual: S.dual,
        };
      });
    const get = async (sel, target) => {
      const [download] = await Promise.all([p.waitForEvent("download"), click(sel)]);
      await download.saveAs(file(target));
      return fs.readFileSync(file(target));
    };
    await p.goto(base + "/?run=" + expected.original + "&view=slew");
    await ready(expected.original);
    await click("#slewStart");
    await ready(id);
    const focus = await inspect();
    assert.equal(focus.sha, expected.scene_sha);
    assert.equal(focus.src, expected.source_sha);
    assert.ok(focus.dual);
    assert.equal(focus.kks.length, 12);
    assert.equal(await p.locator(".targetMark").count(), 2);
    assert.ok(focus.badges[0].includes("+32.725") && focus.badges[1].includes("+0.347"));
    await shot("motion");
    log("从原工况打开改瞄轨迹并核对同一格", focus);
    await click("#decisionMore");
    assert.equal(await p.locator("[data-slew]").count(), 12);
    assert.match(await p.innerText("#slewCell"), /32\.3736/);
    await shot("cell");
    await click("#slewFirst");
    assert.equal((await inspect()).out[1].t, 94);
    await click("#decisionMore");
    await click("#slewBack");
    assert.equal((await inspect()).out[1].t, 139);
    await click("#decisionMore");
    await click("#slewWorst");
    assert.equal((await inspect()).out[1].t, expected.optical.focus.aps.t);
    await click("#decisionMore");
    await p.locator("[data-slew]").last().click();
    assert.ok((await inspect()).badges.every((x) => x.includes(focus.kks.at(-1))));
    await click("#decisionMore");
    await click("#slewChart");
    assert.ok(Math.abs((await inspect()).out[1].t - 141) < 0.4);
    log("起转、回瞄、定位、曲线和镜号跳转");
    let n = 0,
      err = 0;
    for (const w of witnesses()) {
      const found = await p.evaluate((x) => {
        const s = S.s,
          f = T.frame(s, at(s.branches[x.branch], +x.t));
        const v = Slew.sample(f, true);
        return [f.r.t, v.q, v.line / s.check, v.left, v.moved, v.q - v.moved];
      }, w);
      const delta = found.map((v, i) =>
        Math.abs(
          v - Number(w[["t", "q_kw_m2", "afd_kw_m2", "margin", "twelve_kw_m2", "rest_kw_m2"][i]]),
        ),
      );
      err = Math.max(err, ...delta);
      n++;
    }
    assert.ok(err < 1e-7, "数值误差 " + err);
    log("全场、同一格与改瞄镜组贡献独立反算", { rows: n, error: err });
    await p.evaluate(() => Slew.open());
    await click("#decisionMore");
    await click("#slewCompare");
    await shot("compare");
    await click("#refinedMore");
    for (const name of ["hold", "conservative", "aps", "fixed"]) {
      await click('[data-track="' + name + '"]');
      assert.equal(await p.locator(".stepCell").count(), 25);
    }
    await shot("refined");
    await click("#close");
    await click("#export");
    for (const name of ["motion.csv", "sweep.csv"]) {
      const f = await get('a[href$="/' + name + '"]', name);
      assert.equal(sha(f), meta.files[name]);
    }
    const csv = await get("#nowCsv", "now.csv");
    assert.equal(csv.toString("utf8").trim().split(/\r?\n/).length, 14501);
    const event = await get("#report", "report.html");
    assert.ok(event.toString("utf8").includes("改瞄轨迹"));
    await click("#export");
    const grid = await get("#gridCsv", "grid.csv");
    assert.equal(grid.toString("utf8").trim().split(/\r?\n/).length, 192 * 48 + 1);
    await get('a[href*="/twin/offline/"]', "offline.html");
    await click("#close");
    log("四策略 100 个复核点与逐镜和逐格导出");
    await click("#decisionMore");
    await p.setViewportSize({ width: 390, height: 840 });
    await p.waitForFunction(() => $("slewChart").width === $("slewChart").clientWidth);
    await shot("mobile");
    assert.ok(await p.evaluate(() => $("content").scrollWidth <= $("content").clientWidth + 1));
    await click("#slewWorst");
    await shot("mobileTwin");
    await p.setViewportSize(desktop);
    await p.context().setOffline(true);
    await p.goto(pathToFileURL(file("offline.html")).href + "?view=slew");
    await ready(id);
    assert.deepEqual(await inspect(), focus);
    await click("#decisionMore");
    await shot("sealed");
    await click("#slewBack");
    await p.evaluate(() => go(140.25));
    await shot("moving");
    assert.equal((await inspect()).out[1].t, 140.25);
    await p.context().setOffline(false);
    log("手机窄屏、断网回放与逐帧标记");
    await p.goto(base + "/?run=" + expected.original);
    await ready(expected.original);
    assert.equal(await p.innerText("#decisionMore"), "研判详情");
    assert.equal(await p.locator(".targetMark").count(), 0);
    assert.deepEqual(state.errors, []);
    log("主事件重新载入与异常检查");
  } finally {
    save();
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
