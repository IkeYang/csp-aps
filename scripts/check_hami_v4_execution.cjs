/** Validate finite mirror throughput, clock sensitivity and split pump sampling on the running app. */
const assert = require("node:assert/strict");
const path = require("node:path"),
  fs = require("node:fs");
const { createHash } = require("node:crypto");
const { gunzipSync } = require("node:zlib");
const { chromium } = require("playwright");
const root = path.resolve(process.env.HAMI_V4_OUT || "results/hami_v4");
const dest = path.join(root, "validation", "execution", "browser");
const file = (...names) => path.join(dest, ...names);
const read = (...names) => JSON.parse(fs.readFileSync(path.join(root, ...names), "utf8"));
const sha = (b) => createHash("sha256").update(b).digest("hex");
const base = "http://localhost:" + Number(process.argv[2] || 8765);
const info = read("validation", "execution", "checked.json").cases.G;
const sampler = read("sampler.json");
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
    await p.goto(base + "/?run=" + info.run + "&view=execution&trial=" + info.trials.w16);
    await ready(info.run);
    await p.waitForSelector("#exPast");
    assert.equal(await p.inputValue("#exPast"), info.trials.w16);
    const body = await content();
    assert(body.includes("564.610") && body.includes("0.5355") && body.includes("主工况动作"));
    await shot("desktop");
    await click('[data-cap="' + info.trials.w11 + '"]');
    assert.equal(await p.inputValue("#ex_capacity"), "11");
    assert((await content()).includes("565.077") && (await content()).includes("W8 出口温度"));
    await click(".exPump summary");
    assert.equal(await p.locator("[data-obs]").count(), 29);
    assert((await content()).includes("物理判定有变化"));
    assert((await content()).includes("564.9869"));
    await click('[data-obs="0"]');
    assert.match(await p.locator("#exRead").innerText(), /564.986879/);
    await p.locator(".exPump").evaluate((e) => e.scrollIntoView({ block: "start" }));
    await shot("pump");
    const study = (await get("#exPumpCsv")).toString("utf8").trim().split(/\r?\n/);
    assert.equal(study.length, 30);
    assert(study[1].includes(info.trials.w11) && study[1].includes(info.scene_sha));
    await click('[data-exmode="hold"]');
    assert((await content()).includes("本策略吸热") && !(await content()).includes("APS 比模拟保守"));
    await click('[data-exmode="conservative"]');
    assert((await content()).includes("本策略吸热"));
    await click('[data-exmode="aps"]');
    await p.selectOption("#exPast", info.trials["no-ack"]);
    assert((await content()).includes("缺回执") && (await content()).includes("不计收益"));
    await p.selectOption("#exPast", info.trials.refused10);
    assert((await content()).includes("拒动 10 面次"));
    await p.selectOption("#exPast", info.trials.w12);
    assert((await content()).includes("564.932"));
    const source = read("execution", info.run, info.trials.w12, "result.json");
    const list = await get(".exDrawer a[download]");
    assert.equal(sha(list), source.files["members.csv.gz"]);
    const count = gunzipSync(list).toString("utf8").trim().split(/\r?\n/).length - 1;
    assert.equal(
      count,
      source.packets.reduce((n, r) => n + r.submitted, 0),
    );
    for (const [id, key] of [
      ["#exSamples", "samples"],
      ["#exPackets", "packets"],
    ]) {
      const rows = (await get(id)).toString("utf8").trim().split(/\r?\n/);
      assert.equal(rows.length - 1, source[key].length);
      assert.ok(rows.every((r, i) => !i || (r.includes(info.scene_sha) && r.includes(info.trials.w12))));
    }
    log("按试验编号重载，核对温度判定、三种策略、拒动、缺回执及下载", {
      trial: source.trial,
      members: count,
      pumpClocks: 29,
    });
    await p.setViewportSize({ width: 390, height: 844 });
    const geometry = await p.evaluate(() => {
      const e = document.getElementById("content");
      return [e.scrollWidth, e.clientWidth];
    });
    assert.ok(geometry[0] <= geometry[1] + 1, "overflow " + geometry);
    await shot("mobile");
    await p.setViewportSize({ width: 1600, height: 950 });
    await p.fill("#ex_capacity", "17");
    assert(await p.locator("#exChanged").isVisible());
    assert.equal(await p.inputValue("#exPast"), info.trials.w12);
    await p.fill("#ex_capacity", "12");
    assert(await p.locator("#exChanged").isHidden());
    await p.fill("#ex_capacity", "17");
    const submissions = [];
    p.on("response", async (r) => {
      if (r.url() === base + "/twin/execute") submissions.push((await r.json()).job);
    });
    await click("#exLaunch");
    await p.waitForFunction(
      () =>
        document.getElementById("ex_capacity")?.value === "17" &&
        document.querySelector("#cover").hidden &&
        !S.busy &&
        document.getElementById("exChanged").hidden,
    );
    const actual = await p.inputValue("#exPast");
    if (submissions.length) assert.equal(submissions[0], actual);
    const v = read("execution", info.run, actual, "result.json");
    assert.equal(v.scene_sha, info.scene_sha);
    assert.equal(v.params.capacity, 17);
    assert.equal(v.branches.aps.first_command_last, 112);
    assert.equal(v.branches.aps.moves, 500);
    assert.equal(await p.evaluate(() => S.sig), info.scene_sha);
    await click("#exLaunch");
    await p.waitForTimeout(500);
    assert.equal(await p.inputValue("#exPast"), actual);
    assert(submissions.length <= 1);
    log("分批执行 17 面，复用匹配记录，主事件摘要保持不变", {
      trial: actual,
      created: !!submissions.length,
      peak: v.branches.aps.peak,
    });
    await click("#exBack");
    await click("#exMore");
    await p.waitForSelector("#exPast");
    await click("#close");
    await click("#advanced");
    await p.fill("#a_pump_period", "5");
    await p.fill("#a_pump_phase", "0");
    await shot("sampler");
    await click("#applyCfg");
    await p.waitForSelector("#overlay", { state: "hidden" });
    assert.equal(await p.evaluate(() => readCfg().pump_period), 5);
    assert.equal(await p.evaluate(() => S.s.cfg.pump_period), undefined);
    const before = await p.evaluate(() => S.sig);
    const [req] = await Promise.all([
      p.waitForResponse((r) => r.url() === base + "/twin/run"),
      click("#run"),
    ]);
    const id = (await req.json()).job;
    await ready(id);
    const meta = read("runs", id, "manifest.json");
    const ref = read("runs", sampler["P-5"], "manifest.json");
    assert.notEqual(before, meta.files["scene.json"]);
    assert.deepEqual(meta.cfg, ref.cfg);
    assert.equal(meta.config_digest, ref.config_digest);
    for (const key of ["aps", "hold", "conservative"]) {
      for (const metric of [
        "energy",
        "min_left",
        "peak_a",
        "peak_b",
        "total_actions",
        "passed",
        "min_online",
      ])
        assert.equal(meta.summary[key][metric], ref.summary[key][metric]);
    }
    await click("#saltMore");
    assert((await content()).includes("每 5 s 刷新"));
    await click("#close");
    await p.goto(base + "/?run=" + sampler["P-5"] + "&view=review");
    await ready(sampler["P-5"]);
    assert((await content()).includes("每 5 s 刷新"));
    assert.equal(await p.locator(".stepCell").count(), 15);
    await shot("recheck");
    log("独立泵时钟页面重新调度，逐分支对照 P-5", {
      id,
      reference: ref.id,
      sha: meta.files["scene.json"],
      period: meta.cfg.pump_period,
    });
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
