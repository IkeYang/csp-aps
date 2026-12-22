/** Drive the real AFD selector and both batch modes. Compare to independent CLI archives. */
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { chromium } = require("playwright");
const root = path.resolve(process.env.HAMI_V4_OUT || "results/hami_v4");
const dest = path.join(root, "validation", "afd-batch");
const file = (...names) => path.join(dest, ...names);
const read = (...names) => JSON.parse(fs.readFileSync(path.join(root, ...names), "utf8"));
const base = "http://localhost:" + Number(process.argv[2] || 8765);
const sample = read("showcase.json").B;
const idx =
  process.argv[3] || JSON.parse(fs.readFileSync("cases/hami_v4/release.json", "utf8")).batches?.sweep;
const frozen =
  process.argv[4] || JSON.parse(fs.readFileSync("cases/hami_v4/release.json", "utf8")).batches?.fixed;
const cases = ["S3-P0", "S1-P3", "S2-P3", "S3-P3", "S4-P3", "S5-P3"];
const checks = [],
  errors = [];
function log(test, details = {}) {
  console.log(test, JSON.stringify(details));
  checks.push({ test, ...details });
  fs.writeFileSync(file("browser.json"), JSON.stringify({ checks, errors }, null, 2));
}
async function main() {
  fs.mkdirSync(dest, { recursive: true });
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
  const p = await browser.newPage({
    viewport: { width: 1600, height: 950 },
    locale: "zh-CN",
    acceptDownloads: true,
    reducedMotion: "reduce",
  });
  p.setDefaultTimeout(45000);
  p.on("pageerror", (e) => {
    errors.push(e.message);
    console.error(e.message);
  });
  p.on("request", (r) => {
    if (![base, "data:", "blob:"].some((v) => r.url().startsWith(v))) errors.push("nonlocal " + r.url());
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
      { timeout: 85000 },
    );
  const click = (sel) => p.locator(sel).first().click();
  const select = (sel, v) => p.selectOption(sel, v);
  const loaded = () =>
    p.waitForFunction(
      () => !!document.querySelector("#afdFigure")?.dataset.scenario && !document.querySelector(".afPending"),
    );
  const at = async (percent) => {
    await p.locator('[data-percent="' + percent + '"]').evaluate((el) => el.click());
    return p.evaluate(() =>
      ["afdRaw", "afdWork", "afdCheck"].map((k) => Number(document.getElementById(k).dataset.value)),
    );
  };
  const shot = async (n) => {
    await p.waitForTimeout(380);
    await p.screenshot({ path: file(n + ".png"), timeout: 90000 });
  };
  const check3 = (vals, expected) => {
    for (const [i, r] of [1, 0.938, 0.95].entries())
      assert.ok(Math.abs(vals[i] - expected * r) < 1e-7, JSON.stringify({ vals, expected }));
  };
  const getRun = async (row) => {
    await click('[data-run-study="' + row.run_id + '"]');
    await ready(row.run_id);
    const scene = await p.evaluate(() => ({
      id: S.id,
      sha: S.sig,
      scenario: S.s.scenario.id,
      applied: readCfg().scenario,
      plan: S.s.static.plan_id,
      mirrorCount: S.s.kks.length,
      review: S.review.seal,
      staticCount: S.s.static.online,
      grid: Array.from(S.f.afd),
      alarm: S.review.stats.aps.passed,
      original: S.s.static.fixed_from?.id,
    }));
    assert.equal(scene.scenario, row.scenario_id);
    assert.equal(scene.sha, row.scene_sha);
    assert.equal(scene.plan, row.plan_id);
    assert.equal(scene.applied, row.scenario);
    assert.equal(scene.review, row.refinement_seal);
    assert.equal(scene.mirrorCount, 14500);
    assert.equal(scene.staticCount, row.static_online);
    assert.equal(scene.alarm, row.passed);
    assert.equal(scene.original, row.reference || undefined);
    const l0 = [700, 850, 1000, 1150, 1300][+row.scenario[1] - 1];
    assert.equal(scene.grid.length, 192 * 48);
    let delta = 0;
    scene.grid.forEach((v, i) => {
      const a = 2 * ((Math.floor(i / 192) + 0.5) / 48) - 1;
      delta = Math.max(
        delta,
        Math.abs(v - l0 * (row.scenario.endsWith("P0") ? 1 : 1 + 0.05 * (1 - 3 * a * a))),
      );
    });
    assert(delta < 1e-8);
    await click("#baseCheck");
    assert.ok((await p.locator("#content").innerText()).includes("768×192"));
    if (row.reference) {
      assert.ok((await p.locator("#content").innerText()).includes(row.reference));
      await shot("frozen-start");
    }
    await click("#close");
    log("3D 回放与实算一致", {
      id: row.run_id,
      scenario: row.scenario,
      delta,
      grid: scene.grid.length,
      reference: row.reference,
    });
  };
  const batch = async (method, checkAgainst, names = cases) => {
    await click("#afBatch");
    assert.equal(await p.locator(".afOptions input:checked").count(), 6);
    await click("#afChooseLevels");
    assert.equal(await p.locator(".afOptions input:checked").count(), 5);
    await click("#afChooseShapes");
    assert.equal(await p.locator(".afOptions input:checked").count(), 5);
    await click("#afChoosePresets");
    await select("#afMethod", method);
    for (const name of cases)
      if (!names.includes(name)) await p.locator('.afOptions input[value="' + name + '"]').uncheck();
    await shot("selection-" + method);
    await click("#afLaunch");
    await p.waitForSelector('#afResult[data-done="1"]', { timeout: 850000 });
    const id = await p.locator("#afResult").getAttribute("data-id");
    const result = read("batches", id, "result.json"),
      reference = read("batches", checkAgainst, "result.json");
    assert.equal(result.method, method);
    assert.equal(result.rows.length, names.length);
    const compared = [];
    for (const row of result.rows) {
      const ref = reference.rows.find((v) => v.scenario === row.scenario);
      assert.equal(row.status, "reviewed", row.reason);
      for (const k of [
        "config_digest",
        "plan_id",
        "levels",
        "scenario_id",
        "static_online",
        "static_mw",
        "static_left",
        "hold_passed",
        "passed",
        "event_aps_mwh",
        "event_peak_a",
        "event_peak_b",
        "min_left_kw_m2",
        "peak_c",
        "failed_cases",
        "required_cases",
      ]) {
        assert.deepEqual(row[k], ref[k], k + " " + row.scenario + " " + JSON.stringify([row[k], ref[k]]));
      }
      compared.push([row.scenario, row.run_id, ref.run_id]);
    }
    const dl = p.waitForEvent("download");
    await click("#afCsv");
    await (await dl).saveAs(file("browser-" + method + ".csv"));
    assert.deepEqual(
      fs.readFileSync(file("browser-" + method + ".csv")),
      fs.readFileSync(path.join(root, "batches", id, "afd_comparison.csv")),
    );
    await shot("results-" + method);
    await select("#afPeer", method === "fixed_old" ? idx : frozen);
    await p.waitForSelector("#afPairGrid tbody tr");
    assert.equal(await p.locator("#afPairGrid tbody tr").count(), names.length);
    await p.setViewportSize({ width: 1600, height: 1240 });
    await shot("paired-" + method);
    await p.setViewportSize({ width: 1600, height: 950 });
    log("界面及 CLI 配对通过", { id, method, reference: checkAgainst, compared });
    return result;
  };
  try {
    await p.goto(base + "/?run=" + sample + "&view=afd&t=112&branch=hold");
    await ready(sample);
    await loaded();
    await select("#afState", "frame");
    await loaded();
    const original = await at(50);
    const actual = await p.evaluate(() => S.f.afd[0]);
    check3(original, actual);
    log("当前回放帧与修正预览", { sec: 112, actual });
    await select("#afMod", "combined");
    await select("#afState", "custom");
    await loaded();
    check3(await at(50), 902.5);
    await p.fill("#afFlow", "0");
    await p.locator("#afFlow").blur();
    await p.locator("#afError").waitFor({ state: "visible" });
    assert.equal(await p.locator("#afApply").isDisabled(), true);
    assert.equal(await p.locator("#afExport").isDisabled(), true);
    await p.fill("#afFlow", "213.4");
    await p.locator("#afFlow").blur();
    await loaded();
    await select("#afState", "base");
    await loaded();
    await click('[data-afd="S1-P3"]');
    await select("#afBeta", "0.2");
    await select("#afBg", "S4-P3");
    await select("#afPanel", "W1");
    await loaded();
    check3(await at(50), 1207.5);
    check3(await at(0), 1035);
    await select("#afPanel", "E1");
    await loaded();
    check3(await at(50), 770);
    const mod = await p.evaluate(() => S.s.scenario.code);
    assert.equal(mod, "S3-P0");
    await click("#afOrigin");
    await loaded();
    for (const name of cases) {
      await click('[data-afd="' + name + '"]');
      await loaded();
      const l0 = [700, 850, 1000, 1150, 1300][+name[1] - 1];
      for (const u of [0, 25, 50, 75, 100]) {
        const x = (2 * u) / 100 - 1;
        check3(await at(u), l0 * (name.endsWith("P0") ? 1 : 1 + 0.05 * (1 - 3 * x * x)));
      }
    }
    await click('[data-afd="S3-P3"]');
    await loaded();
    await at(75);
    await select("#afView", "severity");
    await shot("levels");
    await select("#afView", "profile");
    await shot("shapes");
    await p.fill("#afdName", "联调场景");
    await click("#afSave");
    await click("#afOrigin");
    await loaded();
    await select("#afStored", "0");
    await loaded();
    check3(await at(75), 1012.5);
    await p.setViewportSize({ width: 390, height: 844 });
    await shot("mobile");
    assert.equal(await p.locator("#content").evaluate((e) => e.scrollWidth <= e.clientWidth + 1), true);
    await p.setViewportSize({ width: 1600, height: 950 });
    const dl = p.waitForEvent("download");
    await click("#afExport");
    await (await dl).saveAs(file("preview.csv"));
    assert.equal(fs.readFileSync(file("preview.csv"), "utf8").split(/\r?\n/).length, 102);
    log("六预设五高度、手动温流、背景屏、域外禁用、保存还原与曲线导出通过");
    await click("#afOrigin");
    await loaded();
    const multi = await batch("recompute_static", idx);
    const show = async (row) => {
      await p.goto(base + "/?run=" + sample + "&view=batch&batch=" + multi.id);
      await p.waitForSelector('#afResult[data-done="1"]');
      await getRun(row);
    };
    for (const i of [1, 5, 0]) await show(multi.rows[i]);
    await p.goto(base + "/?run=" + sample + "&view=afd");
    await ready(sample);
    await loaded();
    await click("#afOrigin");
    await loaded();
    const old = await batch("fixed_old", frozen, ["S1-P3", "S3-P0", "S5-P3"]);
    await getRun(old.rows[1]);
    assert(!old.rows[1].static_pass);
    assert.deepEqual(errors, []);
    log("批量验收通过", { sweep: multi.id, fixed: old.id });
  } catch (e) {
    log("联调中断", { message: e.message, url: p.url() });
    await shot("diagnose");
    throw e;
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exit(1);
});
