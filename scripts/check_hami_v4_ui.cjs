/** End-to-end V4 acceptance. Only local HTTP and self-contained file URLs. */
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  path = require("node:path");
const { chromium } = require("playwright");
const root = path.resolve(process.env.HAMI_V4_OUT || "results/hami_v4");
const dest = path.join(root, "validation");
const base = "http://localhost:" + Number(process.argv[2] || 8765);
const errors = [],
  checks = [];
const read = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const pin = read(path.join(root, "showcase.json"));
const log = (test, extra = {}) => {
  console.log(test, JSON.stringify(extra));
  checks.push({ test, ...extra });
  fs.writeFileSync(path.join(dest, "browser.json"), JSON.stringify({ checks, errors }, null, 2));
};
async function main() {
  fs.mkdirSync(dest, { recursive: true });
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: ["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--disable-dev-shm-usage"],
  });
  let p = await browser.newPage({
    viewport: { width: 1600, height: 950 },
    locale: "zh-CN",
    acceptDownloads: true,
  });
  p.setDefaultTimeout(45000);
  p.on("pageerror", (e) => {
    errors.push(e.message);
    console.error(e.message);
  });
  p.on("request", (r) => {
    if (![base, "blob:", "data:", "file:"].some((x) => r.url().startsWith(x)))
      errors.push("external " + r.url());
  });
  const click = (s) => p.locator(s).first().click();
  const close = () => click("#close");
  const value = async () =>
    p.evaluate(() => ({
      id: S.id,
      label: S.s.scenario.code,
      hash: S.sig,
      scenario: S.s.scenario.id,
      sec: current().t,
      origin: S.s.origin,
      mask: S.f.c.mask_id,
      on: S.f.c.count,
      power: S.f.r.mw,
      side: current().side,
      afd: S.f.afd[0],
      left: S.f.r.left,
      branch: S.branch,
      step: S.ix,
      sp: S.s.static.plan_id,
    }));
  const ready = async (prev) => {
    await p.waitForFunction(
      (prev) =>
        typeof S !== "undefined" &&
        S.f != null &&
        S.id !== prev &&
        document.querySelector("#cover").hidden &&
        !S.busy,
      prev,
      { timeout: 165000 },
    );
    await p.waitForTimeout(330);
  };
  const open = async (id) => {
    await p.goto(base + "/?run=" + encodeURIComponent(id));
    await ready(null);
    assert.equal((await value()).id, id);
  };
  const shot = async (n) => {
    await p.waitForTimeout(550);
    await p.screenshot({ path: path.join(dest, n + ".png") });
  };
  const seek = async (t) =>
    p.locator("#seek").evaluate((e, t) => {
      e.value = t;
      e.dispatchEvent(new Event("input", { bubbles: true }));
    }, t);
  const run = async () => {
    let old = await value();
    await click("#run");
    await ready(old.id);
    let r = await value();
    assert.notEqual(r.id, old.id);
    const meta = read(path.join(root, "runs", r.id, "manifest.json"));
    assert.equal(meta.files["scene.json"], r.hash);
    assert.equal(meta.scenario_id, r.scenario);
    return r;
  };
  try {
    await open(pin.B);
    let first = await value();
    assert.equal(first.sec, 75);
    assert.equal(first.on, 13731);
    assert.equal(await p.evaluate(() => S.renderer.mode), "WebGL 2");
    assert.equal(await p.locator("[data-layer]").count(), 5);
    assert.match(await p.locator("#signal").innerText(), /建议干预/);
    assert.ok(!(await p.locator("body").innerText()).includes("年度计算"));
    await shot("console");
    for (const [width, height] of [
      [1920, 1080],
      [1600, 950],
      [1536, 864],
      [1366, 768],
      [1280, 720],
      [1000, 880],
    ]) {
      await p.setViewportSize({ width, height });
      await p.waitForTimeout(180);
      const gaps = await p.evaluate(() =>
        [...document.querySelectorAll(".railBody")].map((e) => [
          e.scrollHeight - e.clientHeight,
          e.scrollWidth - e.clientWidth,
        ]),
      );
      log("视口 " + width + "×" + height, { gaps });
      assert.ok(gaps.every(([v, h]) => v <= 2 && h <= 1));
    }
    await p.setViewportSize({ width: 1440, height: 900 });
    await click("#decisionMore");
    assert.equal(await p.locator("#forecastChart").count(), 1);
    await shot("forecast");
    await click("#trackRisk");
    const trace = await p.evaluate(() => {
      let output = [];
      for (const sec of [75, 82, 83, 112, 158]) {
        go(sec);
        for (const k of ["aps", "hold"]) {
          switchBranch(k);
          const [x, l] = pointValue(S.s, S.f.r, S.fine);
          output.push({ sec, k, x, l, sum: S.rows.reduce((v, r) => v + r.q, 0), az: S.fine.az });
        }
      }
      return output;
    });
    const delta = (t, k) => {
      let r = trace.find((v) => v.sec === t && v.k === k);
      return r.l - r.x;
    };
    assert.ok(trace.every((r) => Math.abs(r.sum - r.x) < 1e-7));
    assert.equal(delta(82, "hold"), delta(82, "aps"));
    assert.ok(delta(83, "aps") > delta(83, "hold"));
    assert.ok(delta(112, "hold") < 0 && delta(112, "aps") > 126);
    log("同格预测和逐镜追踪", { before: delta(82, "aps"), hold: delta(112, "hold"), aps: delta(112, "aps") });
    fs.writeFileSync(path.join(dest, "hotspot.json"), JSON.stringify(trace, null, 2));
    await seek(112);
    await shot("over");
    await p.selectOption("#branch", "aps");
    await shot("relief");
    await click("#unpick");
    await click("#baseCheck");
    assert.match(await p.locator("#content").innerText(), /-2.102/);
    await shot("static");
    const [staticCsv] = await Promise.all([p.waitForEvent("download"), click("#baselineCsv")]);
    assert.equal(
      fs
        .readFileSync(await staticCsv.path(), "utf8")
        .trim()
        .split(/\r?\n/).length,
      4,
    );
    log("静态三网格工作线与复核线分列");
    await close();
    await open(pin.B);
    await p.setViewportSize({ width: 1440, height: 900 });
    await seek(82);
    assert.equal((await value()).on, 13731);
    await seek(83);
    assert.equal((await value()).on, 13606);
    await click("#prev");
    let before = await value();
    assert.equal(before.sec, 83);
    assert.equal(before.side, "before");
    assert.equal(before.on, 13731);
    await click("#next");
    let after = await value();
    assert.equal(after.sec, 83);
    assert.equal(after.on, 13606);
    await seek(158);
    assert.equal((await value()).on, 13731);
    log("请求、动作生效前后与恢复", { before, after });
    await seek(112);
    await p.selectOption("#branch", "hold");
    let hold = await value();
    assert.ok(hold.left < 0);
    await p.selectOption("#branch", "aps");
    assert.ok((await value()).left > 0);
    await p.selectOption("#camera", "5");
    await p.waitForTimeout(1000);
    for (const k of ["material", "fd", "afd", "ratio", "margin"]) await click('[data-layer="' + k + '"]');
    await shot("receiver");
    await click("#heatmap");
    const audit = await p.evaluate(() => ({
      fd: S.f.fd[S.spot],
      sum: S.rows.reduce((a, b) => a + b.q, 0),
      n: S.top.size,
    }));
    assert.ok(Math.abs(audit.fd - audit.sum) < 1e-6);
    assert.ok(audit.n > 0);
    log("热点逐镜反查", audit);
    await click("#heatMore");
    await shot("section");
    await click("[data-unit]");
    await p.waitForTimeout(800);
    assert.ok(await p.locator("#inspect").isVisible());
    await click("#unpick");
    await click("#saltMore");
    assert.match(await p.locator("#content").innerText(), /E1 → E2 → E3 → E4 → W5 → W6 → W7 → W8/);
    await shot("trains");
    await close();
    await click("#viewBoth");
    for (const off of ["0", "30", "60", "120", "180"]) await p.selectOption("#offset", off);
    assert.match(await p.locator("#futureBadge").innerText(), /105 s 发布/);
    await p.selectOption("#sync", "plan");
    await shot("synchronous");
    await click("#closeBoth");
    await click("button[data-nav=compare]");
    assert.match(await p.locator("#content").innerText(), /0.5237/);
    await shot("comparison");
    await close();
    await click("#cams");
    await click("#recordCam");
    await close();
    await click("#home");
    await p.waitForTimeout(850);
    await click("#cams");
    await click("#recordCam");
    assert.equal(await p.locator("[data-move]").count(), 2);
    await close();
    await click("#cloudPlace");
    await p.waitForTimeout(950);
    await p.locator("#field").click({ position: { x: 345, y: 282 } });
    assert.equal(await p.locator("#a_weather").inputValue(), "custom");
    await close();
    await click("#reset");
    await click("[data-nav=day]");
    await shot("day");
    const expected = await p.evaluate(() => document.querySelector("#days").value);
    const day = read(path.join(root, "days", expected, "result.json"));
    const [schedule] = await Promise.all([p.waitForEvent("download"), click("#dayMirrorList")]);
    assert.ok(
      fs
        .readFileSync(await schedule.path())
        .equals(fs.readFileSync(path.join(root, "days", expected, "schedule.zip"))),
    );
    log("日计划逐镜文件导出", { id: expected, count: day.rows.length });
    const ix = day.rows.findIndex((v) => v.applied);
    if (ix >= 0) {
      await click('[data-row="' + ix + '"]');
      let plan = await run();
      assert.equal(plan.sp, day.rows[ix].plan_id);
      log("日计划提前切换镜单继承", { plan: plan.sp, selected: day.rows[ix].time });
    } else await close();
    await open(pin.B);
    await click("[data-case=A]");
    const constant = await run();
    assert.equal(await p.evaluate(() => S.s.branches.aps.summary.changed), 0);
    assert.equal(await p.evaluate(() => S.s.cfg.pump), "constant");
    log("恒流零动作", constant);
    await click("[data-case=B]");
    let b1 = await run();
    await click("button[data-nav=compare]");
    await click("#refinedMore");
    await click("#runRefinement");
    await p.waitForSelector("#stepRead h3", { timeout: 125000 });
    assert.equal(await p.locator(".stepCell").count(), 25);
    await click('[data-dt="0.25"][data-mass="1500"]');
    assert.match(await p.locator("#stepRead").innerText(), /567.623/);
    await shot("review");
    await click('[data-track="hold"]');
    assert.match(await p.locator("#stepRead").innerText(), /E1 复核线/);
    await click('[data-track="conservative"]');
    assert.equal(await p.locator(".stepCell.failed").count(), 0);
    await click("#backCompare");
    assert.match(await p.locator("#content").innerText(), /0.5237/);
    assert.equal((await value()).id, b1.id);
    log("页面发起固定指令加密复核并核对三分支", { id: b1.id });
    await close();
    async function state() {
      const out = [];
      for (const t of [60, 112, 180]) {
        await seek(t);
        out.push(
          await p.evaluate(() => [
            S.f.r.t,
            S.f.c.plan,
            S.f.afd[0],
            S.f.fd[S.f.hot],
            S.f.r.left,
            S.f.r.tight.cell,
          ]),
        );
      }
      return out;
    }
    const rows1 = await state();
    await p.selectOption("#level", "S1");
    await p.selectOption("#profile", "P3");
    assert.ok(await p.locator("#notice").isVisible());
    const low = await run();
    assert.equal(low.label, "S1-P3");
    let rows2 = await state();
    assert.ok(rows2.every((r, i) => r[2] !== rows1[i][2]));
    assert.equal(await p.evaluate(() => S.s.cfg.modifier), "flow");
    await click("button[data-nav=movie]");
    await p
      .locator("#content")
      .getByText(/尚未渲染/)
      .waitFor();
    await close();
    await p.selectOption("#level", "S3");
    await p.selectOption("#profile", "P0");
    let b2 = await run();
    let rows3 = await state();
    assert.deepEqual(rows1, rows3);
    assert.equal(b1.scenario, b2.scenario);
    assert.notEqual(b1.scenario, low.scenario);
    log("三次独立计算与遮云、复明、恢复校验", { ids: [b1.id, low.id, b2.id], rows1, rows2, rows3 });
    await click("#advanced");
    await p.fill("#a_age", "45");
    await click("#applyCfg");
    await click("#run");
    await p.waitForSelector("#oldRun");
    assert.match(await p.locator("#cover").innerText(), /过期/);
    await click("#oldRun");
    assert.equal((await value()).id, b2.id);
    log("本次数据过期拦截");
    await p.goto(base + "/afd");
    await p.waitForSelector("#classic");
    await click("#history");
    await click("#runlist button.link");
    await p.waitForFunction(() => document.querySelector("#classic").href.includes("v3="));
    const target = await p.locator("#classic").getAttribute("href");
    await p.goto(base + target);
    await ready(null);
    const legacy = await value();
    assert.equal(legacy.origin, decodeURIComponent(target.split("v3=")[1]));
    log("V3 界面到本次归档", legacy);
    await p.goto(base + "/?v3=E-S3-P0-D3");
    await ready(null);
    assert.equal((await value()).origin, "E-S3-P0-D3");
    await seek(0);
    assert.ok((await value()).left < 0);
    log("V3 动态热图复原", await value());
    await open(pin.G);
    await click("[data-nav=compare]");
    assert.match(await p.locator("#content").innerText(), /5 \/ 5 档通过/);
    assert.equal(await p.evaluate(() => S.s.branches.aps.summary.changed), 250);
    await click("#refinedMore");
    assert.equal(await p.locator(".stepCell.clear").count(), 15);
    await shot("review-joint");
    log("多库存同镜单校核");
    await close();
    const expanded = read(path.join(root, "expanded.json"));
    await open(expanded["W-all"]);
    await click("[data-nav=compare]");
    assert.match(await p.locator("#content").innerText(), /不计收益/);
    await shot("review-fail");
    await click("#refinedMore");
    await shot("review-wide");
    await close();
    await click("#export");
    const [rejected] = await Promise.all([p.waitForEvent("download"), click("#reviewedCsv")]);
    const reviewed = fs
      .readFileSync(await rejected.path(), "utf8")
      .trim()
      .split(/\r?\n/)
      .map((s) => s.split('","'));
    assert.equal(reviewed.length, 4);
    for (let row of reviewed.slice(1)) {
      assert.equal(row[reviewed[0].indexOf("comparison_allowed")], "false");
      assert.equal(row[reviewed[0].indexOf("gain_mwh_th")], "");
    }
    await close();
    await open(expanded["W-guard"]);
    await click("[data-nav=compare]");
    assert.match(await p.locator("#content").innerText(), /12.3664/);
    log("扩区候选步长翻转后屏蔽收益，联合对照通过");
    await p.goto(base + "/?run=" + pin.B + "&view=risk&issue=75&t=112&branch=hold");
    await ready(null);
    assert.match(await p.locator("#inspect").innerText(), /-1.857/);
    log("直接打开复核越线格");
    await open(pin.B);
    await click("#export");
    const [file] = await Promise.all([p.waitForEvent("download"), click("#nowCsv")]);
    const lines = fs
      .readFileSync(await file.path(), "utf8")
      .trim()
      .split(/\r?\n/);
    assert.equal(lines.length, 14501);
    assert.ok(lines[1].includes(pin.B));
    const [report] = await Promise.all([p.waitForEvent("download"), click("#report")]);
    const reportFile = path.join(dest, "event-report.html");
    await report.saveAs(reportFile);
    const reportText = fs.readFileSync(reportFile, "utf8");
    for (const piece of ["data:image/png;base64,", "567.623", "940.102", "0.5237", first.hash]) {
      assert.ok(reportText.includes(piece), piece);
    }
    assert.ok(!reportText.includes("<canvas"));
    await click("#export");
    const [offline] = await Promise.all([p.waitForEvent("download"), click('a[href*="/twin/offline/"]')]);
    const destFile = path.join(dest, "offline.html");
    await offline.saveAs(destFile);
    await p.context().setOffline(true);
    await p.goto("file://" + reportFile);
    assert.ok(await p.evaluate(() => document.images[0].naturalWidth > 100));
    log("事件报告包含静态复核、加密记录和独立图像");
    await p.goto("file://" + destFile);
    await ready(null);
    assert.equal((await value()).id, pin.B);
    assert.equal(await p.locator("#run").isVisible(), false);
    await click("#baseCheck");
    assert.match(await p.locator("#content").innerText(), /940.102/);
    await close();
    await seek(83);
    assert.equal((await value()).on, 13606);
    log("14,500 镜导出及断网重开", { id: pin.B });
    await p.context().setOffline(false);
    await p.setViewportSize({ width: 390, height: 844 });
    await open(pin.B);
    await shot("mobile");
    await click("#foldLeft");
    assert.ok(await p.locator("#run").isVisible());
    await p.keyboard.press("Escape");
    await click("#foldRight");
    assert.ok(await p.locator("#routes").isVisible());
    await p.keyboard.press("Escape");
    log("移动端侧栏");
    assert.deepEqual(errors, []);
    log("浏览器验收通过");
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
