/** Exercise both H.264 cuts and jump from video time to a verified live frame. */
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  path = require("node:path");
const { chromium } = require("playwright");
const base = "http://localhost:" + Number(process.argv[2] || 8765);
const root = path.resolve(process.env.HAMI_V4_OUT || "results/hami_v4");
const dest = path.resolve(process.env.HAMI_V4_FILM_CHECK_DIR || path.join(root, "validation"));
fs.mkdirSync(dest, { recursive: true });
const read = (...x) => JSON.parse(fs.readFileSync(path.join(...x), "utf8"));
const spec = read("cases/hami_v4/release.json");
const names = { ...read(root, "showcase.json"), ...spec.timed };
async function main() {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-dev-shm-usage"],
  });
  const errors = [];
  const screens = process.argv.slice(3);
  try {
    for (const key of screens.length ? screens : ["M", "T", "G", "B", "A"]) {
      const run = names[key],
        id = spec.films[key],
        dir = path.join(root, "films", run, id);
      const expected = read(dir, "status.json"),
        rows = read(dir, "clock.json");
      const seconds = { M: 36, T: 38.4, G: 41, B: 45, A: 12.15 }[key],
        idx = Math.floor(seconds * expected.fps);
      const target = rows[idx],
        prefix = base + "/twin/film/" + run + "/" + id + "/";
      const p = await browser.newPage({
        viewport: { width: 1600, height: 980 },
        locale: "zh-CN",
        reducedMotion: "reduce",
      });
      p.setDefaultTimeout(35000);
      p.on("pageerror", (e) => errors.push(String(e)));
      p.on("request", (r) => {
        if (![base + "/", "data:", "blob:"].some((x) => r.url().startsWith(x))) errors.push(r.url());
      });
      try {
        const deep = base + "/?run=" + run + "&view=movie&clip=" + id + "&frame=" + (idx + 1);
        await p.goto(deep);
        const host = p.locator('[data-clip="' + id + '"]'),
          v = host.locator("video");
        await v.waitFor();
        const waitFrame = async (ix) =>
          p.waitForFunction(
            ({ id, ix }) => {
              const el = document.querySelector('[data-clip="' + id + '"]');
              return (
                el &&
                +el.querySelector("output").dataset.index === ix + 1 &&
                !el.querySelector("[data-jump]").disabled
              );
            },
            { id, ix },
          );
        await waitFrame(idx);
        assert.equal(await host.locator("[data-frame-link]").evaluate((el) => el.href), deep);
        await host.locator("[data-next-frame]").click();
        await waitFrame(idx + 1);
        await host.locator("[data-back-frame]").click();
        await waitFrame(idx);

        const seek = async (t) => {
          await v.evaluate(async (el, t) => {
            if (el.readyState < 1)
              await new Promise((resolve, reject) => {
                el.addEventListener("loadedmetadata", resolve, { once: true });
                el.addEventListener("error", reject, { once: true });
              });
            el.pause();
            el.muted = true;
            el.currentTime = t;
          }, t);
          await p.waitForFunction(
            ({ id, t }) => {
              const el = document.querySelector('[data-clip="' + id + '"] video');
              return el.readyState >= 2 && Math.abs(el.currentTime - t) < 0.012 && !el.seeking;
            },
            { id, t },
          );
        };
        await seek(seconds);
        const label = await host.locator("output").textContent();
        assert.ok(label.includes("仿真 " + target.sim_s + " s"), label);
        await v.evaluate(async (el) => {
          await el.play();
        });
        await p.waitForFunction(() => document.querySelector("video").played.length > 0);
        await seek(seconds);
        await p.selectOption("#story", key === "A" ? "custom" : "story");
        await p.fill("#duration", "49");
        await p.selectOption("#movieSpp", "64");
        await p.click("#refreshMovies");
        await host.locator("[data-cut]").click();
        await p.waitForFunction(
          () =>
            document.querySelector("video")?.currentSrc.endsWith("show.mp4") &&
            document.querySelector("video").readyState >= 2 &&
            !document.querySelector("video").seeking,
        );
        assert.ok(Math.abs((await v.evaluate((el) => el.currentTime)) - seconds) < 0.012);
        await host.locator("[data-cut]").click();
        await p.waitForFunction(
          () =>
            document.querySelector("video")?.currentSrc.endsWith("engineering.mp4") &&
            document.querySelector("video").readyState >= 2 &&
            !document.querySelector("video").seeking,
        );
        assert.equal(await p.inputValue("#duration"), "49");
        assert.equal(await p.inputValue("#movieSpp"), "64");
        await seek(seconds);
        await p.locator("#content").evaluate((el) => {
          el.scrollTop = 0;
        });
        await p.mouse.move(1, 1);
        const got = await host.evaluate((el) => {
          const v = el.querySelector("video");
          return {
            src: v.currentSrc,
            frame_link: el.querySelector("[data-frame-link]").href,
            playable: v.canPlayType('video/mp4; codecs="avc1.4D401E"'),
            failure: v.error?.message || "",
            duration: v.duration,
            w: v.videoWidth,
            h: v.videoHeight,
            second: v.currentTime,
            ready: v.readyState,
            hrefs: [...el.querySelectorAll("a[download]")].map((a) => a.href),
            label: el.querySelector("output").textContent,
            chapters: el.querySelectorAll(".filmChapters button").length,
            film: el.dataset.clip,
            code: S.id,
            signature: S.sig,
            budget: document.getElementById("filmBudget").innerText,
          };
        });
        assert.equal(got.src, prefix + "engineering.mp4");
        assert.deepEqual(
          got.hrefs,
          ["engineering.mp4", "show.mp4", "editable.blend", "frames.csv"].map((k) => prefix + k),
        );
        assert.equal(got.duration, expected.duration);
        assert.equal(got.w, expected.width);
        assert.equal(got.h, (expected.width * 9) / 16);
        assert.equal(got.signature, expected.sha);
        assert.equal(got.chapters, new Set(rows.map((r) => r.shot)).size);
        assert.equal(got.failure, "");
        await p.screenshot({ path: path.join(dest, "film-ui-" + key + ".png") });
        if (key === "M") {
          await p.setViewportSize({ width: 390, height: 844 });
          await p.waitForTimeout(250);
          const size = await p.locator("#content").evaluate((e) => [e.scrollWidth, e.clientWidth]);
          assert.ok(size[0] <= size[1] + 2, String(size));
          await p.screenshot({ path: path.join(dest, "film-ui-mobile.png") });
          await p.setViewportSize({ width: 1600, height: 980 });
        }
        await host.locator("[data-jump]").click();
        const result = await p.evaluate(() => ({
          run: S.id,
          time: current().t,
          action: current().action,
          count: S.f.c.count,
          plan: S.f.c.plan,
          dual: S.dual,
          sync: $("sync").value,
          branch: S.branch,
          eye: S.base.eye,
          ref: S.dual
            ? at(S.s.branches[$("sync").value === "timing" ? "fixed" : "hold"], S.sec).action
            : null,
        }));
        assert.equal(result.run, run);
        assert.equal(result.time, target.sim_s);
        assert.equal(result.plan, target.plan);
        assert.equal(result.action, target.action);
        assert.equal(result.count, target.online);
        assert.equal(result.branch, target.branch);
        assert.equal(result.dual, !!target.reference);
        assert.ok(Math.hypot(...result.eye.map((v, i) => v - target.eye[i])) < 1e-6);
        if (target.reference) assert.equal(result.ref, rows[target.reference - 1].action);
        await p.screenshot({ path: path.join(dest, "from-film-" + key + ".png") });
        if (key === "M" || key === "T") {
          await p.click("#moreDemo");
          const other = key === "M" ? "T" : "M";
          await p.click('[data-focus="' + other + '"]');
          await p.waitForFunction(
            (id) => S.id === id && S.dual && $("sync").value === "timing" && $("cover").hidden,
            names[other],
          );
        }
        assert.deepEqual(errors, []);
        console.log(key, got.label, result.dual, got.ready);
        fs.writeFileSync(
          path.join(dest, "film-ui-" + key + ".json"),
          JSON.stringify({ ...got, jump: result, errors }, null, 2),
        );
      } catch (err) {
        console.error(
          key,
          errors,
          await p
            .locator("#content")
            .innerText()
            .catch(() => null),
        );
        await p.screenshot({ path: path.join(dest, "film-ui-failed.png") }).catch(() => {});
        throw err;
      } finally {
        await p.close();
      }
    }
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
