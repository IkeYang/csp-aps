/* Render the self-contained report without any network requests.
 * Usage: node scripts/render_hami_v4_report.cjs [report directory] [--draft]
 */
const { chromium } = require("playwright");
const fs = require("node:fs/promises");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

async function render() {
  const folder = path.resolve(process.argv[2] || "results/hami_v4/delivery");
  const input = path.join(folder, "report.html");
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    headless: true,
    args: ["--disable-dev-shm-usage"],
  });
  try {
    const ctx = await browser.newContext({
      viewport: { width: 1440, height: 810 },
      locale: "zh-CN",
      offline: true,
    });
    const page = await ctx.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (e) => {
      if (/^https?:/i.test(e.url())) errors.push(e.url());
    });
    await page.emulateMedia({ media: "print" });
    await page.goto(pathToFileURL(input).href);
    const results = await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map((i) => i.decode()));
      const boxes = [...document.querySelectorAll("article")].map((el) => {
        const rect = el.getBoundingClientRect();
        const top = rect.y;
        const $ = (sel) => el.querySelector(sel).getBoundingClientRect();
        const bad = [...el.querySelectorAll("main *:not(svg *)")]
          .filter(
            (e) =>
              e.nodeType === 1 && e.clientWidth && e.scrollWidth > e.clientWidth + 2 && e.tagName !== "IMG",
          )
          .map((e) => e.tagName + "." + e.className + " +" + (e.scrollWidth - e.clientWidth));
        const source = $(".source");
        const mb = Math.max(
          $("main").bottom,
          ...[...el.querySelectorAll("main img")].map((e) => e.getBoundingClientRect().bottom),
        );
        const s = el.querySelector(".source");
        return {
          id: el.id,
          title: el.querySelector("h2,h1").textContent,
          bottom: Math.round(mb - top),
          gap: Math.round((s.textContent ? source.top : $("footer").top) - mb),
          source: source.height,
          over: el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1,
          bad,
        };
      });
      return {
        boxes,
        images: document.images.length,
        notice: [...document.querySelectorAll("footer")].every((e) =>
          e.textContent.includes("未经哈密厂方核准"),
        ),
        placeholder: document.body.innerText.includes("草稿不用于验收"),
      };
    });
    results.errors = errors;
    const problems = results.boxes.filter((r) => r.gap < 7 || r.bad.length || r.over || r.source > 25);
    console.log(
      JSON.stringify({
        pages: results.boxes.length,
        gaps: results.boxes.map((r) => r.gap),
        images: results.images,
        problems,
        errors,
      }),
    );
    if (
      !process.argv.includes("--draft") &&
      (problems.length || results.placeholder || !results.notice || errors.length || !results.boxes.length)
    )
      throw Error("版式或数据验收未通过");
    const filename = "Hami-APS-V4.pdf";
    await page.pdf({
      path: path.join(folder, filename),
      preferCSSPageSize: true,
      printBackground: true,
      tagged: true,
      outline: true,
    });
    const dest = process.argv.includes("--draft") ? folder : path.join(folder, "../validation");
    await fs.mkdir(dest, { recursive: true });
    await fs.writeFile(path.join(dest, "report-layout.json"), JSON.stringify(results, null, 2));
  } finally {
    await browser.close();
  }
}
render().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
