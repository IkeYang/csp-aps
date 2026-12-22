"use strict";
const $ = (id) => document.getElementById(id),
  video = $("film");
const variants = [
  ["泵响应", 0, 1, "#85ccfa", "#ffc478", "两组保持同一镜单。泵响应影响 A 路流量，进而改变 E1 的模拟限值。"],
  [
    "提前干预",
    1,
    2,
    "#ffc478",
    "#62e7d1",
    "同为慢泵工况。第 75 秒请求撤出，83 秒生效，158 秒恢复。逐秒读数显示生效后的状态。",
  ],
  [
    "模拟预撤",
    3,
    2,
    "#85ccfa",
    "#62e7d1",
    "同为慢泵工况。模拟预撤 758 面，APS 撤出 125 面。两种方案均在第 158 秒恢复。",
  ],
  [
    "多档复核",
    4,
    5,
    "#ffc478",
    "#62e7d1",
    "G 组撤出 250 面，98 秒生效，143 秒恢复。此处显示名义 2,000 kg/屏曲线，五档峰值见下方。",
  ],
];
const cols = [
  ["在投镜数", "面", 0],
  ["吸收功率", "MW", 2],
  ["A 路流量", "kg/s", 2],
  ["同格 FD", "kW/m²", 2],
  ["同格 AFD", "kW/m²", 2],
  ["同格复核余量", "kW/m²", 2],
  ["全场最小余量", "kW/m²", 2],
  ["W8 出口", "°C", 2],
  ["E8 出口", "°C", 2],
];
const fmtTime = (s) =>
  String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(Math.floor(s % 60)).padStart(2, "0");
const print = (v, d, sign = false) =>
  (sign && v > 0 ? "+" : "") +
  v.toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }).replace("-", "−");
const pairData = D.tracks;
const point = (track, t) => {
  const arr = pairData[track];
  let a = 0,
    b = arr.length;
  while (a < b) {
    const k = (a + b) >> 1;
    if (arr[k][0] <= t) a = k + 1;
    else b = k;
  }
  return arr[Math.max(0, a - 1)];
};
let pair = 0,
  sec = 0,
  ix = -1,
  locked = true,
  frame = -1,
  metric = 6,
  zoom = false;
const bounds = () => (zoom ? [110, 130] : [0, 360]);
const clock = (t) => Math.min(2399, Math.max(0, Math.floor(t * 24 + 0.00001)));
const chapter = (t) => D.chapters.reduce((n, q, j) => (t + 0.00001 >= q[0] ? j : n), 0);
const strategy = (t) => (t < 32 ? 0 : t < D.freeze ? 1 : t < D.freeze + 4 ? 0 : t < 75 ? 1 : t < 85 ? 2 : 3);
const fromFilm = (t) => D.clock[clock(t)] ?? 112;
const colsNow = [1, 2, 3, 4, 5, 7, 8, 9];
function refresh() {
  let [, a, b, one, two, tip] = variants[pair];
  if (sec < 110 || sec > 130) zoom = false;
  const [min, max] = bounds();
  $("seek").min = min;
  $("seek").max = max;
  $("zoom").setAttribute("aria-pressed", String(zoom));
  $("zoom").textContent = zoom ? "查看全程" : "放大云散段";
  $("chartRange").textContent = zoom ? "110 至 130 秒" : "六分钟事件";
  $("inventory").hidden = pair !== 3;
  const events = [
    [
      [75, "预报"],
      [104, "云散初"],
      [112, "云散后"],
      [163, "B 温峰"],
    ],
    [
      [75, "请求"],
      [83, "生效"],
      [112, "云散后"],
      [163, "温峰"],
    ],
    [
      [8, "预撤"],
      [83, "撤镜"],
      [112, "云散后"],
      [158, "恢复"],
    ],
    [
      [90, "请求"],
      [98, "生效"],
      [112, "云散后"],
      [143, "恢复"],
    ],
  ][pair];
  document.querySelectorAll("[data-sec]").forEach((button, i) => {
    const [t, title] = events[i];
    if (+button.dataset.sec !== t || button.dataset.mark !== title) {
      button.dataset.sec = t;
      button.dataset.mark = title;
      button.textContent = t + " s " + title;
    }
  });
  document.documentElement.style.setProperty("--one", one);
  document.documentElement.style.setProperty("--two", two);
  [...$("modes").children].forEach((x, k) => x.setAttribute("aria-pressed", String(k === pair)));
  document
    .querySelectorAll("[data-sec]")
    .forEach((x) => x.setAttribute("aria-pressed", String(+x.dataset.sec === sec)));
  let data = [point(a, sec), point(b, sec)];
  $("point").innerHTML = data
    .map(
      (v, j) =>
        '<div class="readout ' +
        (j ? "right" : "left") +
        '"><div>' +
        D.names[j ? b : a] +
        '</div><strong class="' +
        (v[6] < 0 ? "bad" : "") +
        '">' +
        print(v[6], 2, true) +
        "</strong><small>kW/m²</small></div>",
    )
    .join("");
  $("detail").innerHTML = colsNow
    .map((k) => {
      let [name, unit, d] = cols[k - 1];
      const val = (row) =>
        '<span class="' +
        ((k === 7 && row[k] < 0) || (k >= 8 && row[k] > 565) ? "bad" : "") +
        '">' +
        print(row[k], d, k === 7) +
        "</span>";
      return (
        '<div class="line">' +
        val(data[0]) +
        "<label>" +
        name +
        "<small>" +
        unit +
        "</small></label>" +
        val(data[1]) +
        "</div>"
      );
    })
    .join("");
  const sum = D.clock[frame] === null;
  $("mode").textContent = !locked ? "手动读数" : sum ? "关键时刻" : "随片同步";
  $("hint").textContent = (sum && locked ? "本章为汇总，读数定位至 " + sec + " 秒。" : "") + tip;
  $("at").textContent = print(sec, Number.isInteger(sec) ? 0 : 2) + " s";
  $("follow").disabled = locked;
  $("seek").step = pair === 3 ? "0.25" : "1";
  $("seek").value = sec;
  $("seek").setAttribute("aria-valuetext", sec + " 秒");
  $("legend").innerHTML =
    '<span class="left">' + D.names[a] + '</span><span class="right">' + D.names[b] + "</span>";
  draw();
}
function update(force = false) {
  const t = video.currentTime || 0,
    k = chapter(t),
    f = clock(t),
    past = D.clock[frame] === null;
  if (!force && frame === f) return;
  frame = f;
  $("progress").value = t >= 100 ? 2400 : frame;
  $("progress").setAttribute("aria-valuetext", fmtTime(t) + " / 01:40");
  document.documentElement.style.setProperty("--progress", t + "%");
  if (k !== ix || force) {
    ix = k;
    $("chapterTitle").textContent = D.chapters[k][1];
    $("caption").textContent = D.chapters[k][2];
    $("chapterNo").textContent = String(k + 1).padStart(2, "0") + " / " + D.chapters.length;
    $("prev").disabled = k === 0;
    $("next").disabled = k === D.chapters.length - 1;
    [...$("chapters").children].forEach((el, j) =>
      el.setAttribute("aria-current", j === ix ? "true" : "false"),
    );
  }
  $("videoTime").textContent = fmtTime(t) + " / 01:40";
  if (locked) {
    const n = strategy(t),
      s = fromFilm(t);
    if (force || pair !== n || sec !== s || past !== (D.clock[f] === null)) {
      pair = n;
      sec = s;
      refresh();
    }
  }
}
function pick(n, t) {
  video.pause();
  locked = false;
  pair = n;
  sec = Math.max(0, Math.min(360, n === 3 ? Math.round(t * 4) / 4 : Math.round(t)));
  refresh();
}
function locate(n) {
  if (n < 0 || n >= D.chapters.length) return;
  locked = true;
  if (video.readyState) {
    video.currentTime = D.chapters[n][0];
    update(true);
  } else {
    video.addEventListener("loadedmetadata", () => locate(n), { once: true });
    video.load();
  }

  $("start").hidden = true;
}
function draw() {
  const c = $("chart"),
    w = c.clientWidth,
    h = c.clientHeight,
    scale = Math.min(2, window.devicePixelRatio || 1);
  if (w < 50 || h < 50) return;
  const g = c.getContext("2d"),
    nw = Math.round(w * scale),
    nh = Math.round(h * scale);
  if (c.width !== nw || c.height !== nh) {
    c.width = nw;
    c.height = nh;
  }
  g.setTransform(scale, 0, 0, scale, 0, 0);
  g.clearRect(0, 0, w, h);
  const [lo, hi] = bounds();
  const [, a, b, one, two] = variants[pair],
    arr = [pairData[a], pairData[b]].map((rr) => rr.filter((z) => z[0] >= lo && z[0] <= hi));
  let low = Infinity,
    high = -Infinity;
  arr.forEach((s) =>
    s.forEach((row) => {
      low = Math.min(low, row[metric]);
      high = Math.max(high, row[metric]);
    }),
  );
  const limit = metric >= 8 ? 565 : metric === 7 || metric === 6 ? 0 : null;
  if (limit !== null) {
    low = Math.min(low, limit);
    high = Math.max(high, limit);
  }
  let step = Math.max(1, (high - low) / 4);
  const mag = 10 ** Math.floor(Math.log10(step));
  step = mag * [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((z) => z + 1e-9 >= step / mag);
  low = Math.floor(low / step) * step;
  high = Math.ceil(high / step) * step;
  if (low === high) {
    low -= step;
    high += step;
  }
  const left = 52,
    right = w - 24,
    top = 16,
    end = h - 32,
    px = (t) => left + ((right - left) * (t - lo)) / (hi - lo),
    py = (v) => top + ((end - top) * (high - v)) / (high - low);
  g.fillStyle = "#90adbf";
  g.font = "12px Arial,sans-serif";
  g.textBaseline = "middle";
  g.textAlign = "right";
  const line = (x, y, p, q, clr, stroke = 1) => {
    g.strokeStyle = clr;
    g.lineWidth = stroke;
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(p, q);
    g.stroke();
  };
  for (let y = low; y <= high + 1e-6; y += step) {
    line(left, py(y), right, py(y), "#203749");
    g.fillText(String(Math.round(y * 100) / 100), left - 10, py(y));
  }
  g.textAlign = "center";
  for (let s = lo; s <= hi; s += zoom ? 5 : w < 460 ? 90 : 60) g.fillText(s + " s", px(s), h - 10);
  if (limit !== null) {
    g.setLineDash([5, 5]);
    line(left, py(limit), right, py(limit), "#d27668", 1.3);
    g.setLineDash([]);
  }
  line(px(sec), top - 5, px(sec), end, "#e6f2fb78");
  // A solid stroke and a dashed overlay keep coincident lines visible.
  arr.forEach((s, k) => {
    g.strokeStyle = k ? two : one;
    g.lineWidth = k ? 2.3 : 2.8;
    g.setLineDash(k ? [7, 4] : []);
    g.beginPath();
    s.forEach((row, j) => {
      const x = px(row[0]),
        y = py(row[metric]);
      if (!j) g.moveTo(x, y);
      else g.lineTo(x, y);
    });
    g.stroke();
    g.setLineDash([]);
    g.beginPath();
    g.arc(px(sec), py(point(k ? b : a, sec)[metric]), k ? 3.6 : 6.2, 0, 2 * Math.PI);
    g.fillStyle = k ? two : one;
    g.fill();
  });
}
$("ids").textContent = Object.entries(D.ids)
  .map(([k, v]) => k + "   " + v[0] + "   /   " + v[1] + "\nSHA-256  " + D.sigs[k])
  .join("\n\n");
$("modes").innerHTML = variants.map((v) => "<button>" + v[0] + "</button>").join("");
[...$("modes").children].forEach((b, k) => (b.onclick = () => pick(k, sec)));
$("chapters").innerHTML = D.chapters
  .map((v) => '<button class="chbtn"><small>' + fmtTime(v[0]) + "</small>" + v[1] + "</button>")
  .join("");
[...$("chapters").children].forEach((b, k) => (b.onclick = () => locate(k)));
$("metric").innerHTML = cols
  .map(([label, unit], k) => '<option value="' + (k + 1) + '">' + label + " · " + unit + "</option>")
  .join("");
$("metric").value = metric;
$("metric").onchange = () => {
  metric = +$("metric").value;
  draw();
};
$("invdata").innerHTML = D.inventory
  .map(
    ([kg, x, y]) =>
      "<tr><td>" +
      print(kg, 0) +
      ' kg</td><td class="' +
      (x > 565 ? "bad" : "") +
      '">' +
      print(x, 3) +
      " °C</td><td>" +
      print(y, 3) +
      " °C</td></tr>",
  )
  .join("");
$("zoom").onclick = () => {
  zoom = !zoom;
  pick(pair, zoom && (sec < 110 || sec > 130) ? 112 : sec);
};
$("follow").onclick = () => {
  locked = true;
  zoom = false;
  update(true);
};
$("prev").onclick = () => locate(ix - 1);
$("next").onclick = () => locate(ix + 1);
$("start").onclick = () =>
  video.play().catch(() => {
    $("start").hidden = true;
  });
document.querySelectorAll("[data-sec]").forEach((b) => (b.onclick = () => pick(pair, +b.dataset.sec)));
$("seek").oninput = (e) => pick(pair, +e.target.value);
let dragging = false;
function atX(e) {
  const r = $("chart").getBoundingClientRect(),
    [lo, hi] = bounds();
  pick(pair, lo + (hi - lo) * Math.max(0, Math.min(1, (e.clientX - r.left - 52) / (r.width - 76))));
}
$("seek").addEventListener("pointerdown", (e) => {
  e.preventDefault();
  dragging = true;
  e.currentTarget.focus({ preventScroll: true });
  e.currentTarget.setPointerCapture(e.pointerId);
  atX(e);
});
$("seek").addEventListener("pointermove", (e) => {
  if (dragging) atX(e);
});
for (const n of ["pointercancel", "pointerup", "lostpointercapture"])
  $("seek").addEventListener(n, () => (dragging = false));
function transport() {
  const paused = video.paused;
  $("toggle")
    .querySelector("path")
    .setAttribute("d", paused ? "M5 3v18l16-9z" : "M5 4H10V20H5Z M14 4H19V20H14Z");
  const action = paused ? "播放影片" : "暂停影片";
  $("toggle").title = action;
  $("toggle").setAttribute("aria-label", action);
}
$("toggle").onclick = video.onclick = () => {
  if (video.paused)
    video.play().catch(() => {
      $("mediaError").hidden = false;
    });
  else video.pause();
};
$("progress").oninput = (e) => {
  video.currentTime = +e.target.value / 24;
  locked = true;
  zoom = false;
  update(true);
};
$("mute").onclick = () => {
  video.muted = !video.muted;
  $("mute").setAttribute("aria-pressed", String(video.muted));
  $("mute").title = video.muted ? "取消静音" : "静音";
  $("mute").setAttribute("aria-label", $("mute").title);
  $("wave").setAttribute("d", video.muted ? "M15 9L22 16 M15 16L22 9" : "M15 9Q18 12 15 15 M18 5Q25 12 18 19");
};
if (!document.fullscreenEnabled && !video.webkitEnterFullscreen) $("expand").hidden = true;
$("expand").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (document.fullscreenEnabled) await $("theater").requestFullscreen();
  else video.webkitEnterFullscreen?.();
};
document.addEventListener("fullscreenchange", () => {
  const title = document.fullscreenElement ? "退出全屏" : "全屏";
  $("expand").title = title;
  $("expand").setAttribute("aria-label", title);
});
let rid = 0;
function loop() {
  update();
  if (!video.paused) rid = requestAnimationFrame(loop);
}
video.onplay = () => {
  transport();
  locked = true;
  zoom = false;

  $("start").hidden = true;
  update(true);
  cancelAnimationFrame(rid);
  loop();
};
video.onpause = () => {
  transport();
  cancelAnimationFrame(rid);
  update();
};
video.onseeking = () => {
  locked = true;
  zoom = false;

  $("start").hidden = true;
  update(true);
};
video.onseeked = () => update(true);
video.ontimeupdate = () => update();
video.onended = () => {
  transport();
  $("start").hidden = false;
  update(true);
};
video.onerror = () => {
  $("start").hidden = true;
  $("mediaError").hidden = false;
  for (const el of document.querySelectorAll(".transport button,#progress,.chbtn,#prev,#next,#follow"))
    el.disabled = true;
};
video.src = D.filenames.video;
new ResizeObserver(() => draw()).observe($("chart"));
update(true);
