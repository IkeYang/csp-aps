/* Optical replay of a sampled E1 slew, paired with the same commands switched on arrival. */
const Slew = (() => {
  function supported(s) {
    const c = s.branches.aps.commands;
    return (
      !offline &&
      s.origin === "V4" &&
      !s.pacing &&
      !s.motion &&
      !s.cfg.boost &&
      s.cfg.dispatch === "E1" &&
      !s.cfg.early &&
      c.length === 2 &&
      c[0].before === 0 &&
      c[1].action === 0 &&
      c[0].action !== 0 &&
      c[0].action === c[1].before &&
      c[0].ack <= c[1].request &&
      c[0].effective < c[1].start &&
      c[0].effective - c[0].start === c[1].effective - c[1].start &&
      c.every(
        (r) =>
          r.aimed > 0 &&
          r.aimed <= 64 &&
          !r.added &&
          !r.removed &&
          [s.start, r.request, r.solve_end, r.verify_end, r.delivered, r.start, r.effective, r.ack].every(
            (t, i, all) => Number.isFinite(t) && (!i || t >= all[i - 1]),
          ) &&
          Number.isInteger(r.start * 32) &&
          Number.isInteger(r.effective * 32) &&
          r.effective - r.start >= 0.5 &&
          r.effective - r.start <= 8 &&
          r.ack <= s.end,
      )
    );
  }
  function index(s) {
    return s.motion.indices.includes(S.mirror) ? S.mirror : s.motion.indices[0];
  }
  // Use the same physical cell in both views. Each trajectory still has its
  // own thermal history, so its AFD must use its own factor at the given time.
  const targets = new WeakMap();
  function witnessCell(s) {
    if (!targets.has(s)) {
      const b = s.branches.aps;
      const p = at(b, b.summary.tight_s);
      const aim = p.tight && p.spot_l != null ? physicalSpot(s, p.tight, p, p.spot_l) : null;
      targets.set(s, aim);
    }
    return targets.get(s);
  }
  function sample(f, contributions = false) {
    const aim = witnessCell(f.s);
    if (!aim) return null;
    const [q, line] = pointValue(f.s, f.r, aim);
    let moved = null;
    if (contributions) {
      const group = new Set(f.s.motion.indices);
      moved = T.contributions(f, aim).reduce((n, v) => n + (group.has(v.i) ? v.q : 0), 0);
    }
    return { q, line, moved, left: line == null ? null : line - q };
  }
  function badge(f, name) {
    const i = index(f.s),
      q = f.r,
      cell = sample(f);
    return (
      "<b>" +
      esc(name) +
      "　" +
      q.t +
      " s</b><span>" +
      esc(f.s.kks[i]) +
      " · " +
      fmt(f.c.pose[2 * i + 1], 3) +
      " m</span>" +
      "<span>全场余量 " +
      pill(signed(q.left, 3), q.left == null ? "sub" : q.left < 0 ? "bad" : q.left < 1 ? "warn" : "good") +
      " kW/m²</span>" +
      (cell ? "<span>同格余量 " + signed(cell.left, 3) + " kW/m²</span>" : "") +
      "<span>W8 " +
      fmt(q.temp[0][7], 2) +
      " °C　E8 " +
      fmt(q.temp[1][7], 2) +
      " °C</span>"
    );
  }
  function pointer(f, projection, id) {
    const el = $(id),
      i = index(f.s),
      p = T.mirror(f, i).aim,
      r = f.s.receiver.radius;
    const [x, y, z] = projection.project(p);
    if (
      z < 0.1 ||
      projection.eye[0] * p[0] + projection.eye[1] * p[1] < r * r ||
      x < 12 ||
      x > el.clientWidth - 12 ||
      y < 15 ||
      y > el.clientHeight - 20
    ) {
      el.innerHTML = "";
      return;
    }
    el.innerHTML =
      '<div class="targetMark" style="left:' +
      x +
      "px;top:" +
      y +
      'px"><i></i><span>' +
      fmt(p[2], 2) +
      " m</span></div>";
  }
  function open(t = null, i = null) {
    const s = S.s;
    if (!s.motion) return;
    pause();
    dismiss();
    S.mirror = s.motion.indices.includes(i) ? i : null;
    S.spot = null;
    S.panel = 0;
    S.fine = null;
    S.cache = null;
    $("metric").value = "margin";
    $("sync").value = "timing";
    $("speed").value = "0.5×";
    S.rays = true;
    $("rays").classList.add("selected");
    viewBoth(true);
    go(t ?? s.branches.aps.summary.tight_s);
    camTo("5", true);
  }
  async function launch(fresh = false) {
    const id = S.id,
      sha = S.sig;
    if (!fresh) {
      const record = (await api("history")).rows.find((x) => x.motion_source === id && x.motion_sha === sha);
      if (id !== S.id || sha !== S.sig) throw Error("已切换工况");
      if (record) {
        dismiss();
        await load(record.id);
        if (S.s.motion?.source_sha !== sha || S.s.motion?.source !== id)
          throw Error("改瞄轨迹和主试验不匹配");
        open();
        return;
      }
    }
    return job("slew", { id, sha });
  }
  function detail() {
    const s = S.s,
      m = s.motion,
      t = S.f.r.t,
      k = index(s),
      a = s.branches.aps,
      b = s.branches.fixed,
      first = a.commands[0],
      back = a.commands[1];
    const original = s.controls[0].pose,
      target = s.controls[first.action].pose;
    const high = at(a, t),
      pose = s.controls[high.action].pose,
      now = T.frame(s, high);
    const aim = witnessCell(s);
    const twins = [T.frame(s, at(b, t)), now].map((f, j) => {
      const cell = sample(f, true);
      return (
        cell && [
          j ? "平滑改瞄" : "到位切换",
          fmt(cell.q, 3),
          fmt(cell.line, 3),
          signed(cell.left, 3),
          fmt(cell.moved, 4),
          signed(f.r.left, 3),
        ]
      );
    });
    const rows = m.indices.map((i) => {
      const n = T.mirror(now, i).normal;
      return [
        '<button class="link" data-slew="' + i + '">' + esc(s.kks[i]) + "</button>",
        fmt(original[2 * i + 1], 4),
        fmt(target[2 * i + 1], 4),
        fmt(pose[2 * i + 1], 4),
        fmt(pose[2 * i], 4) + "°",
        n.map((x) => fmt(x, 5)).join("　"),
      ];
    });
    modal(
      "E1 改瞄轨迹 · 同一镜组",
      info([
        ["始终在投 · 面", int(m.indices.length)],
        ["单程 · 秒", fmt(m.duration, 2)],
        ["最大转角 · °", fmt(m.angle_max_deg, 4)],
        ["峰值角速度 · °/s", fmt(m.speed_max_deg_s, 4)],
        ["峰值角加速度 · °/s²", fmt(m.accel_max_deg_s2, 4)],
      ]) +
        (aim
          ? "<h3>同格对照　/　" +
            t +
            " s　·　" +
            esc(aim.panel) +
            "　" +
            fmt(aim.z, 3) +
            " m　" +
            fmt(aim.az, 3) +
            "°　·　" +
            esc(aim.grid) +
            '</h3><div id="slewCell">' +
            table(
              ["kW/m²", "入射 FD", "复核线", "同格余量", m.indices.length + " 面贡献", "全场最小余量"],
              twins,
            ) +
            "</div><p>固定平滑改瞄分支全程余量最低的网格。两侧独立计算盐温和限值。全场最低点可能位于其他管屏。</p>"
          : "") +
        '<h3>回瞄过程　/　全场最小复核余量</h3><div class="bar"><span class="warn">橙色虚线　到位切换</span><span class="good">绿色　平滑改瞄</span><span>kW/m²</span></div><canvas class="chartDetail" id="slewChart" title="点击曲线，跳到对应时刻"></canvas>' +
        "<p>按原指令保持在投。模拟镜面法向沿最短弧运动，起止速度和加速度均为零。反射线与吸热器圆柱的首个交点用于重算光斑。名义库存 " +
        int(s.cfg.inventory) +
        " kg/屏，泵目标每 " +
        m.fixed_period +
        " s 刷新。运动段每 " +
        m.display_dt +
        " s 显示，独立检查细至 " +
        m.fine_dt +
        " s。</p>" +
        table(
          ["同一时窗", "请求 s", "起转 s", "到位 s", "回执 s"],
          [first, back].map((c, j) => [j ? "回瞄" : "改瞄", c.request, c.start, c.effective, fmt(c.ack, 2)]),
        ) +
        "<h3>逐镜中心命中　/　" +
        t +
        " s</h3><p>点击镜号在双窗口定位。所列高度以本地塔基代理零点为基准，法向顺序为东、北、上。</p>" +
        table(["KKS", "基准 m", "改瞄 m", "当前 m", "方位角", "单位法向"], rows) +
        '<p class="warn">假设轨迹仅供离散复核。驱动轴限速、同步误差、停镜扫掠及单管应力待核。这里列出的角速度为模拟需求，未与设备上限作比对。</p><p class="sub">原始运行　' +
        esc(m.source) +
        "<br>" +
        esc(m.source_sha) +
        "</p>",
      button("slewFirst", "看上移") +
        button("slewBack", "看回瞄") +
        button("slewWorst", "定位最低余量", "primary") +
        button("slewCompare", "四策略复核"),
      s.id + "　/　" + s.scenario.code,
      "wide",
    );
    const lo = back.start - 1,
      hi = back.effective + 1;
    const series = [b, a].map((x, j) => [
      x.frames.filter((r) => r.t >= lo && r.t <= hi).map((r) => [r.t, r.left]),
      j ? "#63e1d3" : "#ffb869",
      !j,
    ]);
    const values = series.flatMap((q) => q[0].map((r) => r[1])).filter(Number.isFinite);
    const redraw = () =>
      chart(
        $("slewChart"),
        series,
        Math.min(0, ...values) - 0.2,
        Math.max(1, ...values) + 0.5,
        t >= lo && t <= hi ? t : null,
        lo,
        hi,
        "kW/m²",
        [[0, "#ff746d"]],
      );
    redraw();
    const plot = $("slewChart");
    const observer = new ResizeObserver(() => {
      if (!plot.isConnected) observer.disconnect();
      else redraw();
    });
    observer.observe(plot);
    on("slewChart", (e) => {
      const fraction = T.clamp((e.offsetX - 61) / Math.max(1, plot.clientWidth - 83));
      open(lo + fraction * (hi - lo), k);
    });
    on("slewFirst", () => open(first.start, k));
    on("slewBack", () => open(back.start, k));
    on("slewWorst", () => open(null, k));
    on("slewCompare", compare);
    all("[data-slew]").forEach((el) => (el.onclick = () => open(t, +el.dataset.slew)));
  }
  return { supported, open, launch, badge, pointer, detail, sample };
})();
