/* Same preselected mirrors and batch order. Every value here belongs to the paired study. */
const Paced = (() => {
  function toggle(v) {
    const p = v.paced,
      first = S.s.branches.aps.commands;
    if (
      (offline && !p) ||
      v.params.miss_ack ||
      v.params.refuse ||
      !v.branches.aps.execution_ok ||
      S.s.cfg.boost ||
      S.s.cfg.dispatch !== "E1" ||
      first.length !== 2 ||
      first[1].action !== 0
    )
      return "";
    const a = p?.outcome;
    return `<div class="paceBanner"><div><b>重选发令时机</b>
      <span>${
        a
          ? "同一镜组 · " +
            fmt(v.branches.aps.peak, 3) +
            " → " +
            fmt(a.peak, 3) +
            " °C　" +
            pill(a.passed ? "通过" : "未通过", a.passed ? "good" : "bad")
          : "固定每批镜号，按实际吞吐量重新选择调整与恢复的时刻"
      }</span></div>
      ${button("exPace", a ? "对照两条时钟" : "重算时机", "secondary")}</div>`;
  }
  const keys = { w8: "A 路 / W8", e8: "B 路 / E8", online: "在投镜数", gap: "全场最小余量", mw: "吸收功率" };
  const unit = { w8: "°C", e8: "°C", online: "面", gap: "kW/m²", mw: "MW" };
  const number = (k, x) => (k === "online" ? int(x) : k === "gap" ? signed(x, 3) : fmt(x, 3));
  function chart(r) {
    const g = r.graph,
      a = g.before,
      b = g.after,
      T = a.t.at(-1),
      q = r.original;
    const W = 938,
      H = 236,
      x0 = 86,
      x1 = 903,
      y0 = 20,
      y1 = 199;
    const data = (k) => [...a[k], ...b[k]].filter((x) => x != null);
    const metric = (k) => k === "w8" || k === "e8";
    const primary = Math.max(...a.w8, ...b.w8) >= Math.max(...a.e8, ...b.e8) ? "w8" : "e8";
    const highest = a[primary].indexOf(Math.max(...a[primary]));
    let key = primary,
      t = highest,
      zoom = true;
    const sketch = () => {
      const lo = zoom ? Math.max(0, Math.min(...r.requests, ...q, highest) - 15) : 0;
      const hi = zoom
        ? Math.min(T, Math.max(...r.packets.map((x) => x.due), ...q, highest, r.outcome.effective_last) + 40)
        : T;
      const x = (i) => x0 + ((x1 - x0) * (i - lo)) / (hi - lo);
      const line = metric(key) ? 565 : key === "gap" ? 0 : null;
      const values = data(key);
      if (!values.length) values.push(0);
      const vmax = Math.max(...values, ...(line == null ? [] : [line]));
      const vmin = Math.min(...values, ...(line == null ? [] : [line]));
      const span = Math.max(vmax - vmin, 1);
      // Detail view shows the upper envelope of outlet temperatures. Label the clipped lower bound.
      const lower = zoom && metric(key) ? vmax - Math.min(10, span * 1.03) : vmin - span * 0.07;
      const upper = vmax + (vmax - lower) * 0.11;
      const y = (v) => y1 - ((y1 - y0) * (v - lower)) / (upper - lower);
      const dash = "stroke-dasharray='4 4'";
      const grid = [];
      for (let i = 0; i < 5; i++) {
        const value = lower + ((upper - lower) * i) / 4;
        grid.push(`<path d="M${x0} ${y(value)}H${x1}" stroke="#223949"/>
            <text x="74" y="${y(value) + 4}" text-anchor="end">${key === "online" ? int(value) : fmt(value, upper - lower > 30 ? 1 : 2)}</text>`);
      }
      for (let i = 0; i <= 6; i++) {
        const time = Math.round(lo + ((hi - lo) * i) / 6);
        grid.push(`<path d="M${x(time)} 20V199" stroke="#2a4051" ${dash}/>
               <text x="${x(time)}" y="222" text-anchor="middle">${time} s</text>`);
      }
      const changes = r.requests
        .map((time, i) => {
          const packets = r.packets.filter((b) => b.command === i + 1);
          if (!packets.length) return "";
          const x1 = x(packets[0].due),
            x2 = x(packets.at(-1).due);
          return `<path d="M${x1} 20H${x2}V199H${x1}Z" fill="#4dd8c414"/>
              <path d="M${x1} 20H${x2}" stroke="#69e1cf" stroke-width="2.4"/>`;
        })
        .join("");
      const paths = [a, b]
        .map((src, j) => {
          let start = true,
            d = "";
          for (let i = lo; i <= hi; i++) {
            const v = src[key][i];
            if (v == null) {
              start = true;
              continue;
            }
            let u = +x(i).toFixed(2),
              h = +y(v).toFixed(2);
            d += start ? "M" + u + " " + h : key === "online" ? "H" + u + "V" + h : "L" + u + " " + h;
            start = false;
          }
          return `<path d="${d}" clip-path="url(#paceClip)" fill="none" stroke="${j ? "#63e1d3" : "#ffbd70"}" stroke-width="${j ? 2.45 : 2.1}" ${j ? "" : 'stroke-dasharray="6 3"'}/>`;
        })
        .join("");
      const threshold =
        line != null && line >= lower && line <= upper
          ? `<path d="M86 ${y(line)}H903" stroke="#ff716c" stroke-dasharray="6 5"/><text x="898" y="${y(line) - 6}" text-anchor="end" fill="#ff938d">${line} ${unit[key]}</text>`
          : "";
      html(
        "paceChart",
        `<svg role="img" aria-label="${keys[key]} 同工况原时机与重排时机对照" viewBox="0 0 ${W} ${H}"><defs><clipPath id="paceClip"><rect x="86" y="19" width="817" height="181"/></clipPath></defs>${grid.join("")}${changes}${threshold}${paths}<g id="paceHair"></g></svg>`,
      );
      const svg = $("paceChart").querySelector("svg"),
        slider = $("paceTime");
      slider.min = lo;
      slider.max = hi;
      const cursor = (now) => {
        t = Math.max(lo, Math.min(hi, Math.round(now)));
        slider.value = t;
        set("paceStamp", t + " s");
        set("paceOld", number(key, a[key][t]) + " " + unit[key]);
        set("paceNew", number(key, b[key][t]) + " " + unit[key]);
        html(
          "paceHair",
          `<path d="M${x(t)} 18V200" stroke="#d4e5fd" stroke-opacity=".63"/>` +
            [a, b]
              .map((src, j) => {
                const v = src[key][t];
                return v == null || v < lower
                  ? ""
                  : `<circle cx="${x(t)}" cy="${y(v)}" r="4" fill="${j ? "#63e1d3" : "#ffbd70"}" stroke="#0f1823" stroke-width="1.5"/>`;
              })
              .join(""),
        );
      };
      function pick(e) {
        const r = svg.getBoundingClientRect();
        cursor(lo + ((((e.clientX - r.left) / r.width) * W - x0) / (x1 - x0)) * (hi - lo));
      }
      svg.onpointermove = (e) => {
        if (e.pointerType === "mouse") pick(e);
      };
      svg.onpointerdown = pick;
      slider.oninput = () => cursor(+slider.value);
      cursor(t);
      set(
        "paceCaption",
        (zoom && metric(key) ? "温峰局部放大，下方低温段已裁去。" : "") +
          "阴影表示重排后各批生效区间。图中每秒取生效后的状态，判定使用表内原始和加密步长。",
      );
      set("paceScale", zoom ? "查看全事件" : "放大调整段");
      all("[data-pace-key]").forEach((el) => el.classList.toggle("selected", el.dataset.paceKey === key));
    };
    all("[data-pace-key]").forEach(
      (el) =>
        (el.onclick = () => {
          key = el.dataset.paceKey;
          sketch();
        }),
    );
    on("paceScale", () => {
      zoom = !zoom;
      sketch();
    });
    sketch();
  }

  function show(v, title, back) {
    const r = v.paced,
      a = r.outcome,
      b = v.branches.aps;
    const gain = r.gain_mwh == null ? "不计收益" : signed(r.gain_mwh, 5);
    const metric = info([
      ["预选镜组 · 面", int(r.mirrors)],
      ["分批原峰温 · °C", fmt(b.peak, 4)],
      ["重排峰温 · °C", fmt(a.peak, 4)],
      ["最小余量 · kW/m²", signed(a.worst_gap, 3)],
      ["比模拟保守 · MWh(th)", gain],
    ]);
    const graph = `<div class="paceGraph">
      <div class="bar paceTabs"><div class="tabs">${Object.entries(keys)
        .map(([k, name]) => `<button data-pace-key="${k}">${name}</button>`)
        .join("")}</div>
      ${button("paceScale", "查看全事件", "link")}</div>
      <div class="paceLegend"><span id="paceStamp"></span><span>原时机 <b id="paceOld"></b></span><span>重排后 <b id="paceNew"></b></span><em>${int(r.graph.kg)} kg/屏 · ${r.dt} s 步长</em></div>
      <div id="paceChart"></div><input id="paceTime" aria-label="重排对照时刻，秒" type="range" min="0" max="${S.s.end}" step="1">
      <p class="sub" id="paceCaption"></p></div>`;
    const summary = table(
      ["同一吞吐量", "调整请求", "首批生效", "调整完成", "恢复请求", "恢复完成", "吸热 MWh(th)", "必检样本"],
      [
        [b, r.original, "原时机"],
        [a, r.requests, "重排后"],
      ].map(([z, p, name]) => [
        name,
        labelTime(p[0]),
        labelTime(z.effective_start),
        labelTime(z.first_command_last),
        labelTime(p[1]),
        labelTime(p[1] != null ? z.effective_last : null),
        fmt(z.heat, 6),
        pill((z.passed ? "通过" : "未过") + " · " + z.samples, z.passed ? "good" : "bad"),
      ]),
    );
    const days = r.decisions;
    const tool =
      button("paceBack", "返回分批复核") +
      button("paceDecision", "决策表") +
      button("pacePlan", "候选表") +
      button("paceSamples", "加密样本") +
      button("paceCSV", "轨迹表") +
      (offline
        ? ""
        : `<a class="secondary" href="/twin/pace/${esc(r.run)}/${esc(r.trial)}/${esc(r.pace)}/members.csv.gz" download>重排镜单</a>`) +
      (!offline && !r.timed_out && v.branches.conservative.execution_ok
        ?button("paceTimeline",v.timeline?"三维同步对照":"生成三维对照","primary"):"");
    const lead = `<div class="bar paceLead"><div>${esc(title)}　/　${r.guard ? "五档库存" : "名义库存"}　/　${int(a.max_parallel)} 面同时转动</div>
      ${pill(a.passed ? "重排复核通过" : a.reason || "重排未通过", a.passed ? "good" : "bad")}</div>`;
    const picker = `<div class="bar paceLead"><h3>当时能选哪些方案</h3><select id="paceIssue" aria-label="预报发布时刻">${days.map((d) => option(d.issue, d.issue + " s　" + d.reason)).join("")}</select></div>
       <p id="paceReason"></p><div id="paceChoice"></div>`;
    const notes = `<p>${esc(r.note)} 绿色曲线与橙色虚线共用库存和时间步。上方判定分别取各自必检样本的极值。主三维与影片仍使用主工况动作。</p>
    <p>${r.period} s 评估一次，前视 ${r.horizon} s，等上次指令全部回执后再调整。每轮仅发出当下命令，后续时机取决于下一轮预测。优先比较满足约束的累计吸热量，仅在相等时优先少动。</p>
    <p class="sub">${esc(r.notice)}　/　${esc(r.trial)}　/　${esc(r.pace)}</p>`;
    modal(
      "E1 分批调度 · 发令时机对照",
      lead +
        metric +
        summary +
        (r.gain_mwh == null
          ? '<p class="warn">重排或同吞吐量下的模拟保守方案未完整通过，不比较热量收益。</p>'
          : "") +
        graph +
        picker +
        notes,
      tool,
      r.run + "　 /　固定镜组与批次顺序",
      "wide afStudy exDrawer paceView",
    );
    chart(r);
    const refresh = () => {
      const d = days.find((x) => x.issue === +$("paceIssue").value);
      const rows = r.candidates.filter((x) => x.issue === d.issue);
      set(
        "paceReason",
        "预测至 " +
          d.end +
          " s，" +
          (d.hold_pass
            ? "保持可行"
            : d.hold_first != null
              ? "维持原状态将于 " + fmt(d.hold_first, 3) + " s 首次违反约束"
              : "保持未通过") +
          "。" +
          (d.considered ? "本轮试算 " + d.considered + " 组，" + d.feasible + " 组通过。" : "") +
          (d.pending ? "仍有 " + d.pending + " 批在途。" : "") +
          "计算用时 " +
          fmt(d.elapsed_s, 3) +
          " s。",
      );
      html(
        "paceChoice",
        table(
          ["候选", "请求 s", "恢复 s", "最小余量 kW/m²", "W8 峰 °C", "E8 峰 °C", "窗口 MWh(th)", "预测"],
          rows
            .sort((a, b) => +b.selected - +a.selected || +b.passed - +a.passed || b.energy - a.energy)
            .map((x) => [
              (x.selected ? pill("✓ ") : "") + { hold: "保持", intervene: "调整", return: "恢复" }[x.kind],
              x.request ?? "—",
              x.restore ?? "—",
              signed(x.min_left, 3),
              fmt(x.peak_a, 3),
              fmt(x.peak_b, 3),
              fmt(x.energy, 6),
              pill(!x.valid ? "出域" : x.passed ? "通过" : "未过", x.passed ? "good" : "bad"),
            ]),
        ),
      );
    };
    $("paceIssue").value = (days.find((d) => d.issued) || days[0]).issue;
    on("paceIssue", refresh, "change");
    refresh();
    on("paceBack", back);
    if($("paceTimeline"))on("paceTimeline",async()=>{
      if(!v.timeline)return job("timeline",{id:S.id,sha:S.sig,trial:v.trial,pace:r.pace});
      dismiss();
      await load(v.timeline.id);
      if(S.sig!==v.timeline.sha || S.s.pacing?.pace_sha!==r.seal)throw Error("三维回放与重排摘要不匹配");
      showTiming()
    });
    const exportData = (name, rows) => {
      const headers = Object.keys(rows[0]);
      csv(r.pace + "-" + name + ".csv", [
        ["run", "trial", "pace", "scene_sha", "reference", "seal", "notice", ...headers],
        ...rows.map((x) => [
          r.run,
          r.trial,
          r.pace,
          r.scene_sha,
          r.reference,
          r.seal,
          r.notice,
          ...headers.map((k) => x[k]),
        ]),
      ]);
    };
    on("paceDecision", () => exportData("decisions", days));
    on("pacePlan", () => exportData("candidates", r.candidates));
    on("paceSamples", () => exportData("samples", r.samples));
    on("paceCSV", () =>
      exportData(
        "trace",
        ["before", "after"].flatMap((clock) => {
          const s = r.graph[clock];
          return s.t.map((t, i) => ({
            clock,
            t,
            kg: r.graph.kg,
            step: r.dt,
            online: s.online[i],
            mw: s.mw[i],
            w8: s.w8[i],
            e8: s.e8[i],
            gap: s.gap[i],
          }));
        }),
      ),
    );
  }
  return { show, toggle };
})();
