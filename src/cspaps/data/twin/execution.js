/* Throughput diagnostics. Keep the published event and each replay explicitly separate. */
const ExecutionStudy = (() => {
  const keys = ["aps", "conservative", "hold"];
  const standard = ({ params: x }) => !x.miss_ack && !x.refuse && x.spacing === 1 && x.extra === 0;
  const title = (x) =>
    int(x.capacity) +
    " 面 / " +
    x.spacing +
    " s" +
    (x.extra ? " · 延迟 +" + x.extra + " s" : "") +
    (x.refuse ? " · " + int(x.refuse) + " 面拒动" : "") +
    (x.miss_ack ? " · 首批缺回执" : "");
  function rowLabel(a) {
    return pill(
      !a.valid
        ? "无法评估"
        : !a.physics
          ? "越线"
          : !a.complete
            ? "未恢复"
            : !a.execution_ok
              ? "执行未通过"
              : "通过",
      a.passed ? "good" : !a.valid || a.pending ? "warn" : "bad",
    );
  }
  function exportRows(trial, kind) {
    const rows = trial[kind];
    const c = Object.keys(rows[0] || {}),
      q = Object.keys(trial.params);
    csv(trial.trial + "-" + kind + ".csv", [
      ["run", "trial", "scene_sha", "notice", ...q, ...c],
      ...rows.map((r) => [
        S.id,
        trial.trial,
        S.sig,
        trial.notice,
        ...q.map((k) => +trial.params[k]),
        ...c.map((k) => r[k]),
      ]),
    ]);
  }
  function schedulePlot(t, mode) {
    const commands = S.s.branches[mode].commands;
    if (!commands.length) return "<p>此分支没有发出调镜请求。</p>";
    const list = t.packets.filter((x) => x.branch === mode);
    const changes = list.filter((x) => x.effective != null);
    const latest = Math.min(
      S.s.end,
      Math.max(...list.map((v) => v.due), ...commands.map((v) => v.effective)) + 7,
    );
    const start = Math.max(0, commands[0].request - 4),
      end = Math.max(start + 1, latest);
    const planned = commands.map((c) => [c.effective, c.added + c.removed + c.aimed]);
    const actual = changes.map((c) => [c.effective, c.applied]);
    const total = Math.max(
      1,
      planned.reduce((n, r) => n + r[1], 0),
      actual.reduce((n, r) => n + r[1], 0),
    );
    const W = 920,
      H = 156,
      x = (t) => 69 + (824 * (t - start)) / (end - start),
      y = (n) => 123 - (n * 102) / total;
    let grid = "",
      signal = "";
    for (let i = 0; i < 5; i++) {
      const n = Math.round(start + ((end - start) * i) / 4);
      grid +=
        '<path d="M' +
        x(n) +
        ' 16V125" stroke="#25394b" stroke-dasharray="2 4"/><text x="' +
        x(n) +
        '" y="146" text-anchor="middle">' +
        n +
        "s</text>";
    }
    for (let i = 0; i < 3; i++) {
      const n = Math.round((total * i) / 2);
      grid +=
        '<path d="M69 ' +
        y(n) +
        'H893" stroke="#263b4b"/><text x="58" y="' +
        (y(n) + 4) +
        '" text-anchor="end">' +
        int(n) +
        "</text>";
    }
    for (const [series, color, style] of [
      [actual, "#57dacf", 'stroke-width="3"'],
      [planned, "#f8c573", 'stroke-width="1.7" stroke-dasharray="5 5"'],
    ]) {
      let n = 0,
        path = "M69 " + y(0);
      for (const [t0, d] of series) if (t0 <= end) path += " H" + x(t0) + " V" + y((n += d));
      signal += '<path d="' + path + ' H893" fill="none" stroke="' + color + '" ' + style + "/>";
    }
    return (
      '<div class="exPlot"><div class="bar"><span>累计生效面次</span><span class="exKeys"><b>分批试算</b><em>原动作</em></span></div><svg aria-label="按时刻比较累计生效面次" role="img" viewBox="0 0 ' +
      W +
      " " +
      H +
      '">' +
      grid +
      signal +
      "</svg></div>"
    );
  }
  function pumpStudy(v) {
    const p = v.pump_study;
    if (!p) return "";
    const periods = [...new Set(p.points.map((r) => r.period_s))];
    const cell = (r, i) => {
      if (!r) return '<span class="muted">—</span>';
      const label = !r.physical_complete ? "物理复核未过" : !r.all_required ? "执行未通过" : "通过";
      return (
        '<button class="stepCell ' +
        (!r.physical_complete ? "failed" : !r.all_required ? "pending" : "clear") +
        '" data-obs="' +
        i +
        '" title="' +
        label +
        " · 首次刷新 " +
        r.phase_s +
        ' s">' +
        fmt(r.peak, 3) +
        "</button>"
      );
    };
    const grid = periods.map((t) => {
      const samples = p.points.filter((r) => r.period_s === t);
      return [
        (t === p.integration_s ? "1/128" : t) + " s",
        ...[0, 1, 2, 3].map((k) => cell(samples[k], p.points.indexOf(samples[k]))),
        samples.filter((r) => r.all_required).length + " / " + samples.length,
      ];
    });
    const text =
      p.grid && p.grid.fine_thermal_optical !== v.branches.aps.physics
        ? '<p class="warn">细化后物理判定有变化。保留上方原结果，不能据此确定现场最低吞吐量。</p>'
        : "";
    return (
      '<details class="exPump"><summary>泵目标刷新敏感性　·　' +
      p.points.length +
      " 组时钟</summary>" +
      "<p>只看智能 APS 分支。冻结请求和每一批动作，先把热工步长细化到 1/128 s，仍按 " +
      p.clock +
      " s 刷新，再单独改变泵目标刷新周期。每路延迟 9 s。下表是模型敏感性试验，独立于上方判定。</p>" +
      info([
        ["原步长峰温 · °C", fmt(p.original, 4)],
        ["仅细化积分 · °C", fmt(p.fixed_update, 4)],
        ["两者均细化 · °C", fmt(p.fast_update, 4)],
        ["积分影响 · °C", signed(p.delta_integration, 5)],
        ["刷新影响 · °C", signed(p.delta_refresh, 5)],
      ]) +
      text +
      "<h3>两路最不利出口温度 · °C</h3><p>列标题为首次刷新的时差占周期的比例。选中温度查看峰时、库存与复核余量。绿色通过，红色超限或未恢复，黄色执行未确认或拒动。灰线表示未取样。</p>" +
      table(["刷新周期", "0", "¼ 周期", "½ 周期", "¾ 周期", "通过数"], grid) +
      '<div id="exRead" role="status"></div><div class="bar"><span>' +
      (p.direct ? int(p.direct) + " 个状态已按整场光斑复算" : "整批基准") +
      "</span>" +
      button("exPumpCsv", "下载时钟对照") +
      "</div></details>"
    );
  }
  function bindPumpStudy(v) {
    if (!$("exRead")) return;
    const p = v.pump_study;
    const select = (el) => {
      const r = p.points[+el.dataset.obs];
      all("[data-obs]").forEach((b) => b.classList.toggle("marked", el === b));
      html(
        "exRead",
        "<p>刷新周期 " +
          r.period_s +
          " s，首次 " +
          r.phase_s +
          " s。峰温 " +
          fmt(r.peak, 6) +
          " °C 发生于 " +
          fmt(r.peak_s, 3) +
          " s，库存 " +
          int(r.kg) +
          " kg/屏。各必检库存中的最小复核余量为 " +
          signed(r.min_left, 4) +
          " kW/m²。</p>",
      );
    };
    all("[data-obs]").forEach((el) => (el.onclick = () => select(el)));
    select(
      $("content").querySelector(
        '[data-obs="' + p.points.findIndex((r) => r.period_s === p.clock && !r.phase_s) + '"]',
      ),
    );
    on("exPumpCsv", () => {
      const cols = Object.keys(p.points[0]);
      csv(v.trial + "-pump.csv", [
        ["run", "trial", "scene_sha", "reference", "study_sha", "notice", "integration_s", "branch", ...cols],
        ...p.points.map((r) => [
          S.id,
          v.trial,
          S.sig,
          v.seal,
          p.study_sha,
          v.notice,
          p.integration_s,
          "aps",
          ...cols.map((c) => r[c]),
        ]),
      ]);
    });
  }
  function summary(list, v, mode) {
    const a = v.branches[mode],
      rows = v.packets.filter((x) => x.branch === mode);
    const sizes = [
      ...new Map(
        [...list]
          .reverse()
          .concat(v)
          .filter(standard)
          .map((r) => [r.params.capacity, r]),
      ).values(),
    ];
    const badges =
      '<div class="exStrip" style="--n:' +
      (sizes.length > 12 ? Math.min(12, Math.ceil(sizes.length / 2)) : Math.max(5, sizes.length)) +
      '">' +
      sizes
        .sort((a, b) => a.params.capacity - b.params.capacity)
        .map((x) => {
          const a = x.branches[mode];
          return (
            '<button data-cap="' +
            esc(x.trial) +
            '" class="' +
            (a.passed ? "exPass" : "exMiss") +
            (x.trial === v.trial ? " exNow" : "") +
            '" title="' +
            esc(title(x.params) + " · " + (a.reason || "通过")) +
            '"><strong>' +
            (x.params.capacity === 14500 ? "整批" : x.params.capacity) +
            "</strong><span>" +
            fmt(a.peak, 2) +
            "</span></button>"
          );
        })
        .join("") +
      "</div>";
    const metrics = info([
      ["首次调整排至", labelTime(a.first_command_last)],
      ["同时转动镜数峰值", int(a.max_parallel)],
      ["最小复核余量 · kW/m²", signed(a.worst_gap, 3)],
      ["出口峰温 · °C", fmt(a.peak, 3)],
      mode === "aps"
        ? ["APS 比模拟保守 · MWh(th)", v.gain_mwh != null ? signed(v.gain_mwh, 4) : "不计收益"]
        : ["本策略吸热 · MWh(th)", fmt(a.heat, 4)],
    ]);
    const detail =
      (a.reason ? '<span class="warn">' + esc(a.reason) + "</span>　" : "") +
      (a.first != null
        ? "首次违反约束 " +
          labelTime(a.first) +
          "，" +
          int(a.first_inventory) +
          " kg/屏，步长 " +
          a.first_dt +
          " s。"
        : "") +
      "温峰取 " +
      int(a.peak_inventory) +
      " kg/屏、" +
      a.peak_dt +
      " s。" +
      (a.rejected ? "拒动 " + a.rejected + " 面次。" : "") +
      (a.missing ? "已执行但首批未回执。" : "") +
      (a.pending ? "待完成的批次按旧光斑计。" : "");
    const compareTable = table(
      ["策略", "有效面次", "最低在投", "最紧屏", "峰温 °C", "热量 MWh(th)", "执行", "总判定"],
      keys.map((k) => {
        const r = v.branches[k];
        return [
          esc(titles[k]),
          int(r.moves),
          int(r.min_online),
          esc(r.tight),
          fmt(r.peak, 3),
          fmt(r.heat, 6),
          r.execution_ok ? "完整" : pill("异常", "warn"),
          rowLabel(r),
        ];
      }),
    );
    const packets = rows.length
      ? table(
          ["批次", "请求 s", "原定 s", "排程 s", "实际 s", "回执 s", "生效", "拒动", "在投", "首个 KKS"],
          rows.map((r) => [
            r.packet,
            r.request,
            r.scheduled,
            r.due,
            r.effective ?? "—",
            r.ack == null ? pill("未收到", "warn") : fmt(r.ack, 1),
            int(r.applied),
            r.refused || "—",
            int(r.online),
            esc(r.first_kks),
          ]),
        )
      : "<p>未调镜。</p>";
    return (
      '<div class="bar exBar"><div class="tabs">' +
      keys
        .map(
          (k) =>
            '<button class="' +
            (k === mode ? "selected" : "") +
            '" data-exmode="' +
            k +
            '">' +
            esc(titles[k]) +
            "</button>",
        )
        .join("") +
      '</div><span class="exOutcome">' +
      rowLabel(a) +
      "　" +
      esc(v.guard ? "五档联合" : "名义库存") +
      " · " +
      a.samples +
      " 个样本</span></div>" +
      (list.some(standard)
        ? "<small>每秒一批，正常执行　/　每批面数与最不利出口温度 °C　·　点击切换试算</small>" + badges
        : "") +
      metrics +
      '<p class="exReason">' +
      detail +
      "</p>" +
      (mode === "aps" ? Paced.toggle(v) : "") +
      schedulePlot(v, mode) +
      compareTable +
      (mode === "aps" ? pumpStudy(v) : "") +
      "<details><summary>逐批生效与回执　·　" +
      int(rows.length) +
      " 批</summary>" +
      packets +
      "</details>" +
      '<p class="sub">' +
      esc(v.trial) +
      "　·　" +
      esc(title(v.params)) +
      "　·　" +
      esc(v.order) +
      "</p>"
    );
  }
  function showTrials(list, pick, mode = "aps") {
    const first = S.s.branches.aps.commands[0];
    const limit = first ? first.added + first.removed + first.aimed : 0;
    const v =
      list.find((r) => r.trial === pick) ||
      list.find((r) => standard(r) && r.params.capacity === (limit > 1000 ? 512 : limit < 16 ? 4 : 16)) ||
      list[0];
    const c = v?.params || { capacity: 64, spacing: 1, extra: 0, refuse: 0, miss_ack: false };
    const input = (key, name, min, max) =>
      "<label>" +
      name +
      '<input id="ex_' +
      key +
      '" type="number" step="1" min="' +
      min +
      '" max="' +
      max +
      '" required value="' +
      c[key] +
      '"></label>';
    const form = offline
      ? ""
      : '<div class="exForm">' +
        input("capacity", "每批上限 · 面", 1, 14500) +
        input("spacing", "批次间隔 · s", 1, 60) +
        input("extra", "附加延迟 · s", 0, 200) +
        input("refuse", "拒动 · 面", 0, limit) +
        '<label class="check"><input id="ex_miss" type="checkbox" ' +
        (c.miss_ack ? "checked" : "") +
        ">首批缺回执</label>" +
        button("exLaunch", "开始试算", "primary") +
        '</div><p id="exChanged" class="warn" role="status" hidden>参数已修改，请开始试算。下方仍显示已归档的结果。</p>';
    const selection = v
      ? '<div class="exList"><span>查看已算结果</span><select id="exPast" aria-label="已算执行试验">' +
        list.map((x) => option(x.trial, title(x.params) + "　/　" + x.trial)).join("") +
        "</select></div>"
      : "";
    const tools =
      button("exBack", "返回策略对比") +
      (v
        ? button("exSamples", "全部样本") +
          (v.packets.length ? button("exPackets", "分批时钟") : "") +
          (!offline
            ? '<a class="primary" href="/twin/execute/' +
              esc(S.id) +
              "/" +
              esc(v.trial) +
              '/members.csv.gz" download>逐镜执行表</a>'
            : "")
        : "");
    const intro =
      "<p>固定本次请求与气象，改变每批生效镜数和时间。下表和时序图属于独立复核。三维回放与影片仍使用主工况动作。</p>";
    const notes =
      '<details class="exNotes"><summary>执行顺序与判定规则</summary><p>每个请求沿用原 ' +
      S.s.cfg.delay +
      " s 延迟，附加延迟只叠加一次。调镜过程中使用旧光斑，实际生效后切换。不同批次可以同时转动，间隔指批次最短生效间隔。未验证连续扫掠。</p><p>拒动按 APS 第一条请求中 KKS 升序的前 N 面指定。三种策略共享故障镜清单。首批缺回执保留实际光斑变化。失去确认、拒动、越线、截断或出域均不能计作可比收益。</p><p>三种策略的功率按原步长积分。余量和温度的最不利值分别从各自的加密样本读取，可能来自不同时间、库存和步长。静态镜单和控制器不重新优化。</p></details>";
    modal(
      "分批执行复核",
      intro +
        form +
        selection +
        (v ? summary(list, v, mode) : "<p>暂无试算记录。选择每批上限和生效时间后可独立复核三种策略。</p>") +
        notes +
        '<p class="sub">' +
        esc(S.s.notice) +
        "</p>",
      tools,
      S.id + "　 /　固定动作试算",
      "wide afStudy exDrawer",
    );
    on("exBack", compare);
    if (v) {
      $("exPast").value = v.trial;
      if ($("exPace")) on("exPace", () => selectPace(list, v));
      bindPumpStudy(v);
      on("exPast", () => showTrials(list, $("exPast").value, mode), "change");
      all("[data-cap]").forEach((e) => (e.onclick = () => showTrials(list, e.dataset.cap, mode)));
      all("[data-exmode]").forEach((e) => (e.onclick = () => showTrials(list, v.trial, e.dataset.exmode)));
      on("exSamples", () => exportRows(v, "samples"));
      if ($("exPackets")) on("exPackets", () => exportRows(v, "packets"));
    }
    if (!offline) {
      if (v) {
        const mark = () => {
          show(
            "exChanged",
            $("ex_miss").checked !== c.miss_ack ||
              ["capacity", "spacing", "extra", "refuse"].some((k) => $("ex_" + k).valueAsNumber !== c[k]),
          );
          if ($("exPace")) $("exPace").disabled = !$("exChanged").hidden;
        };
        all(".exForm input").forEach((el) => el.addEventListener("input", mark));
      }
      on("exLaunch", async () => {
        const params = { miss_ack: $("ex_miss").checked };
        for (const key of ["capacity", "spacing", "extra", "refuse"]) {
          const el = $("ex_" + key);
          if (!el.reportValidity()) return;
          params[key] = +el.value;
        }
        const existing = list.find((i) => Object.entries(params).every(([k, val]) => i.params[k] === val));
        if (existing) {
          showTrials(list, existing.trial, mode);
          toast("已选同一归档的匹配试算");
          return;
        }
        await job("execute", { id: S.id, sha: S.sig, params });
      });
    }
  }
  function selectPace(list, v) {
    if (v.paced) return Paced.show(v, title(v.params), () => showTrials(list, v.trial));
    if (offline) throw Error("此重排未收录于当前离线归档");
    return job("pace", { id: S.id, sha: S.sig, trial: v.trial });
  }
  async function open(id, paced = false, paceId = null) {
    if (S.s.origin !== "V4") return;
    const run = S.id;
    const query = new URLSearchParams();
    if (id) query.set("trial", id);
    if (paceId) query.set("pace", paceId);
    const list = offline ? BOOT.offline.trials || [] : await api("execution/" + run + (query.size ? "?" + query : ""));
    if (S.id !== run) return;
    if (
      list.some(
        (x) =>
          x.scene_sha !== S.sig ||
          x.run !== S.id ||
          x.version !== BOOT.version ||
          !x.branches?.aps ||
          !x.seal ||
          (x.pump_study && x.pump_study.reference !== x.seal) ||
          (x.paced &&
            (x.paced.reference !== x.seal || x.paced.trial !== x.trial || x.paced.scene_sha !== S.sig)),
      )
    )
      throw Error("分批执行记录与当前场景不一致");
    if (id && !list.some((r) => r.trial === id)) throw Error("该分批记录未收录于当前场景");
    if (paced) {
      const row = list.find((x) => x.trial === id && x.paced);
      if (!row || (paceId && paceId !== row.paced.pace)) throw Error("所选重排未绑定到本次归档");
      return selectPace(list, row);
    }
    showTrials(list, id);
  }
  return { open };
})();
