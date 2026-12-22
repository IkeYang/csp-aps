/* Shared AFD inspector and sealed design sweeps. Physical curves come from the solver. */
const AfdStudy = (() => {
  const colors = ["#ef976b", "#f2ca75", "#65e1d3", "#77baff", "#c4a0f1"];
  const modifiers = { off_fixed: "固定限值", flow: "分路流量", temperature: "盐温", combined: "温度与流量" };
  const scopes = (c) =>
    Array.isArray(c.scope) ? c.scope : c.scope === "all_panels" ? BOOT.panels : [c.scope];
  const label = (c) =>
    c.source === "csv"
      ? "CSV 表"
      : c.source === "custom"
        ? c.mean_kw + " · " + c.scenario.split("-")[1]
        : c.scenario;
  const short = (c) =>
    label(c) +
    " · " +
    (scopes(c).length === 16 ? "全屏" : scopes(c).length === 1 ? scopes(c)[0] : scopes(c).length + " 屏") +
    " · " +
    modifiers[c.modifier];
  const list = (items) => Object.fromEntries(items.map((k) => [k, k]));
  const tags = () =>
    Object.keys(book.severity).flatMap((l) => Object.keys(book.profiles).map((p) => l + "-" + p));
  const modeName = (m) => (m === "fixed_old" ? "固定原镜单" : "按场景重算");
  const one = (c) => ({ scenario: c.scenario, beta: c.beta });
  const rkey = (k) => k.scenario + "-" + Number(k.beta);
  const panelText = (c) => (scopes(c).length === 16 ? "16 屏" : scopes(c).join("、"));
  const curveKeys = [
    "source",
    "scenario",
    "scope",
    "background",
    "beta",
    "modifier",
    "a",
    "b",
    "mean_kw",
    "csv",
  ];
  const control = (id, name, body = "") => `<label>${name}<select id="${id}">${body}</select></label>`;
  const mini = (id, label, style = "link") => button(id, label, style);
  function saved() {
    try {
      return JSON.parse(localStorage.getItem("aps4-afd-v1") || "[]").filter(
        (v) => v.version === book.version,
      );
    } catch {
      return [];
    }
  }
  function save(c) {
    const name = $("afdName").value.trim();
    if (!name) return toast("请填写场景名", true);
    try {
      const entry = { name, version: book.version, cfg: Object.fromEntries(curveKeys.map((k) => [k, c[k]])) };
      localStorage.setItem(
        "aps4-afd-v1",
        JSON.stringify([entry, ...saved().filter((v) => v.name !== name)].slice(0, 40)),
      );
      toast("场景保存在此浏览器中 · " + name);
    } catch {
      toast("浏览器存储不足，可导出当前配置", true);
    }
  }
  function emitter(c) {
    const title = short(c);
    set("afdStamp", title);
    $("afdStamp").title =
      panelText(c) + " · β " + fmt(c.beta, 2) + " · 背景 " + c.background + " · " + book.notice;
    for (const k of ["level", "profile"])
      $(k).disabled = offline || S.busy || c.source === "csv" || (k === "level" && c.source === "custom");
  }
  function sourceState(panel) {
    const branches = Object.values(S.s.paths),
      i = branches.findIndex((a) => a.includes(panel)),
      j = branches[i]?.indexOf(panel);
    const r = S.f.r;
    if (i < 0 || j < 0 || !r.temp?.[i]) return null;
    return { temperature: (r.temp[i][j] + (j ? r.temp[i][j - 1] : book.thermal.t_min)) / 2, flow: r.flow[i] };
  }
  function recorded(panel) {
    const [h, w] = S.s.grid,
      j = S.s.panels.indexOf(panel),
      rows = Array.from({ length: h }, (_, k) => k * w + Math.floor((w * (j + 0.5)) / 16));
    const L = rows.map((k) => S.f.afd[k]),
      u = rows.map((_, k) => (k + 0.5) / h);
    if (!L.every(Number.isFinite)) throw Error("此帧超出有效域，无法提供 AFD");
    const curve = {
      u,
      L,
      work: L.map((v) => v * S.s.work),
      check: L.map((v) => v * S.s.check),
      mean: L.reduce((x, y) => x + y, 0) / h,
      minimum: Math.min(...L),
      maximum: Math.max(...L),
    };
    return {
      scenario: S.s.scenario,
      curve,
      base: { L: rows.map((k) => S.s.shape[k]) },
      curves: {},
      panel,
      local: S.s.scenario.panels.includes(panel),
      factor: S.f.r.factor[j],
      check: S.s.check,
      work: S.s.work,
      recorded: true,
    };
  }
  function previewCurve(data, mode) {
    const g = data.curve,
      pane = $("afdFigure"),
      W = Math.max(302, Math.round(pane.clientWidth)),
      H = W < 425 ? 222 : 252;
    const x0 = 50,
      x1 = W - 17,
      y0 = 18,
      y1 = H - 35;
    let lines = [];
    if (mode === "lines" || !Object.keys(data.curves).length) {
      if (data.factor !== 1) lines.push(["未修正", data.base.L, "#95a7be", "3 5"]);
      lines.push(
        ["原始 AFD", g.L, colors[2]],
        ["整镜复核", g.check, colors[1], "7 4"],
        ["求解工作线", g.work, colors[3], "3 3"],
      );
    } else {
      const cmp = mode === "severity" ? "S" : "P";
      const cfg = data.scenario.config,
        selected = cmp === "S" ? cfg.severity : cfg.profile;
      const keys = Object.keys(data.curves).filter((k) => k.startsWith(cmp));
      keys.forEach((k, i) => lines.push([k, data.curves[k], colors[i], null, k !== selected]));
      if (cmp === "S") lines.unshift(["原型", g.L.map(() => book.severity.S3), "#9db0c7", "3 5"]);
    }
    let lo = Infinity,
      hi = -Infinity;
    for (const [, vals] of lines)
      for (const y of vals) {
        lo = Math.min(lo, y);
        hi = Math.max(hi, y);
      }
    const padding = Math.max((hi - lo) * 0.12, hi * 0.01, 1);
    const minStep = (hi - lo + 2 * padding) / 4;
    const power = 10 ** Math.floor(Math.log10(Math.max(1, minStep)));
    const step = [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5, 8, 10].find((v) => v * power >= minStep) * power;
    const gap = 4 * step - (hi - lo);
    const quantum = step >= 20 ? 5 : 1;
    lo = Math.max(0, Math.floor((lo - gap / 2) / quantum) * quantum);
    hi = lo + step * 4;
    const x = (t) => x0 + t * (x1 - x0),
      y = (v) => y1 - ((v - lo) / (hi - lo)) * (y1 - y0);
    let svg = `<svg role="img" aria-label="管屏相对高度与入射能流限制" viewBox="0 0 ${W} ${H}">`;
    for (let j = 0; j <= 4; j++) {
      const t = j / 4,
        a = x(t),
        v = lo + t * (hi - lo),
        b = y(v);
      svg += `<path d="M${x0} ${b}H${x1} M${a} ${y0} V${y1}" stroke="#27384a" fill="none" stroke-dasharray="${j === 0 ? "none" : "3 4"}"/>
  <text x="${x0 - 7}" y="${b + 4}" text-anchor="end">${v > 99999 ? v.toExponential(1) : fmt(v, 0)}</text>
  <text x="${a}" y="${y1 + 22}" text-anchor="${!j ? "start" : j === 4 ? "end" : "middle"}">${!j ? (W < 400 ? "屏底" : "屏底 0%") : j === 4 ? (W < 400 ? "屏顶" : "屏顶 100%") : pct(t, 0)}</text>`;
    }
    const markers = [];
    for (const [name, vals, color, dash, muted] of lines) {
      const seg = vals.map((val, i) => (i ? "L" : "M") + fmt(x(g.u[i]), 2) + " " + fmt(y(val), 2)).join("");
      svg += `<path d="${seg}" stroke="${color}" fill="none" stroke-width="${dash || muted ? 1.7 : 2.8}" stroke-dasharray="${dash || "none"}" stroke-linejoin="round" opacity="${muted ? 0.82 : 1}"/>`;
      markers.push(`<circle r="3.5" stroke="#0a141f" stroke-width="1.5" fill="${color}"/>`);
    }
    svg += `<g id="afdMarker"><line x1="0" x2="0" y1="${y0 - 4}" y2="${y1}" stroke="#e7f2ff" stroke-opacity=".6"/>${markers.join("")}</g></svg>`;
    pane.innerHTML = svg;
    const key = $("afdLegend");
    key.innerHTML = lines
      .map(([name, , c], i) => `<span style="--ink:${c}">${name} <b data-value="${i}"></b></span>`)
      .join("");
    const read = (index) => {
      const k = Math.max(0, Math.min(index, g.u.length - 1)),
        u = g.u[k];
      $("afdMarker").setAttribute("transform", "translate(" + x(u) + " 0)");
      all("#afdMarker circle").forEach((el, j) => el.setAttribute("cy", y(lines[j][1][k])));
      all("#afdLegend b").forEach((el, j) => (el.textContent = fmt(lines[j][1][k], 1)));
      set(
        "afdMeter",
        pct(u, data.recorded ? 2 : 1) +
          "　·　" +
          fmt(S.s.receiver.bottom + u * S.s.receiver.height, 3) +
          " m",
      );
      for (const [id, val] of [
        ["afdRaw", g.L[k]],
        ["afdWork", g.work[k]],
        ["afdCheck", g.check[k]],
      ]) {
        set(id, fmt(val, 3));
        $(id).dataset.value = val;
      }
      $("afdSlider").value = String(k);
      $("afdSlider").setAttribute("aria-valuetext", pct(u, 2));
    };
    const slide = $("afdSlider");
    slide.max = g.u.length - 1;

    const nearest = (u) => {
      const i = T.index(g.u, u);
      return i + 1 < g.u.length && g.u[i + 1] - u < u - g.u[i] ? i + 1 : i;
    };
    read(nearest(+(pane.dataset.height || 0.5)));
    const update = (idx) => {
      pane.dataset.height = g.u[idx];
      read(idx);
    };
    slide.oninput = () => update(+slide.value);
    pane.onpointermove = pane.onpointerdown = (e) => {
      const box = pane.getBoundingClientRect();
      const t = T.clamp((((e.clientX - box.left) * W) / box.width - x0) / (x1 - x0));
      update(nearest(t));
    };
    all("[data-percent]").forEach((e) => (e.onclick = () => update(nearest(+e.dataset.percent / 100))));
  }
  function exportCurve(d) {
    const g = d.curve;
    csv("AFD-" + d.scenario.id + "-" + d.panel + ".csv", [
      [
        "scenario_id",
        "panel",
        "u",
        "height_m",
        "shape_kw_m2",
        "afd_kw_m2",
        "work_kw_m2",
        "check_kw_m2",
        "base_only",
        "factor",
        "temperature_c",
        "branch_kg_s",
        "source_run",
        "second",
        "notice",
      ],
      ...g.u.map((u, k) => [
        d.scenario.id,
        d.panel,
        u,
        S.s.receiver.bottom + u * S.s.receiver.height,
        d.base.L[k],
        g.L[k],
        g.work[k],
        g.check[k],
        !!g.base_only,
        d.factor,
        d.state?.temperature,
        d.state?.flow,
        d.recorded || d.fromFrame ? S.id : null,
        d.recorded || d.fromFrame ? S.f.r.t : null,
        book.notice,
      ]),
    ]);
  }

  function open(initial) {
    if (!S.s) return;
    const c = clone(initial?.scenario ? initial : readCfg());
    const currentPanel = scopes(c).includes(S.s.panels[S.panel]) ? S.s.panels[S.panel] : scopes(c)[0];
    const quick = book.presets
      .map(
        (v, i) =>
          `<button data-afd="${v}"><i style="background:${i ? colors[i - 1] : "#a8bed2"}"></i><b>${i ? book.labels[v.slice(0, 2)] : "原型复现"}</b><small>${v}　${book.severity[v.slice(0, 2)]}</small></button>`,
      )
      .join("");
    const header = offline ? "" : `<div class="afQuick">${quick}</div>`;
    const tools = offline
      ? ""
      : `<div class="afFields">${control("afLevel", "限制程度")}${control("afShape", "空间曲线")}${control("afBeta", "变化幅度 β")}${control("afScope", "作用管屏")}${control("afBg", "背景曲线")}${control("afMod", "状态修正")}</div>`;
    const graph = `<div class="afInspector">
 <div class="afBox"><div class="bar"><strong id="afCurveName"></strong><small>入射　kW/m²</small></div>
 <div id="afdLegend"></div><div id="afdFigure"></div>
 <div class="afTrack"><input type="range" min="0" max="100" step="1" value="50" id="afdSlider" aria-label="相对高度"><b id="afdMeter"></b></div></div>
 <div class="afAside">
 <div class="pair">${control("afPanel", "观察管屏")}${offline ? "" : control("afView", "图层")}</div>
 <div class="afMeter"><span>原始 AFD</span><strong id="afdRaw">—</strong><span>工作线</span><strong id="afdWork">—</strong><span>整镜复核线</span><strong id="afdCheck">—</strong></div>
 <div class="afJumps">${[0, 25, 50, 75, 100].map((t) => `<button data-percent="${t}">${t}%</button>`).join("")}</div>
 <div class="afState" id="afStateArea" hidden>
 ${control("afState", "预览热状态", option("base", "仅空间限值") + option("frame", "代入回放帧") + option("custom", "手动试算"))}
 <div class="pair" id="afThermal" hidden><label>屏均温 °C<input id="afTemp" type="number" step="any" value="427.5"></label><label>分路 kg/s<input id="afFlow" type="number" step="any" value="213.4"></label></div>
 </div>
 <div id="afStats"></div>
 </div></div>
 <div class="afWarn" id="afError" role="status" hidden></div>
 <div class="afNote" id="afNote"></div>`;
    const library = offline
      ? ""
      : `<div class="afSave">
 ${mini("afAdvanced", "选屏、CSV 与修正系数")}
 <span></span><select id="afStored" aria-label="已保存场景"></select>
 <input id="afdName" maxlength="48" placeholder="输入自定义场景名" aria-label="自定义场景名">
 ${mini("afSave", "保存场景", "secondary")}</div>`;
    const actions =
      mini("afExport", "导出曲线", "secondary") +
      (offline
        ? ""
        : mini("afOrigin", "恢复原型") +
          mini("afBatch", "批量对照", "secondary") +
          mini("afApply", "应用场景", "primary"));
    modal(
      offline ? "AFD 归档剖面" : "允许能流密度 · AFD",
      header + tools + graph + library,
      actions,
      book.notice,
      "wide afStudy",
    );
    const root = $("afdFigure"),
      alive = () => root === $("afdFigure");
    let last = null,
      ticket = 0;
    const setEnabled = (ok) => {
      for (const k of ["afExport", "afSave", "afApply", "afBatch"])
        if ($(k)) $(k).disabled = !ok || (k === "afBatch" && c.source !== "synthetic");
    };
    const sync = (panel) => {
      options(
        "afPanel",
        Object.fromEntries(BOOT.panels.map((p) => [p, p + (scopes(c).includes(p) ? "" : " · 背景")])),
        panel,
      );
      if (offline) return;
      const [l, p] = c.scenario.split("-"),
        scope = scopes(c),
        target = scope.join("|");
      options(
        "afLevel",
        c.source === "synthetic"
          ? Object.fromEntries(Object.keys(book.severity).map((k) => [k, k + " · " + int(book.severity[k])]))
          : { [l]: c.source === "csv" ? "CSV 表" : "自定义 " + c.mean_kw },
        l,
      );
      options(
        "afShape",
        c.source === "csv"
          ? { [p]: "表内曲线" }
          : Object.fromEntries(Object.entries(book.profiles).map(([v, n]) => [v, v + " " + n])),
        p,
      );
      options(
        "afBeta",
        Object.fromEntries([...new Set([0, 0.05, 0.1, 0.15, 0.2, +c.beta])].map((v) => [v, String(v)])),
        c.beta,
      );
      options(
        "afScope",
        {
          all_panels: "全 16 屏",
          ...list(BOOT.panels),
          ...(scope.length > 1 && scope.length < 16 ? { [target]: scope.join(" + ") } : {}),
        },
        scope.length === 16 ? "all_panels" : target,
      );
      options("afBg", list(tags()), c.background);
      options("afMod", modifiers, c.modifier);
      $("afLevel").disabled = c.source !== "synthetic";
      $("afShape").disabled = $("afBeta").disabled = c.source === "csv";
      $("afBg").disabled = scope.length === 16;
      const isTarget = scope.includes(panel),
        full = isTarget && c.source === "synthetic";
      const channel = $("afView").value || "lines";
      options(
        "afView",
        full ? { lines: "三条限值线", severity: "五档对照", profile: "五种形状" } : { lines: "三条限值线" },
        full ? channel : "lines",
      );
      show("afStateArea", isTarget && c.modifier !== "off_fixed");
      show("afThermal", $("afState").value === "custom");
      all("[data-afd]").forEach((e) =>
        e.classList.toggle(
          "selected",
          c.source === "synthetic" && c.scenario === e.dataset.afd && c.beta === book.defaults.beta,
        ),
      );
    };
    function drawGraph() {
      if (last && alive()) previewCurve(last, offline ? "lines" : $("afView").value);
    }
    async function refresh() {
      const n = ++ticket;
      const panel = $("afPanel").value;
      setEnabled(false);
      last = null;
      delete root.dataset.scenario;
      root.closest(".afInspector").classList.add("afPending");
      show("afError", false);
      try {
        let state = null;
        if (!offline && !$("afStateArea").hidden) {
          if ($("afState").value === "frame") {
            state = sourceState(panel);
            if (!state) throw Error("当前帧没有可供试算的热状态");
          }
          if ($("afState").value === "custom")
            state = { temperature: +$("afTemp").value, flow: +$("afFlow").value };
        }
        const d = offline ? recorded(panel) : await api("profile", { cfg: c, panel, state });
        if (!alive() || n !== ticket) return;
        d.fromFrame = !!state && $("afState").value === "frame";
        last = d;
        root.closest(".afInspector").classList.remove("afPending");
        set(
          "afCurveName",
          panel +
            "　/　" +
            (d.local ? label(c) : "背景 " + c.background) +
            (offline ? "　·　" + labelTime(S.f.r.t) : ""),
        );
        let note = d.recorded
          ? "原归档第 " + fmt(S.f.r.t, 2) + " 秒 · 直接读取 48 个高度网格中心，均值为显示网格均值。"
          : !d.local
            ? "背景屏沿用 " + c.background + "，β = " + book.defaults.beta + "，不叠加目标屏热修正。"
            : d.curve.base_only
              ? "当前仅显示未降额的空间曲线。运行时将根据两路盐温及流量逐帧重算。"
              : d.state
                ? "仅预览 · " +
                  ($("afState").value === "frame"
                    ? "取 " + titles[S.branch] + " 第 " + labelTime(S.f.r.t) + " 的热状态"
                    : "手动试算") +
                  "，屏均温 " +
                  fmt(d.state.temperature) +
                  " °C，分路流量 " +
                  fmt(d.state.flow) +
                  " kg/s。不会改写仿真初态。"
                : "限值按受热面入射量计算，温流修正关闭。";
        set(
          "afNote",
          note + "　作用屏 " + panelText(c) + " · 其余屏采用 " + c.background + " · 全场统一复核。",
        );
        html(
          "afStats",
          `<span>屏面均值 <b>${fmt(d.curve.mean, 2)}</b></span><span>最小 / 最大 <b>${fmt(d.curve.minimum, 2)} / ${fmt(d.curve.maximum, 2)}</b></span><span>修正倍率 <b>${fmt(d.factor, 5)}</b></span><small>${esc(d.scenario.id)} · ${esc(d.scenario.version)}</small>`,
        );
        root.dataset.scenario = d.scenario.id;
        drawGraph();
        setEnabled(true);
      } catch (e) {
        if (!alive() || n !== ticket) return;
        root.onpointermove = root.onpointerdown = null;
        $("afdSlider").oninput = null;
        all("[data-percent]").forEach((e) => (e.onclick = null));
        delete root.dataset.scenario;
        root.innerHTML = "";
        html("afdLegend", "");
        html("afStats", "");
        set("afCurveName", "无有效限值");
        for (const k of ["afdRaw", "afdWork", "afdCheck", "afdMeter"]) {
          set(k, "—");
          delete $(k).dataset.value;
        }
        set("afError", e.message);
        set("afNote", "请检查观察管屏、热状态与数据覆盖范围。无效输入不会自动换用其他场景。");
        show("afError");
      }
    }
    sync(currentPanel);
    on(
      "afPanel",
      () => {
        sync($("afPanel").value);
        refresh();
      },
      "change",
    );
    on("afExport", () => last && exportCurve(last));
    const resize = new ResizeObserver(() => {
      if (!alive()) resize.disconnect();
      else drawGraph();
    });
    resize.observe(root);
    refresh();
    if (offline) return;
    const update = (patch, move = false) => {
      Object.assign(c, patch);
      sync(move ? scopes(c)[0] : $("afPanel").value);
      refresh();
    };
    const asPreset = (scenario) =>
      update({ scenario, source: "synthetic", beta: book.defaults.beta, csv: "" }, true);
    all("[data-afd]").forEach((e) => (e.onclick = () => asPreset(e.dataset.afd)));
    on("afOrigin", () => {
      $("afState").value = "base";
      update(
        {
          source: "synthetic",
          scenario: "S3-P0",
          scope: "all_panels",
          beta: book.defaults.beta,
          background: "S3-P0",
          modifier: "off_fixed",
          csv: "",
          a: book.thermal.a,
          b: book.thermal.b,
          mean_kw: book.severity.S3,
        },
        true,
      );
    });
    for (const k of [
      "afLevel",
      "afShape",
      "afBeta",
      "afScope",
      "afBg",
      "afMod",
      "afState",
      "afTemp",
      "afFlow",
    ])
      on(
        k,
        () => {
          const s = $("afScope").value;
          update(
            {
              scenario: $("afLevel").value + "-" + $("afShape").value,
              beta: +$("afBeta").value,
              scope: s.includes("|") ? s.split("|") : s,
              background: $("afBg").value,
              modifier: $("afMod").value,
            },
            k === "afScope",
          );
        },
        "change",
      );
    on("afView", drawGraph, "change");
    const apply = () => {
      fill(c);
      modify(true);
      dismiss();
    };
    on("afAdvanced", () => {
      if (last) {
        fill(c);
        modify(true);
      }
      advanced("afd");
    });
    on("afApply", () => {
      apply();
      toast(short(c) + " · 点击运行后更新三维结果");
    });
    on("afBatch", () => batchOptions(c));
    const renderLibrary = () =>
      options(
        "afStored",
        { "-1": "本地场景库", ...Object.fromEntries(saved().map((r, i) => [i, r.name])) },
        "-1",
      );
    on("afSave", () => {
      save(c);
      renderLibrary();
    });
    on(
      "afStored",
      () => {
        const r = saved()[+$("afStored").value];
        if (r) {
          $("afdName").value = r.name;
          update(r.cfg, true);
        }
      },
      "change",
    );
    renderLibrary();
  }

  function batchOptions(input) {
    const c = clone(input),
      preset = () => book.presets.map((scenario) => ({ scenario, beta: book.defaults.beta }));
    const scheme = (vals) => vals.map((scenario) => ({ scenario, beta: c.beta }));
    const title = `<div class="bar"><h3>同一工况 · 只改变 AFD</h3>${mini("afArchive", "查看已存批次 ↗")}</div>`;
    const matrix = `<div class="panelBlock">
 <div class="bar"><strong>选取计算曲线</strong><div class="flex">
 ${mini("afChoosePresets", "六个预设", "secondary")}${mini("afChooseLevels", "同形状五档", "secondary")}${mini("afChooseShapes", "同档五形状", "secondary")}${mini("afChooseOne", "仅当前曲线", "secondary")}
 </div></div><div class="afOptions" id="afPick"></div>
 <div class="bar"><span id="afCount"></span><span>全场 16 屏　/　双盐路　/　三级网格</span></div></div>`;
    const body =
      title +
      `<p>${esc(c.time.slice(0, 19).replace("T", " "))} 北京时间　·　DNI ${fmt(c.dni, 1)} W/m²　·　${BOOT.weather[c.weather]}　·　${pumps[c.pump]}　·　${c.tail} s　·　${c.guard_inventory ? "多库存联合校核" : "名义 " + c.inventory + " kg/屏"}</p>
 <p>作用屏 ${panelText(c)}　·　${modifiers[c.modifier]}　·　背景 ${c.background}　·　${c.mode === "dual" ? "E1 双点" : "扇区单点"}　·　${c.dispatch === "all" ? "全场可撤" : c.dispatch === "near" ? "近邻三区" : "E1 调度"}</p>` +
      matrix +
      `<div class="bar">
 ${control("afMethod", "静态起点", option("recompute_static", "按新场景重算镜单") + (S.s.origin === "V4" ? option("fixed_old", "固定当前归档的起始镜单") : ""))}
 <div class="afRef" id="afRef"></div></div>
 <p>服务逐项执行，每项独立封存镜单、三种策略和固定动作加密复核。失败项单独保留。跨档位只做敏感性对照，热量差不能当作调度收益。</p>`;
    modal(
      "AFD 批量对照",
      body,
      mini("afReturn", "返回曲线") +
        mini("afConfig", "导出输入", "secondary") +
        mini("afLaunch", "开始批量计算", "primary"),
      book.notice,
      "wide afStudy",
    );
    const update = () => {
      const count = all(".afOptions input:checked").length;
      set("afCount", "已选 " + count + " 项");
      $("afLaunch").disabled = !count;
      $("afConfig").disabled = !count;
    };
    const setList = (items) => {
      const choices = new Map([...items, ...preset(), ...scheme(tags())].map((v) => [rkey(v), v]));
      html(
        "afPick",
        [...choices.values()]
          .map(
            (v) =>
              `<label class="check"><input type="checkbox" value="${v.scenario}" data-beta="${v.beta}" ${items.some((i) => rkey(i) === rkey(v)) ? "checked" : ""}><b>${v.scenario}</b><small>β ${v.beta}</small></label>`,
          )
          .join(""),
      );
      all(".afOptions input").forEach((e) => (e.onchange = update));
      update();
    };
    setList(preset());
    on("afChoosePresets", () => setList(preset()));
    on("afChooseLevels", () =>
      setList(scheme(Object.keys(book.severity).map((k) => k + "-" + c.scenario.split("-")[1]))),
    );
    on("afChooseShapes", () =>
      setList(scheme(Object.keys(book.profiles).map((k) => c.scenario.split("-")[0] + "-" + k))),
    );
    on("afChooseOne", () => setList([one(c)]));
    const reference = () => ($("afMethod").value === "fixed_old" ? { id: S.id, sha: S.sig } : null);
    const refMsg = () =>
      set(
        "afRef",
        reference()
          ? S.id + " · " + S.s.static.plan_id + "　只更换限值，保留初始镜姿，再运行调度。"
          : "每项单独生成晴空镜单，重新计算热状态与云散调度。",
      );
    refMsg();
    on("afMethod", refMsg, "change");
    const request = () => ({
      cfg: c,
      profiles: all(".afOptions input:checked").map((el) => ({ scenario: el.value, beta: +el.dataset.beta })),
      reference: reference(),
    });
    on("afReturn", () => open(c));
    on("afArchive", historyView);
    on("afConfig", () => download("afd-batch.json", JSON.stringify(request(), null, 2), "application/json"));
    on("afLaunch", async () => {
      const q = request(),
        el = $("afLaunch");
      el.disabled = true;
      try {
        const { job } = await api("batch", q);
        toast("已提交本地批次 · " + job);
        if (el === $("afLaunch")) await results(job, true);
      } finally {
        el.disabled = false;
      }
    });
  }
  async function historyView() {
    const batches = await api("batches");
    modal(
      "AFD 试算记录",
      batches.length
        ? table(
            ["批次编号", "静态起点", "已完成", "状态", ""],
            batches.map((r) => [
              esc(r.id),
              modeName(r.method),
              r.count + " / " + r.total,
              r.complete ? pill("已归档") : pill("未结束", "warn"),
              `<button class="link" data-study="${esc(r.id)}">查看 ↗</button>`,
            ]),
          )
        : "<p>暂无已保存的批量试算。</p>",
      mini("afNew", "选择曲线", "primary"),
      book.notice,
      "wide",
    );
    all("[data-study]").forEach((e) => (e.onclick = guard(() => results(e.dataset.study))));
    on("afNew", () => open());
  }
  function reason(text) {
    const labels = {
      local_AFD: "复核线越限",
      over_raw: "原始 AFD 越限",
      temperature: "出口超温",
      truncated: "回放截断",
      inventory: "库存校核未通过",
      domain: "模型出域",
    };
    return String(text ?? "")
      .split("、")
      .map((k) => labels[k] || k)
      .join(" · ");
  }
  function resultTable(data) {
    const rows = data.rows;
    if (!rows.length) return "<p>正在准备第一个场景。</p>";
    const trace = (r) =>
      `<button class="link" data-run-study="${esc(r.run_id)}" title="${esc(r.run_id)}">回放 ↗</button>`;
    const tone = (v) => pill(signed(v, 3), v == null ? "warn" : v >= 0 ? "good" : "bad");
    const label = (r) => esc(r.scenario) + " <small>β " + fmt(r.beta, 2) + "</small>";
    const bar = (v) => `<span class="afPower" style="--width:${T.clamp(v / 410) * 100}%">${fmt(v, 3)}</span>`;
    const grid = table(
      ["曲线", "起点 MW", "投入镜数", "静态余量", "最低镜数", "事件余量", "峰温 °C", "热量 MWh", "复核", ""],
      rows.map((r) =>
        r.status === "reviewed"
          ? [
              label(r),
              bar(r.static_mw),
              int(r.static_online),
              tone(r.static_left),
              int(r.min_online),
              tone(r.min_left_kw_m2),
              fmt(r.peak_c, 3),
              fmt(r.event_aps_mwh, 5),
              r.passed ? pill("通过") : pill(r.valid ? "未通过" : "出域", "bad"),
              trace(r),
            ]
          : [esc(r.scenario), "—", "—", "—", "—", "—", "—", "—", pill("无法评估", "warn"), "—"],
      ),
    );
    const failures = rows.filter((v) => !v.passed);
    return (
      grid +
      (failures.length
        ? '<div class="afWarn">' +
          failures
            .map(
              (v) =>
                esc(v.scenario) +
                "　" +
                esc(reason(v.reason) || "复核未通过") +
                "　" +
                (v.first != null ? "首次 " + labelTime(v.first) : ""),
            )
            .join("<br>") +
          "</div>"
        : "") +
      "<p>余量单位为 kW/m²。事件列为 APS 分支，最低投入镜数和吸收热量取原步长，余量、峰温、判定含固定动作加密复核。未通过行保留诊断量，不计收益。</p>"
    );
  }
  async function results(id, newJob = false) {
    const alive = () => holder === $("afResult");
    modal(
      "AFD 试算结果",
      '<div id="afRunStatus" role="status"></div><div id="afResult"></div><div id="afPaired"></div>',
      mini("afBrowse", "全部批次", "secondary") + mini("afRerun", "返回曲线", "primary"),
      id + "　/　" + book.notice,
      "wide afStudy",
    );
    const holder = $("afResult");
    holder.dataset.id = id;
    const link = "/?run=" + encodeURIComponent(S.id) + "&view=batch&batch=" + encodeURIComponent(id);
    window.history.replaceState(null, "", link);
    let data,
      done = -1;
    on("afBrowse", historyView);
    on("afRerun", () => open(data ? { ...defaults, ...data.request.cfg } : readCfg()));
    for (;;) {
      if (!alive()) return;
      if (newJob && !data) {
        const status = await api("job/" + id);
        if (status.failed) throw Error(status.message);
        if (status.running && status.message === "核对本次输入") {
          await wait(250);
          continue;
        }
      }
      data = await api("batch/" + encodeURIComponent(id));
      if (!alive()) return;
      const c = { ...defaults, ...data.request.cfg };
      const progress = data.rows.length / data.total;
      html(
        "afRunStatus",
        `<div class="bar"><strong>${modeName(data.method)}　·　${panelText(c)}　·　${modifiers[c.modifier]}</strong><span>${data.rows.length} / ${data.total}　${data.complete ? "已完成" : data.running ? esc(data.message) : "中途停止"}</span></div>
   <div class="afProgress"><i style="width:${progress * 100}%"></i></div>`,
      );
      if (done !== data.rows.length || data.complete) {
        done = data.rows.length;
        html(
          "afResult",
          `<p>${esc(c.time.slice(0, 19).replace("T", " "))}　·　${fmt(c.dni, 0)} W/m²　·　${BOOT.weather[c.weather]}　·　${pumps[c.pump]}　·　${c.tail} s　·　背景 ${esc(c.background)}　·　${c.guard_inventory ? "多库存联合" : "名义 " + c.inventory + " kg/屏"}</p>` +
            resultTable(data),
        );
        all("[data-run-study]").forEach(
          (el) =>
            (el.onclick = guard(async () => {
              const row = data.rows.find((r) => r.run_id === el.dataset.runStudy);
              const m = await api("manifest/" + row.run_id);
              if (
                m.files["scene.json"] !== row.scene_sha ||
                m.scenario_id !== row.scenario_id ||
                m.config_digest !== row.config_digest
              )
                throw Error("原始计算与本批次摘要不一致");
              dismiss();
              await load(row.run_id, true);
              if (S.review?.seal !== row.refinement_seal) toast("该运行已另行加密复核，请核对新记录", true);
            })),
        );
      }
      if (data.complete || !data.running) break;
      await wait(1100);
    }
    if (!data.complete || !alive()) return;
    holder.dataset.done = "1";
    const path = "/twin/batch/" + encodeURIComponent(id);
    $("drawerFoot").insertAdjacentHTML(
      "afterbegin",
      `<a class="secondary" download href="${path}/result.json">批次归档</a><a id="afCsv" class="secondary" download href="${path}/afd_comparison.csv">对照表 CSV</a>`,
    );
    const alternatives = (await api("batches")).filter((b) => b.complete && b.method !== data.method);
    if (!alternatives.length || !alive()) return;
    html(
      "afPaired",
      `<div class="bar"><h3>固定原镜单与重算起点</h3><select id="afPeer" aria-label="相同配置的另一批次"><option value="">选取对照批次</option>${alternatives.map((v) => option(v.id, v.id + "　" + modeName(v.method))).join("")}</select></div><div id="afPairGrid"></div>`,
    );
    on(
      "afPeer",
      async () => {
        const peer = $("afPeer").value;
        html("afPairGrid", "");
        if (!peer) return;
        const other = await api("batch/" + peer);
        if (!alive() || $("afPeer").value !== peer) return;
        const [fixed, fresh] = data.method === "fixed_old" ? [data, other] : [other, data];
        const pairs = fixed.rows
          .filter((r) => r.status === "reviewed")
          .map((r) => [
            r,
            fresh.rows.find(
              (v) =>
                v.status === "reviewed" &&
                r.config_digest === v.config_digest &&
                r.scenario_id === v.scenario_id &&
                r.input_id === v.input_id,
            ),
          ]);
        const valid = pairs.filter((r) => r[1]);
        html(
          "afPairGrid",
          valid.length
            ? table(
                ["曲线", "固定镜数", "重算镜数", "固定余量", "重算余量", "固定起点", "重算起点"],
                valid.map(([a, b]) => [
                  esc(a.scenario),
                  int(a.static_online),
                  int(b.static_online),
                  signed(a.static_left, 3),
                  signed(b.static_left, 3),
                  a.static_pass ? pill("通过") : pill("未通过", "bad"),
                  b.static_pass ? pill("通过") : pill("未通过", "bad"),
                ]),
              ) +
                "<p>仅列出共同输入、工况和 AFD 摘要完全相同的静态对照。共匹配 " +
                valid.length +
                " 项，余量单位为 kW/m²。</p>"
            : '<p class="warn">没有配置和限值完全相同的已复核记录。</p>',
        );
      },
      "change",
    );
  }
  return { open, emitter, results, historyView, label, short };
})();
