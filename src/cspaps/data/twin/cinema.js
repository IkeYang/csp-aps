/* Offline renders and the live console share one signed clock. Film seconds need not equal simulation seconds. */
const Cinema = (() => {
  function bindClock(host, cut, clock, initialFrame) {
    const run = S.id;
    if (
      clock.run !== run ||
      cut.run !== run ||
      clock.id !== cut.id ||
      clock.sha !== S.sig ||
      clock.clock !== cut.clock_sha256 ||
      clock.fps !== cut.fps ||
      clock.frames.length !== cut.fps * cut.duration
    )
      throw Error("影片帧钟与当前仿真不一致");
    function check(frame, key) {
      const b = S.s.branches[key];
      const record = b && at(b, frame.sim_s);
      const c = record && S.s.controls[record.action];
      if (
        !c ||
        record.t !== frame.sim_s ||
        record.action !== frame.action ||
        c.plan !== frame.plan ||
        c.count !== frame.online
      )
        throw Error("影片时刻或镜单与本次回放不符");
    }
    for (const row of clock.frames) {
      check(row, clock.branch);
      if (row.reference) check(row.reference, row.reference.branch);
    }
    const video = host.querySelector("video");
    const jump = host.querySelector("[data-jump]");
    const counter = host.querySelector("output");
    const n = clock.frames.length;
    const frameAt = (t) => T.clamp(Math.floor(t * cut.fps + 1e-5), 0, n - 1);
    const paintClock = () => {
      const ix = frameAt(video.currentTime),
        r = clock.frames[ix];
      counter.dataset.index = ix + 1;
      counter.dataset.time = r.sim_s;
      counter.textContent =
        "帧 " +
        (ix + 1) +
        " / " +
        n +
        "　·　仿真 " +
        r.sim_s +
        " s　·　" +
        (r.reference ? "双窗对照" : titles[clock.branch] || clock.branch);
      jump.disabled = !!video.error || video.readyState < 2 || video.seeking;
      host.querySelector("[data-back-frame]").disabled = ix === 0;
      host.querySelector("[data-next-frame]").disabled = ix >= n - 1;
      const link = host.querySelector("[data-frame-link]");
      link.href = "/?" + new URLSearchParams({ run, view: "movie", clip: cut.id, frame: ix + 1 });
      link.title = "可右键复制当前帧的本机链接";
    };
    ["timeupdate", "seeked", "seeking", "loadeddata", "pause", "ended"].forEach((name) =>
      video.addEventListener(name, paintClock),
    );
    const seek = (ix) => {
      video.pause();
      // Slightly inside the presentation interval, away from a media timebase rounding boundary.
      video.currentTime = (T.clamp(ix, 0, n - 1) + 0.15) / cut.fps;
    };
    host.querySelector("[data-back-frame]").onclick = () => seek(frameAt(video.currentTime) - 1);
    host.querySelector("[data-next-frame]").onclick = () => seek(frameAt(video.currentTime) + 1);
    if (initialFrame != null) {
      const ix = Number(initialFrame) - 1;
      if (Number.isInteger(ix) && ix >= 0 && ix < n) {
        if (video.readyState >= 1) seek(ix);
        else video.addEventListener("loadedmetadata", () => seek(ix), { once: true });
      } else toast("指定帧不在这部影片的范围内", true);
    }
    const bar = host.querySelector(".filmChapters");
    const listed = new Set();
    for (const [ix, r] of clock.frames.entries()) {
      if (listed.has(r.shot)) continue;
      listed.add(r.shot);
      const b = document.createElement("button");
      b.textContent = String(r.shot + 1).padStart(2, "0");
      b.title = (cams[r.camera] || "自定义路径") + " · " + fmt(ix / cut.fps, 1) + " s";
      b.setAttribute("aria-label", "镜头 " + (r.shot + 1) + " " + b.title);
      b.onclick = () => seek(ix);
      bar.append(b);
    }
    function updateShot() {
      const shot = clock.frames[frameAt(video.currentTime)].shot;
      [...bar.children].forEach((b, i) => b.classList.toggle("selected", i === shot));
    }
    video.addEventListener("timeupdate", updateShot);
    updateShot();
    const version = host.querySelector("[data-cut]");
    version.onclick = () => {
      const showCut = version.dataset.cut !== "show",
        t = video.currentTime;
      const playing = !video.paused;
      video.pause();
      jump.disabled = true;
      version.disabled = true;
      video.addEventListener(
        "loadedmetadata",
        () => {
          video.currentTime = Math.min(t, video.duration);
          version.disabled = false;
          if (playing) video.play().catch(fail);
        },
        { once: true },
      );
      version.dataset.cut = showCut ? "show" : "engineering";
      version.textContent = showCut ? "切回工程版" : "预览展示版";
      video.src = "/twin/film/" + run + "/" + cut.id + "/" + version.dataset.cut + ".mp4";
    };
    jump.onclick = guard(() => {
      video.pause();
      if (S.id !== run || S.sig !== cut.sha || video.seeking) throw Error("本次回放已变化或影片正定位");
      const ix = frameAt(video.currentTime),
        r = clock.frames[ix];
      check(r, clock.branch);
      const compare = r.reference?.branch;
      if (compare) check(r.reference, compare);
      if (
        compare &&
        (clock.branch !== "aps" ||
          !["hold", "fixed"].includes(compare) ||
          at(S.s.branches[compare], r.sim_s).t !== r.reference.sim_s)
      )
        throw Error("当前对照时刻无法同步，请检查帧时钟");
      dismiss();
      pause();
      S.spot = null;
      S.fine = null;
      S.mirror = null;
      S.cache = null;
      viewBoth(false);
      switchBranch(clock.branch);
      if (compare) {
        $("sync").value = compare === "fixed" ? "timing" : "plan";
        if (S.s.motion) $("metric").value = "margin";
        if (S.s.pacing) $("metric").value = "temp";
        viewBoth(true);
      }
      go(r.sim_s);
      S.anim++;
      $("camera").value = "free";
      S.camera = T.view(r.eye, r.target, r.fov);
      draw();
      toast("已定位第 " + (ix + 1) + " 帧 · 仿真 " + r.sim_s + " s · " + int(r.online) + " 面在投");
    });
    paintClock();
  }
  function panel(cut, initialFrame) {
    const host = document.createElement("section");
    host.className = "panelBlock filmCard";
    host.dataset.clip = cut.id;
    const base = "/twin/film/" + S.id + "/" + cut.id + "/";
    const links = Object.entries({
      "engineering.mp4": "工程版",
      "show.mp4": "展示版",
      "editable.blend": "可编辑场景",
      "frames.csv": "帧时钟",
    })
      .filter(([k]) => cut.files.includes(k))
      .map(([k, v]) => '<a download href="' + base + k + '">' + v + " ↓</a>")
      .join("");
    host.innerHTML =
      '<div class="bar"><b>' +
      (cut.studio ? "离线工程包　" : "") +
      esc(cut.id) +
      "</b><span>" +
      cut.width +
      " × " +
      (cut.width * 9) / 16 +
      "　·　" +
      cut.fps +
      " fps　·　" +
      cut.duration +
      " s</span></div>" +
      '<video controls playsinline preload="metadata" src="' +
      base +
      'engineering.mp4"></video>' +
      '<div class="bar"><div class="filmSeek"><button data-back-frame disabled aria-label="上一帧" title="上一帧">‹</button><output>核对帧时钟…</output><button data-next-frame disabled aria-label="下一帧" title="下一帧">›</button><a data-frame-link target="_blank" rel="noopener">本帧 ↗</a></div><div class="filmChapters" aria-label="选择镜头"></div></div>' +
      '<div class="bar filmActions"><div class="flex">' +
      links +
      '</div><div class="flex"><button data-cut="engineering" class="secondary">预览展示版</button><button data-jump class="primary" disabled>定位到三维</button></div></div>';
    host.querySelector("video").onerror = () => {
      host.querySelector("output").textContent = "视频暂不可用，请检查成片或使用支持 H.264 的浏览器";
      host.querySelector("[data-jump]").disabled = true;
    };
    api("clock/" + S.id + "/" + cut.id)
      .then((c) => {
        if (host.isConnected) bindClock(host, cut, c, initialFrame);
      })
      .catch((e) => {
        host.querySelector("output").textContent = e.message;
        host.querySelector("[data-cut]").disabled = true;
        host.querySelector("[data-jump]").disabled = true;
      });
    return host;
  }
  function bind(run, request) {
    const root = $("films"),
      btn = $("render"),
      trigger = $("refreshMovies");
    let clock = null,
      ticket = 0;
    const live = () => root.isConnected && run === S.id;
    async function refresh() {
      if (!live()) return;
      const token = ++ticket;
      clearTimeout(clock);
      try {
        const [films, status] = await Promise.all([api("films/" + run), api("status")]);
        if (!live() || token !== ticket) return;
        const active = films.find((x) => x.status === "渲染中");
        const busy = !!status.render || !!active;
        const item = active || films.find((x) => x.status === "完成");
        const capacity = item?.cpu_slots
          ? "<span>" +
            (active ? "渲染中" : "最近成片") +
            "　" +
            (item.gpu_count ? item.gpu_count + " 张 GPU" : "CPU 模式") +
            " · " +
            item.cpu_slots +
            " 个逻辑核上限 · 预留 " +
            fmt(item.reserve_gib, 1) +
            " GiB</span>"
          : "";
        html(
          "filmBudget",
          "<b>离线队列　" +
            (busy ? "占用中" : "空闲") +
            "</b><span>服务可用内存　" +
            (status.available_gib == null ? "未知" : fmt(status.available_gib, 1) + " GiB") +
            "</span>" +
            capacity,
        );
        btn.disabled = busy;
        const cards = all("[data-clip]", root);
        for (const c of cards)
          if (!films.some((x) => x.id === c.dataset.clip && x.status === "完成")) c.remove();
        const completed = films.filter((x) => x.status === "完成");
        const selected = completed.find((x) => x.id === request?.clip);
        if (request?.clip && !selected) toast("本次运行没有该影片，未跳转到其他影片", true);
        const ordered = selected ? [selected, ...completed.filter((x) => x !== selected)] : completed;
        for (const cut of ordered.reverse()) {
          if (!cards.some((c) => c.dataset.clip === cut.id))
            root.prepend(panel(cut, cut === selected ? request.frame : null));
        }
        request = null;
        show("noClips", !films.length);
        const other = films.filter((x) => x.status !== "完成");
        html(
          "filmJobs",
          other
            .map((x) => {
              const label = esc(x.id) + "　·　" + esc(x.status);
              if (x.resumable === false)
                return (
                  "<details><summary>" +
                  label +
                  "　·　旧版场景，仅供诊断</summary><p>" +
                  esc(x.message) +
                  "</p></details>"
                );
              const running = x.status === "渲染中";
              return (
                '<div class="panelBlock"><b>' +
                label +
                "</b><p>" +
                esc(x.message) +
                '</p><button class="secondary" data-film="' +
                x.id +
                '" data-mode="' +
                (running ? "pause" : "resume") +
                '" ' +
                (!running && busy ? "disabled" : "") +
                ">" +
                (running ? "暂停" : "断点续渲") +
                "</button></div>"
              );
            })
            .join(""),
        );
        all("[data-film]", root).forEach(
          (e) =>
            (e.onclick = guard(async () => {
              if (e.dataset.mode === "pause") {
                await api("pause", { id: run, film: e.dataset.film });
                toast("已请求在当前帧完成后暂停");
              } else await queueFilm({ id: run, resume: e.dataset.film });
            })),
        );
        if (busy) clock = setTimeout(refresh, 6000);
      } catch (e) {
        if (!live() || token !== ticket) return;
        btn.disabled = true;
        set("filmBudget", "队列暂时不可用 · " + e.message);
        clock = setTimeout(refresh, 8000);
      }
    }
    btn.disabled = true;
    trigger.onclick = refresh;
    return refresh();
  }
  return { bind };
})();
