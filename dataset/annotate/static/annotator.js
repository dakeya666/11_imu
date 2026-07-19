/* IMU + video annotator — interactive frontend */

const LABEL_COLORS = {
  standing: "rgba(31, 119, 180, 0.35)",
  sitting: "rgba(255, 127, 14, 0.35)",
  "lying down": "rgba(44, 160, 44, 0.35)",
  walking: "rgba(214, 39, 40, 0.35)",
};

const LINE_COLORS_ACC = ["#1f77b4", "#ff7f0e", "#2ca02c"];
const LINE_COLORS_GYR = ["#9467bd", "#8c564b", "#e377c2"];

const state = {
  mode: "align",
  session: null,
  alignment: { video_anchor: 0, imu_anchor: 0, offset: 0, confirmed: false },
  segments: [],
  draft: null,
  selectedLabel: "standing",
  files: [],
  fileIndex: 0,
  drag: null,
};

const $ = (id) => document.getElementById(id);

const video = $("video");
const accCanvas = $("accCanvas");
const gyrCanvas = $("gyrCanvas");
const videoTimeline = $("videoTimeline");
const videoPlayhead = $("videoPlayhead");
const videoAnchor = $("videoAnchor");

function setStatus(msg, isError = false) {
  const el = $("status");
  el.textContent = msg;
  el.style.color = isError ? "#c62828" : "#2e7d32";
}

function recomputeOffset() {
  const a = state.alignment;
  a.offset = a.video_anchor - a.imu_anchor;
}

function imuDuration() {
  return state.session?.imu?.duration ?? 0;
}

function videoDuration() {
  return state.session?.video?.duration ?? 0;
}

function imuToVideo(imuT) {
  return imuT + state.alignment.offset;
}

function videoToImu(videoT) {
  return videoT - state.alignment.offset;
}

const MIN_DRAFT_SEC = 0.1;
const DEFAULT_DRAFT_HALF = 2.5;

/** Existing segments as IMU-time intervals [start, end], sorted. */
function occupiedImuIntervals() {
  return state.segments
    .map((seg) => ({
      start: videoToImu(seg.start_video),
      end: videoToImu(seg.end_video),
    }))
    .map((iv) => ({
      start: Math.min(iv.start, iv.end),
      end: Math.max(iv.start, iv.end),
    }))
    .sort((a, b) => a.start - b.start);
}

/** Free gap on IMU timeline that contains imuT, or the gap after the segment containing imuT. */
function freeGapAt(imuT) {
  const dur = imuDuration();
  const occupied = occupiedImuIntervals();
  const gaps = [];
  let cursor = 0;
  for (const iv of occupied) {
    if (iv.start > cursor) gaps.push({ start: cursor, end: iv.start });
    cursor = Math.max(cursor, iv.end);
  }
  if (cursor < dur) gaps.push({ start: cursor, end: dur });

  if (!gaps.length) return null;

  for (const gap of gaps) {
    if (imuT >= gap.start && imuT <= gap.end) return { ...gap };
  }

  for (const iv of occupied) {
    if (imuT > iv.start && imuT < iv.end) {
      return gaps.find((g) => g.start >= iv.end) ?? null;
    }
  }

  return gaps[gaps.length - 1];
}

function clampDraft(start, end, gap) {
  if (!gap) return null;
  let lo = Math.min(start, end);
  let hi = Math.max(start, end);
  lo = Math.max(lo, gap.start);
  hi = Math.min(hi, gap.end);
  if (hi - lo < MIN_DRAFT_SEC) return null;
  return { start_imu: lo, end_imu: hi };
}

function clampDraftInPlace() {
  if (!state.draft) return false;
  const lo = Math.min(state.draft.start_imu, state.draft.end_imu);
  const hi = Math.max(state.draft.start_imu, state.draft.end_imu);
  const mid = (lo + hi) / 2;
  const gap = freeGapAt(mid);
  const clamped = clampDraft(lo, hi, gap);
  if (!clamped) {
    state.draft = null;
    return false;
  }
  state.draft.start_imu = clamped.start_imu;
  state.draft.end_imu = clamped.end_imu;
  return true;
}

function createDraftAt(imuT) {
  const gap = freeGapAt(imuT);
  if (!gap || gap.end - gap.start < MIN_DRAFT_SEC) {
    setStatus("该位置没有可用的未标注区间", true);
    return false;
  }

  let anchor = imuT;
  const occupied = occupiedImuIntervals();
  for (const iv of occupied) {
    if (anchor > iv.start && anchor < iv.end) {
      anchor = iv.end;
      break;
    }
  }
  anchor = Math.max(gap.start, Math.min(gap.end, anchor));

  const half = DEFAULT_DRAFT_HALF;
  let lo = anchor - half;
  let hi = anchor + half;
  if (anchor - gap.start < half) {
    lo = gap.start;
    hi = Math.min(gap.end, gap.start + half * 2);
  } else if (gap.end - anchor < half) {
    hi = gap.end;
    lo = Math.max(gap.start, gap.end - half * 2);
  }

  const clamped = clampDraft(lo, hi, gap);
  if (!clamped) {
    setStatus("该位置没有可用的未标注区间", true);
    return false;
  }
  state.draft = clamped;
  return true;
}

function draftOverlapsOccupied() {
  if (!state.draft) return false;
  const lo = Math.min(state.draft.start_imu, state.draft.end_imu);
  const hi = Math.max(state.draft.start_imu, state.draft.end_imu);
  return occupiedImuIntervals().some((iv) => lo < iv.end && hi > iv.start);
}

function updateMetrics() {
  const a = state.alignment;
  $("videoAnchorVal").textContent = `${a.video_anchor.toFixed(2)}s`;
  $("imuAnchorVal").textContent = `${a.imu_anchor.toFixed(2)}s`;
  $("offsetVal").textContent = `${a.offset.toFixed(2)}s`;
  $("videoTimeLabel").textContent = `${video.currentTime.toFixed(2)}s`;
  $("videoDurationLabel").textContent = `/ ${videoDuration().toFixed(2)}s`;
  if (state.draft) {
    const s = imuToVideo(state.draft.start_imu);
    const e = imuToVideo(state.draft.end_imu);
    $("draftRange").textContent = `${Math.min(s, e).toFixed(2)}s – ${Math.max(s, e).toFixed(2)}s`;
  } else {
    $("draftRange").textContent = "—";
  }
}

function positionOnTimeline(el, timeSec, duration) {
  const pct = duration > 0 ? (timeSec / duration) * 100 : 0;
  el.style.left = `${Math.max(0, Math.min(100, pct))}%`;
}

function resizeCanvases() {
  for (const canvas of [accCanvas, gyrCanvas]) {
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = Math.max(300, Math.floor(rect.width - 2));
    canvas.height = Math.max(160, Math.floor(rect.height - 24));
  }
  drawImu();
}

function drawGrid(ctx, w, h, yMin, yMax) {
  ctx.strokeStyle = "#e9ecef";
  ctx.lineWidth = 1;
  const ySteps = 4;
  for (let i = 0; i <= ySteps; i++) {
    const y = (h * i) / ySteps;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }
  const xSteps = 8;
  for (let i = 0; i <= xSteps; i++) {
    const x = (w * i) / xSteps;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  ctx.fillStyle = "#888";
  ctx.font = "10px sans-serif";
  ctx.fillText(yMax.toFixed(1), 4, 12);
  ctx.fillText(yMin.toFixed(1), 4, h - 4);
}

function drawSeries(ctx, w, h, tArr, series, colors, yMin, yMax) {
  const dur = imuDuration();
  if (!dur || !tArr.length) return;
  const yRange = yMax - yMin || 1;
  const mapX = (t) => (t / dur) * w;
  const mapY = (v) => h - ((v - yMin) / yRange) * h;

  series.forEach((vals, si) => {
    ctx.strokeStyle = colors[si];
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    vals.forEach((v, i) => {
      const x = mapX(tArr[i]);
      const y = mapY(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

function drawVerticalLine(ctx, w, h, imuT, color, width = 2, dash = []) {
  const dur = imuDuration();
  if (dur <= 0) return;
  const x = (imuT / dur) * w;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, h);
  ctx.stroke();
  ctx.restore();
}

function drawRectImu(ctx, w, h, startImu, endImu, fill, stroke = null) {
  const dur = imuDuration();
  if (dur <= 0) return;
  const x0 = (Math.min(startImu, endImu) / dur) * w;
  const x1 = (Math.max(startImu, endImu) / dur) * w;
  ctx.fillStyle = fill;
  ctx.fillRect(x0, 0, x1 - x0, h);
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.strokeRect(x0, 0, x1 - x0, h);
  }
}

function drawImuPlot(canvas, channels, colors, yRef = null) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const imu = state.session?.imu;
  if (!imu) return;

  ctx.clearRect(0, 0, w, h);
  const arrs = channels.map((c) => imu[c]);
  let yMin = Infinity;
  let yMax = -Infinity;
  arrs.flat().forEach((v) => {
    yMin = Math.min(yMin, v);
    yMax = Math.max(yMax, v);
  });
  if (yRef !== null) {
    yMin = Math.min(yMin, yRef - 0.5);
    yMax = Math.max(yMax, yRef + 0.5);
  }
  const pad = (yMax - yMin) * 0.08 || 0.5;
  yMin -= pad;
  yMax += pad;

  drawGrid(ctx, w, h, yMin, yMax);
  if (yRef !== null) {
    const y = h - ((yRef - yMin) / (yMax - yMin)) * h;
    ctx.strokeStyle = "#aaa";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  drawSeries(ctx, w, h, imu.t, arrs, colors, yMin, yMax);

  state.segments.forEach((seg) => {
    const s = videoToImu(seg.start_video);
    const e = videoToImu(seg.end_video);
    drawRectImu(ctx, w, h, s, e, LABEL_COLORS[seg.label] || "rgba(128,128,128,0.3)");
  });

  if (state.draft) {
    drawRectImu(
      ctx,
      w,
      h,
      state.draft.start_imu,
      state.draft.end_imu,
      "rgba(255, 215, 0, 0.4)",
      "#e0a800",
    );
  }

  if (!state.alignment.confirmed || state.mode === "align") {
    drawVerticalLine(ctx, w, h, state.alignment.imu_anchor, "#1f6feb", 3);
  }

  const playImu = videoToImu(video.currentTime);
  if (state.alignment.confirmed) {
    drawVerticalLine(ctx, w, h, playImu, "#d62728", 2);
  }
}

function drawImu() {
  if (!state.session) return;
  drawImuPlot(accCanvas, ["ax", "ay", "az"], LINE_COLORS_ACC, 1.0);
  drawImuPlot(gyrCanvas, ["gx", "gy", "gz"], LINE_COLORS_GYR);
  updateTimelineUi();
}

function updateTimelineUi() {
  const vd = videoDuration();
  positionOnTimeline(videoPlayhead, video.currentTime, vd);
  positionOnTimeline(videoAnchor, state.alignment.video_anchor, vd);
  updateMetrics();
}

function canvasXToImu(canvas, clientX) {
  const rect = canvas.getBoundingClientRect();
  const x = clientX - rect.left;
  const ratio = x / rect.width;
  return Math.max(0, Math.min(imuDuration(), ratio * imuDuration()));
}

function timelineXToVideo(clientX) {
  const rect = videoTimeline.getBoundingClientRect();
  const x = clientX - rect.left;
  const ratio = x / rect.width;
  return Math.max(0, Math.min(videoDuration(), ratio * videoDuration()));
}

function hitDraftEdge(imuT) {
  if (!state.draft) return null;
  const dur = imuDuration();
  const w = accCanvas.width;
  const tol = 10 / w * dur;
  const { start_imu, end_imu } = state.draft;
  const lo = Math.min(start_imu, end_imu);
  const hi = Math.max(start_imu, end_imu);
  if (Math.abs(imuT - lo) < tol) return "left";
  if (Math.abs(imuT - hi) < tol) return "right";
  if (imuT >= lo && imuT <= hi) return "move";
  return null;
}

function renderSegmentList() {
  const ul = $("segmentList");
  ul.innerHTML = "";
  state.segments.forEach((seg, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${seg.label}<br>${seg.start_video.toFixed(1)}–${seg.end_video.toFixed(1)}s</span>`;
    const btn = document.createElement("button");
    btn.textContent = "删";
    btn.onclick = () => {
      state.segments.splice(i, 1);
      renderSegmentList();
      drawImu();
    };
    li.appendChild(btn);
    ul.appendChild(li);
  });
}

function buildLabelButtons() {
  const wrap = $("labelButtons");
  wrap.innerHTML = "";
  (state.session?.labels || []).forEach((label) => {
    const btn = document.createElement("button");
    btn.textContent = label;
    btn.className = state.selectedLabel === label ? "selected" : "";
    btn.onclick = () => {
      state.selectedLabel = label;
      buildLabelButtons();
    };
    wrap.appendChild(btn);
  });
}

function setMode(mode) {
  state.mode = mode;
  $("modeAlign").classList.toggle("active", mode === "align");
  $("modeAnnotate").classList.toggle("active", mode === "annotate");
  $("annotatePanel").classList.toggle("hidden", mode !== "annotate");
  const canvasMode = mode === "align" ? "mode-align" : "mode-annotate";
  accCanvas.className = canvasMode;
  gyrCanvas.className = canvasMode;
  $("modeHint").textContent =
    mode === "align"
      ? "拖动视频与 IMU 上的蓝色锚线，使同一时刻对齐，然后确认。"
      : "单击 IMU 图添加标注框（不可与已有片段重叠），拖动边界调整，选择类别后确认片段。";
  if (mode === "annotate" && !state.alignment.confirmed) {
    setStatus("请先完成对齐", true);
  }
  drawImu();
}

async function loadFiles() {
  const res = await fetch("/api/files");
  const data = await res.json();
  state.files = data.files || [];
  const sel = $("fileSelect");
  sel.innerHTML = "";
  state.files.forEach((f, i) => {
    const opt = document.createElement("option");
    opt.value = f.json;
    opt.textContent = `${f.name}${f.has_video ? "" : " (无视频)"}${f.has_annotations ? " ✓" : ""}`;
    sel.appendChild(opt);
  });
}

async function loadSession(jsonPath) {
  const res = await fetch(`/api/session?json=${encodeURIComponent(jsonPath)}`);
  if (!res.ok) throw new Error(await res.text());
  state.session = await res.json();
  state.alignment = { ...state.session.alignment };
  state.segments = state.session.segments.map((s) => ({ ...s }));
  state.draft = null;
  recomputeOffset();

  if (state.session.video?.url) {
    video.src = state.session.video.url;
  } else {
    video.removeAttribute("src");
  }
  video.currentTime = state.alignment.video_anchor || 0;

  buildLabelButtons();
  renderSegmentList();
  setMode(state.alignment.confirmed ? "annotate" : "align");
  resizeCanvases();
  setStatus(`已加载 ${jsonPath}`);
}

async function saveSession() {
  const payload = {
    source_json: state.session.source_json,
    source_video: state.session.source_video,
    alignment: state.alignment,
    segments: state.segments,
  };
  const res = await fetch("/api/session/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();
  setStatus(`已保存 ${data.saved}`);
}

async function exportCsv() {
  const res = await fetch(
    `/api/session/export?json=${encodeURIComponent(state.session.source_json)}`,
  );
  if (!res.ok) throw new Error(await res.text());
  const text = await res.text();
  const blob = new Blob([text], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = state.session.source_json.replace(".json", "_labeled.csv");
  a.click();
  setStatus("CSV 已下载");
}

function confirmSegment() {
  if (!state.draft) {
    setStatus("请先添加标注框", true);
    return;
  }
  if (!clampDraftInPlace()) {
    setStatus("标注框与已有片段重叠或无效", true);
    return;
  }
  const lo = Math.min(state.draft.start_imu, state.draft.end_imu);
  const hi = Math.max(state.draft.start_imu, state.draft.end_imu);
  if (hi - lo < MIN_DRAFT_SEC) {
    setStatus("片段太短", true);
    return;
  }
  if (draftOverlapsOccupied()) {
    setStatus("标注框不能与已有片段重叠", true);
    return;
  }
  state.segments.push({
    start_video: imuToVideo(lo),
    end_video: imuToVideo(hi),
    label: state.selectedLabel,
  });
  state.draft = null;
  renderSegmentList();
  drawImu();
  setStatus(`已添加 ${state.selectedLabel} 片段`);
}

function setupImuDrag(canvas) {
  canvas.addEventListener("pointerdown", (e) => {
    if (!state.session) return;
    const imuT = canvasXToImu(canvas, e.clientX);
    canvas.setPointerCapture(e.pointerId);

    if (state.mode === "align" && !state.alignment.confirmed) {
      state.drag = { type: "imu-anchor", startImu: imuT };
      state.alignment.imu_anchor = imuT;
      recomputeOffset();
      drawImu();
      return;
    }

    if (state.mode === "annotate" && state.alignment.confirmed) {
      const edge = state.draft ? hitDraftEdge(imuT) : null;
      if (edge) {
        const mid = (state.draft.start_imu + state.draft.end_imu) / 2;
        const gap = freeGapAt(mid);
        state.drag = {
          type: `draft-${edge}`,
          startImu: imuT,
          draft: { ...state.draft },
          gap: gap ? { ...gap } : null,
        };
      } else if (createDraftAt(imuT)) {
        const mid = (state.draft.start_imu + state.draft.end_imu) / 2;
        state.drag = {
          type: "draft-right",
          startImu: imuT,
          draft: { ...state.draft },
          gap: freeGapAt(mid),
        };
        updateMetrics();
        drawImu();
      }
      return;
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!state.drag) return;
    const imuT = canvasXToImu(canvas, e.clientX);

    if (state.drag.type === "imu-anchor") {
      state.alignment.imu_anchor = imuT;
      recomputeOffset();
    } else if (state.drag.type === "draft-left") {
      const gap = state.drag.gap;
      const hi = Math.max(state.draft.start_imu, state.draft.end_imu);
      const clamped = clampDraft(imuT, hi, gap);
      if (clamped) {
        state.draft.start_imu = clamped.start_imu;
        state.draft.end_imu = clamped.end_imu;
      }
    } else if (state.drag.type === "draft-right") {
      const gap = state.drag.gap;
      const lo = Math.min(state.draft.start_imu, state.draft.end_imu);
      const clamped = clampDraft(lo, imuT, gap);
      if (clamped) {
        state.draft.start_imu = clamped.start_imu;
        state.draft.end_imu = clamped.end_imu;
      }
    } else if (state.drag.type === "draft-move") {
      const d = state.drag.draft;
      const gap = state.drag.gap;
      if (!gap) return;
      const lo = Math.min(d.start_imu, d.end_imu);
      const hi = Math.max(d.start_imu, d.end_imu);
      const width = hi - lo;
      const delta = imuT - state.drag.startImu;
      let ns = lo + delta;
      let ne = hi + delta;
      if (ns < gap.start) {
        ns = gap.start;
        ne = ns + width;
      }
      if (ne > gap.end) {
        ne = gap.end;
        ns = ne - width;
      }
      state.draft.start_imu = ns;
      state.draft.end_imu = ne;
    }
    updateMetrics();
    drawImu();
  });

  canvas.addEventListener("pointerup", () => {
    state.drag = null;
  });
}

function setupVideoTimeline() {
  videoTimeline.addEventListener("pointerdown", (e) => {
    if (e.target === videoAnchor) return;
    const vt = timelineXToVideo(e.clientX);
    video.currentTime = vt;
    updateTimelineUi();
  });

  videoAnchor.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    videoAnchor.setPointerCapture(e.pointerId);
    state.drag = { type: "video-anchor" };
  });

  videoAnchor.addEventListener("pointermove", (e) => {
    if (state.drag?.type !== "video-anchor") return;
    const vt = timelineXToVideo(e.clientX);
    state.alignment.video_anchor = vt;
    recomputeOffset();
    positionOnTimeline(videoAnchor, vt, videoDuration());
    updateMetrics();
    drawImu();
  });

  videoAnchor.addEventListener("pointerup", () => {
    if (state.drag?.type === "video-anchor") state.drag = null;
  });
}

function bindUi() {
  $("btnReload").onclick = async () => {
    const json = $("fileSelect").value;
    await loadSession(json);
  };

  $("fileSelect").onchange = async () => {
    await loadSession($("fileSelect").value);
  };

  $("modeAlign").onclick = () => setMode("align");
  $("modeAnnotate").onclick = () => {
    if (!state.alignment.confirmed) {
      setStatus("请先确认对齐", true);
      return;
    }
    setMode("annotate");
  };

  $("btnConfirmAlign").onclick = () => {
    recomputeOffset();
    state.alignment.confirmed = true;
    video.currentTime = state.alignment.video_anchor;
    setMode("annotate");
    setStatus("对齐已确认，可开始标注");
  };

  $("btnResetAlign").onclick = () => {
    state.alignment.confirmed = false;
    state.draft = null;
    setMode("align");
    setStatus("已重置对齐");
  };

  $("btnConfirmSegment").onclick = confirmSegment;
  $("btnCancelDraft").onclick = () => {
    state.draft = null;
    drawImu();
    updateMetrics();
  };

  $("btnSave").onclick = () => saveSession().catch((e) => setStatus(e.message, true));
  $("btnExport").onclick = async () => {
    try {
      await saveSession();
      await exportCsv();
    } catch (e) {
      setStatus(e.message, true);
    }
  };

  $("btnFinishNext").onclick = async () => {
    try {
      await saveSession();
      const idx = state.files.findIndex((f) => f.json === state.session.source_json);
      const next = state.files[idx + 1];
      if (next) {
        $("fileSelect").value = next.json;
        await loadSession(next.json);
        setStatus(`已进入下一个: ${next.name}`);
      } else {
        setStatus("已是最后一个文件");
      }
    } catch (e) {
      setStatus(e.message, true);
    }
  };

  video.addEventListener("timeupdate", () => {
    updateTimelineUi();
    drawImu();
  });

  video.addEventListener("loadedmetadata", updateTimelineUi);

  window.addEventListener("resize", resizeCanvases);
  setupImuDrag(accCanvas);
  setupImuDrag(gyrCanvas);
  setupVideoTimeline();
}

async function init() {
  bindUi();
  await loadFiles();
  const params = new URLSearchParams(window.location.search);
  const json = params.get("json") || (state.files[0]?.json ?? "dataset/xiaobu_2.json");
  if (state.files.length) {
    const idx = state.files.findIndex((f) => f.json === json);
    $("fileSelect").value = state.files[Math.max(0, idx)].json;
  }
  await loadSession($("fileSelect").value || json);
  fetch('http://127.0.0.1:7391/ingest/50b3451a-791b-4ef2-bf99-ef94f990982f',{method:'POST',headers:{'Content-Type':'application/json','X-Debug-Session-Id':'52f9b5'},body:JSON.stringify({sessionId:'52f9b5',location:'annotator.js:init',message:'frontend init',data:{ok:true},timestamp:Date.now(),hypothesisId:'H3',runId:'post-fix'})}).catch(()=>{});
}

init().catch((e) => setStatus(e.message, true));
