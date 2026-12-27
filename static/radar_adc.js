/* ---------- 雷达 ADC 信号面板 ----------
 * 数据：GET /api/radar/adc —— 后端用当前雷达目标（距离/横向/速度）合成 FMCW 中频采样。
 * 视图（单张 canvas，约 10Hz 刷新）：
 *   ① I 通道 ADC 时域波形（12bit 计数）
 *   ② 距离谱 Range FFT（dBFS，目标处竖线标注）
 *   ③ 距离-多普勒热力图（x=距离，y=径向速度，圆圈标注目标）
 *   ④ 目标数值表（ID / 距离 / 径向速度 / 方位 / SNR）
 */
(() => {
  const FONT = '"Consolas", "Microsoft YaHei", ui-monospace, monospace';
  const C = {
    bg: "#04070c",
    panel: "rgba(9,17,27,0.72)",
    border: "rgba(70,110,150,0.24)",
    grid: "rgba(90,130,170,0.14)",
    title: "#8fb6d8",
    muted: "#587a96",
    tick: "#5d7f9c",
    wave: "#4fd2ff",
    rangeLine: "#5fe3ff",
    target: "#ffd166",
    text: "#cfe6f7",
  };

  const ST = {
    canvas: null, ctx: null, view: null, hud: null, count: null,
    fetching: false, lastFetch: 0, lastDraw: 0, lastAt: 0, dirty: true,
    data: null, meta: null, targets: [],
    wave: null, range: null, rd: null,
    rdCanvas: null, rdCtx: null, rdImg: null, rdW: 0, rdH: 0, palette: null,
  };

  function buildPalette() {
    const stops = [
      [0.0, 4, 8, 22], [0.18, 12, 32, 96], [0.36, 10, 96, 168], [0.55, 0, 190, 196],
      [0.72, 240, 214, 74], [0.86, 255, 120, 44], [1.0, 255, 250, 235],
    ];
    const lut = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const v = i / 255;
      let k = 0;
      while (k < stops.length - 2 && v > stops[k + 1][0]) k++;
      const a = stops[k], b = stops[k + 1];
      const t = Math.max(0, Math.min(1, (v - a[0]) / Math.max(1e-6, b[0] - a[0])));
      lut[i * 3] = Math.round(a[1] + (b[1] - a[1]) * t);
      lut[i * 3 + 1] = Math.round(a[2] + (b[2] - a[2]) * t);
      lut[i * 3 + 2] = Math.round(a[3] + (b[3] - a[3]) * t);
    }
    return lut;
  }

  function b64ToU8(str) {
    const bin = atob(str || "");
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function buildRdImage() {
    const m = ST.meta, rd = ST.rd;
    if (!m || !rd) return;
    const R = m.range_bins | 0, M = m.n_chirps | 0;
    if (!R || !M || rd.length < R * M) return;
    if (!ST.rdCanvas || ST.rdW !== R || ST.rdH !== M) {
      ST.rdCanvas = document.createElement("canvas");
      ST.rdCanvas.width = R;
      ST.rdCanvas.height = M;
      ST.rdCtx = ST.rdCanvas.getContext("2d");
      ST.rdImg = ST.rdCtx.createImageData(R, M);
      ST.rdW = R;
      ST.rdH = M;
    }
    const lut = ST.palette || (ST.palette = buildPalette());
    const out = ST.rdImg.data;
    // 后端 rd 行 0 = -vmax（fftshift 后），图顶部应为 +vmax → 垂直翻转
    for (let iy = 0; iy < M; iy++) {
      const srcRow = (M - 1 - iy) * R;
      const dst = iy * R * 4;
      for (let ix = 0; ix < R; ix++) {
        const v = rd[srcRow + ix];
        const o = dst + ix * 4;
        out[o] = lut[v * 3];
        out[o + 1] = lut[v * 3 + 1];
        out[o + 2] = lut[v * 3 + 2];
        out[o + 3] = 255;
      }
    }
    ST.rdCtx.putImageData(ST.rdImg, 0, 0);
  }

  function hudText(d) {
    const mode = d.mode || "off";
    const n = (d.targets || []).length;
    const m = d.meta;
    const p = m ? `${m.n_samples}点×${m.n_chirps} · ${m.fs_mhz}MHz` : "";
    if (mode === "off") return "雷达未启用 · 背景噪声";
    const tag = mode === "sim" ? "模拟雷达" : `串口 ${d.port || "?"}`;
    return `${tag} · ${n} 目标 · ${p}`;
  }

  function applyData(d) {
    ST.data = d;
    ST.meta = d.meta || null;
    ST.targets = Array.isArray(d.targets) ? d.targets : [];
    const wu = b64ToU8(d.wave);
    ST.wave = new Int16Array(wu.buffer.slice(0, wu.length & ~1));
    ST.range = b64ToU8(d.range);
    ST.rd = b64ToU8(d.rd);
    if (ST.hud) ST.hud.textContent = hudText(d);
    if (ST.count) ST.count.textContent = String(ST.targets.length);
    buildRdImage();
    ST.lastAt = performance.now() / 1000;
    ST.dirty = true;
  }

  function fetchAdc(now) {
    // 雷达未启用时面板只是静态提示 + 1Hz 合成噪声：拉低到 1 秒一次，
    // 否则会一直以 ~11 次/秒请求 + 30fps 重绘，白占观看端主线程（影响视频上屏帧率）
    const off = !ST.data || ST.data.mode === "off";
    if (ST.fetching || now - ST.lastFetch < (off ? 1.0 : 0.09)) return;
    ST.lastFetch = now;
    ST.fetching = true;
    fetch("/api/radar/adc", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (d && d.meta) applyData(d); })
      .catch(() => {})
      .finally(() => { ST.fetching = false; });
  }

  function panelBg(ctx, x0, y0, x1, y1) {
    ctx.fillStyle = C.panel;
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
  }

  function sectionTitle(ctx, text, right, x0, x1, y) {
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.font = `600 9.5px ${FONT}`;
    ctx.fillStyle = C.title;
    ctx.fillText(text, x0, y);
    if (right) {
      ctx.textAlign = "right";
      ctx.font = `8px ${FONT}`;
      ctx.fillStyle = C.muted;
      ctx.fillText(right, x1, y);
    }
  }

  function shortId(id) {
    const s = String(id || "");
    const i = s.lastIndexOf("-");
    const tail = i >= 0 ? s.slice(i + 1) : s;
    return tail.length > 5 ? tail.slice(-4) : tail;
  }

  function drawTargetMarkers(ctx, meta, x0, x1, y0, y1, kind) {
    const maxR = meta.max_range || 250;
    const vmax = meta.vmax || 32.4;
    const lastX = [-999, -999];     // 距离标签两行错开，避免相邻目标文字重叠
    for (const t of ST.targets) {
      const r = Number(t.range) || 0;
      const px = x0 + Math.max(0, Math.min(1, r / maxR)) * (x1 - x0);
      if (px < x0 - 1 || px > x1 + 1) continue;
      if (kind === "range") {
        ctx.strokeStyle = "rgba(255,209,102,0.55)";
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(px, y0 + 1);
        ctx.lineTo(px, y1 - 1);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = C.target;
        ctx.beginPath();
        ctx.moveTo(px, y0 + 1);
        ctx.lineTo(px - 3.2, y0 + 6);
        ctx.lineTo(px + 3.2, y0 + 6);
        ctx.closePath();
        ctx.fill();
        const label = `${Math.round(r)}m`;
        ctx.font = `7.5px ${FONT}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillStyle = C.target;
        if (px > x0 + 12 && px < x1 - 12) {
          let row = -1;
          if (Math.abs(px - lastX[0]) >= 24) row = 0;
          else if (Math.abs(px - lastX[1]) >= 24) row = 1;
          if (row >= 0) {
            lastX[row] = px;
            ctx.fillText(label, px, y0 + 7 + row * 8);
          }
        }
      } else {
        // 多普勒按 ±vmax 折叠（与真实采样混叠一致）
        let v = Number(t.speed) || 0;
        if (vmax > 0) {
          const span = 2 * vmax;
          v = ((v + vmax) % span + span) % span - vmax;
        }
        const py = y1 - ((v + vmax) / (2 * vmax)) * (y1 - y0);
        ctx.strokeStyle = C.target;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(px, py, 4, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(px - 6, py); ctx.lineTo(px - 2, py);
        ctx.moveTo(px + 2, py); ctx.lineTo(px + 6, py);
        ctx.moveTo(px, py - 6); ctx.lineTo(px, py - 2);
        ctx.moveTo(px, py + 2); ctx.lineTo(px, py + 6);
        ctx.stroke();
        const tag = shortId(t.id);
        if (tag) {
          ctx.font = `7px ${FONT}`;
          ctx.textAlign = "left";
          ctx.textBaseline = "bottom";
          ctx.fillStyle = C.target;
          const tx = px + 6 > x1 - 18 ? px - 16 : px + 6;
          const ty = py - 5 < y0 + 8 ? py + 13 : py - 4;
          ctx.fillText(tag, tx, ty);
        }
      }
    }
  }

  function draw(W, H) {
    const ctx = ST.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const dpr = ST._dpr || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    if (!ST.data || !ST.meta) {
      ctx.fillStyle = C.muted;
      ctx.font = `11px ${FONT}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("等待雷达 ADC 数据…", W / 2, H / 2);
      return;
    }
    const meta = ST.meta;
    const PAD = 8, LM = 34, RM = 8;
    const x0 = PAD + LM, x1 = W - RM;
    const pw = x1 - x0;
    const maxR = meta.max_range || 250;
    const vmax = meta.vmax || 32.4;
    const axisH = 9;

    const waveH = Math.max(34, Math.min(60, Math.round(H * 0.145)));
    const rangeH = Math.max(46, Math.min(82, Math.round(H * 0.195)));
    const rdH = Math.max(56, Math.min(100, Math.round(H * 0.24)));
    let y = 26;     // 顶部预留给 HUD 状态条

    /* 1) 时域波形 */
    sectionTitle(ctx, "ADC 时域波形 · I 通道",
      `${meta.n_samples}点 @ ${meta.fs_mhz}MHz · 1 chirp`, PAD, x1, y + 9);
    y += 12;
    const wy0 = y, wy1 = y + waveH;
    panelBg(ctx, x0, wy0, x1, wy1);
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = 1; k < 4; k++) {
      const yy = Math.round(wy0 + (waveH * k) / 4) + 0.5;
      ctx.moveTo(x0 + 1, yy);
      ctx.lineTo(x1 - 1, yy);
    }
    for (let k = 1; k < 4; k++) {
      const xx = Math.round(x0 + (pw * k) / 4) + 0.5;
      ctx.moveTo(xx, wy0 + 1);
      ctx.lineTo(xx, wy1 - 1);
    }
    ctx.stroke();
    if (ST.wave && ST.wave.length > 1) {
      const w = ST.wave, n = w.length;
      const mid = (wy0 + wy1) / 2;
      const amp = (waveH / 2 - 2) / 2048;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = x0 + (i / (n - 1)) * pw;
        const py = mid - w[i] * amp;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = C.wave;
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }
    ctx.font = `7.5px ${FONT}`;
    ctx.fillStyle = C.tick;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText("+2048", x0 - 3, wy0 + 6);
    ctx.fillText("0", x0 - 3, (wy0 + wy1) / 2);
    ctx.fillText("-2048", x0 - 3, wy1 - 5);
    y = wy1 + 8;

    /* 2) 距离谱 */
    sectionTitle(ctx, "距离谱 Range FFT",
      `0–${Math.round(maxR)}m · ΔR ${Number(meta.range_res || 1).toFixed(2)}m`, PAD, x1, y + 9);
    y += 12;
    const ry0 = y, ry1 = y + rangeH;
    const rPlot1 = ry1 - axisH;
    panelBg(ctx, x0, ry0, x1, rPlot1);
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let d = 50; d < maxR; d += 50) {
      const xx = Math.round(x0 + (d / maxR) * pw) + 0.5;
      ctx.moveTo(xx, ry0 + 1);
      ctx.lineTo(xx, rPlot1 - 1);
    }
    for (let k = 1; k < 3; k++) {
      const yy = Math.round(ry0 + ((rPlot1 - ry0) * k) / 3) + 0.5;
      ctx.moveTo(x0 + 1, yy);
      ctx.lineTo(x1 - 1, yy);
    }
    ctx.stroke();
    if (ST.range && ST.range.length > 1) {
      const r = ST.range, n = r.length;
      const rPlotH = rPlot1 - ry0;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = x0 + (i / (n - 1)) * pw;
        const py = rPlot1 - 1 - (r[i] / 255) * (rPlotH - 2);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = C.rangeLine;
      ctx.lineWidth = 1;
      ctx.stroke();
      // 填充
      ctx.lineTo(x1, rPlot1 - 1);
      ctx.lineTo(x0, rPlot1 - 1);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, ry0, 0, rPlot1);
      grad.addColorStop(0, "rgba(95,227,255,0.30)");
      grad.addColorStop(1, "rgba(95,227,255,0.02)");
      ctx.fillStyle = grad;
      ctx.fill();
    }
    drawTargetMarkers(ctx, meta, x0, x1, ry0, rPlot1, "range");
    // 距离轴刻度
    ctx.font = `7.5px ${FONT}`;
    ctx.fillStyle = C.tick;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let d = 0; d <= maxR + 1; d += 50) {
      const xx = x0 + (d / maxR) * pw;
      if (d === 0) ctx.textAlign = "left";
      else if (d + 50 > maxR + 1) ctx.textAlign = "right";
      else ctx.textAlign = "center";
      ctx.fillText(String(d), xx, rPlot1 + 1);
    }
    ctx.textAlign = "right";
    ctx.fillText("m", x1, rPlot1 + 1);
    y = ry1 + 8;

    /* 3) 距离-多普勒 */
    sectionTitle(ctx, "距离-多普勒 Range-Doppler",
      `±${vmax.toFixed(0)}m/s · Δv ${Number(meta.doppler_res || 1).toFixed(1)}m/s`, PAD, x1, y + 9);
    y += 12;
    const dy0 = y, dy1 = y + rdH;
    const dPlot1 = dy1 - axisH;
    panelBg(ctx, x0, dy0, x1, dPlot1);
    if (ST.rdCanvas) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x0 + 1, dy0 + 1, pw - 2, dPlot1 - dy0 - 2);
      ctx.clip();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(ST.rdCanvas, x0 + 1, dy0 + 1, pw - 2, dPlot1 - dy0 - 2);
      ctx.restore();
    }
    drawTargetMarkers(ctx, meta, x0, x1, dy0 + 1, dPlot1 - 1, "rd");
    // 速度轴
    ctx.font = `7.5px ${FONT}`;
    ctx.fillStyle = C.tick;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`+${Math.round(vmax)}`, x0 - 3, dy0 + 7);
    ctx.fillText("0", x0 - 3, (dy0 + dPlot1) / 2);
    ctx.fillText(`-${Math.round(vmax)}`, x0 - 3, dPlot1 - 5);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let d = 0; d <= maxR + 1; d += 50) {
      const xx = x0 + (d / maxR) * pw;
      if (d === 0) ctx.textAlign = "left";
      else if (d + 50 > maxR + 1) ctx.textAlign = "right";
      else ctx.textAlign = "center";
      ctx.fillText(String(d), xx, dPlot1 + 1);
    }
    ctx.textAlign = "right";
    ctx.fillText("m", x1, dPlot1 + 1);
    y = dy1 + 6;

    /* 4) 目标数值表 */
    const cols = [PAD, PAD + pw * 0.30, PAD + pw * 0.52, PAD + pw * 0.72, PAD + pw * 0.86];
    ctx.textBaseline = "top";
    ctx.font = `600 8px ${FONT}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = "left";
    ctx.fillText("目标", cols[0], y);
    ctx.fillText("距离", cols[1], y);
    ctx.fillText("径向速度", cols[2], y);
    ctx.fillText("方位", cols[3], y);
    ctx.fillText("SNR", cols[4], y);
    ctx.textAlign = "right";
    ctx.fillText(`共 ${ST.targets.length} 个`, x1, y);
    y += 11;
    const maxRows = Math.max(1, Math.floor((H - y - 3) / 12.5));
    if (!ST.targets.length) {
      ctx.font = `9px ${FONT}`;
      ctx.fillStyle = C.muted;
      ctx.textAlign = "left";
      const off = ST.data.mode === "off" ? "雷达未启用（左下角「雷达」选择模拟或串口）" : "当前无雷达目标";
      ctx.fillText(off, cols[0], y + 1);
      return;
    }
    const rows = ST.targets.slice(0, maxRows);
    ctx.font = `9px ${FONT}`;
    for (const t of rows) {
      ctx.fillStyle = C.target;
      ctx.textAlign = "left";
      const id = String(t.id || "");
      ctx.fillText(id.length > 10 ? id.slice(-9) : id, cols[0], y);
      ctx.fillStyle = C.text;
      ctx.fillText(`${Number(t.range || 0).toFixed(1)} m`, cols[1], y);
      ctx.fillText(`${Number(t.speed || 0) >= 0 ? "+" : ""}${Number(t.speed || 0).toFixed(1)} m/s`, cols[2], y);
      ctx.fillText(`${Number(t.bearing || 0) >= 0 ? "+" : ""}${Number(t.bearing || 0).toFixed(1)}°`, cols[3], y);
      ctx.fillText(`${Number(t.snr_db || 0).toFixed(0)} dB`, cols[4], y);
      y += 12.5;
      if (y > H - 8) break;
    }
  }

  function loop() {
    requestAnimationFrame(loop);
    if (!ST.canvas || !ST.view || document.hidden) return;
    const rect = ST.view.getBoundingClientRect();
    if (rect.width < 30 || rect.height < 30) return;
    const now = performance.now() / 1000;
    fetchAdc(now);
    // 雷达未启用且没有新数据时不必 30fps 重绘静态面板
    const off = !ST.data || ST.data.mode === "off";
    if (off && !ST.dirty) return;
    if (now - (ST.lastDraw || 0) < 0.033) return;
    ST.dirty = false;
    ST.lastDraw = now;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ST._dpr = dpr;
    const cw = Math.round(rect.width * dpr), ch = Math.round(rect.height * dpr);
    if (ST.canvas.width !== cw || ST.canvas.height !== ch) {
      ST.canvas.width = cw;
      ST.canvas.height = ch;
    }
    draw(rect.width, rect.height);
  }

  function init() {
    ST.canvas = document.getElementById("radarAdcCanvas");
    ST.view = document.getElementById("radarAdcView");
    ST.hud = document.getElementById("radarAdcHud");
    ST.count = document.getElementById("radarAdcCount");
    if (!ST.canvas || !ST.view) return;
    ST.ctx = ST.canvas.getContext("2d");
    requestAnimationFrame(loop);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
