const $ = (sel) => document.querySelector(sel);

const VEHICLE = new Set(["car", "motorcycle", "bus", "truck", "bicycle"]);
const SIGN = new Set(["traffic light", "stop sign", "road_sign"]);

let selectedFile = null;
let currentFilter = "all";
let targetsCache = [];
let lastRunning = false;

/* ---------- 输入源切换 ---------- */
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#panel-${btn.dataset.tab}`).classList.add("active");
  });
});

/* ---------- 文件选择与拖放 ---------- */
const dropzone = $("#dropzone");
const fileInput = $("#fileInput");
const uploadBtn = $("#uploadBtn");

const pickFile = (file) => {
  if (!file) return;
  selectedFile = file;
  $("#uploadName").textContent = file.name;
  uploadBtn.disabled = false;
};

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => pickFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => pickFile(e.dataTransfer.files[0]));

/* ---------- 画面推流（WebSocket 低延迟，失败时回退快照轮询） ---------- */
function showStage() {
  $("#emptyState").classList.add("hide");
  if (directActive) {
    $("#feed").classList.remove("on");
    return;
  }
  $("#feed").classList.add("on");
}

let displayFrames = 0;
let displayWinStart = performance.now();
setInterval(() => {
  const el = $("#displayFps");
  const now = performance.now();
  const dt = (now - displayWinStart) / 1000;
  // 按真实窗口时长折算帧率：setInterval 会被主线程抢占（晚触发就把多出来的帧
  // 算进这一格、下一格偏少），直接用计数显示会出现「一会 45 一会 68」的假波动
  if (el) el.textContent = dt > 0.2 ? Math.round(displayFrames / dt) : 0;
  displayFrames = 0;
  displayWinStart = now;
}, 1000);

let ws = null;
let wsReady = false;
let decoding = false;

/* ---------- 显示通道：WebCodecs 异步解码 + MediaStream 播放 ---------- */
const videoEl = $("#video");
// ImageDecoder 在独立线程解 JPEG，不会像 createImageBitmap 那样抢主线程
const canDecode = typeof window.ImageDecoder === "function";
// 解码出的 VideoFrame 直接送进媒体管线，由合成器按时上屏
const TrackGenerator =
  window.MediaStreamTrackGenerator || window.VideoTrackGenerator || null;

let generator = null;
let trackWriter = null;
let inflight = 0;
let lastFrameTs = 0;
let videoOn = false;
let lastVideoTs = 0;

function initVideoTrack() {
  if (!TrackGenerator) return;
  try {
    generator = new TrackGenerator({ kind: "video" });
    trackWriter = generator.writable.getWriter();
    videoEl.srcObject = new MediaStream([generator]);
    videoEl.play().catch(() => {});
  } catch (err) {
    generator = null;
    trackWriter = null;
  }
}
initVideoTrack();

function drawToCanvas(image) {
  const canvas = $("#feed");
  const ctx = canvas.getContext("2d");
  if (canvas.width !== image.displayWidth || canvas.height !== image.displayHeight) {
    canvas.width = image.displayWidth;
    canvas.height = image.displayHeight;
  }
  ctx.drawImage(image, 0, 0);
  showStage();
  displayFrames++;
}

// 视频管线写入失败时彻底退回 canvas，避免画面停在最后一帧
function disableVideoTrack() {
  generator = null;
  trackWriter = null;
  inflight = 0;
  videoOn = false;
  videoEl.classList.remove("on");
  try { videoEl.srcObject = null; } catch (err) {}
}

async function decodeFrame(blob) {
  if (!canDecode) return drawFrame(blob);
  let decoder = null;
  try {
    const data = await blob.arrayBuffer();
    decoder = new ImageDecoder({ data, type: "image/jpeg" });
    const { image } = await decoder.decode();

    if (!trackWriter) {
      drawToCanvas(image);
      image.close();
      return;
    }
    if (inflight >= 1) {
      image.close(); // 上一帧还没进管线，这帧直接丢
      return;
    }

    inflight++;
    let frame = null;
    try {
      // 时间戳是微秒，必须按真实时间递增（单调），否则播放时钟会严重滞后
      lastFrameTs = Math.max(Math.round(performance.now() * 1000), lastFrameTs + 1);
      frame = new VideoFrame(image, { timestamp: lastFrameTs });
    } catch (err) {
      inflight--;
      drawToCanvas(image);
      image.close();
      return;
    }
    image.close();

    const done = () => {
      try { frame.close(); } catch (err) {}
      inflight--;
    };
    const pending = trackWriter.write(frame);
    if (pending && typeof pending.then === "function") {
      pending.then(done, () => { done(); disableVideoTrack(); });
    } else {
      done();
    }
  } catch (err) {
    /* 损坏帧忽略 */
  } finally {
    if (decoder) {
      try { decoder.close(); } catch (err) {}
    }
  }
}

videoEl.addEventListener("playing", () => {
  videoOn = true;
  videoEl.classList.add("on");
  $("#feed").classList.remove("on");
  $("#emptyState").classList.add("hide");
  if (directActive) setSyncUi(true);
});

// 统计真实上屏帧数；卡顿超过 4 秒才判定通道卡住并重建连接
let lastPresentedFrames = -1;
function watchVideoFrames() {
  const tick = (now, meta) => {
    // 主线程忙时 rVFC 回调会被合并（一帧一次的回调少发，实测 60fps 画面回调只有
    // 40~55 次/秒），按回调次数算帧率数字会忽高忽低；用 meta.presentedFrames
    // （浏览器真实上屏帧计数）的增量统计，数字才是真实帧率
    if (meta && typeof meta.presentedFrames === "number") {
      if (lastPresentedFrames >= 0 && meta.presentedFrames > lastPresentedFrames) {
        displayFrames += meta.presentedFrames - lastPresentedFrames;
      }
      lastPresentedFrames = meta.presentedFrames;
    } else {
      displayFrames++;
    }
    lastVideoTs = Date.now();
    if (meta && typeof meta.mediaTime === "number" && relayFrameTs) {
      // relayFrameTs 是「刚送进播放管线」的帧，真正上屏还要排队若干帧；
      // mediaTime 是正在显示那一帧的时间戳。现代浏览器（VideoFrame 时间戳被
      // MediaStreamTrackGenerator/视频元素保留）里 mediaTime 与码流时间同轴，
      // 直接用它才是上屏帧的真实码流时刻。
      // 以前统一用 d=relayFrameTs-mediaTime 的最小值当原点：它把播放管线固有的
      // 最小排队延迟（实测非 0，常为 1~3 帧）算进了上屏时间，presentedTs 整体提前
      // 几十~上百毫秒；行车画面里框就按更晚位置画（近车框偏大、整体偏移）。
      // 只有媒体轴和码流轴起点明显不同（个别浏览器 mediaTime 从 0 开始）时才回退
      // 到「最小差值」估计原点。
      const d = relayFrameTs - meta.mediaTime;
      const sameEpoch = Math.abs(meta.mediaTime - relayFrameTs) < 60;
      let ts;
      if (sameEpoch) {
        mediaOrigin = 0;
        mediaOriginSet = true;
        ts = meta.mediaTime;
      } else {
        if (!mediaOriginSet || d < mediaOrigin) {
          mediaOrigin = d;
          mediaOriginSet = true;
        }
        ts = meta.mediaTime + mediaOrigin;
      }
      if (ts > 0 && ts <= relayFrameTs + 0.05) {
        presentedTs = ts;
        presentedAt = performance.now();
      }
    }
    if (meta && typeof meta.mediaTime === "number" && meta.mediaTime > 0) {
      if (lastPresentedMediaTime > 0 && meta.mediaTime > lastPresentedMediaTime) {
        const fd = meta.mediaTime - lastPresentedMediaTime;
        if (fd > 0.004 && fd < 0.08) {
          presentedFrameDt = presentedFrameDt ? presentedFrameDt * 0.7 + fd * 0.3 : fd;
        }
      }
      lastPresentedMediaTime = meta.mediaTime;
    }
    videoOn = true;
    videoEl.classList.add("on");
    $("#feed").classList.remove("on");
    $("#emptyState").classList.add("hide");
    videoEl.requestVideoFrameCallback(tick);
  };
  if (videoEl.requestVideoFrameCallback) videoEl.requestVideoFrameCallback(tick);
  setInterval(() => {
    // 后台/被遮挡的标签页浏览器会暂停上屏回调，不代表断流，不能触发重连
    if (document.hidden) return;
    if (videoOn && lastVideoTs && Date.now() - lastVideoTs > 4000) {
      videoOn = false;
      videoEl.classList.remove("on");
      // H.264 通道卡住（换源后编码参数变化、解码器报错）时重建连接
      if (!directActive && lastRunning && h264ws) {
        stopH264();
        connectStream();
      }
      return;
    }
    // 真实上屏帧率远低于服务端检测帧率：常见于浏览器没走硬件解码 4K VP9
    //（Trae 内置 Electron 浏览器、关闭硬件加速等），只提示，不反复重连
    if (lastRunning && videoOn && !directActive && h264ws) {
      const disp = Number(($("#displayFps") || {}).textContent) || 0;
      const srv = Number(($("#detectFps") || {}).textContent) || 0;
      if (srv >= 15 && disp > 0 && disp < 8) slowDecodeSec += 1;
      else slowDecodeSec = 0;
      if (slowDecodeSec >= 5 && !slowDecodeHinted) {
        slowDecodeHinted = true;
        showToast("视频解码很慢（约 " + disp + " FPS）：请用 Chrome/Edge 打开页面，或把画质切到 1080p", true);
      }
    }
  }, 1000);
}
watchVideoFrames();

async function drawFrame(blob) {
  // 解码跟不上时直接丢帧，避免延迟堆积
  if (decoding) return;
  decoding = true;
  try {
    const bmp = await createImageBitmap(blob);
    const canvas = $("#feed");
    const ctx = canvas.getContext("2d");
    if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
      canvas.width = bmp.width;
      canvas.height = bmp.height;
    }
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    showStage();
    displayFrames++;
  } catch (err) {
    /* 损坏帧忽略 */
  } finally {
    decoding = false;
  }
}

/* ---------- H.264 通道：WebCodecs VideoDecoder，服务端不画框之外的负担更小 ---------- */
const canVideo = typeof window.VideoDecoder === "function" && !!TrackGenerator;
let h264ws = null;
let h264dec = null;
let h264NeedKey = true;
let h264Format = "annexb";
let slowDecodeSec = 0;
let slowDecodeHinted = false;

function stopH264() {
  if (h264ws) {
    try { h264ws.onclose = null; h264ws.close(); } catch (err) {}
    h264ws = null;
  }
  if (h264dec) {
    try { h264dec.close(); } catch (err) {}
    h264dec = null;
  }
  h264NeedKey = true;
  relayFrameTs = 0;
  // 换源/重连后码流时间轴会重新开始，上屏时间映射必须一起清掉，否则 3D 与
  // 叠框会拿旧原点算出错误时刻
  presentedTs = 0;
  presentedAt = 0;
  mediaOrigin = 0;
  mediaOriginSet = false;
  presentedFrameDt = 0;
  lastPresentedMediaTime = 0;
}

function isKeyChunk(data, format) {
  if (format === "avcc") {
    // 长度前缀：逐个 NAL 看类型，IDR(5)/SPS(7) 视为关键帧
    let i = 0;
    while (i + 5 <= data.length) {
      const len = ((data[i] << 24) | (data[i + 1] << 16) | (data[i + 2] << 8) | data[i + 3]) >>> 0;
      if (!len || i + 4 + len > data.length) break;
      const t = data[i + 4] & 0x1f;
      if (t === 5 || t === 7) return true;
      i += 4 + len;
    }
    return false;
  }
  const n = Math.min(data.length, 200);
  for (let i = 0; i + 3 < n; i++) {
    if (data[i] === 0 && data[i + 1] === 0 && data[i + 2] === 1) {
      const t = data[i + 3] & 0x1f;
      if (t === 5 || t === 7) return true;
    }
  }
  return false;
}

function pushFrame(frame) {
  if (!trackWriter) {
    try { frame.close(); } catch (err) {}
    return false;
  }
  if (inflight >= 1) {
    try { frame.close(); } catch (err) {}
    return false;
  }
  inflight++;
  const done = () => {
    try { frame.close(); } catch (err) {}
    inflight--;
  };
  const pending = trackWriter.write(frame);
  if (pending && typeof pending.then === "function") pending.then(done, done);
  else done();
  return true;
}

function startH264(cfg, sock) {
  h264NeedKey = true;
  slowDecodeSec = 0;
  slowDecodeHinted = false;
  h264Format = cfg.format || (cfg.description ? "avcc" : "annexb");
  h264dec = new VideoDecoder({
    output: (frame) => {
      const fts = frame.timestamp / 1e6;
      // 只有真正送进播放管线的帧才更新对齐时间戳，丢帧时不能提前推进
      if (pushFrame(frame)) relayFrameTs = fts;
    },
    error: () => { h264NeedKey = true; },
  });
  const conf = {
    codec: cfg.codec,
    codedWidth: cfg.w || undefined,
    codedHeight: cfg.h || undefined,
    optimizeForLatency: true,
    hardwareAcceleration: "prefer-hardware",
  };
  const raw = h264Format === "raw";  // VP9/AV1 直通帧：关键帧标记由服务端附带
  if (cfg.description) {
    // 描述块：avcC（H.264/HEVC 的 SPS/PPS）或 av1C（AV1 配置），WebCodecs 配置解码器必需
    const bin = atob(cfg.description);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    conf.description = bytes;
  } else if (!raw) {
    // H.264 Annex-B 裸流：无描述块时按 annexb 解
    conf.avc = { format: "annexb" };
  }
  h264dec.configure(conf);
  sock.onmessage = (ev) => {
    if (typeof ev.data === "string" || !h264dec) return;
    const buf = ev.data;
    const ts = new DataView(buf, 0, 8).getFloat64(0, true);
    let data, key;
    if (raw) {
      // [8 字节时间戳][1 字节关键帧标记][裸帧数据]
      key = new Uint8Array(buf, 8, 1)[0] === 1;
      data = new Uint8Array(buf, 9);
    } else {
      data = new Uint8Array(buf, 8);
      key = isKeyChunk(data, h264Format);
    }
    if (h264NeedKey && !key) return;
    h264NeedKey = false;
    try {
      h264dec.decode(new EncodedVideoChunk({
        type: key ? "key" : "delta",
        timestamp: Math.round(ts * 1e6),
        data,
      }));
    } catch (err) {
      h264NeedKey = true;
    }
  };
}

function connectStream() {
  if (!canVideo) {
    connectFeed();
    return;
  }
  stopH264();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const sock = new WebSocket(`${proto}://${location.host}/ws/stream`);
  h264ws = sock;
  sock.binaryType = "arraybuffer";
  let configured = false;
  sock.onmessage = (ev) => {
    if (typeof ev.data !== "string") return;
    let cfg = {};
    try { cfg = JSON.parse(ev.data); } catch (err) {}
    if (!cfg.codec) {           // 服务端暂无 H.264（图片源或编码器不可用）
      try { sock.close(); } catch (err) {}
      return;
    }
    configured = true;
    // 之前可能因编码配置未就绪退回过 JPEG 通道，现在切回 H.264，关掉多余的连接
    if (ws) {
      try { ws.onclose = null; ws.close(); } catch (err) {}
      ws = null;
      wsReady = false;
    }
    startH264(cfg, sock);
  };
  sock.onerror = () => { try { sock.close(); } catch (err) {} };
  sock.onclose = () => {
    if (h264ws === sock) h264ws = null;
    if (h264dec) {
      try { h264dec.close(); } catch (err) {}
      h264dec = null;
    }
    if (!configured) {
      // 中继模式下服务端只推 H.264、不产 JPEG；编码配置未就绪（刚启动、在线源
      // 解析慢，超过服务端 6 秒等待）时应继续重连，不能退回 /ws/feed
      if (relayActive && !directActive && lastRunning) {
        setTimeout(() => {
          if (!directActive && lastRunning && relayActive && !h264ws) connectStream();
        }, 1000);
        return;
      }
      connectFeed();            // 退回 JPEG 通道
      return;
    }
    setTimeout(() => {
      if (!directActive && lastRunning) connectStream();
    }, 1200);
  };
}

function connectFeed() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
  try {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/feed`);
    ws.binaryType = "blob";
    ws.onopen = () => { wsReady = true; };
    ws.onmessage = (event) => decodeFrame(event.data);
    ws.onerror = () => { try { ws.close(); } catch (err) {} };
    ws.onclose = () => {
      wsReady = false;
      ws = null;
      setTimeout(connectFeed, 1200);
    };
  } catch (err) {
    wsReady = false;
  }
}

async function pumpFallback() {
  while (true) {
    // 中继/直通模式画面走 WebCodecs，服务端根本不产 JPEG；
    // 没有视频源（等待输入源）时也没有快照可拉。两种情况都不轮询：
    // 既省请求，也不会在刷新页面时因为取消在途请求而在控制台刷出 net::ERR_ABORTED。
    const videoMode = !!h264ws || directActive || relayActive;
    let delay = 300;
    if (lastRunning && !videoMode && !wsReady) {
      try {
        const res = await fetch("/api/snapshot?t=" + Date.now(), { cache: "no-store" });
        if (res.status === 204) {
          // 服务端明确表示当前模式不产快照，不要再按 300ms 去敲
          delay = 1000;
        } else if (res.ok) {
          await drawFrame(await res.blob());
          delay = 60;
        }
      } catch (err) {
        /* 暂无画面，稍后重试 */
      }
    }
    await new Promise((resolve) => setTimeout(resolve, delay));
  }
}

/* ---------- RTSP 直通：WebRTC 播原画 + 前端按时间对齐叠框 ---------- */
const overlayEl = $("#overlay");
const overlayCtx = overlayEl.getContext("2d");
const CLR = { vehicle: "#00d68f", person: "#40c4ff", sign: "#ffaa28", plate: "#ffd000" };

let directActive = false;
let whepUrl = "";
let whepPc = null;
let targetsWs = null;
let syncLatency = 250;   // 毫秒：检测坐标相对画面要回退的时间
let clockOffset = 0;     // 服务器时钟 - 浏览器时钟（秒）
const detHistory = [];
// 目标超过 STALE_KEEP 秒没被检测到就开始淡出，满 0.5 秒（STALE_HIDE）后直接不画：
// 丢失目标后框保留 0.5 秒，避免框停在原地等车辆消失。
// 车辆驶出画面后检测到的最后一帧会一直留在 detHistory 里，不按时效过滤，
// 框就会停在车辆消失的位置等下一个快照覆盖。
const STALE_KEEP = 0.3;
const STALE_HIDE = 1.5;
// 车牌框额外外推上限（秒）：和服务端 predict_bbox 一致，别让过期目标越推越歪
// 定义见文件下方 PLATE_LAG_EXTRAP
let relayActive = false;   // GPU 中继：服务端不画框，坐标由前端叠加
/* ---------- 本机/手机摄像头输入（getUserMedia 本地预览 + 上传帧供后端检测 + 前端叠框） ---------- */
let cameraActive = false;
let camStream = null;
let camTimer = null;
let camSending = false;
let camCanvas = null;
let camCtx = null;
let camStartedAt = 0;
let cameraHttpsPort = 0;
let relayFrameTs = 0;      // 最近一个交给播放管线的帧时间戳（秒）
// 「正在上屏」那一帧的码流时间。relayFrameTs 只是刚塞进播放管线的帧，屏幕上
// 真正显示的那一帧还要排队几十到几百毫秒；行车画面整体在动，这段时间差就会
// 变成整幅画面的错位。用 requestVideoFrameCallback 的 mediaTime 校正。
let presentedTs = 0;       // 上屏帧的码流时间（秒）
let presentedAt = 0;       // 上次更新 presentedTs 的本地时刻（performance.now）
let mediaOrigin = 0;       // 播放时间轴与码流时间的固定偏移（取观测最小值）
let mediaOriginSet = false;
let lastMediaTime = 0;
// 实测上屏帧间隔与上一次计入间隔的 mediaTime
let presentedFrameDt = 0;
let lastPresentedMediaTime = 0;
// 叠框取坐标相对上屏帧的额外帧提前量：rVFC 的 mediaTime 已经是当前上屏帧的时刻，
// 再提前一帧反而让框跑到车前面（实测播放中边缘偏差 6.2→4.9px）；只保留下面平滑的稳态滞后补偿
const DISPLAY_LEAD_FRAMES = 0.0;
// 播放器还没显示这一帧：每帧间隔约 1/fps，取半个间隔做亚帧补偿，
// 否则框会对齐到「上一帧」，整体比画面落后 0~2 帧
const FRAME_HALF = 0.008;
// 中继下检测结果插值到显示帧的最远外推（秒）。
// 同时作为过期判断上限：检测连续这么久没更新，就不按速度往外推，只淡出。
const PLATE_LAG_EXTRAP = 0.25;
// 服务端播放时钟版本：坐标已外推到「画面时刻」，前端只做 0~1 帧的线性插值
let relayClock = false;
const RELAY_PICK_FWD = 0.12;   // 只接受不晚于画面 120ms 的快照，更晚的说明要用旧的那条
// 快照时间与画面最多差多少：服务端按码流时钟每帧外推并推送（~40ms 一条），
// 画面与最近快照通常只差 0~2 帧（≤80ms）。原来 50ms 太小，推送稍一抖动
// 就被截断，框停在旧位置等下一帧（表现为追不上车）；放到 120ms 仍远小于
// 一个检测周期（~120ms），不会把外推变成瞎猜。
const RELAY_INTERP_MAX = 0.12;
// 服务端画框模式：正在显示的那一帧对应哪一条检测结果（服务端换算）
const srvDet = { frameTs: 0, lastAsk: 0, detTs: 0, loading: false };

function isSign(cls) {
  return cls === "traffic light" || cls === "stop sign" || cls === "road_sign";
}

function setSyncUi(on) {
  ["#syncTitle", "#syncBox"].forEach((sel) => {
    const el = $(sel);
    if (el) el.hidden = !on;
  });
}

function iceComplete(pc, timeout) {
  return new Promise((resolve) => {
    if (pc.iceGatheringState === "complete") return resolve();
    const done = () => {
      pc.removeEventListener("icegatheringstatechange", check);
      resolve();
    };
    const check = () => { if (pc.iceGatheringState === "complete") done(); };
    pc.addEventListener("icegatheringstatechange", check);
    setTimeout(done, timeout);
  });
}

async function connectWhep(url) {
  const pc = new RTCPeerConnection({ iceServers: [] });
  whepPc = pc;
  pc.addTransceiver("video", { direction: "recvonly" });
  pc.ontrack = (ev) => {
    videoEl.srcObject = ev.streams[0] || new MediaStream([ev.track]);
    videoEl.play().catch(() => {});
  };
  pc.onconnectionstatechange = () => {
    if (!directActive || whepPc !== pc) return;
    if (pc.connectionState === "failed" || pc.connectionState === "disconnected") {
      try { pc.close(); } catch (err) {}
      whepPc = null;
      setTimeout(() => { if (directActive) connectWhep(whepUrl).catch(() => {}); }, 1500);
    }
  };
  await pc.setLocalDescription(await pc.createOffer());
  await iceComplete(pc, 2500);
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/sdp" },
    body: pc.localDescription.sdp,
  });
  if (!res.ok) throw new Error("WHEP 握手失败：" + res.status);
  await pc.setRemoteDescription({ type: "answer", sdp: await res.text() });
}

function connectTargets() {
  if (targetsWs && targetsWs.readyState <= 1) return;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  targetsWs = new WebSocket(`${proto}://${location.host}/ws/targets`);
  targetsWs.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      relayClock = msg.clock === "relay";
      // 暂停/卡顿期间保留暂停帧附近的快照：不追加新时间快照，否则 4 秒后暂停帧
      // 对应的快照被裁剪掉，框会跳到旧/错位目标上。恢复播放后新快照会立即补齐。
      if (isDisplayFrozen()) return;
      if (Array.isArray(msg.frames)) {
        // 播放时钟版本：一次可能带多条快照，按 ts 顺序入队，供按帧对上号
        for (const [ts, targets] of msg.frames) {
          if (typeof ts !== "number" || !Array.isArray(targets)) continue;
          detHistory.push({ ts, clock: "relay", targets });
        }
      } else {
        detHistory.push(msg);
      }
      const refTs = typeof msg.ts === "number"
        ? msg.ts
        : (detHistory.length ? detHistory[detHistory.length - 1].ts : 0);
      const cutoff = refTs - 4;
      while (detHistory.length > 1 && detHistory[0].ts < cutoff) detHistory.shift();
      if (detHistory.length > 400) detHistory.shift();
    } catch (err) {}
  };
  targetsWs.onclose = () => {
    targetsWs = null;
    if (directActive || relayActive || lastRunning) setTimeout(connectTargets, 1000);
  };
}

async function startDirect(url) {
  if (directActive && whepUrl === url && whepPc) return;
  stopDirect();
  directActive = true;
  relayActive = false;
  whepUrl = url;
  detHistory.length = 0;
  // 直通模式下画面由 WebRTC 提供，停掉服务端的图片/视频编码通道
  stopH264();
  if (ws) {
    try { ws.onclose = null; ws.close(); } catch (e) {}
    ws = null;
    wsReady = false;
  }
  disableVideoTrack();          // 直通模式不用 WebCodecs 管道
  videoEl.classList.remove("on");
  $("#feed").classList.remove("on");
  connectTargets();
  tryConnectWhep();
}

async function tryConnectWhep() {
  if (!directActive) return;
  try {
    await connectWhep(whepUrl);
    showMessage("直通模式：WebRTC 原画 + 前端叠框");
  } catch (err) {
    if (whepPc) {
      try { whepPc.close(); } catch (e) {}
      whepPc = null;
    }
    if (!directActive) return;
    showMessage("等待视频流（" + err.message + "），自动重试中…");
    setTimeout(tryConnectWhep, 2500);
  }
}

function stopDirect() {
  directActive = false;
  whepUrl = "";
  if (whepPc) {
    try { whepPc.close(); } catch (err) {}
    whepPc = null;
  }
  if (targetsWs) {
    try { targetsWs.close(); } catch (err) {}
    targetsWs = null;
  }
  detHistory.length = 0;
  overlayEl.classList.remove("on");
  overlayCtx.clearRect(0, 0, overlayEl.width, overlayEl.height);
  setSyncUi(false);
}

function pickAt(tsSec) {
  for (let i = detHistory.length - 1; i >= 0; i--) {
    if (detHistory[i].ts <= tsSec) return detHistory[i];
  }
  return null;
}

// 当前屏幕上正在显示那一帧的码流时间。只要 rVFC 报过上屏帧，就始终以它为准：
// 暂停/缓冲卡住时画面停在旧帧，框也必须停在同一帧的时间上——以前 500ms 后回退到
// relayFrameTs（还在随码流前进）会让框按新帧预测、画在旧画面上，越靠近镜头的车
// 偏移越大（截图里就是整组框提前/放大）；只有还没收到过任何上屏帧时才退回最新帧。
function displayTs() {
  if (presentedTs) return presentedTs;
  return relayFrameTs;
}

// 画面是否冻结（暂停/播放结束/上屏回调长时间未更新说明在缓冲卡住）
function isDisplayFrozen() {
  return presentedTs > 0 && (videoEl.paused || videoEl.ended
    || (presentedAt > 0 && performance.now() - presentedAt > 400));
}

// 中继播放时钟：快照 ts 就是它外推到的画面时刻（服务端按每个码流包外推后推送）。
// 取「不晚于画面」的最新一条：坐标不会跑到车前面，最多落后一个推送间隔（~16ms）。
// 以前取时间最近的一条，画面恰好落在两条快照之间时会选中更晚的那条，框就整体
// 领先画面几十毫秒——所有目标一起偏，车越快偏得越多。
function pickRelay(tsSec) {
  if (!tsSec) return detHistory[detHistory.length - 1] || null;
  if (relayClock && detHistory.length) {
    for (let i = detHistory.length - 1; i >= 0; i--) {
      if (detHistory[i].ts <= tsSec + 0.004) return detHistory[i];
    }
    // 画面比全部快照都旧（刚连上/播放刚重启）：用最早的一条，它离画面最近
    return detHistory[0];
  }
  const lim = tsSec + RELAY_PICK_FWD;
  for (let i = detHistory.length - 1; i >= 0; i--) {
    if (detHistory[i].ts <= lim) return detHistory[i];
  }
  return detHistory[0] || null;
}

// 取包住画面时刻的前后两条快照做线性插值：不再用速度外推，画面帧率再高也平滑。
// 下一帧快照比画面晚太久（推送断档）时不插值，退回旧逻辑保持画面不冻结。
const RELAY_PAIR_MAX_GAP = 0.12;
function pickRelayPair(tsSec) {
  const n = detHistory.length;
  if (!n) return null;
  let i = n - 1;
  while (i >= 0 && detHistory[i].ts > tsSec + 0.004) i--;
  if (i < 0) return { prev: detHistory[0], next: null, alpha: 0 };
  const prev = detHistory[i];
  let next = i + 1 < n ? detHistory[i + 1] : null;
  let alpha = 0;
  if (next && next.ts > prev.ts && next.ts - prev.ts <= RELAY_PAIR_MAX_GAP) {
    alpha = Math.max(0, Math.min(1, (tsSec - prev.ts) / (next.ts - prev.ts)));
  } else {
    next = null;
  }
  return { prev, next, alpha };
}

// 显示层轻量低通：按时间常数平滑框/车牌坐标，压住残留的逐帧抖动。
// 低通对匀速目标有 速度×TAU 的稳态滞后，取坐标时把这部分提前量补回来（见 overlayLoop）
const DISPLAY_SMOOTH = true;
// 平滑时间常数由自动校准动态下发（/api/status.autotune.params.display_smooth_tau）
let displaySmoothTau = 0.028;
const DISPLAY_SMOOTH_MAX_GAP = 0.25;
const displaySmooth = new Map();
// 显示层质量指标采样：每目标保留上一帧显示中心/速度，供抖动/滞后估计与上报
const dispTrack = new Map();
const dispMetric = { lagSum: 0, jitSum: 0, n: 0, lastPost: 0 };

// 服务端画框模式：画面帧是服务端渲染时画上框的那一帧，向服务端要这帧对应的检测时刻。
// 不用固定的 syncLatency 猜延迟——猜大了框跑到车前面，猜小了框落在车后面。
function syncServerDet() {
  const ts = relayFrameTs;
  if (!ts || srvDet.loading) return;
  // 同一帧不重复问；播放卡住时也能定期刷新
  if (Math.abs(ts - srvDet.frameTs) < 0.002 && Date.now() - srvDet.lastAsk < 500) return;
  srvDet.loading = true;
  srvDet.frameTs = ts;
  srvDet.lastAsk = Date.now();
  fetch(`/api/det_ts?frame_ts=${ts.toFixed(4)}`)
    .then((res) => res.json())
    .then((data) => {
      if (typeof data.det_ts === "number") srvDet.detTs = data.det_ts;
    })
    .catch(() => {})
    .finally(() => { srvDet.loading = false; });
}

let overlayDrawn = false;
function overlayLoop() {
  requestAnimationFrame(overlayLoop);
  if ((!directActive && !relayActive && !cameraActive) || !videoEl.videoWidth) {
    // 画面走 canvas 或未就绪时隐藏叠框层，避免残留
    if (overlayEl.classList.contains("on")) {
      overlayEl.classList.remove("on");
      overlayCtx.clearRect(0, 0, overlayEl.width, overlayEl.height);
    }
    overlayDrawn = false;
    return;
  }

  const box = videoEl.getBoundingClientRect();
  if (!box.width || !box.height) return;
  // <video> 用 object-fit: contain 铺满舞台：实际画面是元素框内居中的等比区域（可能有黑边），
  // 叠框必须按这个画面区域对齐，直接用元素框会让框整体错位
  const vw = videoEl.videoWidth || 1;
  const vh = videoEl.videoHeight || 1;
  const fit = Math.min(box.width / vw, box.height / vh);
  const vr = {
    width: vw * fit,
    height: vh * fit,
    left: box.left + (box.width - vw * fit) / 2,
    top: box.top + (box.height - vh * fit) / 2,
  };
  const stage = $("#stage").getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.round(vr.width * dpr);
  const chh = Math.round(vr.height * dpr);
  if (overlayEl.width !== cw || overlayEl.height !== chh) {
    overlayEl.width = cw;
    overlayEl.height = chh;
    overlayEl.style.left = (vr.left - stage.left) + "px";
    overlayEl.style.top = (vr.top - stage.top) + "px";
    overlayEl.style.width = vr.width + "px";
    overlayEl.style.height = vr.height + "px";
  }
  overlayEl.classList.add("on");

  const ctx = overlayCtx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // 直通模式按墙上时钟回退；GPU 中继模式按当前解码帧的时间戳对齐；
  // 服务端画框（H.264 中继）模式下画面已经是服务端渲染帧，直接按这帧
  // 对应的检测时刻取快照，和画面上已画好的框完全重合。
  let wantTs;
  let frozenNow = false;
  if (directActive || cameraActive) {
    wantTs = Date.now() / 1000 + clockOffset - syncLatency / 1000;
  } else if (relayActive) {
    // 播放时钟版本：服务端已经按码流进度把坐标外推好了，前端按
    // 「即将上屏的那一帧」取坐标：rAF 绘制与下一次合成之间画面会前进一帧，
    // presentedTs 仍是上一帧，按实测帧间隔提前一帧；显示低通对运动目标另有
    // 速度×TAU 的稳态滞后，一并提前补回，框才不会整体落在车后面。
    const disp = relayClock ? displayTs() : relayFrameTs;
    // 暂停/缓冲卡住：画面停在 presentedTs 那一帧，不能提前一帧或补平滑提前量，
    // 否则框会按更晚时间的位置画在冻结画面上（近车偏大/偏移最明显）
    frozenNow = isDisplayFrozen();
    const lead = presentedFrameDt > 0.004 && presentedFrameDt < 0.05 ? presentedFrameDt : 1 / 60;
    const smoothLead = DISPLAY_SMOOTH ? displaySmoothTau : 0;
    wantTs = relayClock ? (frozenNow ? disp : disp + lead * DISPLAY_LEAD_FRAMES + smoothLead)
      : (disp ? disp - FRAME_HALF : 0);
  } else {
    syncServerDet();
    // 还没拿到服务端换算结果时不清空画布：画面上服务端已经画好框了，
    // 叠框层只需保持一致，多等一两帧再说
    if (!srvDet.detTs) return;
    wantTs = srvDet.detTs;
  }
  // 播放时钟版本：优先取前后两条快照插值到画面时刻（替代按速度外推，避免速度噪声
  // 变成高频抖动）；没有合适的下一帧时才退回旧的 pickRelay。
  const pair = relayActive && relayClock ? pickRelayPair(wantTs) : null;
  let snap = pair ? pair.prev : (relayActive ? pickRelay(wantTs) : pickAt(wantTs));
  if (!snap) snap = detHistory[detHistory.length - 1];
  const nextSnap = pair ? pair.next : null;
  const interpA = pair ? pair.alpha : 0;
  const items = snap && Array.isArray(snap.targets) ? snap.targets : [];
  // 没有可画的目标且上一帧也没画过框：跳过清屏/重绘。4K 画面下每帧清一次整块
  // 叠框画布会白占观看端主线程，软件合成/远程桌面时会把上屏帧率拖低。
  if (!items.length) {
    if (overlayDrawn) {
      ctx.clearRect(0, 0, vr.width, vr.height);
      overlayDrawn = false;
    }
    return;
  }
  ctx.clearRect(0, 0, vr.width, vr.height);

  const sx = vr.width / videoEl.videoWidth;
  const sy = vr.height / videoEl.videoHeight;
  const k = Math.max(1, vr.width / 1280);

  // 播放时钟版本：权威坐标就是 snap.ts 时刻的位置。
  const clockSnap = relayClock && Array.isArray(snap.targets);
  const dtAll = relayActive ? wantTs - snap.ts : 0;
  // 画面比快照旧（dtAll>0）时按速度补一段；补的上限随检测周期走：快照本身
  // 已外推到它的播放时刻，前端只负责把「画面时刻 - 快照时刻」这段补齐。
  // dtAll<=0（快照比画面新，或时间基准不一致）时不能用负的外推量，直接用
  // 快照坐标——否则算出负 dt 把框往回拉，表现为一直落后车半拍。
  const clockDt = clockSnap && dtAll > 0 ? Math.min(dtAll, RELAY_INTERP_MAX) : 0;
  const nextById = clockSnap && nextSnap && interpA > 0 && Array.isArray(nextSnap.targets)
    ? new Map(nextSnap.targets.map((x) => [x.id, x])) : null;
  const nowMs = performance.now();

  let drewAny = false;
  for (const t of items) {
    // 旧的检测帧基准版本：seen 一直等于检测时刻的条目是已失活的历史轨迹
    if (relayActive && !clockSnap && typeof t.seen === "number" && typeof snap.ts === "number"
        && Math.abs(t.seen - snap.ts) > 0.05) continue;
    // 外推量按「快照时刻 - 被检测时刻」算：快照已外推到 snap.ts，所以这既是
    // 该目标距上次检测多久，也与画面时刻无关，不会因画面往前跑而误判为过期。
    let age = typeof t.age === "number" ? t.age : 0;
    if (relayActive && clockSnap) age = Math.min(Math.max(0, snap.ts - (t.seen || snap.ts)), STALE_HIDE);
    if (age > STALE_HIDE) continue;
    const alpha = age > STALE_KEEP ? Math.max(0.15, 1 - (age - STALE_KEEP) / (STALE_HIDE - STALE_KEEP)) : 1;

    let x = t.bbox[0], y = t.bbox[1], w = t.bbox[2], h = t.bbox[3];
    let plateBbox = Array.isArray(t.plate_bbox) && t.plate_bbox.length === 4 ? t.plate_bbox.slice() : null;
    let plateQuad = Array.isArray(t.plate_quad) && t.plate_quad.length === 4
      ? t.plate_quad.map((p) => [p[0], p[1]]) : null;
    // 用下一帧快照里同一目标的位置做线性插值（车牌按同一插值系数跟上车身）
    const nxt = nextById ? nextById.get(t.id) : null;
    if (nxt && Array.isArray(nxt.bbox) && nxt.bbox.length === 4) {
      const a = interpA;
      x += (nxt.bbox[0] - x) * a;
      y += (nxt.bbox[1] - y) * a;
      w += (nxt.bbox[2] - w) * a;
      h += (nxt.bbox[3] - h) * a;
      if (plateBbox && Array.isArray(nxt.plate_bbox) && nxt.plate_bbox.length === 4) {
        for (let q = 0; q < 4; q++) plateBbox[q] += (nxt.plate_bbox[q] - plateBbox[q]) * a;
      }
      if (plateQuad && Array.isArray(nxt.plate_quad) && nxt.plate_quad.length === 4) {
        for (let q = 0; q < 4; q++) {
          plateQuad[q][0] += (nxt.plate_quad[q][0] - plateQuad[q][0]) * a;
          plateQuad[q][1] += (nxt.plate_quad[q][1] - plateQuad[q][1]) * a;
        }
      }
    }
    // 速度外推只在插值不可用时兜底（快照推送断档，或旧的检测帧对齐模式）。
    // 超过 PLATE_LAG_EXTRAP 说明检测断档，不再按速度外推（越推越歪），只淡出。
    let dx = 0, dy = 0;
    const moveDt = clockSnap ? clockDt : dtAll;
    const allowVel = clockSnap ? (!nextSnap && !nxt) : true;
    if (allowVel && moveDt > 0 && age <= PLATE_LAG_EXTRAP && Array.isArray(t.vel)) {
      const dt = clockSnap ? moveDt : Math.min(moveDt, PLATE_LAG_EXTRAP - age);
      if (dt > 0) {
        // vel 存在但全是 0（目标静止）时也不影响
        dx = t.vel[0] * dt;
        dy = t.vel[1] * dt;
        // 与服务端一致：额外外推位移不超过框尺寸的 15%，速度抖动不会让框乱跳
        const maxDx = w * 0.15, maxDy = h * 0.15;
        dx = Math.max(-maxDx, Math.min(maxDx, dx));
        dy = Math.max(-maxDy, Math.min(maxDy, dy));
      }
    }
    x += dx; y += dy;
    if (plateBbox) { plateBbox[0] += dx; plateBbox[1] += dy; }
    if (plateQuad) for (const p of plateQuad) { p[0] += dx; p[1] += dy; }

    // 显示层轻量低通：同一目标按时间常数向新位置收敛；位置突变（框换了目标）直接跟新
    const rawCx = x + w / 2, rawCy = y + h / 2;
    if (DISPLAY_SMOOTH && clockSnap) {
      const prev = displaySmooth.get(t.id);
      if (prev && nowMs - prev.ms <= DISPLAY_SMOOTH_MAX_GAP * 1000) {
        const dtS = Math.max(0.001, (nowMs - prev.ms) / 1000);
        const cx = x + w / 2, cy = y + h / 2;
        const pcx = prev.x + prev.w / 2, pcy = prev.y + prev.h / 2;
        const jumpOk = Math.hypot(cx - pcx, cy - pcy)
          <= Math.max(w, h, prev.w, prev.h, 1) * 0.8;
        if (jumpOk) {
          const a = 1 - Math.exp(-dtS / displaySmoothTau);
          x = prev.x + (x - prev.x) * a;
          y = prev.y + (y - prev.y) * a;
          w = prev.w + (w - prev.w) * a;
          h = prev.h + (h - prev.h) * a;
          if (plateBbox && Array.isArray(prev.pb) && prev.pb.length === 4) {
            for (let q = 0; q < 4; q++) plateBbox[q] = prev.pb[q] + (plateBbox[q] - prev.pb[q]) * a;
          }
          if (plateQuad && Array.isArray(prev.pq) && prev.pq.length === 4) {
            for (let q = 0; q < 4; q++) {
              plateQuad[q][0] = prev.pq[q][0] + (plateQuad[q][0] - prev.pq[q][0]) * a;
              plateQuad[q][1] = prev.pq[q][1] + (plateQuad[q][1] - prev.pq[q][1]) * a;
            }
          }
        }
      }
      displaySmooth.set(t.id, {
        ms: nowMs, x, y, w, h,
        pb: plateBbox ? plateBbox.slice() : null,
        pq: plateQuad ? plateQuad.map((p) => [p[0], p[1]]) : null,
      });
    }
    // 显示层质量采样（仅运动目标）：显示抖动 = 显示中心相对上一帧速度外推的残差；
    // 显示滞后 = 平滑输出相对「理想位置=raw 按速度回退 tau」的沿运动方向偏差。
    // 由 overlayLoop 汇总后周期上报给自动校准，用于评估 display_smooth_tau 的效果。
    if (DISPLAY_SMOOTH && clockSnap && !frozenNow) {
      const vx = Array.isArray(t.vel) ? Number(t.vel[0]) || 0 : 0;
      const vy = Array.isArray(t.vel) ? Number(t.vel[1]) || 0 : 0;
      const sp = Math.hypot(vx, vy);
      const videoW = videoEl.videoWidth || 1920;
      const srcScale = videoW / 1920;
      if (sp > 60 * srcScale) {
        const scx = x + w / 2, scy = y + h / 2;
        const rec = dispTrack.get(t.id);
        if (rec && nowMs - rec.ms > 1 && nowMs - rec.ms < 150) {
          const dt = (nowMs - rec.ms) / 1000;
          const norm = 1920 / videoW;
          const px = rec.cx + rec.vx * dt;
          const py = rec.cy + rec.vy * dt;
          const resid = Math.hypot(scx - px, scy - py) * norm;
          const idealX = rawCx - vx * displaySmoothTau;
          const idealY = rawCy - vy * displaySmoothTau;
          const ex = scx - idealX, ey = scy - idealY;
          const lagMs = (ex * vx + ey * vy) / Math.max(sp * sp, 1e-6) * 1000;
          if (resid < 80 && Math.abs(lagMs) < 120) {
            dispMetric.jitSum += resid;
            dispMetric.lagSum += Math.abs(lagMs);
            dispMetric.n += 1;
          }
          const ivx = (scx - rec.cx) / dt, ivy = (scy - rec.cy) / dt;
          dispTrack.set(t.id, {
            ms: nowMs, cx: scx, cy: scy,
            vx: rec.vx * 0.6 + ivx * 0.4,
            vy: rec.vy * 0.6 + ivy * 0.4,
          });
        } else {
          dispTrack.set(t.id, { ms: nowMs, cx: scx, cy: scy, vx, vy });
        }
      }
    }

    // 车牌刚体绑定：用最终（外推+插值+低通平滑后）的车辆框重新投影相对位置，
    // 保证黄框与外推后的车身框零相对延迟（不依赖上一帧的绝对车牌坐标）
    const prel = Array.isArray(t.plate_rel) && t.plate_rel.length === 4 ? t.plate_rel : null;
    const pqrel = Array.isArray(t.plate_quad_rel) && t.plate_quad_rel.length === 4 ? t.plate_quad_rel : null;
    if (pqrel) {
      plateQuad = pqrel.map(([u, v]) => [x + u * w, y + v * h]);
      const pxs = plateQuad.map((p) => p[0]);
      const pys = plateQuad.map((p) => p[1]);
      plateBbox = [Math.min(...pxs), Math.min(...pys),
        Math.max(...pxs) - Math.min(...pxs), Math.max(...pys) - Math.min(...pys)];
    } else if (prel) {
      plateBbox = [x + prel[0] * w, y + prel[1] * h, prel[2] * w, prel[3] * h];
      plateQuad = null;
    }

    const bx = x * sx, by = y * sy, bw = w * sx, bh = h * sy;
    // 完全在画面外的框不画（服务端外推/误检可能产生画面外的坐标，
    // canvas 画上去只是白耗性能，用户也看不到）
    if (bx + bw < 0 || bx > vr.width || by + bh < 0 || by > vr.height) continue;
    const radarOnly = !!t.radar_only;
    const color = radarOnly ? "#58e0ff"
      : t.cls === "person" ? CLR.person : isSign(t.cls) ? CLR.sign : CLR.vehicle;
    drewAny = true;

    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, 2 * k);
    ctx.setLineDash(radarOnly ? [Math.max(4, 7 * k), Math.max(3, 5 * k)] : []);
    ctx.strokeRect(bx, by, bw, bh);
    ctx.setLineDash([]);

    if (plateQuad) {
      ctx.strokeStyle = CLR.plate;
      ctx.lineWidth = Math.max(2, 1.6 * k);
      ctx.beginPath();
      plateQuad.forEach(([qx, qy], i) => {
        const X = qx * sx, Y = qy * sy;
        if (i === 0) ctx.moveTo(X, Y);
        else ctx.lineTo(X, Y);
      });
      ctx.closePath();
      ctx.stroke();
    } else if (plateBbox) {
      const [px, py, pw, ph] = plateBbox;
      ctx.strokeStyle = CLR.plate;
      ctx.lineWidth = Math.max(2, 1.6 * k);
      ctx.strokeRect(px * sx, py * sy, pw * sx, ph * sy);
    }

    const radarKmh = t.radar_speed != null ? Math.round(t.radar_speed * 3.6) : null;
    const radarTag = t.radar_id != null
      ? ` ${Number(t.radar_dist || 0).toFixed(0)}m ${radarKmh >= 0 ? "+" : ""}${radarKmh}km/h`
      : "";
    const label = radarOnly
      ? `雷达 #${t.radar_id}${radarTag}`
      : `${t.label || t.cls} #${t.id}${radarTag}`;
    const fs = Math.round(13 * k);
    ctx.font = `${fs}px "Microsoft YaHei", system-ui, sans-serif`;
    const tw = ctx.measureText(label).width + 10;
    const lh = fs + 8;
    const ly = Math.max(0, by - lh);
    ctx.fillStyle = color;
    ctx.globalAlpha = alpha * 0.9;
    ctx.fillRect(bx, ly, tw, lh);
    ctx.globalAlpha = alpha;
    ctx.fillStyle = "#0a0f14";
    ctx.textBaseline = "middle";
    ctx.fillText(label, bx + 5, ly + lh / 2);

    if (t.plate) {
      const ptxt = t.plate;
      const pw2 = ctx.measureText(ptxt).width + 12;
      ctx.fillStyle = CLR.plate;
      ctx.fillRect(bx, by + bh, pw2, lh);
      ctx.fillStyle = "#0a0f14";
      ctx.fillText(ptxt, bx + 6, by + bh + lh / 2);
    }
    ctx.globalAlpha = 1;
  }
  if (clockSnap && displaySmooth.size) {
    for (const [id, rec] of displaySmooth) {
      if (nowMs - rec.ms > 400) displaySmooth.delete(id);
    }
  }
  if (dispTrack.size) {
    for (const [id, rec] of dispTrack) {
      if (nowMs - rec.ms > 400) dispTrack.delete(id);
    }
  }
  // 周期上报显示层指标（每 2s，累计足够样本后发送）
  if (dispMetric.n >= 20 && nowMs - dispMetric.lastPost >= 2000) {
    const payload = {
      display: {
        lag_ms: dispMetric.lagSum / dispMetric.n,
        jitter_px: dispMetric.jitSum / dispMetric.n,
        n: dispMetric.n,
      },
    };
    dispMetric.lagSum = 0;
    dispMetric.jitSum = 0;
    dispMetric.n = 0;
    dispMetric.lastPost = nowMs;
    fetch("/api/autotune/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).catch(() => {});
  }
  overlayDrawn = drewAny;
}
requestAnimationFrame(overlayLoop);

const syncRangeEl = $("#syncRange");
if (syncRangeEl) {
  syncRangeEl.addEventListener("input", (event) => {
    syncLatency = Number(event.target.value);
    const valEl = $("#syncVal");
    if (valEl) valEl.textContent = syncLatency + " ms";
  });
}

function startFeed() {
  showStage();
  if (directActive) return;
  if (!generator) initVideoTrack();   // 直通模式会拆掉媒体管线，退出后要重建
  connectStream();
}

pumpFallback();

/* ---------- 显示分辨率选择（点击「分辨率」卡片切换） ---------- */
const DISPLAY_QUALITIES = [
  { value: "auto", label: "自动 · 最高画质" },
  { value: "1080p", label: "1080p" },
  { value: "720p", label: "720p 流畅" },
  { value: "480p", label: "480p 省流" },
];
let displayQuality = "auto";
const statResBox = $("#statResBox");
const qualityMenu = $("#qualityMenu");

function renderQualityMenu() {
  if (!qualityMenu) return;
  qualityMenu.innerHTML = `<div class="quality-menu-title">显示分辨率</div>` + DISPLAY_QUALITIES.map((q) =>
    `<button type="button" data-quality="${q.value}" class="${q.value === displayQuality ? "active" : ""}">${q.label}</button>`
  ).join("");
  if (statResBox) {
    const cur = (DISPLAY_QUALITIES.find((q) => q.value === displayQuality) || {}).label || displayQuality;
    statResBox.title = `显示分辨率：${cur}（点击切换）`;
  }
}
function closeQualityMenu() {
  if (!qualityMenu) return;
  qualityMenu.hidden = true;
  if (statResBox) statResBox.classList.remove("menu-open");
}
renderQualityMenu();
if (statResBox && qualityMenu) {
  statResBox.addEventListener("click", (event) => {
    event.stopPropagation();
    const open = qualityMenu.hidden;
    qualityMenu.hidden = !open;
    statResBox.classList.toggle("menu-open", open);
  });
  statResBox.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      const open = qualityMenu.hidden;
      qualityMenu.hidden = !open;
      statResBox.classList.toggle("menu-open", open);
    } else if (event.key === "Escape") {
      closeQualityMenu();
    }
  });
  qualityMenu.addEventListener("click", (event) => {
    event.stopPropagation();
    const btn = event.target.closest("button[data-quality]");
    if (!btn) return;
    displayQuality = btn.dataset.quality;
    renderQualityMenu();
    closeQualityMenu();
    const cur = (DISPLAY_QUALITIES.find((q) => q.value === displayQuality) || {}).label || displayQuality;
    showToast(`显示分辨率：${cur}${lastRunning ? "（重新开始播放后生效）" : ""}`);
  });
  document.addEventListener("click", closeQualityMenu);
}

uploadBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  if (cameraActive) await stopCamera(true);
  uploadBtn.disabled = true;
  uploadBtn.textContent = "上传中...";
  try {
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("quality", displayQuality);
    form.append("codec", canVideo ? "h264" : "jpeg");
    const res = await fetch("/api/upload", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || "上传失败");
    await startFeed();
  } catch (err) {
    showMessage(err.message, true);
  } finally {
    uploadBtn.textContent = "上传并分析";
    uploadBtn.disabled = !selectedFile;
  }
});

async function startSource(payload) {
  if (cameraActive) await stopCamera(true);
  payload.quality = displayQuality;
  payload.codec = canVideo ? "h264" : "jpeg";
  try {
    const res = await fetch("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error((await res.json()).detail || "启动失败");
    await startFeed();
  } catch (err) {
    showMessage(err.message, true);
  }
}

$("#pathBtn").addEventListener("click", () => {
  const path = $("#pathInput").value.trim();
  if (!path) return showMessage("请输入视频或图片的绝对路径", true);
  startSource({ source_type: "file", path });
});

$("#rtspBtn").addEventListener("click", () => {
  const url = $("#rtspInput").value.trim();
  const passthrough = $("#passthroughChk").checked;
  if (!url && !passthrough) return showMessage("请输入 RTSP 地址", true);
  startSource({ source_type: "rtsp", path: url, passthrough });
});

$("#webBtn").addEventListener("click", () => {
  const url = $("#webInput").value.trim();
  if (!url) return showMessage("请输入在线视频链接", true);
  startSource({ source_type: "web", path: url });
});

/* ---------- 摄像头输入：getUserMedia 本地预览 + 上传帧检测 + 前端叠框 ---------- */
const camHintEl = $("#cameraHint");

function setCameraHint(html, isErr = false) {
  if (!camHintEl) return;
  camHintEl.innerHTML = html;
  camHintEl.classList.toggle("err", !!isErr);
}

function cameraSupported() {
  return !!(window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

function cameraHttpsUrl() {
  if (!cameraHttpsPort) return "";
  const host = location.hostname;
  return `https://${host}:${cameraHttpsPort}${location.pathname}${location.search || ""}`;
}

async function ensureHttpsPort() {
  if (cameraHttpsPort) return cameraHttpsPort;
  try {
    const res = await fetch("/api/status", { cache: "no-store" });
    const st = await res.json();
    cameraHttpsPort = Number(st.https_port) || 0;
  } catch (err) {}
  return cameraHttpsPort;
}

function cameraInsecureHint() {
  const url = cameraHttpsUrl();
  if (url) {
    return `当前地址 ${location.protocol}//${location.host} 不是安全环境，手机浏览器不允许调用摄像头。<br>`
      + `请改用 <a href="${url}" target="_blank" rel="noopener">${url}</a>`
      + `（或点下方「打开 HTTPS 页面」）。<br>`
      + `出现证书警告时：Android Chrome 点「高级 → 继续前往」，iOS Safari 点「显示详细信息 → 访问此网站」，`
      + `然后点「开启摄像头分析」并允许摄像头权限。`;
  }
  return "当前页面不是安全环境（需要 HTTPS 或 localhost），浏览器不允许调用摄像头。请确认服务端已启用 HTTPS（默认端口 8443）。";
}

function syncCameraInsecureUi() {
  const ok = cameraSupported();
  const startBtn = $("#cameraBtn");
  const httpsBtn = $("#cameraHttpsBtn");
  if (!ok && !cameraActive) {
    const url = cameraHttpsUrl();
    if (httpsBtn) httpsBtn.hidden = !url;
    if (startBtn) startBtn.hidden = !!url;
    setCameraHint(cameraInsecureHint(), true);
  } else if (ok && !cameraActive) {
    if (httpsBtn) httpsBtn.hidden = true;
    if (startBtn) startBtn.hidden = false;
  }
}

async function refreshCameras() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  const sel = $("#cameraSelect");
  if (!sel) return;
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cur = sel.value;
    const cams = devs.filter((d) => d.kind === "videoinput");
    sel.innerHTML = `<option value="">默认摄像头（优先后置）</option>` +
      cams.map((d, i) => `<option value="${escapeHtml(d.deviceId)}">${escapeHtml(d.label || ("摄像头 " + (i + 1)))}</option>`).join("");
    if (cur && [...sel.options].some((o) => o.value === cur)) sel.value = cur;
  } catch (err) {}
}

async function acquireCamera() {
  const sel = $("#cameraSelect");
  const devId = sel ? sel.value : "";
  const base = devId ? { deviceId: { exact: devId } } : { facingMode: { ideal: "environment" } };
  const video = Object.assign({ width: { ideal: 1280 }, height: { ideal: 720 } }, base);
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video });
  } catch (err) {
    if (err && ["OverconstrainedError", "NotFoundError", "ConstraintNotSatisfiedError"].includes(err.name)) {
      return await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
    }
    throw err;
  }
}

async function sendCamFrame() {
  if (!cameraActive || camSending || !videoEl.videoWidth || document.hidden) return;
  camSending = true;
  try {
    const vw = videoEl.videoWidth, vh = videoEl.videoHeight;
    const tw = Math.min(vw, 1280);
    const th = Math.max(2, Math.round((vh * tw) / vw));
    if (!camCanvas) {
      camCanvas = document.createElement("canvas");
      camCtx = camCanvas.getContext("2d");
    }
    if (camCanvas.width !== tw || camCanvas.height !== th) {
      camCanvas.width = tw;
      camCanvas.height = th;
    }
    camCtx.drawImage(videoEl, 0, 0, tw, th);
    const blob = await new Promise((resolve) => camCanvas.toBlob(resolve, "image/jpeg", 0.72));
    if (!blob || !cameraActive) return;
    await fetch("/api/camera/frame", {
      method: "POST",
      headers: { "Content-Type": "image/jpeg" },
      body: blob,
      cache: "no-store",
    });
  } catch (err) {
    /* 单帧上传失败忽略，下个周期重试 */
  } finally {
    camSending = false;
  }
}

function startCamUpload() {
  if (camTimer) clearInterval(camTimer);
  camTimer = setInterval(sendCamFrame, 100);   // ~10fps 上传检测，本地预览保持摄像头原始帧率
}

async function startCamera() {
  await ensureHttpsPort();
  if (!cameraSupported()) {
    const url = cameraHttpsUrl();
    syncCameraInsecureUi();
    if (url && location.protocol !== "https:") {
      showMessage("正在切换到 HTTPS 页面以启用摄像头…");
      location.href = url;
      return;
    }
    showMessage("当前页面无法调用摄像头（需 HTTPS 或 localhost）", true);
    return;
  }
  if (cameraActive) return;
  const btn = $("#cameraBtn");
  btn.disabled = true;
  btn.textContent = "正在开启...";
  try {
    const stream = await acquireCamera();
    camStream = stream;
    // 停掉后端推流通道（H.264 / JPEG），画面改用本地摄像头预览
    stopH264();
    if (ws) {
      try { ws.onclose = null; ws.close(); } catch (err) {}
      ws = null;
      wsReady = false;
    }
    disableVideoTrack();
    if (directActive) stopDirect();
    cameraActive = true;
    camStartedAt = performance.now();
    videoEl.srcObject = stream;
    videoEl.classList.add("on");
    $("#feed").classList.remove("on");
    $("#emptyState").classList.add("hide");
    videoEl.play().catch(() => {});
    detHistory.length = 0;
    setSyncUi(true);
    overlayEl.classList.remove("on");
    connectTargets();
    startCamUpload();
    const res = await fetch("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_type: "camera", path: "" }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || "启动失败");
    await refreshCameras();
    // 开启后隐藏「开启」按钮，只保留「关闭」；避免手机上两个按钮同时出现误点
    btn.hidden = true;
    const stopBtnEl = $("#cameraStopBtn");
    if (stopBtnEl) {
      stopBtnEl.hidden = false;
      stopBtnEl.disabled = false;
    }
    const opt = $("#cameraSelect").selectedOptions[0];
    const label = opt ? opt.textContent : "默认摄像头";
    setCameraHint(`摄像头已开启：${escapeHtml(label)}（本地预览 + 后端检测/车牌/雷达）· 框比画面慢可用「直通同步偏移」校正`);
  } catch (err) {
    await stopCamera(true);
    const name = err && err.name;
    const msg = name === "NotAllowedError" || name === "SecurityError"
      ? "摄像头权限被拒绝：请在浏览器地址栏允许摄像头访问后重试"
      : name === "NotFoundError" || name === "DevicesNotFoundError"
        ? "未找到摄像头设备"
        : name === "NotReadableError"
          ? "摄像头被其他程序占用，请关闭后重试"
          : (err.message || "摄像头启动失败");
    setCameraHint(escapeHtml(msg), true);
    showMessage(msg, true);
    try { await fetch("/api/stop", { method: "POST" }); } catch (e2) {}
  } finally {
    if (!cameraActive) {
      btn.disabled = false;
      btn.textContent = "开启摄像头分析";
      syncCameraInsecureUi();
    }
  }
}

async function stopCamera(silent) {
  const was = cameraActive;
  cameraActive = false;
  if (camTimer) { clearInterval(camTimer); camTimer = null; }
  camSending = false;
  if (camStream) {
    camStream.getTracks().forEach((t) => { try { t.stop(); } catch (err) {} });
    camStream = null;
  }
  try { videoEl.pause(); } catch (err) {}
  try { videoEl.srcObject = null; } catch (err) {}
  videoEl.classList.remove("on");
  overlayEl.classList.remove("on");
  overlayCtx.clearRect(0, 0, overlayEl.width, overlayEl.height);
  detHistory.length = 0;
  setSyncUi(false);
  if (targetsWs) {
    try { targetsWs.onclose = null; targetsWs.close(); } catch (err) {}
    targetsWs = null;
  }
  const stopBtnEl = $("#cameraStopBtn");
  if (stopBtnEl) {
    stopBtnEl.hidden = true;
    stopBtnEl.disabled = true;
  }
  const startBtnEl = $("#cameraBtn");
  if (startBtnEl) {
    startBtnEl.disabled = false;
    startBtnEl.textContent = "开启摄像头分析";
  }
  syncCameraInsecureUi();
  if (was) {
    if (!silent) {
      try { await fetch("/api/stop", { method: "POST" }); } catch (err) {}
      showMessage("摄像头已关闭");
    }
    if (cameraSupported()) {
      setCameraHint("摄像头已关闭。点击「开启摄像头分析」可重新使用本机/手机摄像头。");
    }
  }
}

$("#cameraBtn").addEventListener("click", startCamera);
$("#cameraHttpsBtn")?.addEventListener("click", () => {
  const url = cameraHttpsUrl();
  if (url) location.href = url;
});
$("#cameraStopBtn").addEventListener("click", () => stopCamera(false));
$("#cameraSelect").addEventListener("change", async () => {
  if (!cameraActive) return;
  try {
    const old = camStream;
    const stream = await acquireCamera();
    camStream = stream;
    videoEl.srcObject = stream;
    videoEl.play().catch(() => {});
    if (old) old.getTracks().forEach((t) => { try { t.stop(); } catch (err) {} });
    await refreshCameras();
  } catch (err) {
    showMessage("切换摄像头失败：" + err.message, true);
  }
});
document.querySelector('.tab[data-tab="camera"]')?.addEventListener("click", async () => {
  await ensureHttpsPort();
  refreshCameras();
  syncCameraInsecureUi();
});
refreshCameras();
ensureHttpsPort().then(() => syncCameraInsecureUi());

$("#stopBtn").addEventListener("click", async () => {
  if (cameraActive) {
    await stopCamera(false);
    return;
  }
  await fetch("/api/stop", { method: "POST" });
});

$("#fsBtn").addEventListener("click", () => {
  const stage = $("#stage");
  if (!document.fullscreenElement) {
    stage.requestFullscreen?.();
  } else {
    document.exitFullscreen?.();
  }
});

/* ---------- 筛选 ---------- */
document.querySelectorAll(".filter").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".filter").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentFilter = btn.dataset.filter;
    renderTargets();
  });
});

/* ---------- 状态轮询 ---------- */
// 刷新：双箭头环形刷新（Lucide refresh-cw 风格），升级：圆圈上箭头
const ICON_REFRESH =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"/><path d="M16 16h5v5"/></svg>';
const ICON_UPGRADE =
  '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 16V8"/><path d="M8.5 11.5 12 8l3.5 3.5"/></svg>';
const MODEL_NAMES = { det: "物体检测", pdet: "车牌检测", rec: "车牌识别" };

function showMessage(msg, isError = false) {
  const el = $("#statusMsg");
  el.textContent = msg || "";
  el.classList.toggle("error", !!isError);
}

function formatDuration(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function groupOf(t) {
  if (t.cls === "person") return "person";
  if (SIGN.has(t.cls)) return "sign";
  if (VEHICLE.has(t.cls)) return "vehicle";
  return "vehicle";
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function renderTargets() {
  const list = $("#targetList");
  const visible = targetsCache.filter(
    (t) => currentFilter === "all" || groupOf(t) === currentFilter
  );
  $("#targetCount").textContent = targetsCache.length;

  if (!visible.length) {
    list.innerHTML = `<div class="list-empty">${targetsCache.length ? "当前筛选下无目标" : "暂无目标"}</div>`;
    return;
  }

  list.innerHTML = visible
    .map((t) => {
      const group = groupOf(t);
      const text = t.plate
        ? `<span class="plate">${escapeHtml(t.plate)}</span>` +
          (t.plate_conf ? `<span class="plate-conf">${Math.round(t.plate_conf * 100)}%</span>` : "")
        : `<span class="plate none">${t.radar_only ? "雷达辅助目标" : "车牌未识别"}</span>`;
      // 车牌小图在左，识别文字在右；图片 404 时自动隐藏，只留文字
      const fix = t.plate_img && !t.radar_only
        ? `<button class="plate-fix" data-tid="${t.id}" title="纠正车牌并上报云端学习">纠错</button>`
        : "";
      const plate = t.radar_only
        ? text
        : (t.plate && t.plate_img
          ? `<div class="plate-row">
               <img class="plate-img" src="/api/plate/${t.id}?v=${encodeURIComponent(t.plate)}"
                    alt="车牌" loading="lazy" onerror="this.remove()">
               ${text}
               ${fix}
             </div>`
          : (t.plate_img ? `<div class="plate-row">${text}${fix}</div>` : text));
      const radarKmh = t.radar_speed != null ? Math.round(t.radar_speed * 3.6) : null;
      const radarBlock = t.radar_id != null
        ? `<div class="meta radar-meta">
             <span>雷达 <b>#${escapeHtml(String(t.radar_id))}</b></span>
             <span>距离 <b>${Number(t.radar_dist || 0).toFixed(1)} m</b></span>
             <span>速度 <b>${radarKmh != null ? (radarKmh >= 0 ? "+" : "") + radarKmh + " km/h" : "--"}</b></span>
           </div>
           <div class="meta radar-meta">
             <span>坐标 <b>X ${Number(t.radar_x || 0).toFixed(1)} m · Y ${Number(t.radar_y || 0).toFixed(1)} m</b></span>
           </div>`
        : "";
      return `
        <div class="target ${group} ${t.active ? "" : "inactive"}">
          <div class="target-head">
            <span class="tid">#${t.id}</span>
            <span class="tlabel">${escapeHtml(t.label)}</span>
            <span class="tconf">${t.radar_only ? "RADAR" : Math.round(t.conf * 100) + "%"}</span>
          </div>
          ${plate}
          ${radarBlock}
          <div class="meta">
            <span>x <b>${Math.round(t.bbox[0])}</b></span>
            <span>y <b>${Math.round(t.bbox[1])}</b></span>
            <span>w <b>${Math.round(t.bbox[2])}</b></span>
            <span>h <b>${Math.round(t.bbox[3])}</b></span>
          </div>
          <div class="meta">
            <span>中心 <b>(${Math.round(t.center[0])}, ${Math.round(t.center[1])})</b></span>
            <span>持续 <b>${t.duration.toFixed(1)}s</b></span>
          </div>
        </div>`;
    })
    .join("");
}

let lastFlowHtml = "";
function renderPipelineTiming(pt) {
  const list = $("#flowList");
  const totalEl = $("#flowTotal");
  if (!list) return;
  const stages = pt && Array.isArray(pt.stages) ? pt.stages : [];
  const detailGroups = pt && Array.isArray(pt.detail_groups) ? pt.detail_groups : [];
  const hasAny = stages.some((s) => s && typeof s.ms === "number" && isFinite(s.ms));
  if (!stages.length || !hasAny) {
    if (lastFlowHtml !== "empty") {
      list.innerHTML = '<div class="flow-empty">等待数据…</div>';
      lastFlowHtml = "empty";
    }
    if (totalEl) totalEl.hidden = true;
    return;
  }
  const num = (v) => (typeof v === "number" && isFinite(v) ? v : null);
  const allMs = stages.map((s) => (s && num(s.ms) !== null ? s.ms : 0));
  detailGroups.forEach((g) => {
    const items = g && Array.isArray(g.items) ? g.items : [];
    items.forEach((it) => { if (it && num(it.ms) !== null) allMs.push(it.ms); });
  });
  const maxMs = Math.max(1, ...allMs);
  const fmt = (v) => (num(v) !== null ? v.toFixed(v >= 100 ? 0 : 1) : "--") + " ms";
  const subLine = (p95, jit) => {
    const p = num(p95), j = num(jit);
    return `p95 <b>${fmt(p)}</b> · 抖动 <b>${j !== null ? "±" + fmt(j) : "--"}</b>`;
  };
  const stageHtml = stages.map((s) => {
    const has = s && typeof s.ms === "number" && isFinite(s.ms);
    const w = has ? Math.max(3, Math.min(100, (s.ms / maxMs) * 100)) : 0;
    const slow = has && s.ms >= 20 ? " slow" : "";
    const subs = Array.isArray(s.subs) ? s.subs.filter((x) => x && num(x.ms) !== null) : [];
    const subsHtml = subs.length ? `<div class="flow-subs">${subs.map((sub) => {
      const sm = num(sub.ms);
      const ss = sm !== null && sm >= 20 ? " slow" : "";
      const subP = num(sub.p95), subJ = num(sub.jitter);
      const tip = (subP !== null || subJ !== null)
        ? `p95 ${fmt(subP)} · 抖动 ${subJ !== null ? "±" + fmt(subJ) : "--"}`
        : "";
      return `<div class="flow-subrow"${tip ? ` title="${escapeHtml(tip)}"` : ""}>
          <span class="flow-subname">${escapeHtml(sub.name || "")}</span>
          <span class="flow-subms${ss}">${fmt(sm)}</span>
        </div>`;
    }).join("")}</div>` : "";
    const subNote = s.sub_note ? `<div class="flow-note">${escapeHtml(s.sub_note)}</div>` : "";
    return `<div class="flow-card">
      <div class="flow-row">
        <div class="flow-path"><span class="from">${escapeHtml(s.from || "")}</span><span class="flow-arrow">→</span><span class="to">${escapeHtml(s.to || "")}</span></div>
        <span class="flow-ms${slow}">${has ? fmt(s.ms) : "--"}</span>
      </div>
      <div class="flow-bar"><i style="width:${w.toFixed(1)}%"></i></div>
      <div class="flow-sub">${subLine(s.p95, s.jitter)}</div>
      ${subsHtml}
      ${subNote}
      ${s.note ? `<div class="flow-note">${escapeHtml(s.note)}</div>` : ""}
    </div>`;
  }).join("");
  const detailHtml = detailGroups.map((g) => {
    const items = (g && Array.isArray(g.items) ? g.items : [])
      .filter((it) => it && num(it.ms) !== null);
    if (!items.length) return "";
    const rows = items.map((it) => {
      const w = Math.max(3, Math.min(100, (it.ms / maxMs) * 100));
      const slow = it.ms >= 20 ? " slow" : "";
      const hasSub = num(it.p95) !== null || num(it.jitter) !== null;
      return `<div class="flow-card flow-detail">
        <div class="flow-row">
          <div class="flow-path"><span class="to">${escapeHtml(it.name || "")}</span></div>
          <span class="flow-ms${slow}">${fmt(it.ms)}</span>
        </div>
        <div class="flow-bar"><i style="width:${w.toFixed(1)}%"></i></div>
        ${hasSub ? `<div class="flow-sub">${subLine(it.p95, it.jitter)}</div>` : ""}
        ${it.note ? `<div class="flow-note">${escapeHtml(it.note)}</div>` : ""}
      </div>`;
    }).join("");
    return `<div class="flow-group-title">${escapeHtml(g.title || "细分耗时")}</div>${rows}`;
  }).join("");
  const html = stageHtml + detailHtml;
  if (html !== lastFlowHtml) {
    list.innerHTML = html;
    lastFlowHtml = html;
  }
  if (totalEl) {
    const total = num(pt && pt.total_ms);
    totalEl.hidden = total === null;
    const msEl = $("#flowTotalMs");
    if (msEl && total !== null) msEl.textContent = fmt(total);
    const subEl = $("#flowTotalSub");
    if (subEl && total !== null) subEl.innerHTML = subLine(pt.total_p95, pt.total_jitter);
  }
}

/* ---------- 自动校准：显示框贴合/滞后/抖动指标、参数自优化状态与控制 ---------- */
const AT_STATE_LABEL = {
  baseline: "基线采样",
  cand: "试探调整",
  back: "对称复核",
  warmup: "基线采样",
  trial: "试探调整",
  locked: "已收敛",
  disabled: "已关闭",
};

function postAutotune(payload) {
  fetch("/api/autotune", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  })
    .then((r) => r.json())
    .then(() => {
      if (payload.reoptimize) showToast("已开始重新校准");
      if (payload.reset) showToast("已恢复默认参数");
    })
    .catch(() => {});
}

function renderAutotune(at) {
  const box = $("#autotuneLine");
  if (!box) return;
  if (!at || !at.available) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const en = $("#atEnabled");
  if (en && document.activeElement !== en) en.checked = !!at.enabled;
  const num = (v) => (typeof v === "number" && isFinite(v) ? v : null);
  const fmt = (v, unit = "", digits = 1) => {
    const n = num(v);
    if (n === null) return "--";
    return n.toFixed(Math.abs(n) >= 100 ? 0 : digits) + unit;
  };
  const stateEl = $("#atState");
  if (stateEl) {
    const stateText = AT_STATE_LABEL[at.state] || at.state || "--";
    const cost = num(at.cost);
    let html = `${stateText}`;
    if (cost !== null) html += ` · 代价 <b>${cost.toFixed(2)}</b>`;
    const tr = at.trial;
    if (tr && tr.param) {
      const lb = (at.labels && at.labels[tr.param]) || tr.param;
      html += `<div>试探：${escapeHtml(lb)} ${tr.from} → ${tr.to}</div>`;
    }
    stateEl.innerHTML = html;
  }
  const m = at.metrics || {};
  const mEl = $("#atMetrics");
  if (mEl) {
    const rows = [
      `框滞后 <b>${fmt(m.lag_ms, " ms")}</b> · 框抖动 <b>${fmt(m.jitter_px, " px")}</b>`,
      `边缘 <b>${fmt(m.edge_px, " px")}</b> · 贴合 <b>${fmt(m.fit_ms, " ms")}</b> · 外推 <b>${m.ghost_ratio != null ? (m.ghost_ratio * 100).toFixed(0) + "%" : "--"}</b> · 闪没 <b>${m.flicker_pct != null ? fmt(m.flicker_pct, "%") : "--"}</b>`,
      `推送滞后 <b>${fmt(m.push_lag_ms, " ms")}</b> · 显示 <b>${fmt(m.disp_jitter_px, " px")}</b>/<b>${fmt(m.disp_lag_ms, " ms")}</b>`,
    ];
    mEl.innerHTML = rows.map((r) => `<div>${r}</div>`).join("");
  }
  const pEl = $("#atParams");
  if (pEl) {
    const p = at.params || {};
    const parts = [];
    if (num(p.kf_q_pos) !== null) parts.push(`Q${fmt(p.kf_q_pos, "", 0)}`);
    if (num(p.kf_r_pos) !== null) parts.push(`R${fmt(p.kf_r_pos, "", 1)}`);
    if (num(p.push_extrap_sec) !== null) parts.push(`外推${fmt(p.push_extrap_sec * 1000, "", 0)}`);
    if (num(p.lost_hide_sec) !== null) parts.push(`隐藏${fmt(p.lost_hide_sec * 1000, "", 0)}`);
    if (num(p.display_smooth_tau) !== null) parts.push(`平滑${fmt(p.display_smooth_tau * 1000, "", 0)}ms`);
    let html = parts.join(" · ");
    const hist = Array.isArray(at.history) && at.history.length
      ? at.history[at.history.length - 1] : null;
    if (hist && hist.param) {
      const lb = (at.labels && at.labels[hist.param]) || hist.param;
      html += `<div>最近调整：${escapeHtml(lb)} ${hist.from} → ${hist.to} ${hist.accepted ? "✓ 保留" : "↩ 回滚"}</div>`;
    }
    pEl.innerHTML = html;
  }
}

(function wireAutotuneUi() {
  const en = $("#atEnabled");
  if (en) en.addEventListener("change", () => postAutotune({ enabled: en.checked }));
  const rs = $("#atReset");
  if (rs) rs.addEventListener("click", () => postAutotune({ reset: true }));
  const ro = $("#atReopt");
  if (ro) ro.addEventListener("click", () => postAutotune({ reoptimize: true }));
})();

function renderStatus(st) {
  const running = !!st.running;
  $("#liveDot").className = "live-dot" + (st.error ? " err" : running ? " on" : "");

  const badge = $("#modeBadge");
  badge.textContent = running ? "LIVE" : st.error ? "ERROR" : st.source ? "IDLE" : "IDLE";
  badge.classList.toggle("on", running);

  $("#stopBtn").disabled = !running;
  $("#statFps").textContent = (st.fps || 0).toFixed(1);
  $("#statRes").textContent = st.width ? `${st.width}×${st.height}` : "--";
  $("#statTargets").textContent = st.target_count || 0;
  $("#statPlates").textContent = targetsCache.filter((t) => t.plate).length;
  $("#detectFps").textContent = Math.round(st.detect_fps || 0);
  const modeText = st.direct
    ? " · 直通" + (st.width ? "（WebRTC 原画）" : st.direct_mode === "push" ? "（等待推流）" : "（等待摄像头）")
    : "";
  $("#deviceLine").textContent = "推理设备：" + (st.device || st.det_device || "--") + modeText;

  // 模型版本：只显示版本日期（没有日期时退回版本号 / sha 指纹），模型名放在悬停提示里
  const fmtModel = (name, sha, ver, date) => {
    if (!name && !ver && !date) return "--";
    return date || ver || sha || "--";
  };
  const setModelRow = (spanSel, btnSel, name, sha, ver, date, available) => {
    const span = $(spanSel);
    if (span) {
      span.textContent = fmtModel(name, sha, ver, date);
      span.title = [name, ver, date, sha].filter(Boolean).join(" · ");
    }
    const btn = $(btnSel);
    if (!btn) return;
    if (!st.cloud_enabled) { btn.style.display = "none"; return; }
    btn.style.display = "";
    const state = available ? "upgrade" : "refresh";
    if (btn.dataset.state === state) return;
    btn.dataset.state = state;
    btn.dataset.available = available ? "1" : "";
    btn.classList.toggle("upgrade", !!available);
    btn.title = available ? "服务端有新版本，点击立即升级" : "检查更新";
    btn.innerHTML = available ? ICON_UPGRADE : ICON_REFRESH;
  };
  const setSysText = (sel, text) => {
    const el = $(sel);
    if (el) el.textContent = text || "--";
  };
  setModelRow("#mdlDet", "#mdlDetBtn", st.det_model, st.det_model_sha, st.det_model_version, st.det_model_date, st.det_update_available);
  setModelRow("#mdlPlateDet", "#mdlPlateDetBtn", st.plate_det_model, st.plate_det_sha, st.plate_model_version, st.plate_model_date, st.plate_update_available);
  setModelRow("#mdlPlateRec", "#mdlPlateRecBtn", st.plate_rec_model, st.plate_rec_sha, st.model_version, st.model_date, st.model_update_available);
  // 检测视频源：实际送进检测模型的那路视频参数 + 模型输入尺寸
  const ds = st.det_source || {};
  const dsW = Number(ds.width) || 0;
  const dsH = Number(ds.height) || 0;
  const dsFps = Number(ds.fps) || 0;
  const mW = Number(ds.model_w) || 0;
  const mH = Number(ds.model_h) || 0;
  let detSrcText = "--";
  if (dsW > 0 && dsH > 0) {
    detSrcText = `${dsW}×${dsH}`;
    if (dsFps > 0) detSrcText += `@${dsFps.toFixed(0)}fps`;
  }
  setSysText("#mdlDetSrc", detSrcText);
  let detInText = "--";
  if (mW > 0 && mH > 0) {
    detInText = `${mW}×${mH}`;
    const inFps = Number(st.detect_fps) || 0;
    if (inFps > 0) detInText += `@${inFps.toFixed(0)}fps`;
  }
  setSysText("#mdlDetInput", detInText);

  // 当前系统：自动探测的 OS / 架构 / 平台 / 推理后端 / 加速器
  const sysBackendLabel = { rknn: "RKNN", onnx: "ONNXRuntime", torch: "PyTorch" };
  const sysBackend = sysBackendLabel[String(st.model_backend || "").toLowerCase()] || st.model_backend || "--";
  setSysText("#sysOs", st.system_os);
  setSysText("#sysArch", st.system_arch);
  setSysText("#sysPlatform", st.platform);
  setSysText("#sysBackend", sysBackend);
  setSysText("#sysAccel", String(st.accelerator || "").toUpperCase());
  // 软件版本与硬件适配版本（机型/平台/NPU 核数 + 云端模板固化状态）
  setSysText("#sysAppVer", st.app_version);
  const ad = st.adapt || {};
  const adaptEl = $("#sysAdaptVer");
  if (adaptEl) {
    adaptEl.textContent = ad.label || "--";
    adaptEl.title = [
      ad.device_model && ad.platform ? `${ad.device_model}/${ad.platform}` : "",
      ad.npu_cores ? `NPU ${ad.npu_cores} 核` : "",
      ad.profile || "",
      ad.adapted
        ? `模板固化 ${new Date(ad.template_finalized_at * 1000).toLocaleString()}`
        : "服务端暂无已固化模板（自动档）",
      ad.det_version || "",
    ].filter(Boolean).join(" · ");
  }

  // 设备资源占用：CPU / 内存 / NPU / 硬盘（取不到的项显示 --）
  const su = st.sys_usage || {};
  const fmtPct = (v) => (typeof v === "number" && isFinite(v) ? v.toFixed(0) + "%" : "--");
  const fmtSize = (gb) => {
    if (typeof gb !== "number" || !isFinite(gb)) return "";
    if (gb >= 1024) return Math.round((gb / 1024) * 100) / 100 + "T";
    if (gb >= 1) return Math.round(gb * 100) / 100 + "G";
    return Math.round(gb * 1024) + "M";
  };
  setSysText("#useCpu", fmtPct(su.cpu));
  const memPct = fmtPct(su.mem);
  const memUsed = fmtSize(su.mem_used_gb);
  const memTotal = fmtSize(su.mem_total_gb);
  setSysText(
    "#useMem",
    memUsed && memTotal ? `${memPct}（已用 ${memUsed} / 共 ${memTotal}）` : memPct
  );
  setSysText("#useNpu", fmtPct(su.npu));
  const diskPct = fmtPct(su.disk);
  const diskUsed = fmtSize(su.disk_used_gb);
  const diskFree = fmtSize(su.disk_free_gb);
  setSysText(
    "#useDisk",
    diskUsed || diskFree
      ? `${diskPct}（已用 ${diskUsed || "--"}，剩余 ${diskFree || "--"}）`
      : diskPct
  );
  renderPipelineTiming(st.pipeline_timing);

  // 自动校准：应用显示平滑参数并渲染指标/状态面板
  const at = st.autotune || {};
  if (at.params && typeof at.params.display_smooth_tau === "number"
      && isFinite(at.params.display_smooth_tau)) {
    displaySmoothTau = Math.max(0.004, Math.min(0.08, at.params.display_smooth_tau));
  }
  renderAutotune(at);

  if (st.source_type === "camera" && st.source) {
    $("#sourceName").textContent = "本机/手机摄像头 · camera";
  } else if (st.direct) {
    $("#sourceName").textContent = `${st.source || "MediaMTX 中继"} · 直通`;
  } else if (st.title) {
    $("#sourceName").textContent = `${st.title} · ${st.source_type}`;
  } else if (st.source) {
    const name = ["rtsp", "web"].includes(st.source_type)
      ? st.source
      : st.source.split(/[\\/]/).pop();
    $("#sourceName").textContent = `${name} · ${st.source_type}`;
  } else {
    $("#sourceName").textContent = "未连接";
  }

  if (st.error) showMessage(st.error, true);
  else if (directActive && !(st.message || "").match(/中断|等待/))
    showMessage("直通模式：WebRTC 原画 + 前端叠框");
  else showMessage(st.message || "等待输入源");

  if (st.radar) renderRadarStatus(st.radar);
  $("#statusTime").textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false });
  $("#statusElapsed").textContent = formatDuration(st.elapsed);
}

async function poll() {
  try {
    const [stRes, tgRes] = await Promise.all([
      fetch("/api/status"),
      fetch("/api/targets"),
    ]);
    const st = await stRes.json();
    const tg = await tgRes.json();

    targetsCache = tg.targets || [];
    if (st.server_ts) clockOffset = st.server_ts - Date.now() / 1000;
    cameraHttpsPort = Number(st.https_port) || 0;
    if (!cameraActive) syncCameraInsecureUi();
    renderStatus(st);
    renderTargets();

    if (st.direct) {
      if (st.direct !== whepUrl || !whepPc) startDirect(st.direct);
    } else if (directActive) {
      stopDirect();
      if (st.running) startFeed();
    }

    // GPU 中继（server_draw=false）：服务端不画框，坐标由前端叠
    const relay = !!st.running && st.server_draw === false && !st.direct;
    if (relay && !relayActive) {
      relayActive = true;
      detHistory.length = 0;
      connectTargets();
    } else if (!relay && relayActive) {
      relayActive = false;
      detHistory.length = 0;
      overlayEl.classList.remove("on");
      overlayCtx.clearRect(0, 0, overlayEl.width, overlayEl.height);
      if (targetsWs) {
        try { targetsWs.close(); } catch (err) {}
        targetsWs = null;
      }
    }

    if (st.running) connectTargets();
    if (st.running && st.source_type !== "camera" && !lastRunning && !cameraActive) startFeed();
    if (cameraActive && !st.running && performance.now() - camStartedAt > 4000) {
      stopCamera(true);        // 后端已停止（停止按钮/异常退出）：同步关掉本地摄像头
    }
    lastRunning = st.running;
  } catch (err) {
    /* 服务暂不可达时静默重试 */
  }
  setTimeout(poll, 800);
}

function showToast(msg, isError = false) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.toggle("error", !!isError);
  el.classList.add("show");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.remove("show"), 2400);
}

// 目标卡片：人工纠错并上报云端（事件委托，列表每 800ms 重绘也不丢监听）
const targetListEl = $("#targetList");
if (targetListEl) {
  targetListEl.addEventListener("click", async (event) => {
    const btn = event.target.closest(".plate-fix");
    if (!btn) return;
    const tid = Number(btn.dataset.tid);
    const t = targetsCache.find((x) => x.id === tid);
    const input = prompt("请输入正确的车牌号（将上报云端用于模型优化）", (t && t.plate) || "");
    if (input === null) return;
    const text = input.trim().toUpperCase();
    if (!text) return;
    try {
      const res = await fetch("/api/plate/correct", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ track_id: tid, text }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "上报失败");
      showToast(`已上报纠错：#${tid} → ${text}`);
    } catch (err) {
      showToast("纠错失败：" + (err.message || err), true);
    }
  });
}

// 模型行尾图标：有新版 → 点击立即升级；无新版 → 点击检查更新
document.addEventListener("click", async (event) => {
  const btn = event.target.closest(".model-act");
  if (!btn || btn.classList.contains("busy")) return;
  const kind = btn.dataset.kind;
  const upgrade = btn.dataset.available === "1";
  btn.classList.add("busy");
  try {
    const url = upgrade ? `/api/cloud/update?kind=${kind}` : `/api/cloud/check?kind=${kind}`;
    const res = await fetch(url, { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "操作失败");
    const flagKey = kind === "det" ? "det_update_available"
      : kind === "pdet" ? "plate_update_available" : "model_update_available";
    const errKey = kind === "det" ? "det_last_error"
      : kind === "pdet" ? "plate_last_error" : "last_error";
    if (upgrade) {
      if (data[errKey]) throw new Error(data[errKey]);
      showToast(`${MODEL_NAMES[kind]}已升级`);
    } else if (data[flagKey]) {
      showToast(`发现${MODEL_NAMES[kind]}新版本，点击 ↑ 立即升级`);
    } else {
      showToast(`${MODEL_NAMES[kind]}已是最新版本`);
    }
  } catch (err) {
    showToast("更新失败：" + (err.message || err), true);
  } finally {
    btn.classList.remove("busy");
  }
});

/* ---------- 雷达：数据源开关 + 状态 ---------- */
const radarModeEl = $("#radarMode");
const radarSerialEl = $("#radarSerial");
const radarPortEl = $("#radarPort");
const radarBaudEl = $("#radarBaud");
const radarStatusEl = $("#radarStatus");
let radarCfgSaving = false;

function renderRadarStatus(rd) {
  if (!radarModeEl) return;
  const mode = rd.mode || "off";
  if (document.activeElement !== radarModeEl && radarModeEl.value !== mode) radarModeEl.value = mode;
  radarSerialEl.hidden = mode !== "serial";
  let text;
  if (mode === "off") text = "未启用";
  else if (mode === "sim") text = `模拟运行中 · ${rd.target_count || 0} 目标`;
  else text = rd.ok ? `串口 ${rd.port || radarPortEl.value || "?"} · ${rd.target_count || 0} 目标`
    : (rd.error ? `串口错误：${rd.error}` : "等待串口数据…");
  if (mode !== "off") text += rd.calibrated ? " · 已标定" : " · 未标定";
  radarStatusEl.textContent = text;
  radarStatusEl.title = rd.error || text;
}

async function saveRadarConfig() {
  if (radarCfgSaving) return;
  radarCfgSaving = true;
  try {
    const res = await fetch("/api/radar/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: radarModeEl.value,
        port: radarPortEl.value.trim() || undefined,
        baud: Number(radarBaudEl.value) || undefined,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "雷达设置失败");
    radarSerialEl.hidden = radarModeEl.value !== "serial";
    showToast(radarModeEl.value === "off" ? "雷达已关闭"
      : radarModeEl.value === "sim" ? "雷达已切换到模拟数据" : "雷达串口已设置");
  } catch (err) {
    showToast("雷达设置失败：" + (err.message || err), true);
  } finally {
    radarCfgSaving = false;
  }
}
if (radarModeEl) {
  radarModeEl.addEventListener("change", () => {
    radarSerialEl.hidden = radarModeEl.value !== "serial";
    saveRadarConfig();
  });
  radarPortEl.addEventListener("change", saveRadarConfig);
  radarBaudEl.addEventListener("change", saveRadarConfig);
}

/* ---------- 雷达-摄像头标定弹窗 ---------- */
const calibState = {
  open: false, pairs: [], selected: null, radar: [], camera: [], frameW: 0, frameH: 0,
  snapshot: null, timer: null, frozen: false,
};
// 右侧雷达目标按距离（前向 x）由近到远编号；画面里的车辆框按框底边 y 由下到上编号
function sortedRadar() {
  return [...calibState.radar].sort((a, b) => (a.x - b.x) || String(a.id).localeCompare(String(b.id)));
}
function sortedCamera() {
  return [...calibState.camera].sort((a, b) =>
    (b.bbox[1] + b.bbox[3]) - (a.bbox[1] + a.bbox[3]));
}
const calibCanvas = $("#radarCalibCanvas");

function captureDisplayFrame() {
  const vid = (videoEl && videoEl.videoWidth > 0 && videoEl.videoHeight > 0) ? videoEl : null;
  let src = vid;
  if (!src) {
    // 只有 canvas 通道已经显示真实画面时才用它，避免抓到 300x150 的默认空画布
    const feed = $("#feed");
    if (feed && feed.classList.contains("on") && feed.width > 320 && feed.height > 180) src = feed;
  }
  if (!src) return null;
  const w = src.videoWidth || src.width || 0;
  const h = src.videoHeight || src.height || 0;
  if (!w || !h) return null;
  const cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  try {
    cv.getContext("2d").drawImage(src, 0, 0, w, h);
  } catch (err) {
    return null;
  }
  return cv;
}

function drawCalibCanvas() {
  const snap = calibState.snapshot;
  if (!snap) {
    const wrap = calibCanvas.parentElement;
    const w = Math.max(360, Math.min(760, (wrap.clientWidth || 760) - 24));
    const h = Math.round(w * 9 / 16 / 2) * 2;
    calibCanvas.width = w; calibCanvas.height = h;
    const g = calibCanvas.getContext("2d");
    g.fillStyle = "#0b121a"; g.fillRect(0, 0, w, h);
    g.fillStyle = "#7d8b99"; g.font = "14px \"Microsoft YaHei\", sans-serif";
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText("未检测到视频画面，请先连接摄像头/视频源", w / 2, h / 2);
    g.textAlign = "start"; g.textBaseline = "alphabetic";
    $("#radarCalibEmpty").hidden = true;
    return;
  }
  $("#radarCalibEmpty").hidden = true;
  const wrap = calibCanvas.parentElement;
  const maxW = Math.max(320, (wrap.clientWidth || 800) - 24);
  const maxH = Math.max(220, Math.min(620, window.innerHeight - 240));
  const scale = Math.min(maxW / snap.width, maxH / snap.height);
  const dw = Math.max(1, Math.round(snap.width * scale));
  const dh = Math.max(1, Math.round(snap.height * scale));
  if (calibCanvas.width !== dw || calibCanvas.height !== dh) {
    calibCanvas.width = dw; calibCanvas.height = dh;
  }
  const g = calibCanvas.getContext("2d");
  g.drawImage(snap, 0, 0, dw, dh);
  const sx = dw / snap.width, sy = dh / snap.height;
  // 摄像头检测到的车辆：细框 + 底边中点的距离序号（越靠下越近）
  sortedCamera().forEach((cam, idx) => {
    const [bx, by, bw, bh] = cam.bbox;
    const X = bx * sx, Y = by * sy, W = bw * sx, H = bh * sy;
    g.strokeStyle = "rgba(255, 170, 40, .85)";
    g.lineWidth = 1.5;
    g.setLineDash([5, 4]);
    g.strokeRect(X, Y, W, H);
    g.setLineDash([]);
    const mx = X + W / 2;
    const my = Math.max(11, Math.min(dh - 11, Y + H));
    g.fillStyle = "#ffaa28";
    g.beginPath(); g.arc(mx, my, 11, 0, Math.PI * 2); g.fill();
    g.fillStyle = "#1a1206";
    g.font = "bold 12px monospace";
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(String(idx + 1), mx, my);
  });
  g.textAlign = "start"; g.textBaseline = "alphabetic";
  g.font = "12px monospace";
  calibState.pairs.forEach((p, idx) => {
    const x = p.u * dw / snap.width, y = p.v * dh / snap.height;
    g.strokeStyle = "#ffd000"; g.lineWidth = 2;
    g.beginPath(); g.arc(x, y, 7, 0, Math.PI * 2); g.stroke();
    g.beginPath(); g.moveTo(x - 11, y); g.lineTo(x + 11, y); g.moveTo(x, y - 11); g.lineTo(x, y + 11); g.stroke();
    g.fillStyle = "#ffd000"; g.fillText(String(idx + 1), x + 9, y - 9);
  });
}

function renderCalibPairs() {
  $("#radarPairCount").textContent = calibState.pairs.length;
  $("#radarPairList").innerHTML = calibState.pairs.map((p, i) => `
    <div class="calib-pair">
      <span>#${i + 1} 雷达${escapeHtml(String(p.rid))} (${p.x.toFixed(1)}, ${p.y.toFixed(1)})m → px(${Math.round(p.u)}, ${Math.round(p.v)})</span>
      <button data-idx="${i}" title="删除">×</button>
    </div>`).join("");
}

// 目标列表每 400ms 原地更新文字/高亮，不重建按钮 DOM：
// 早期版本每次轮询都重写 innerHTML，用户按下鼠标的瞬间元素被替换，click 直接丢失（选不中）
function renderCalibTargets() {
  const box = $("#radarCalibTargets");
  const list = calibState.radar;
  if (!list.length) {
    if (box.dataset.sig !== "__empty__") {
      box.dataset.sig = "__empty__";
      box.innerHTML = `<div class="hint">无雷达目标（确认左侧雷达已开启）</div>`;
    }
    return;
  }
  if (box.dataset.sig === "__empty__") {
    box.innerHTML = "";
    box.dataset.sig = "";
  }
  const ids = new Set(list.map((t) => String(t.id)));
  const ranked = sortedRadar();
  const rankOf = new Map(ranked.map((t, i) => [String(t.id), i + 1]));
  box.querySelectorAll(".calib-target").forEach((btn) => {
    if (!ids.has(btn.dataset.rid)) btn.remove();
  });
  for (const t of list) {
    const rid = String(t.id);
    const rank = rankOf.get(rid) || 0;
    let btn = [...box.querySelectorAll(".calib-target")].find((b) => b.dataset.rid === rid);
    if (!btn) {
      btn = document.createElement("button");
      btn.className = "calib-target";
      btn.dataset.rid = rid;
      btn.innerHTML = "<b></b><span></span><span></span>";
      box.appendChild(btn);
    }
    btn.style.order = String(rank || 99); // flex 排序：按距离由近到远，不重建 DOM
    const b = btn.querySelector("b");
    const label = `${rank ? rank + ". " : ""}#${rid}`;
    if (b && b.textContent !== label) b.textContent = label;
    const spans = btn.querySelectorAll("span");
    if (spans.length >= 2) {
      const coords = `X ${t.x.toFixed(1)}m · Y ${t.y.toFixed(1)}m`;
      const speed = `${Math.round((t.speed || 0) * 3.6)}km/h`;
      if (spans[0].textContent !== coords) spans[0].textContent = coords;
      if (spans[1].textContent !== speed) spans[1].textContent = speed;
    }
    btn.classList.toggle("sel", rid === String(calibState.selected));
  }
}

function setCalibMsg(text) {
  const el = $("#radarCalibMsg");
  if (el) el.textContent = text || "";
}

async function refreshCalib() {
  if (!calibState.open || calibState.frozen) return;
  const snap = captureDisplayFrame();
  if (snap) {
    calibState.snapshot = snap;
    calibState.frameW = snap.width;
    calibState.frameH = snap.height;
  }
  try {
    const [rRes, tRes] = await Promise.all([
      fetch("/api/radar/status", { cache: "no-store" }),
      fetch("/api/targets", { cache: "no-store" }),
    ]);
    const rd = await rRes.json();
    const tg = await tRes.json();
    calibState.radar = rd.targets || [];
    const fh = calibState.frameH || 0;
    calibState.camera = (tg.targets || []).filter((t) =>
      !t.radar_only && VEHICLE.has(t.cls) && t.active !== false &&
      Array.isArray(t.bbox) && t.bbox[2] > 8 && t.bbox[3] > 8 &&
      (!fh || t.bbox[1] + t.bbox[3] < fh - 3)); // 排除贴底边被裁的框：底边中点不是真实接地点
  } catch (err) { /* 轮询失败忽略 */ }
  renderCalibTargets();
  drawCalibCanvas();
}

function updateCalibFreezeUi() {
  const btn = $("#radarCalibFreeze");
  if (!btn) return;
  btn.textContent = calibState.frozen ? "解冻 / 刷新画面" : "冻结画面";
  btn.classList.toggle("primary", calibState.frozen);
}

function openCalib() {
  calibState.open = true;
  calibState.pairs = [];
  calibState.selected = null;
  calibState.snapshot = null;
  calibState.frameW = 0;
  calibState.frameH = 0;
  calibState.camera = [];
  calibState.frozen = false;
  updateCalibFreezeUi();
  $("#radarCalibModal").hidden = false;
  setCalibMsg("");
  renderCalibPairs();
  fetch("/api/radar/status", { cache: "no-store" }).then((r) => r.json()).then((d) => {
    if (d.calibrated && d.calib) {
      setCalibMsg(`当前已标定（平均误差 ${d.calib.error_px}px），可重新拟合覆盖`);
    }
  }).catch(() => {});
  refreshCalib();
  clearInterval(calibState.timer);
  calibState.timer = setInterval(refreshCalib, 400);
}

function closeCalib() {
  calibState.open = false;
  $("#radarCalibModal").hidden = true;
  clearInterval(calibState.timer);
  calibState.timer = null;
}

if (calibCanvas) {
  $("#radarCalibBtn")?.addEventListener("click", openCalib);
  $("#radarCalibClose").addEventListener("click", closeCalib);
  $("#radarCalibModal").addEventListener("click", (ev) => {
    if (ev.target === $("#radarCalibModal")) closeCalib();
  });
  // 用 pointerdown 选中，按下即生效；列表内容每 400ms 原地刷新不会吞掉点击
  $("#radarCalibTargets").addEventListener("pointerdown", (ev) => {
    const btn = ev.target.closest(".calib-target");
    if (!btn) return;
    ev.preventDefault();
    calibState.selected = btn.dataset.rid;
    const tgt = calibState.radar.find((t) => String(t.id) === String(calibState.selected));
    setCalibMsg(tgt
      ? `已选中雷达 #${tgt.id}（X ${tgt.x.toFixed(1)}m · Y ${tgt.y.toFixed(1)}m），请点击画面中该车底部中点`
      : `已选中雷达 #${calibState.selected}，请点击画面中该车底部中点`);
    renderCalibTargets();
  });
  calibCanvas.addEventListener("click", (ev) => {
    if (!calibState.snapshot) {
      setCalibMsg("未检测到视频画面，请先连接摄像头/视频源");
      showToast("未检测到视频画面，无法标定", true);
      return;
    }
    if (calibState.selected == null) {
      setCalibMsg("先在上方选中一个雷达目标");
      showToast("请先在右侧列表中选中一个雷达目标");
      return;
    }
    const tgt = calibState.radar.find((t) => String(t.id) === String(calibState.selected));
    if (!tgt) {
      setCalibMsg("该雷达目标已消失，请重新选择");
      showToast("选中的雷达目标已消失，请重新选择", true);
      return;
    }
    const r = calibCanvas.getBoundingClientRect();
    const u = (ev.clientX - r.left) / r.width * calibState.frameW;
    const v = (ev.clientY - r.top) / r.height * calibState.frameH;
    calibState.pairs.push({ rid: tgt.id, x: Number(tgt.x), y: Number(tgt.y), u, v });
    setCalibMsg(`已配对 #${calibState.pairs.length}：雷达 #${tgt.id} → 像素 (${Math.round(u)}, ${Math.round(v)})`);
    renderCalibPairs();
    drawCalibCanvas();
  });
  $("#radarPairList").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-idx]");
    if (!btn) return;
    calibState.pairs.splice(Number(btn.dataset.idx), 1);
    renderCalibPairs();
    drawCalibCanvas();
  });
  $("#radarCalibReset").addEventListener("click", () => {
    calibState.pairs = [];
    setCalibMsg("已清空配对");
    renderCalibPairs();
    drawCalibCanvas();
  });
  $("#radarCalibFreeze").addEventListener("click", () => {
    if (!calibState.frozen) {
      if (!calibState.snapshot) {
        showToast("未检测到视频画面，无法冻结", true);
        return;
      }
      calibState.frozen = true;
      updateCalibFreezeUi();
      renderCalibTargets();
      drawCalibCanvas();
      setCalibMsg(`画面已冻结：雷达 ${calibState.radar.length} 个目标 / 画面 ${calibState.camera.length} 辆车，编号按距离由近到远`);
    } else {
      calibState.frozen = false;
      updateCalibFreezeUi();
      refreshCalib();
      setCalibMsg("已解冻，画面与目标实时刷新");
    }
  });
  $("#radarCalibAutoPair").addEventListener("click", () => {
    if (!calibState.snapshot) {
      showToast("未检测到视频画面，无法标定", true);
      return;
    }
    const r = sortedRadar();
    const c = sortedCamera();
    if (!r.length || !c.length) {
      setCalibMsg("没有可用目标：请确认雷达已开启且画面里检测到车辆");
      return;
    }
    const n = Math.min(r.length, c.length);
    if (n < 4) {
      setCalibMsg(`可用目标不足 4 组（雷达 ${r.length} 个 / 画面 ${c.length} 辆），请等更多车辆入画`);
      return;
    }
    calibState.pairs = r.slice(0, n).map((t, i) => {
      const [x, y, w, h] = c[i].bbox;
      return { rid: t.id, x: Number(t.x), y: Number(t.y), u: x + w / 2, v: y + h };
    });
    renderCalibPairs();
    drawCalibCanvas();
    const tip = calibState.frozen ? "" : "（未冻结时画面在动，建议先点“冻结画面”）";
    const diff = r.length !== c.length
      ? `；数量不一致（雷达 ${r.length} / 画面 ${c.length}），已配对最近 ${n} 组，请核对配对列表` : "";
    setCalibMsg(`已按距离编号配对 ${n} 组（1↔1 … ${n}↔${n}）${diff}${tip}`);
  });
  $("#radarCalibFit").addEventListener("click", async () => {
    if (calibState.pairs.length < 4) {
      setCalibMsg("至少需要 4 组对应点");
      return;
    }
    if (!calibState.frameW) {
      setCalibMsg("当前没有可用画面");
      return;
    }
    try {
      const res = await fetch("/api/radar/calib", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          width: calibState.frameW,
          height: calibState.frameH,
          pairs: calibState.pairs.map((p) => [p.x, p.y, p.u, p.v]),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "标定失败");
      setCalibMsg(`标定成功：${calibState.pairs.length} 组，平均重投影误差 ${data.calib.error_px}px`);
      showToast("雷达标定已保存");
    } catch (err) {
      setCalibMsg("标定失败：" + (err.message || err));
    }
  });
  $("#radarCalibDelete").addEventListener("click", async () => {
    try {
      const res = await fetch("/api/radar/calib", { method: "DELETE" });
      if (!res.ok) throw new Error("清除失败");
      calibState.pairs = [];
      renderCalibPairs();
      drawCalibCanvas();
      setCalibMsg("已清除标定");
      showToast("已清除雷达标定");
    } catch (err) {
      setCalibMsg(err.message || String(err));
    }
  });
}

poll();
