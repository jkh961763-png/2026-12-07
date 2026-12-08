'use strict';

const byId = (id) => document.getElementById(id);
const video = byId('monitorVideo');
const stage = byId('videoStage');
const overlay = byId('overlayCanvas');
const overlayCtx = overlay.getContext('2d');
const captureCanvas = document.createElement('canvas');
const captureCtx = captureCanvas.getContext('2d', { willReadFrequently: true });
const prepCanvas = document.createElement('canvas');
prepCanvas.width = 640;
prepCanvas.height = 640;
const prepCtx = prepCanvas.getContext('2d', { willReadFrequently: true });
const cropCanvas = byId('cropCanvas');
cropCanvas.width = 520;
cropCanvas.height = 220;
const cropCtx = cropCanvas.getContext('2d');

const MODEL_URL = 'yolo26n.onnx';
const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const CLASS_NAMES = { 0: '行人', 1: '自行车', 2: '小汽车', 3: '摩托车', 5: '公交车', 7: '卡车' };
const KEEP_CLASSES = new Set(Object.keys(CLASS_NAMES).map(Number));
const VEHICLE_CLASSES = new Set([2, 3, 5, 7]);
const DETECTION_CONFIDENCE = 0.38;
const DETECTION_NMS_IOU = 0.5;
const TARGET_INFERENCE_INTERVAL_MS = 0;
const MAX_BOX_PREDICTION_SECONDS = 0.6;
const MAX_INTERVAL_SPEED_KMH = 160;
const GATE_RATIOS = [0.43, 0.64];
const tracks = new Map();
let visibleObjects = [];
let events = [];
let selectedId = null;
let nextTrackId = 1;
let loopVersion = 0;
let currentSourceName = '';
let activeObjectUrl = null;
let replayRange = null;
let lastReplayAt = null;
let lastInferenceTime = 0;
let measuredInferenceFps = 0;
let gateDistance = null;
let inferenceSession = null;
let inferenceBackend = 'wasm';
let slowModelLoadTimer = null;
let lastVideoTimestamp = null;
let lastGlobalEventAt = -Infinity;
const lastEventAt = new Map();
const riskStreaks = new Map();

function formatTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00';
  const whole = Math.floor(seconds);
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const secs = whole % 60;
  return hours ? String(hours).padStart(2, '0') + ':' + String(minutes % 60).padStart(2, '0') + ':' + String(secs).padStart(2, '0')
    : String(minutes).padStart(2, '0') + ':' + String(secs).padStart(2, '0');
}

function setStatus(text, active) {
  byId('metricStatus').textContent = text;
  byId('statusPulse').classList.toggle('active', Boolean(active));
  byId('liveLabel').textContent = active ? '监测中' : (video.currentSrc ? '已载入' : '待机');
  byId('liveLabel').parentElement.classList.toggle('active', Boolean(active));
}

function updateVideoTime() {
  byId('videoTime').textContent = formatTime(video.currentTime || 0) + ' / ' + formatTime(video.duration || 0);
}

function updateReplayControls() {
  if (!replayRange) return;
  const span = Math.max(0.05, replayRange.end - replayRange.start);
  const offset = Math.max(0, Math.min(span, video.currentTime - replayRange.start));
  const seek = byId('replaySeek');
  seek.max = String(span);
  seek.value = String(offset);
  byId('replayClock').textContent = formatTime(video.currentTime || replayRange.start) + ' / ' + formatTime(replayRange.end);
  byId('replayToggle').textContent = video.paused
    ? (video.currentTime >= replayRange.end - 0.05 ? '重新播放' : '继续播放')
    : '暂停片段';
}

function startReplay(eventTime, label) {
  if (!Number.isFinite(video.duration) || video.duration <= 0) return;
  const start = Math.max(0, eventTime - 5);
  const end = Math.min(video.duration, eventTime + 5);
  replayRange = { start: start, end: end, eventTime: eventTime };
  byId('replayBar').hidden = false;
  byId('replayEventLabel').textContent = label || '事件前后各 5 秒';
  byId('replayToggle').disabled = false;
  video.currentTime = start;
  updateReplayControls();
  video.play().catch(() => {});
}

function resetSession() {
  loopVersion += 1;
  tracks.clear();
  visibleObjects = [];
  events = [];
  lastEventAt.clear();
  lastVideoTimestamp = null;
  lastInferenceTime = 0;
  measuredInferenceFps = 0;
  lastGlobalEventAt = -Infinity;
  selectedId = null;
  replayRange = null;
  byId('replayBar').hidden = true;
  riskStreaks.clear();
  lastReplayAt = null;
  nextTrackId = 1;
  renderObjects();
  renderEvents();
  updateMetrics();
  updateRiskBanner();
  updateSelected();
}

async function setVideoSource(url, name, isObjectUrl) {
  if (activeObjectUrl && activeObjectUrl !== url) URL.revokeObjectURL(activeObjectUrl);
  activeObjectUrl = isObjectUrl ? url : null;
  currentSourceName = name;
  video.pause();
  resetSession();
  video.removeAttribute('src');
  video.src = url;
  video.load();
  byId('videoName').textContent = name;
  stage.classList.remove('empty-stage');
  setStatus(inferenceSession ? '视频已载入' : '模型加载中', false);
  updateVideoTime();
}

byId('videoInput').addEventListener('change', async (event) => {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  const ext = file.name.split('.').pop().toLowerCase();
  const supported = ['mp4', 'm4v', 'mov', 'webm', 'ogg'];
  if (!file.type.startsWith('video/') && !supported.includes(ext)) {
    byId('videoName').textContent = '请选择 MP4、MOV 或 WebM 视频';
    return;
  }
  await setVideoSource(URL.createObjectURL(file), file.name, true);
  event.target.value = '';
});

byId('demoButton').addEventListener('click', async () => {
  await setVideoSource('CASE.mp4', '案例视频 · CASE', false);
});

byId('applySpeed').addEventListener('click', () => {
  const raw = byId('speedDistance').value.trim();
  const distance = raw ? Number(raw) : null;
  if (raw && (!Number.isFinite(distance) || distance <= 0)) {
    byId('speedDistance').focus();
    return;
  }
  gateDistance = distance;
  if (distance) localStorage.setItem('roadSightGateDistance', String(distance));
  else localStorage.removeItem('roadSightGateDistance');
  for (const track of tracks.values()) {
    track.gateCross = null;
    track.speedKmh = null;
    track.gateState = 'waiting';
  }
  byId('applySpeed').textContent = distance ? '已标定' : '标定';
  renderObjects();
  updateSelected();
});

byId('gateAxis').addEventListener('change', () => {
  for (const track of tracks.values()) {
    track.gateCross = null;
    track.speedKmh = null;
    track.gateState = 'waiting';
  }
  renderObjects();
  updateSelected();
});

byId('clearSelection').addEventListener('click', () => {
  selectedId = null;
  updateSelected();
  renderObjects();
});

byId('replayButton').addEventListener('click', async () => {
  const eventTime = lastReplayAt !== null ? lastReplayAt : (events[0] && events[0].time);
  if (eventTime === null || eventTime === undefined) return;
  startReplay(eventTime, '最近一次风险 · 前后各 5 秒');
});

byId('replayToggle').addEventListener('click', () => {
  if (!replayRange) return;
  if (video.paused) {
    if (video.currentTime >= replayRange.end - 0.05) video.currentTime = replayRange.start;
    video.play().catch(() => {});
  } else video.pause();
  updateReplayControls();
});

byId('replaySeek').addEventListener('input', (event) => {
  if (!replayRange) return;
  video.currentTime = Math.min(replayRange.end, replayRange.start + Number(event.target.value));
  updateReplayControls();
});

byId('replayClose').addEventListener('click', () => {
  video.pause();
  replayRange = null;
  byId('replayBar').hidden = true;
});

video.addEventListener('loadedmetadata', () => {
  if (!video.videoWidth || !video.videoHeight) return;
  stage.style.aspectRatio = video.videoWidth + ' / ' + video.videoHeight;
  const scale = Math.min(1, 960 / video.videoWidth, 720 / video.videoHeight);
  captureCanvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  captureCanvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  overlay.width = captureCanvas.width;
  overlay.height = captureCanvas.height;
  byId('frameResolution').textContent = video.videoWidth + ' × ' + video.videoHeight;
  updateVideoTime();
});

video.addEventListener('play', () => {
  setStatus('正在分析', true);
  updateReplayControls();
  lastInferenceTime = 0;
  loopVersion += 1;
  inferLoop(loopVersion);
});
video.addEventListener('pause', () => {
  if (!video.ended) setStatus(visibleObjects.length ? '已暂停' : '等待分析', false);
  updateReplayControls();
});
video.addEventListener('ended', () => {
  if (!replayRange) byId('replayBar').hidden = true;
  setStatus('分析完成', false);
});
video.addEventListener('timeupdate', () => {
  updateVideoTime();
  if (replayRange && video.currentTime >= replayRange.end) {
    if (video.currentTime > replayRange.end) video.currentTime = replayRange.end;
    video.pause();
  }
  updateReplayControls();
});
video.addEventListener('seeking', () => {
  if (replayRange && (video.currentTime < replayRange.start || video.currentTime > replayRange.end)) {
    video.currentTime = Math.max(replayRange.start, Math.min(replayRange.end, video.currentTime));
    return;
  }
  if (lastVideoTimestamp !== null && Math.abs(video.currentTime - lastVideoTimestamp) > 1.5) {
    tracks.clear();
    visibleObjects = [];
    selectedId = null;
  }
  updateReplayControls();
});
video.addEventListener('error', () => {
  if (video.currentSrc) {
    setStatus('视频无法播放', false);
    byId('videoName').textContent = '当前编码不受浏览器支持，请换 H.264 MP4 或 WebM';
  }
});

function preprocessFrame() {
  captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  prepCtx.fillStyle = 'rgb(114,114,114)';
  prepCtx.fillRect(0, 0, 640, 640);
  const scale = Math.min(640 / captureCanvas.width, 640 / captureCanvas.height);
  const width = captureCanvas.width * scale;
  const height = captureCanvas.height * scale;
  const left = (640 - width) / 2;
  const top = (640 - height) / 2;
  prepCtx.drawImage(captureCanvas, left, top, width, height);
  const pixels = prepCtx.getImageData(0, 0, 640, 640).data;
  const plane = 640 * 640;
  const tensorData = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i += 1) {
    tensorData[i] = pixels[i * 4] / 255;
    tensorData[plane + i] = pixels[i * 4 + 1] / 255;
    tensorData[plane * 2 + i] = pixels[i * 4 + 2] / 255;
  }
  return {
    tensor: new ort.Tensor('float32', tensorData, [1, 3, 640, 640]),
    scale: scale,
    left: left,
    top: top
  };
}

function inferDetections(output, transform) {
  const data = output.data;
  const count = output.dims.length >= 3 ? output.dims[1] : Math.floor(data.length / 6);
  const result = [];
  for (let i = 0; i < count; i += 1) {
    const offset = i * 6;
    const confidence = data[offset + 4];
    const classId = Math.round(data[offset + 5]);
    if (confidence < DETECTION_CONFIDENCE || !KEEP_CLASSES.has(classId)) continue;
    const x1 = Math.max(0, Math.min(captureCanvas.width, (data[offset] - transform.left) / transform.scale));
    const y1 = Math.max(0, Math.min(captureCanvas.height, (data[offset + 1] - transform.top) / transform.scale));
    const x2 = Math.max(0, Math.min(captureCanvas.width, (data[offset + 2] - transform.left) / transform.scale));
    const y2 = Math.max(0, Math.min(captureCanvas.height, (data[offset + 3] - transform.top) / transform.scale));
    if (x2 - x1 < 4 || y2 - y1 < 4) continue;
    result.push({ classId: classId, confidence: confidence, box: [x1, y1, x2, y2] });
  }
  const sorted = result.sort((a, b) => b.confidence - a.confidence);
  const selected = [];
  for (const detection of sorted) {
    const overlaps = selected.some((other) => other.classId === detection.classId
      && boxIoU(other.box, detection.box) > DETECTION_NMS_IOU);
    if (overlaps) continue;
    selected.push(detection);
    if (selected.length >= 60) break;
  }
  return selected;
}

async function inferLoop(version) {
  while (version === loopVersion && !video.paused && !video.ended) {
    const started = performance.now();
    if (inferenceSession && video.readyState >= 2) {
      try {
        const frameTimestamp = video.currentTime;
        const prepared = preprocessFrame();
        const feeds = {};
        feeds[inferenceSession.inputNames[0]] = prepared.tensor;
        const outputs = await inferenceSession.run(feeds);
        if (version !== loopVersion) return;
        const output = outputs[inferenceSession.outputNames[0]];
        const detections = inferDetections(output, prepared);
        visibleObjects = updateTracks(detections, frameTimestamp);
        analyzeRisk(visibleObjects, frameTimestamp);
        const completedAt = performance.now();
        const elapsed = Math.max(1, completedAt - started);
        const frameInterval = lastInferenceTime > 0 ? completedAt - lastInferenceTime : elapsed;
        const currentFps = 1000 / Math.max(1, frameInterval);
        measuredInferenceFps = measuredInferenceFps ? measuredInferenceFps * 0.72 + currentFps * 0.28 : currentFps;
        lastInferenceTime = completedAt;
        byId('inferenceRate').textContent = '分析约 ' + measuredInferenceFps.toFixed(1) + ' 帧/秒';
        setStatus('正在分析', true);
        updateMetrics();
        renderObjects();
        renderEvents();
        updateRiskBanner();
        updateSelected();
      } catch (error) {
        setStatus('推理错误', false);
        byId('videoName').textContent = '模型推理失败：' + error.message;
        return;
      }
    }
    const elapsed = performance.now() - started;
    await new Promise((resolve) => setTimeout(resolve, Math.max(0, TARGET_INFERENCE_INTERVAL_MS - elapsed)));
  }
}

function boxCenter(box) {
  return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
}

function formatSpeedKmh(track) {
  return Number.isFinite(track.speedKmh) ? track.speedKmh.toFixed(1) + ' km/h' : '— km/h';
}

function boxIoU(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return intersection / Math.max(1, areaA + areaB - intersection);
}

function shiftBox(box, dx, dy) {
  return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy];
}

function getDisplayBox(track) {
  if (video.paused || !Number.isFinite(track.lastSeen)) return track.box;
  const age = Math.max(0, Math.min(MAX_BOX_PREDICTION_SECONDS, video.currentTime - track.lastSeen));
  return shiftBox(track.box, track.vx * age, track.vy * age);
}

function updateTracks(detections, time) {
  if (lastVideoTimestamp !== null && (time < lastVideoTimestamp - 0.2 || time - lastVideoTimestamp > 2.5)) {
    tracks.clear();
    lastEventAt.clear();
  }
  lastVideoTimestamp = time;
  const active = Array.from(tracks.values()).filter((track) => time - track.lastSeen < 1.2);
  const used = new Set();
  const objects = [];
  const diagonal = Math.hypot(captureCanvas.width, captureCanvas.height);

  for (const detection of detections) {
    const center = boxCenter(detection.box);
    let best = null;
    let bestScore = -Infinity;
    for (const track of active) {
      if (used.has(track.id) || track.classId !== detection.classId) continue;
      const elapsed = Math.max(0, Math.min(0.6, time - track.lastSeen));
      const predictedBox = shiftBox(track.box, track.vx * elapsed, track.vy * elapsed);
      const predictedCenter = boxCenter(predictedBox);
      const distance = Math.hypot(center[0] - predictedCenter[0], center[1] - predictedCenter[1]);
      const iou = boxIoU(predictedBox, detection.box);
      const distanceLimit = Math.max(diagonal * 0.045, Math.min(diagonal * 0.13, 24 + track.pixelSpeed * elapsed));
      if (iou < 0.02 && distance > distanceLimit) continue;
      const distanceScore = Math.max(0, 1 - distance / Math.max(1, distanceLimit));
      const score = iou * 0.72 + distanceScore * 0.28;
      if (score > bestScore) { best = track; bestScore = score; }
    }
    if (!best) {
      best = {
        id: nextTrackId++, classId: detection.classId, box: detection.box,
        confidence: detection.confidence, history: [], gateHistory: [], hits: 0, createdAt: time, lastSeen: time,
        pixelSpeed: 0, speedKmh: null, gateCross: null, gateState: 'waiting', direction: '方向分析中',
        trend: '正在观察', intention: '持续观察', risk: { level: 'safe', label: '暂无风险' },
        vx: 0, vy: 0
      };
      tracks.set(best.id, best);
    }
    used.add(best.id);
    best.box = detection.box.slice();
    best.confidence = detection.confidence;
    best.lastSeen = time;
    best.classId = detection.classId;
    best.hits += 1;
    const last = best.history[best.history.length - 1];
    if (!last || time - last.time >= 0.08) best.history.push({ time: time, x: center[0], y: center[1] });
    best.history = best.history.filter((point) => time - point.time <= 1.7).slice(-12);
    const gateLast = best.gateHistory[best.gateHistory.length - 1];
    if (!gateLast || time - gateLast.time >= 0.08) {
      best.gateHistory.push({ time: time, x: center[0], y: detection.box[3] });
      if (best.gateHistory.length > 2) best.gateHistory.shift();
    }
    updateMotion(best);
    updateGateSpeed(best);
    objects.push(best);
  }

  for (const [id, track] of tracks) {
    if (time - track.lastSeen > 1.2) tracks.delete(id);
  }
  if (selectedId !== null && !tracks.has(selectedId)) selectedId = null;
  return objects;
}

function updateMotion(track) {
  if (track.history.length < 2) return;
  const samples = track.history.slice(-5);
  const meanTime = samples.reduce((sum, point) => sum + point.time, 0) / samples.length;
  const meanX = samples.reduce((sum, point) => sum + point.x, 0) / samples.length;
  const meanY = samples.reduce((sum, point) => sum + point.y, 0) / samples.length;
  const variance = samples.reduce((sum, point) => sum + (point.time - meanTime) ** 2, 0);
  if (variance < 0.0001) return;
  track.vx = samples.reduce((sum, point) => sum + (point.time - meanTime) * (point.x - meanX), 0) / variance;
  track.vy = samples.reduce((sum, point) => sum + (point.time - meanTime) * (point.y - meanY), 0) / variance;
  track.pixelSpeed = Math.hypot(track.vx, track.vy);
  if (Math.abs(track.vx) > Math.abs(track.vy) * 1.25) track.direction = track.vx > 0 ? '向右行驶' : '向左行驶';
  else track.direction = track.vy > 0 ? '向下行驶' : '向上行驶';

  if (track.history.length >= 5) {
    const mid = Math.floor(track.history.length / 2);
    const oldPoint = track.history[0];
    const midPoint = track.history[mid];
    const newPoint = track.history[track.history.length - 1];
    const oldAngle = Math.atan2(midPoint.y - oldPoint.y, midPoint.x - oldPoint.x);
    const newAngle = Math.atan2(newPoint.y - midPoint.y, newPoint.x - midPoint.x);
    const delta = Math.atan2(Math.sin(newAngle - oldAngle), Math.cos(newAngle - oldAngle)) * 180 / Math.PI;
    track.intention = delta > 16 ? '右转趋势' : delta < -16 ? '左转趋势' : '保持当前方向';
  }
  track.trend = track.pixelSpeed < 8 ? '低速 / 静止' : (track.intention === '保持当前方向' ? '直行趋势' : track.intention);
}

function updateGateSpeed(track) {
  if (!gateDistance || !VEHICLE_CLASSES.has(track.classId) || track.gateHistory.length < 2) return;
  if (track.hits < 3 || track.confidence < 0.45) {
    track.speedKmh = null;
    track.gateCross = null;
    track.gateState = 'invalid';
    return;
  }
  const current = track.gateHistory[track.gateHistory.length - 1];
  const previous = track.gateHistory[track.gateHistory.length - 2];
  const frameGap = current.time - previous.time;
  if (!(frameGap > 0) || frameGap > 0.4) {
    track.speedKmh = null;
    track.gateCross = null;
    track.gateState = 'invalid';
    return;
  }
  const axis = byId('gateAxis').value;
  const before = axis === 'y' ? previous.y : previous.x;
  const after = axis === 'y' ? current.y : current.x;
  const span = axis === 'y' ? captureCanvas.height : captureCanvas.width;
  const direction = Math.sign(after - before);
  if (!direction || Math.abs(after - before) < 0.001) return;
  const crossings = [];
  for (let i = 0; i < GATE_RATIOS.length; i += 1) {
    const line = span * GATE_RATIOS[i];
    if ((before - line) * (after - line) > 0) continue;
    const fraction = (line - before) / (after - before);
    crossings.push({ index: i, time: previous.time + fraction * frameGap });
  }
  if (crossings.length > 1) {
    track.speedKmh = null;
    track.gateCross = null;
    track.gateState = 'invalid';
    return;
  }
  if (!crossings.length) return;

  const crossing = { ...crossings[0], direction, frameGap };
  const first = track.gateCross;
  if (!first || first.index === crossing.index || first.direction !== direction || crossing.time <= first.time) {
    track.gateCross = crossing;
    track.speedKmh = null;
    track.gateState = 'one-gate';
    return;
  }

  const seconds = crossing.time - first.time;
  const minSeconds = gateDistance * 3.6 / MAX_INTERVAL_SPEED_KMH;
  const timingUncertainty = (first.frameGap + crossing.frameGap) / 2;
  if (seconds < minSeconds || seconds <= 0 || timingUncertainty > seconds * 0.3) {
    track.speedKmh = null;
    track.gateCross = null;
    track.gateState = 'invalid';
    return;
  }

  const speed = gateDistance / seconds * 3.6;
  track.speedKmh = Number.isFinite(speed) && speed <= MAX_INTERVAL_SPEED_KMH ? speed : null;
  track.gateCross = null;
  track.gateState = track.speedKmh === null ? 'invalid' : 'measured';
}

function analyzeRisk(objects, time) {
  for (const object of objects) object.risk = { level: 'safe', label: '暂无风险', ttc: null };
  const currentPairs = new Set();
  let selectedEvent = null;
  for (let i = 0; i < objects.length; i += 1) {
    for (let j = i + 1; j < objects.length; j += 1) {
      const a = objects[i];
      const b = objects[j];
      if (!(VEHICLE_CLASSES.has(a.classId) || VEHICLE_CLASSES.has(b.classId))) continue;
      if (a.history.length < 4 || b.history.length < 4) continue;
      const aHistory = a.history[a.history.length - 1].time - a.history[0].time;
      const bHistory = b.history[b.history.length - 1].time - b.history[0].time;
      if (aHistory < 0.35 || bHistory < 0.35 || a.confidence < 0.38 || b.confidence < 0.38) continue;
      const ca = boxCenter(a.box);
      const cb = boxCenter(b.box);
      const rx = cb[0] - ca[0];
      const ry = cb[1] - ca[1];
      const distance = Math.hypot(rx, ry);
      let level = null;
      let ttc = null;
      const radiusA = Math.max(8, Math.hypot(a.box[2] - a.box[0], a.box[3] - a.box[1]) * 0.24);
      const radiusB = Math.max(8, Math.hypot(b.box[2] - b.box[0], b.box[3] - b.box[1]) * 0.24);
      const combinedRadius = radiusA + radiusB;
      const boxOverlap = boxIoU(a.box, b.box) > 0.12;
      const vx = b.vx - a.vx;
      const vy = b.vy - a.vy;
      const velocity2 = vx * vx + vy * vy;
      const closing = rx * vx + ry * vy < 0;
      if (boxOverlap && velocity2 > 100) {
        level = 'danger';
        ttc = 0;
      } else if (distance < combinedRadius * 0.58 && velocity2 > 36) {
        level = 'danger';
        ttc = 0;
      } else if (closing && velocity2 > 64) {
        const closest = -(rx * vx + ry * vy) / velocity2;
        if (closest > 0 && closest <= 3) {
          const futureGap = Math.hypot(rx + vx * closest, ry + vy * closest);
          if (futureGap < combinedRadius * 0.78 && closest <= 1.2) { level = 'danger'; ttc = closest; }
          else if (futureGap < combinedRadius * 1.5) { level = 'warning'; ttc = closest; }
        }
      }
      if (!level) continue;
      const key = Math.min(a.id, b.id) + ':' + Math.max(a.id, b.id);
      currentPairs.add(key);
      const previousRisk = riskStreaks.get(key);
      const streak = previousRisk && time - previousRisk.time <= 0.9 ? previousRisk.count + 1 : 1;
      riskStreaks.set(key, { count: streak, time: time });
      if (streak < 2) continue;
      const label = ttc === 0 ? '目标距离过近' : '预测路径交汇';
      for (const object of [a, b]) {
        if (severity(level) > severity(object.risk.level)) object.risk = { level: level, label: label, ttc: ttc };
      }
      const previousEventAt = lastEventAt.has(key) ? lastEventAt.get(key) : -100;
      if (time - previousEventAt >= 10) {
        const candidate = { time: time, vehicleId: a.id, otherId: b.id, label: label, level: level, ttc: ttc, pairKey: key };
        if (!selectedEvent || severity(level) > severity(selectedEvent.level)
          || (severity(level) === severity(selectedEvent.level) && (ttc ?? 99) < (selectedEvent.ttc ?? 99))) {
          selectedEvent = candidate;
        }
      }
    }
  }
  for (const [key, state] of riskStreaks) if (time - state.time > 0.9) riskStreaks.delete(key);
  if (selectedEvent && time - lastGlobalEventAt >= 2.5) {
    events.unshift(selectedEvent);
    events = events.slice(0, 30);
    lastEventAt.set(selectedEvent.pairKey, time);
    lastReplayAt = time;
    lastGlobalEventAt = time;
  }
}

function severity(level) { return level === 'danger' ? 2 : level === 'warning' ? 1 : 0; }
function getColor(object) {
  if (object.risk.level === 'danger') return '#e11d48';
  if (object.risk.level === 'warning') return '#d97706';
  return '#2563eb';
}

function drawOverlay() {
  if (overlay.width && overlay.height) {
    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    overlayCtx.save();
    overlayCtx.strokeStyle = 'rgba(255,193,100,.82)';
    overlayCtx.fillStyle = 'rgba(255,193,100,.95)';
    overlayCtx.lineWidth = 2;
    const axis = byId('gateAxis').value;
    for (let i = 0; i < GATE_RATIOS.length; i += 1) {
      const pos = (axis === 'y' ? overlay.height : overlay.width) * GATE_RATIOS[i];
      overlayCtx.beginPath();
      if (axis === 'y') { overlayCtx.moveTo(0, pos); overlayCtx.lineTo(overlay.width, pos); }
      else { overlayCtx.moveTo(pos, 0); overlayCtx.lineTo(pos, overlay.height); }
      overlayCtx.stroke();
      overlayCtx.font = '12px sans-serif';
      overlayCtx.fillText('测速线 ' + (i === 0 ? 'A' : 'B'), axis === 'y' ? 8 : pos + 5, axis === 'y' ? Math.max(14, pos - 5) : 16);
    }
    overlayCtx.restore();
    const scale = overlay.width / 960;
    const fontSize = Math.max(9, Math.round(11 * scale));
    overlayCtx.font = '600 ' + fontSize + 'px "Noto Sans SC", sans-serif';
    overlayCtx.textBaseline = 'middle';
    for (const object of visibleObjects) {
      const [x1, y1, x2, y2] = getDisplayBox(object);
      const color = getColor(object);
      const selected = object.id === selectedId;
      overlayCtx.lineWidth = selected ? 3 : 2;
      overlayCtx.strokeStyle = color;
      overlayCtx.shadowColor = color;
      overlayCtx.shadowBlur = selected ? 11 : 4;
      overlayCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      overlayCtx.shadowBlur = 0;
      const riskText = object.risk.level === 'danger' ? ' · 高风险' : object.risk.level === 'warning' ? ' · 预警' : '';
      const speedText = formatSpeedKmh(object);
      const label = 'ID ' + object.id + ' · ' + CLASS_NAMES[object.classId] + ' · 区间均速 ' + speedText + riskText;
      const labelWidth = Math.min(overlay.width - 4, overlayCtx.measureText(label).width + 12);
      const labelHeight = fontSize + 9;
      const labelY = Math.max(0, y1 - labelHeight + 2);
      const labelX = Math.max(2, Math.min(x1, overlay.width - labelWidth - 2));
      overlayCtx.fillStyle = color;
      overlayCtx.fillRect(labelX, labelY, labelWidth, labelHeight);
      overlayCtx.fillStyle = '#ffffff';
      overlayCtx.fillText(label, labelX + 6, labelY + labelHeight / 2, labelWidth - 10);
    }
  }
  requestAnimationFrame(drawOverlay);
}

function updateMetrics() {
  byId('metricObjects').textContent = String(visibleObjects.length);
  byId('metricRisk').textContent = String(visibleObjects.filter((object) => object.risk.level !== 'safe').length);
  byId('metricEvents').textContent = String(events.length);
  byId('riskBadge').textContent = String(visibleObjects.filter((object) => object.risk.level !== 'safe').length);
  byId('eventCountLabel').textContent = '本次 ' + events.length + ' 条';
}

function updateRiskBanner() {
  const level = visibleObjects.reduce((highest, object) => severity(object.risk.level) > severity(highest) ? object.risk.level : highest, 'safe');
  const banner = byId('riskBanner');
  banner.classList.remove('risk-banner-idle', 'risk-banner-warning', 'risk-banner-danger');
  if (level === 'danger') {
    banner.classList.add('risk-banner-danger');
    byId('riskBannerTitle').textContent = '发现高风险运动趋势';
    byId('riskBannerText').textContent = '相关目标已标红，请查看事件记录与局部画面';
  } else if (level === 'warning') {
    banner.classList.add('risk-banner-warning');
    byId('riskBannerTitle').textContent = '发现需要关注的运动趋势';
    byId('riskBannerText').textContent = '两目标运动方向接近，建议人工复核';
  } else {
    banner.classList.add('risk-banner-idle');
    byId('riskBannerTitle').textContent = '暂无风险预警';
    byId('riskBannerText').textContent = inferenceSession
      ? '载入视频后开始分析目标动态'
      : '正在准备浏览器检测模型，请保持网络连接';
  }
}

function renderObjects() {
  const body = byId('objectRows');
  if (!visibleObjects.length) {
    body.innerHTML = '<tr class="table-empty-row"><td colspan="7"><span>◎</span>播放视频后，识别结果会显示在这里</td></tr>';
    return;
  }
  body.innerHTML = visibleObjects.map((object) => {
    const cls = object.id === selectedId ? ' class="selected-row"' : '';
    const level = object.risk.level === 'danger' ? 'danger' : object.risk.level === 'warning' ? 'warning' : 'safe';
    const riskText = object.risk.level === 'danger' ? '高风险' : object.risk.level === 'warning' ? '需关注' : '正常';
    const speed = formatSpeedKmh(object);
    return '<tr' + cls + ' data-id="' + object.id + '"><td><b>ID ' + object.id + '</b></td><td>' + CLASS_NAMES[object.classId] + '</td><td>' + speed + '</td><td>' + object.direction + '</td><td>' + object.trend + '</td><td><span class="risk-pill ' + level + '">' + riskText + '</span></td><td>' + Math.round(object.confidence * 100) + '%</td></tr>';
  }).join('');
  body.querySelectorAll('tr[data-id]').forEach((row) => row.addEventListener('click', () => {
    selectedId = Number(row.dataset.id);
    renderObjects();
    updateSelected();
  }));
}

function renderEvents() {
  const feed = byId('eventFeed');
  byId('eventCountLabel').textContent = '本次 ' + events.length + ' 条';
  if (!events.length) {
    feed.innerHTML = '<div class="feed-empty"><span>◌</span><b>还没有预警事件</b><small>检测到风险时将在这里显示</small></div>';
    return;
  }
  feed.innerHTML = events.slice(0, 10).map((item, index) => {
    const className = item.level === 'danger' ? 'event-danger' : 'event-warning';
    const time = formatTime(item.time);
    return '<button type="button" class="event-item ' + className + '" data-event="' + index + '"><span class="event-time">' + time + '</span><b>' + item.label + '</b><small>目标 ID ' + item.vehicleId + ' / ' + item.otherId + (item.ttc === null ? '' : ' · TTC ' + item.ttc.toFixed(1) + ' 秒') + '</small></button>';
  }).join('');
  feed.querySelectorAll('[data-event]').forEach((button) => button.addEventListener('click', async () => {
    const item = events[Number(button.dataset.event)];
    if (!item) return;
    selectedId = item.vehicleId;
    lastReplayAt = item.time;
    startReplay(item.time, item.label + ' · 前后各 5 秒');
    updateSelected();
  }));
}

function updateSelected() {
  const object = selectedId === null ? null : tracks.get(selectedId);
  byId('selectedId').textContent = object ? 'ID ' + object.id : '未选择';
  byId('cropPlaceholder').style.display = object ? 'none' : 'grid';
  byId('replayButton').disabled = events.length === 0;
  if (!object) {
    byId('selectedInfo').innerHTML = '<span class="muted">尚未选中监控目标</span>';
    cropCtx.clearRect(0, 0, cropCanvas.width, cropCanvas.height);
    return;
  }
  const speed = formatSpeedKmh(object);
  const speedLabel = Number.isFinite(object.speedKmh) ? '区间均速 ' + speed : '区间均速 — km/h';
  let speedStatus = '等待车辆通过测速线 A';
  if (!gateDistance) speedStatus = '填写两条测速线间距后启用';
  else if (object.gateState === 'one-gate') speedStatus = '已过一条测速线，等待另一条';
  else if (object.gateState === 'invalid') speedStatus = '本次数据无效，请检查框、方向和间距';
  else if (object.gateState === 'measured') speedStatus = '车辆已通过两条测速线';
  byId('selectedInfo').innerHTML = '<b>' + CLASS_NAMES[object.classId] + '</b><span>' + speedLabel + '</span><span>' + speedStatus + '</span><span>' + object.direction + '</span><span>' + object.intention + '</span><span>风险：' + object.risk.label + '</span>';
  const [x1, y1, x2, y2] = object.box;
  const marginX = Math.max(12, (x2 - x1) * 0.25);
  const marginY = Math.max(12, (y2 - y1) * 0.25);
  const sx = Math.max(0, x1 - marginX);
  const sy = Math.max(0, y1 - marginY);
  const sw = Math.min(captureCanvas.width - sx, (x2 - x1) + marginX * 2);
  const sh = Math.min(captureCanvas.height - sy, (y2 - y1) + marginY * 2);
  if (sw > 0 && sh > 0) {
    cropCtx.clearRect(0, 0, cropCanvas.width, cropCanvas.height);
    cropCtx.drawImage(captureCanvas, sx, sy, sw, sh, 0, 0, cropCanvas.width, cropCanvas.height);
  }
}

stage.addEventListener('click', (event) => {
  if (!overlay.width || !overlay.height) return;
  const rect = overlay.getBoundingClientRect();
  if (event.target === video && event.clientY > rect.bottom - 56) return;
  const x = (event.clientX - rect.left) * overlay.width / rect.width;
  const y = (event.clientY - rect.top) * overlay.height / rect.height;
  const object = [...visibleObjects].reverse().find((item) => {
    const [x1, y1, x2, y2] = getDisplayBox(item);
    return x >= x1 && x <= x2 && y >= y1 && y <= y2;
  });
  if (object) {
    selectedId = object.id;
    renderObjects();
    updateSelected();
  }
});

function tickClock() {
  const now = new Date();
  byId('clock').textContent = now.toLocaleTimeString('zh-CN', { hour12: false });
  byId('dateText').textContent = now.toLocaleDateString('zh-CN', { year: 'numeric', month: '2-digit', day: '2-digit', weekday: 'short' });
}

async function boot() {
  tickClock();
  setInterval(tickClock, 1000);
  setInterval(updateVideoTime, 300);
  const savedDistance = Number(localStorage.getItem('roadSightGateDistance'));
  if (savedDistance > 0) {
    gateDistance = savedDistance;
    byId('speedDistance').value = String(savedDistance);
    byId('applySpeed').textContent = '已标定';
  }
  if (!window.ort) {
    byId('modelName').textContent = '无法载入推理组件：请检查网络';
    setStatus('模型加载失败', false);
    byId('riskBannerText').textContent = '推理组件无法连接，请检查网络后刷新页面';
    return;
  }
  try {
    ort.env.wasm.wasmPaths = ORT_CDN;
    const supportsWebGpu = Boolean(navigator.gpu);
    ort.env.wasm.proxy = !supportsWebGpu;
    slowModelLoadTimer = setTimeout(() => {
      if (inferenceSession) return;
      byId('modelName').textContent = '模型仍在加载（约 10 MB），请保持网络连接';
      byId('metricStatus').textContent = '模型加载较慢';
      byId('riskBannerText').textContent = '首次打开正在下载并初始化检测模型，完成后会自动开始分析';
    }, 20000);
    if (supportsWebGpu) {
      try {
        inferenceSession = await ort.InferenceSession.create(MODEL_URL, {
          executionProviders: ['webgpu', 'wasm'],
          graphOptimizationLevel: 'all'
        });
        inferenceBackend = 'webgpu';
      } catch (gpuError) {
        ort.env.wasm.proxy = true;
        inferenceSession = await ort.InferenceSession.create(MODEL_URL, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all'
        });
        inferenceBackend = 'wasm';
      }
    } else {
      inferenceSession = await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all'
      });
      inferenceBackend = 'wasm';
    }
    clearTimeout(slowModelLoadTimer);
    slowModelLoadTimer = null;
    byId('modelName').textContent = inferenceBackend === 'webgpu'
      ? 'YOLO26n · GPU 推理'
      : 'YOLO26n · WASM 推理';
    setStatus('模型已就绪', false);
    if (!currentSourceName) await setVideoSource('CASE.mp4', '案例视频 · CASE', false);
  } catch (error) {
    clearTimeout(slowModelLoadTimer);
    slowModelLoadTimer = null;
    byId('modelName').textContent = '模型载入失败：' + error.message;
    byId('videoName').textContent = '请确认模型文件和网络连接可用';
    setStatus('模型加载失败', false);
    byId('riskBannerText').textContent = '检测模型加载失败，请检查网络后刷新页面';
  }
  requestAnimationFrame(drawOverlay);
}

boot();


