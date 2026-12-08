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
const DETECTION_CONFIDENCE = 0.3;
const DETECTION_NMS_IOU = 0.5;
const TARGET_INFERENCE_INTERVAL_MS = 0;
const MAX_BOX_PREDICTION_SECONDS = 0.9;
const MAX_TRACK_COAST_SECONDS = 0.48;
const MAX_INTERVAL_SPEED_KMH = 120;
const DEFAULT_GATE_DISTANCE_M = 6;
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
let gateDistance = DEFAULT_GATE_DISTANCE_M;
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
  try {
    await video.play();
  } catch (error) {
    setStatus('点击视频播放开始分析', false);
  }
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
  startInferenceLoop();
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

function startInferenceLoop() {
  if (!inferenceSession || video.paused || video.ended) return;
  lastInferenceTime = 0;
  loopVersion += 1;
  inferLoop(loopVersion);
}

function inferDetections(output, transform) {
  const data = output.data;
  const dims = output.dims || [];
  let count;
  let featureCount;
  let readValue;
  let endToEnd = false;
  if (dims.length === 3 && dims[2] === 6) {
    count = dims[1];
    featureCount = 6;
    endToEnd = true;
    readValue = (row, feature) => data[row * 6 + feature];
  } else if (dims.length === 3 && dims[1] === 6) {
    count = dims[2];
    featureCount = 6;
    endToEnd = true;
    readValue = (row, feature) => data[feature * count + row];
  } else if (dims.length === 3 && dims[2] >= 5 && dims[2] <= 100) {
    count = dims[1];
    featureCount = dims[2];
    readValue = (row, feature) => data[row * featureCount + feature];
  } else if (dims.length === 3 && dims[1] >= 5 && dims[1] <= 100) {
    count = dims[2];
    featureCount = dims[1];
    readValue = (row, feature) => data[feature * count + row];
  } else {
    count = Math.floor(data.length / 6);
    featureCount = 6;
    endToEnd = true;
    readValue = (row, feature) => data[row * 6 + feature];
  }
  const result = [];
  for (let i = 0; i < count; i += 1) {
    let x1;
    let y1;
    let x2;
    let y2;
    let confidence;
    let classId;
    if (endToEnd) {
      x1 = readValue(i, 0);
      y1 = readValue(i, 1);
      x2 = readValue(i, 2);
      y2 = readValue(i, 3);
      confidence = readValue(i, 4);
      classId = Math.round(readValue(i, 5));
    } else {
      const cx = readValue(i, 0);
      const cy = readValue(i, 1);
      const width = readValue(i, 2);
      const height = readValue(i, 3);
      confidence = -Infinity;
      classId = -1;
      const classStart = featureCount === 85 ? 5 : 4;
      const objectness = featureCount === 85 ? readValue(i, 4) : 1;
      for (let classIndex = classStart; classIndex < featureCount; classIndex += 1) {
        const score = readValue(i, classIndex) * objectness;
        if (score > confidence) {
          confidence = score;
          classId = classIndex - classStart;
        }
      }
      x1 = cx - width / 2;
      y1 = cy - height / 2;
      x2 = cx + width / 2;
      y2 = cy + height / 2;
    }
    if (confidence < DETECTION_CONFIDENCE || !KEEP_CLASSES.has(classId)) continue;
    if (![x1, y1, x2, y2, confidence].every(Number.isFinite) || x2 <= x1 || y2 <= y1) continue;
    const coords = [x1, y1, x2, y2];
    if (Math.max(...coords.map((value) => Math.abs(value))) <= 2) {
      x1 *= 640; y1 *= 640; x2 *= 640; y2 *= 640;
    }
    const centerX = (x1 + x2) / 2;
    const centerY = (y1 + y2) / 2;
    const contentRight = transform.left + captureCanvas.width * transform.scale;
    const contentBottom = transform.top + captureCanvas.height * transform.scale;
    if (centerX < transform.left || centerX > contentRight || centerY < transform.top || centerY > contentBottom) continue;
    const mappedX1 = Math.max(0, Math.min(captureCanvas.width, (x1 - transform.left) / transform.scale));
    const mappedY1 = Math.max(0, Math.min(captureCanvas.height, (y1 - transform.top) / transform.scale));
    const mappedX2 = Math.max(0, Math.min(captureCanvas.width, (x2 - transform.left) / transform.scale));
    const mappedY2 = Math.max(0, Math.min(captureCanvas.height, (y2 - transform.top) / transform.scale));
    if (mappedX2 - mappedX1 < 4 || mappedY2 - mappedY1 < 4) continue;
    result.push({ classId: classId, confidence: confidence, box: [mappedX1, mappedY1, mappedX2, mappedY2] });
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
  const usedTracks = new Set();
  const matchedDetections = new Map();
  const objects = [];
  const diagonal = Math.hypot(captureCanvas.width, captureCanvas.height);

  // Score every plausible detection/track pair first, then assign the strongest pairs.
  // This avoids detection-order bias when two same-class vehicles pass close together.
  const candidates = [];
  for (let detectionIndex = 0; detectionIndex < detections.length; detectionIndex += 1) {
    const detection = detections[detectionIndex];
    for (const track of active) {
      if (track.classId !== detection.classId) continue;
      const elapsed = Math.max(0, Math.min(0.8, time - track.lastSeen));
      const predictedBox = shiftBox(track.box, track.vx * elapsed, track.vy * elapsed);
      const detectionCenter = boxCenter(detection.box);
      const predictedCenter = boxCenter(predictedBox);
      const distance = Math.hypot(detectionCenter[0] - predictedCenter[0], detectionCenter[1] - predictedCenter[1]);
      const iou = boxIoU(predictedBox, detection.box);
      const trackSize = Math.hypot(track.box[2] - track.box[0], track.box[3] - track.box[1]);
      const detectionSize = Math.hypot(detection.box[2] - detection.box[0], detection.box[3] - detection.box[1]);
      const trackArea = Math.max(1, (track.box[2] - track.box[0]) * (track.box[3] - track.box[1]));
      const detectionArea = Math.max(1, (detection.box[2] - detection.box[0]) * (detection.box[3] - detection.box[1]));
      const areaRatio = detectionArea / trackArea;
      if (areaRatio < 0.18 || areaRatio > 5.5) continue;
      const distanceLimit = Math.min(diagonal * 0.16, Math.max(20, track.pixelSpeed * elapsed + Math.max(trackSize, detectionSize) * 0.9));
      if (iou < 0.02 && distance > distanceLimit) continue;
      const distanceScore = Math.max(0, 1 - distance / Math.max(1, distanceLimit));
      const sizeScore = Math.exp(-Math.abs(Math.log(areaRatio)));
      candidates.push({ detectionIndex: detectionIndex, track: track, score: iou * 0.55 + distanceScore * 0.3 + sizeScore * 0.15 });
    }
  }
  candidates.sort((a, b) => b.score - a.score);
  for (const candidate of candidates) {
    if (candidate.score < 0.2 || usedTracks.has(candidate.track.id) || matchedDetections.has(candidate.detectionIndex)) continue;
    usedTracks.add(candidate.track.id);
    matchedDetections.set(candidate.detectionIndex, candidate.track);
  }

  for (let detectionIndex = 0; detectionIndex < detections.length; detectionIndex += 1) {
    const detection = detections[detectionIndex];
    const center = boxCenter(detection.box);
    let best = matchedDetections.get(detectionIndex);
    if (!best) {
      best = {
        id: nextTrackId++, classId: detection.classId, box: detection.box,
        confidence: detection.confidence, history: [], gateHistory: [], hits: 0, createdAt: time, lastSeen: time,
        pixelSpeed: 0, speedKmh: null, gateCross: null, gateState: 'waiting', gateAxis: null, gateProcessedTime: null, isPredicted: false,
        direction: '方向分析中', trend: '正在观察', intention: '持续观察',
        risk: { level: 'safe', label: '暂无风险' }, vx: 0, vy: 0
      };
      tracks.set(best.id, best);
    }
    best.isPredicted = false;
    best.box = detection.box.slice();
    best.confidence = detection.confidence;
    best.lastSeen = time;
    best.classId = detection.classId;
    best.hits += 1;
    const last = best.history[best.history.length - 1];
    if (!last || time - last.time >= 0.08) best.history.push({ time: time, x: center[0], y: center[1] });
    best.history = best.history.filter((point) => time - point.time <= 1.7).slice(-12);
    const gateLast = best.gateHistory[best.gateHistory.length - 1];
    if (!gateLast || time - gateLast.time >= 0.05) {
      best.gateHistory.push({ time: time, x: center[0], y: detection.box[3] });
      best.gateHistory = best.gateHistory.filter((point) => time - point.time <= 3).slice(-48);
    }
    updateMotion(best);
    updateGateSpeed(best);
    objects.push(best);
  }

  for (const [id, track] of tracks) {
    const age = time - track.lastSeen;
    if (age > 1.2) tracks.delete(id);
    else if (!usedTracks.has(id) && age > 0 && age <= MAX_TRACK_COAST_SECONDS) {
      track.isPredicted = true;
      objects.push(track);
    }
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
  if (!track.gateAxis && track.history.length >= 3) track.gateAxis = Math.abs(track.vy) >= Math.abs(track.vx) ? 'y' : 'x';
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
  if (!VEHICLE_CLASSES.has(track.classId) || !track.gateAxis || track.gateHistory.length < 2) return;
  const axis = track.gateAxis;
  const span = axis === 'y' ? captureCanvas.height : captureCanvas.width;
  let startIndex = 1;
  if (Number.isFinite(track.gateProcessedTime)) {
    const nextIndex = track.gateHistory.findIndex((point, index) => index > 0 && point.time > track.gateProcessedTime + 1e-6);
    startIndex = nextIndex < 0 ? track.gateHistory.length : nextIndex;
  }
  for (let sampleIndex = startIndex; sampleIndex < track.gateHistory.length; sampleIndex += 1) {
    const previous = track.gateHistory[sampleIndex - 1];
    const current = track.gateHistory[sampleIndex];
    const frameGap = current.time - previous.time;
    track.gateProcessedTime = current.time;
    if (!(frameGap > 0) || frameGap > 2) {
      track.gateCross = null;
      track.speedKmh = null;
      track.gateState = 'waiting';
      continue;
    }
    if (track.gateCross && current.time - track.gateCross.time > 3) {
      track.gateCross = null;
      track.gateState = 'waiting';
    }
    const before = axis === 'y' ? previous.y : previous.x;
    const after = axis === 'y' ? current.y : current.x;
    const direction = Math.sign(after - before);
    if (!direction || Math.abs(after - before) < 0.001) continue;
    const crossings = [];
    for (let i = 0; i < GATE_RATIOS.length; i += 1) {
      const line = span * GATE_RATIOS[i];
      const crossed = (before < line && after >= line) || (before > line && after <= line);
      if (!crossed) continue;
      const fraction = (line - before) / (after - before);
      crossings.push({ index: i, time: previous.time + fraction * frameGap });
    }
    crossings.sort((a, b) => a.time - b.time);
    for (const crossing of crossings) {
      const event = { ...crossing, direction: direction, frameGap: frameGap };
      const first = track.gateCross;
      if (!first || first.index === event.index || first.direction !== direction || event.time <= first.time) {
        track.gateCross = event;
        track.gateState = 'one-gate';
        continue;
      }

      const seconds = event.time - first.time;
      const speed = gateDistance / seconds * 3.6;
      const reliableSamples = track.hits >= 3 && track.confidence >= DETECTION_CONFIDENCE;
      if (seconds <= 0 || !reliableSamples || !Number.isFinite(speed) || speed > MAX_INTERVAL_SPEED_KMH) {
        track.speedKmh = null;
        track.gateState = 'invalid';
      } else {
        track.speedKmh = speed;
        track.gateState = 'measured';
      }
      track.gateCross = null;
    }
  }
}

function analyzeRisk(objects, time) {
  for (const object of objects) object.risk = { level: 'safe', label: '暂无风险', ttc: null };
  const currentPairs = new Set();
  let selectedEvent = null;
  for (let i = 0; i < objects.length; i += 1) {
    for (let j = i + 1; j < objects.length; j += 1) {
      const a = objects[i];
      const b = objects[j];
      if (a.isPredicted || b.isPredicted) continue;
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
    overlayCtx.setLineDash([]);
    for (let i = 0; i < GATE_RATIOS.length; i += 1) {
      const y = overlay.height * GATE_RATIOS[i];
      const x = overlay.width * GATE_RATIOS[i];
      overlayCtx.globalAlpha = 0.76;
      overlayCtx.beginPath();
      overlayCtx.moveTo(0, y);
      overlayCtx.lineTo(overlay.width, y);
      overlayCtx.stroke();
      overlayCtx.globalAlpha = 0.28;
      overlayCtx.setLineDash([5, 5]);
      overlayCtx.beginPath();
      overlayCtx.moveTo(x, 0);
      overlayCtx.lineTo(x, overlay.height);
      overlayCtx.stroke();
      overlayCtx.setLineDash([]);
      overlayCtx.globalAlpha = 0.95;
      overlayCtx.font = '12px sans-serif';
      overlayCtx.fillText('测速线 ' + (i === 0 ? 'A' : 'B'), 8, Math.max(14, y - 5));
    }
    overlayCtx.globalAlpha = 1;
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
  let speedStatus = '等待车辆通过横道测速区';
  if (object.gateState === 'one-gate') speedStatus = '已过一条测速线，等待另一条';
  else if (object.gateState === 'invalid') speedStatus = '速度超出可信范围或追踪采样不足';
  else if (object.gateState === 'measured') speedStatus = '车辆已通过两条测速线';
  byId('selectedInfo').innerHTML = '<b>' + CLASS_NAMES[object.classId] + '</b><span>' + speedLabel + '</span><span>' + speedStatus + '</span><span>' + object.direction + '</span><span>' + object.intention + '</span><span>风险：' + object.risk.label + '</span>';
  const [x1, y1, x2, y2] = getDisplayBox(object);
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
    else if (!video.paused) startInferenceLoop();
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


