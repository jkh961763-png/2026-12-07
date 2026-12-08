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

function syncOverlayGeometry() {
  if (!video.videoWidth || !video.videoHeight) return;
  const stageWidth = stage.clientWidth;
  const stageHeight = stage.clientHeight;
  if (!stageWidth || !stageHeight) return;

  // The video uses object-fit: contain. Keep the canvas over the actual video
  // image area instead of stretching it across any letterbox bars.
  const scale = Math.min(stageWidth / video.videoWidth, stageHeight / video.videoHeight);
  const width = video.videoWidth * scale;
  const height = video.videoHeight * scale;
  overlay.style.inset = 'auto';
  overlay.style.left = ((stageWidth - width) / 2) + 'px';
  overlay.style.top = ((stageHeight - height) / 2) + 'px';
  overlay.style.width = width + 'px';
  overlay.style.height = height + 'px';
}

if (typeof ResizeObserver === 'function') {
  new ResizeObserver(syncOverlayGeometry).observe(stage);
} else {
  window.addEventListener('resize', syncOverlayGeometry);
}

const MODEL_URL = 'yolo26n.onnx';
const ORT_CDN_BASES = [
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/',
  'https://unpkg.com/onnxruntime-web@1.22.0/dist/'
];
const MODEL_CACHE_NAME = 'road-sight-yolo26n-cache-v1';
const CLASS_NAMES = { 0: '行人', 1: '自行车', 2: '小汽车', 3: '摩托车', 5: '公交车', 7: '卡车' };
const KEEP_CLASSES = new Set(Object.keys(CLASS_NAMES).map(Number));
const VEHICLE_CLASSES = new Set([2, 3, 5, 7]);
const DETECTION_CONFIDENCE = 0.38;
const DETECTION_NMS_IOU = 0.5;
const tracks = new Map();
let visibleObjects = [];
let events = [];
let selectedId = null;
let nextTrackId = 1;
let loopVersion = 0;
let seekVersion = 0;
let currentSourceName = '';
let activeObjectUrl = null;
let autoPlayOnReady = false;
let replayRange = null;
let lastReplayAt = null;
let lastInferenceTime = 0;
let measuredInferenceFps = 0;
let speedCalibration = null;
let calibrationMode = false;
let calibrationDraftDistance = null;
let calibrationPoints = [];
let inferenceSession = null;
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
  autoPlayOnReady = true;
  speedCalibration = null;
  calibrationMode = false;
  calibrationDraftDistance = null;
  calibrationPoints = [];
  updateCalibrationHint();
  updateCalibrationButton();
  video.controls = true;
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

byId('speedCalibrate').addEventListener('click', () => {
  if (!video.videoWidth) {
    byId('videoName').textContent = '请先选择视频，再校准真实速度';
    return;
  }
  byId('calibrationError').textContent = '';
  byId('speedDistance').value = speedCalibration ? String(speedCalibration.distance) : '';
  byId('speedDialog').showModal();
});
byId('closeSpeedDialog').addEventListener('click', () => byId('speedDialog').close());
byId('cancelSpeedDialog').addEventListener('click', () => byId('speedDialog').close());
byId('startCalibration').addEventListener('click', () => {
  const distance = Number(byId('speedDistance').value);
  if (!Number.isFinite(distance) || distance < 0.5) {
    byId('calibrationError').textContent = '请输入不小于 0.5 米的实际距离。';
    byId('speedDistance').focus();
    return;
  }
  calibrationDraftDistance = distance;
  calibrationPoints = [];
  calibrationMode = true;
  byId('speedDialog').close();
  video.pause();
  video.controls = false;
  updateCalibrationHint();
});
byId('cancelCalibration').addEventListener('click', () => {
  calibrationMode = false;
  calibrationDraftDistance = null;
  calibrationPoints = [];
  video.controls = true;
  updateCalibrationHint();
});

function updateCalibrationHint(message) {
  const hint = byId('calibrationHint');
  if (!hint) return;
  hint.hidden = !calibrationMode && !message;
  byId('calibrationHintText').textContent = message || (calibrationPoints.length === 0
    ? '请点击第一个路面校准点'
    : '请点击第二个路面校准点');
  byId('cancelCalibration').hidden = !calibrationMode;
}

function updateCalibrationButton() {
  const button = byId('speedCalibrate');
  if (button) button.textContent = speedCalibration ? '已校准 · 重设' : '速度校准';
}

function clearTrackSpeedMeasurements() {
  for (const track of tracks.values()) {
    track.gateCross = null;
    track.speedKmh = null;
    track.speedReview = false;
  }
  renderObjects();
  updateSelected();
}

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
  syncOverlayGeometry();
  byId('frameResolution').textContent = video.videoWidth + ' × ' + video.videoHeight;
  updateVideoTime();
  if (autoPlayOnReady && inferenceSession) {
    autoPlayOnReady = false;
    video.play().catch(() => {});
  }
});

video.addEventListener('play', () => {
  setStatus('正在分析', true);
  updateReplayControls();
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
  seekVersion += 1;
  if (replayRange && (video.currentTime < replayRange.start || video.currentTime > replayRange.end)) {
    video.currentTime = Math.max(replayRange.start, Math.min(replayRange.end, video.currentTime));
    return;
  }
  tracks.clear();
  visibleObjects = [];
  selectedId = null;
  renderObjects();
  updateSelected();
  updateMetrics();
  updateRiskBanner();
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
        const frameTime = video.currentTime;
        const seekAtStart = seekVersion;
        const prepared = preprocessFrame();
        const feeds = {};
        feeds[inferenceSession.inputNames[0]] = prepared.tensor;
        const outputs = await inferenceSession.run(feeds);
        if (version !== loopVersion) return;
        // Ignore a result if the user sought to a different part of the video
        // while this inference was still running.
        if (seekAtStart !== seekVersion || Math.abs(video.currentTime - frameTime) > 0.75) {
          const retryDelay = Math.max(0, 120 - (performance.now() - started));
          await new Promise((resolve) => setTimeout(resolve, retryDelay));
          continue;
        }
        const output = outputs[inferenceSession.outputNames[0]];
        const detections = inferDetections(output, prepared);
        visibleObjects = updateTracks(detections, frameTime);
        analyzeRisk(visibleObjects, frameTime);
        const elapsed = Math.max(1, performance.now() - started);
        measuredInferenceFps = measuredInferenceFps ? measuredInferenceFps * 0.72 + (1000 / elapsed) * 0.28 : 1000 / elapsed;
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
    await new Promise((resolve) => setTimeout(resolve, Math.max(0, 120 - elapsed)));
  }
}

function boxCenter(box) {
  return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
}

function getDisplayedBox(track) {
  const box = track.box;
  const age = Math.max(0, Math.min(0.25, video.currentTime - track.lastSeen));
  if (age === 0 || track.history.length < 3) return box;

  // Inference is asynchronous while playback continues. Predict the box from
  // the captured frame to the frame currently visible in the player.
  const boxWidth = box[2] - box[0];
  const boxHeight = box[3] - box[1];
  const maxDx = Math.min(captureCanvas.width * 0.12, Math.max(10, boxWidth * 1.8));
  const maxDy = Math.min(captureCanvas.height * 0.12, Math.max(10, boxHeight * 1.8));
  const dx = Math.max(-maxDx, Math.min(maxDx, track.vx * age));
  const dy = Math.max(-maxDy, Math.min(maxDy, track.vy * age));
  return [
    Math.max(0, Math.min(captureCanvas.width, box[0] + dx)),
    Math.max(0, Math.min(captureCanvas.height, box[1] + dy)),
    Math.max(0, Math.min(captureCanvas.width, box[2] + dx)),
    Math.max(0, Math.min(captureCanvas.height, box[3] + dy))
  ];
}

function formatSpeed(track) {
  if (!VEHICLE_CLASSES.has(track.classId)) return '—';
  const imageSpeed = Number.isFinite(track.pixelSpeed) && track.pixelSpeed > 0.1
    ? track.pixelSpeed.toFixed(1) + ' px/s' : '计算中';
  if (track.speedReview) return '待复核 · ' + imageSpeed;
  return Number.isFinite(track.speedKmh)
    ? track.speedKmh.toFixed(1) + ' km/h · ' + imageSpeed
    : imageSpeed;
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
      const oldCenter = boxCenter(track.box);
      const distance = Math.hypot(center[0] - oldCenter[0], center[1] - oldCenter[1]);
      const iou = boxIoU(track.box, detection.box);
      if (iou < 0.02 && distance > diagonal * 0.11) continue;
      const score = iou + Math.max(0, 1 - distance / Math.max(1, diagonal * 0.12)) * 0.28;
      if (score > bestScore) { best = track; bestScore = score; }
    }
    if (!best) {
      best = {
        id: nextTrackId++, classId: detection.classId, box: detection.box,
        confidence: detection.confidence, history: [], hits: 0, createdAt: time, lastSeen: time,
        pixelSpeed: 0, speedKmh: null, gateCross: null, speedReview: false, direction: '方向分析中',
        trend: '正在观察', intention: '持续观察', risk: { level: 'safe', label: '暂无风险' },
        vx: 0, vy: 0
      };
      tracks.set(best.id, best);
    }
    used.add(best.id);
    // Use the latest detector box directly; blending the previous box makes
    // the outline trail behind fast-moving vehicles.
    best.box = detection.box.slice();
    best.confidence = detection.confidence;
    best.lastSeen = time;
    best.classId = detection.classId;
    best.hits += 1;
    const last = best.history[best.history.length - 1];
    if (!last || time - last.time >= 0.08) best.history.push({ time: time, x: center[0], y: center[1], groundY: detection.box[3] });
    best.history = best.history.filter((point) => time - point.time <= 1.7).slice(-12);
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
  const samples = track.history.slice(-8);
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
  if (!VEHICLE_CLASSES.has(track.classId) || !speedCalibration || track.history.length < 2) return;
  const current = track.history[track.history.length - 1];
  const previous = track.history[track.history.length - 2];
  const { first, unit, length, distance } = speedCalibration;
  const project = (point) => (point.x - first.x) * unit.x + ((point.groundY ?? point.y) - first.y) * unit.y;
  const before = project(previous);
  const after = project(current);
  const gates = [0, length];
  for (let i = 0; i < gates.length; i += 1) {
    const gate = gates[i];
    const crossed = (before < gate && after >= gate) || (before > gate && after <= gate);
    if (!crossed || Math.abs(after - before) < 0.001) continue;
    const fraction = (gate - before) / (after - before);
    const crossTime = previous.time + fraction * (current.time - previous.time);
    if (track.gateCross && track.gateCross.index !== i) {
      const seconds = Math.abs(crossTime - track.gateCross.time);
      if (seconds >= 0.2 && seconds < 30) {
        const speed = distance / seconds * 3.6;
        track.speedKmh = speed <= 220 ? speed : null;
        track.speedReview = speed > 220;
      }
    }
    track.gateCross = { index: i, time: crossTime };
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
    if (calibrationMode) {
      overlayCtx.save();
      calibrationPoints.forEach((point, index) => {
        overlayCtx.beginPath();
        overlayCtx.fillStyle = '#f59e0b';
        overlayCtx.strokeStyle = '#fff';
        overlayCtx.lineWidth = 2;
        overlayCtx.arc(point.x, point.y, 8, 0, Math.PI * 2);
        overlayCtx.fill();
        overlayCtx.stroke();
        overlayCtx.fillStyle = '#fff';
        overlayCtx.font = 'bold 10px sans-serif';
        overlayCtx.textAlign = 'center';
        overlayCtx.fillText(String(index + 1), point.x, point.y + 0.5);
      });
      overlayCtx.restore();
    }
    overlayCtx.restore();
    const scale = overlay.width / 960;
    const fontSize = Math.max(9, Math.round(11 * scale));
    overlayCtx.font = '600 ' + fontSize + 'px "Noto Sans SC", sans-serif';
    overlayCtx.textBaseline = 'middle';
    for (const object of visibleObjects) {
      const [x1, y1, x2, y2] = getDisplayedBox(object);
      const color = getColor(object);
      const selected = object.id === selectedId;
      overlayCtx.lineWidth = selected ? 3 : 2;
      overlayCtx.strokeStyle = color;
      overlayCtx.shadowColor = color;
      overlayCtx.shadowBlur = selected ? 11 : 4;
      overlayCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      overlayCtx.shadowBlur = 0;
      const riskText = object.risk.level === 'danger' ? ' · 高风险' : object.risk.level === 'warning' ? ' · 预警' : '';
      const speedText = formatSpeed(object);
      const label = 'ID ' + object.id + ' · ' + CLASS_NAMES[object.classId] + ' · ' + speedText + riskText;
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
    const speed = formatSpeed(object);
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
  const speed = formatSpeed(object);
  byId('selectedInfo').innerHTML = '<b>' + CLASS_NAMES[object.classId] + '</b><span>速度 ' + speed + '</span><span>' + object.direction + '</span><span>' + object.intention + '</span><span>风险：' + object.risk.label + '</span>';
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
  if (event.clientX < rect.left || event.clientX > rect.right
    || event.clientY < rect.top || event.clientY > rect.bottom) return;
  if (event.target === video && event.clientY > rect.bottom - 56) return;
  const x = (event.clientX - rect.left) * overlay.width / rect.width;
  const y = (event.clientY - rect.top) * overlay.height / rect.height;
  if (calibrationMode) {
    if (calibrationPoints.length && Math.hypot(x - calibrationPoints[0].x, y - calibrationPoints[0].y) < 20) {
      updateCalibrationHint('两处校准点太近，请选择间距更大的位置');
      return;
    }
    calibrationPoints.push({ x: x, y: y });
    if (calibrationPoints.length < 2) {
      updateCalibrationHint();
      return;
    }
    const first = calibrationPoints[0];
    const second = calibrationPoints[1];
    const dx = second.x - first.x;
    const dy = second.y - first.y;
    const length = Math.hypot(dx, dy);
    speedCalibration = {
      first: first,
      unit: { x: dx / length, y: dy / length },
      length: length,
      distance: calibrationDraftDistance
    };
    calibrationMode = false;
    calibrationDraftDistance = null;
    calibrationPoints = [];
    video.controls = true;
    clearTrackSpeedMeasurements();
    updateCalibrationButton();
    updateCalibrationHint('已校准 ' + speedCalibration.distance + ' 米；车辆通过两处位置后显示 km/h');
    window.setTimeout(() => updateCalibrationHint(), 5000);
    video.play().catch(() => {});
    return;
  }
  const object = [...visibleObjects].reverse().find((item) => {
    const box = getDisplayedBox(item);
    return x >= box[0] && x <= box[2] && y >= box[1] && y <= box[3];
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

function updateModelDownloadProgress(loaded, total) {
  const loadedMb = (loaded / (1024 * 1024)).toFixed(1);
  const totalMb = total ? (total / (1024 * 1024)).toFixed(1) : null;
  const progress = total ? Math.min(100, Math.round(loaded / total * 100)) + '% · ' : '';
  byId('modelName').textContent = '下载检测模型 ' + progress + loadedMb + (totalMb ? ' / ' + totalMb : '') + ' MB';
  byId('metricStatus').textContent = '下载模型';
  byId('riskBannerText').textContent = '首次下载模型后会缓存在当前浏览器；之后打开会从本机读取。';
}

async function loadModelBytes() {
  const modelUrl = new URL(MODEL_URL, window.location.href).href;
  let cache = null;
  try {
    if ('caches' in window) {
      cache = await caches.open(MODEL_CACHE_NAME);
      const cachedResponse = await cache.match(modelUrl);
      if (cachedResponse) {
        byId('modelName').textContent = '从本机缓存读取检测模型…';
        return new Uint8Array(await cachedResponse.arrayBuffer());
      }
    }
  } catch (error) {
    cache = null;
  }

  const response = await fetch(modelUrl, { cache: 'force-cache' });
  if (!response.ok) throw new Error('模型下载失败（HTTP ' + response.status + '）');
  const total = Number(response.headers.get('content-length')) || 0;
  let bytes;
  if (response.body && typeof response.body.getReader === 'function') {
    const reader = response.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const part = await reader.read();
      if (part.done) break;
      chunks.push(part.value);
      loaded += part.value.byteLength;
      updateModelDownloadProgress(loaded, total);
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
    updateModelDownloadProgress(bytes.byteLength, total);
  }
  if (cache) {
    const savedResponse = new Response(bytes.slice().buffer, { headers: { 'Content-Type': 'application/octet-stream' } });
    cache.put(modelUrl, savedResponse).catch(() => {});
  }
  return bytes;
}

byId('retryModel').addEventListener('click', () => window.location.reload());

async function boot() {
  tickClock();
  setInterval(tickClock, 1000);
  setInterval(updateVideoTime, 300);
  try {
    slowModelLoadTimer = setTimeout(() => {
      if (inferenceSession) return;
      byId('metricStatus').textContent = '模型加载较慢';
      byId('riskBannerText').textContent = '正在连接运行库、下载约 10 MB 模型或初始化本机推理；页面底部会显示下载进度。';
    }, 20000);
    if (window.ortReady) await window.ortReady;
    if (!window.ort) throw new Error('ONNX Runtime 推理组件不可用');

    ort.env.wasm.numThreads = 1;
    const modelBytes = await loadModelBytes();
    byId('modelName').textContent = '模型已下载，正在初始化本机推理…';
    byId('metricStatus').textContent = '初始化模型';
    const preferredBase = window.ortBaseUrl;
    const wasmBases = [...new Set([preferredBase, ...ORT_CDN_BASES].filter(Boolean))];
    let lastLoadError = null;
    for (const base of wasmBases) {
      try {
        ort.env.wasm.wasmPaths = base;
        inferenceSession = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all'
        });
        break;
      } catch (error) {
        lastLoadError = error;
      }
    }
    if (!inferenceSession) throw lastLoadError || new Error('检测模型初始化失败');

    clearTimeout(slowModelLoadTimer);
    slowModelLoadTimer = null;
    byId('retryModel').hidden = true;
    byId('modelName').textContent = 'YOLO26n · 浏览器本地推理';
    setStatus('模型已就绪', false);
    if (autoPlayOnReady && video.videoWidth && video.paused) {
      autoPlayOnReady = false;
      video.play().catch(() => {});
    }
  } catch (error) {
    clearTimeout(slowModelLoadTimer);
    slowModelLoadTimer = null;
    const message = String(error && error.message ? error.message : error).replace(/\s+/g, ' ').slice(0, 100);
    byId('modelName').textContent = '模型加载失败：' + message;
    byId('retryModel').hidden = false;
    byId('videoName').textContent = '请选择本地视频或点击“加载示例视频”';
    setStatus('模型加载失败', false);
    byId('riskBannerText').textContent = '运行库、WASM 或模型文件无法下载。页面提供了备用镜像；若仍失败，请换网络后重试。';
  }
  requestAnimationFrame(drawOverlay);
}

boot();


