// InferEverything in the browser: sources, scheduling, smoothing and drawing on the page.
// The detection worker plays the Python app's main thread and the attribute worker its
// worker thread. This file holds the per-person state (core.TrackStore) and draws.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as core from './core.js';

const root = document.getElementById('ie-app');
const MODELS = root.dataset.models;
const MANIFEST_SHA256 = root.dataset.manifestSha256 || null;

const $ = (id) => document.getElementById(id);
const canvas = $('ieView');
const ctx = canvas.getContext('2d');
const statusEl = $('ieStatus');
const video = document.createElement('video');
video.muted = true;
video.playsInline = true;

// Colours of overlay.PALETTE (given there as BGR).
const PALETTE = [[255, 178, 29], [49, 210, 207], [10, 249, 72], [23, 204, 146], [134, 219, 61], [52, 147, 26],
  [187, 212, 0], [168, 153, 44], [255, 194, 0], [147, 69, 52], [255, 115, 100], [236, 24, 0], [255, 56, 132],
  [133, 0, 82], [255, 56, 203]].map(([b, g, r]) => `rgb(${r},${g},${b})`);
const SKELETON = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14],
  [14, 16], [0, 1], [0, 2], [1, 3], [2, 4]];
const HELP = 'p pose   m mesh   b BMI   t timing   s snapshot   h help';

const show = { pose: true, mesh: false, bmi: false, timing: false, help: true };
const state = {
  running: false,
  kind: null, // 'camera' | 'video' | 'image'
  stream: null,
  t0: 0,
  store: new core.TrackStore(),
  unmatched: [],
  fps: 0,
  lastFrameAt: 0,
  workerRate: 0,
  lastAttrAt: 0,
  timing: {},
  seq: 0,
  bmiReady: false,
  lastSummary: null,
};

function setStatus(text, error = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', error);
}

/* ---------------------------------------------------------------- workers */

function makeWorker(file) {
  const w = new Worker(new URL(file, import.meta.url), { type: 'module' });
  const wait = { ready: null, bmi: null, result: null };
  const ready = new Promise((resolve, reject) => { wait.ready = { resolve, reject }; });
  w.onmessage = ({ data }) => {
    if (data.type === 'ready') wait.ready.resolve();
    else if (data.type === 'bmi-ready') wait.bmi && wait.bmi.resolve();
    else if (data.type === 'progress') onProgress(file, data);
    else if (data.type === 'error') {
      const err = new Error(data.message);
      if (data.for === 'init') wait.ready.reject(err);
      else if (data.for === 'enable-bmi') { if (wait.bmi) wait.bmi.reject(err); }
      else if (wait.result) { wait.result.reject(err); wait.result = null; }
    } else if (wait.result) { const r = wait.result; wait.result = null; r.resolve(data); }
  };
  return {
    ready,
    post: (msg, transfer = []) => w.postMessage(msg, transfer),
    request: (msg, transfer = []) => new Promise((resolve, reject) => {
      wait.result = { resolve, reject };
      w.postMessage(msg, transfer);
    }),
    enableBmi: () => new Promise((resolve, reject) => { wait.bmi = { resolve, reject }; w.postMessage({ type: 'enable-bmi' }); }),
  };
}

const progress = {};
function onProgress(file, data) {
  if (data.label !== 'preparing the GPU') progress[`${file}:${data.label}`] = data;
  const items = Object.values(progress);
  const loaded = items.reduce((s, p) => s + p.loaded, 0);
  const total = items.reduce((s, p) => s + p.total, 0);
  const pending = items.filter((p) => p.loaded < p.total).map((p) => p.label);
  if (data.label === 'preparing the GPU') {
    setStatus('Preparing the GPU. This takes a few seconds on the first start.');
    return;
  }
  setStatus(`Loading models: ${(loaded / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`
    + (pending.length ? ` (${pending.join(', ')})` : ''));
}

let det = null;
let attr = null;
let loading = null;

function loadModels() {
  if (!loading) {
    det = makeWorker('./detect-worker.js');
    attr = makeWorker('./attr-worker.js');
    det.post({ type: 'init', base: MODELS, manifestSha256: MANIFEST_SHA256 });
    attr.post({ type: 'init', base: MODELS, manifestSha256: MANIFEST_SHA256 });
    loading = Promise.all([det.ready, attr.ready]).catch((error) => { loading = null; throw error; });
  }
  return loading;
}

/* ----------------------------------------------------------------- frames */

// The frame the models see. Camera frames are mirrored first, as in the Python app.
async function grabFrame(source, mirror) {
  const w = source.videoWidth || source.naturalWidth || source.width;
  const h = source.videoHeight || source.naturalHeight || source.height;
  const off = new OffscreenCanvas(w, h);
  const c = off.getContext('2d');
  if (mirror) { c.translate(w, 0); c.scale(-1, 1); }
  c.drawImage(source, 0, 0, w, h);
  return createImageBitmap(off);
}

function applyDetections(result, now) {
  const persons = result.persons.map((p) => ({ ...p, keypoints: Float32Array.from(p.keypoints) }));
  const tracks = state.store.sync(persons, now);
  state.unmatched = result.faces.filter((f) => f.personId === null);
  Object.assign(state.timing, result.timing);
  return tracks;
}

function attributeJob(tracks, result, now, heads) {
  const items = tracks.map((t) => ({ trackId: t.id, box: t.box, face: t.face ? { box: t.face.box } : null, track: t }));
  const slow = core.pickSlowHead(items, heads, now);
  return {
    type: 'job',
    now,
    items: items.map(({ track, ...rest }) => rest),
    faceBoxes: result.faces.map((f) => f.box),
    slow: slow ? { head: slow.head, trackIds: slow.items.map((it) => it.trackId) } : null,
  };
}

function applyAttributes(data, now) {
  const tracks = state.store.tracks;
  for (const e of data.emotion) tracks.get(e.trackId)?.addEmotion(e.probs, e.va);
  for (const m of data.mesh) tracks.get(m.trackId)?.addMesh(m.mesh, now);
  if (data.slow) {
    for (const r of data.slow.results) {
      const t = tracks.get(r.trackId);
      if (!t) continue;
      if (!r.skipped) {
        if (data.slow.head === 'age_gender') t.addAgeGender(r.age, r.pFemale);
        else t.addBuild(r.probs, r.bmi);
      }
      t.lastRun[data.slow.head] = data.now;
    }
  }
  Object.assign(state.timing, data.timing);
}

const heads = () => (show.bmi && state.bmiReady ? ['age_gender', 'bmi'] : ['age_gender']);

/* -------------------------------------------------------------- live loop */

// Camera and video: detection on the newest frame whenever the detector is free, and the
// attribute worker on the newest detected frame whenever it is free (frames in between are
// skipped, as in the Python app's threaded mode).
async function liveLoop() {
  let attrBusy = false;
  let pending = null;
  const sendJob = (job, bitmap) => {
    attrBusy = true;
    attr.request({ ...job, bitmap }, [bitmap]).then((data) => {
      applyAttributes(data, data.now);
      const t = performance.now();
      if (state.lastAttrAt) {
        const rate = 1000 / (t - state.lastAttrAt);
        state.workerRate = state.workerRate ? 0.9 * state.workerRate + 0.1 * rate : rate;
      }
      state.lastAttrAt = t;
      attrBusy = false;
      if (pending && state.running) {
        const p = pending;
        pending = null;
        sendJob(attributeJob([...p.tracks], p.result, p.now, heads()), p.bitmap);
      }
    }).catch((error) => { attrBusy = false; fail(error); });
  };

  while (state.running) {
    if (state.kind === 'video' && (video.ended || video.paused)) { stop('The video ended.'); break; }
    if (video.readyState < 2) { await new Promise((r) => setTimeout(r, 30)); continue; }
    const now = state.kind === 'camera' ? performance.now() / 1000 - state.t0 : video.currentTime;
    const frame = await grabFrame(video, state.kind === 'camera');
    const forDetector = await createImageBitmap(frame);
    let result;
    try {
      result = await det.request({ type: 'frame', bitmap: forDetector, now, seq: ++state.seq }, [forDetector]);
    } catch (error) { frame.close(); fail(error); break; }
    if (!state.running) { frame.close(); break; }
    const tracks = applyDetections(result, now);
    draw(frame, tracks, now);
    const t = performance.now();
    if (state.lastFrameAt) {
      const fps = 1000 / (t - state.lastFrameAt);
      state.fps = state.fps ? 0.9 * state.fps + 0.1 * fps : fps;
    }
    state.lastFrameAt = t;
    if (tracks.length) {
      const forAttr = await createImageBitmap(frame);
      if (!attrBusy) sendJob(attributeJob(tracks, result, now, heads()), forAttr);
      else {
        if (pending) pending.bitmap.close();
        pending = { tracks, result, now, bitmap: forAttr };
      }
    }
    frame.close();
  }
}

/* ------------------------------------------------------------- photo mode */

// A still image runs as 24 frames on a 15 fps clock, each frame fully processed before the
// next, so the averages fill up and the result does not depend on the computer's speed.
// This is the Python app's --source photo.jpg mode.
async function runImage(img) {
  const frames = 24;
  const fps = 15;
  let tracks = [];
  let now = 0;
  for (let i = 0; i < frames && state.running; i++) {
    now = i / fps;
    setStatus(`Analysing the photo: frame ${i + 1} of ${frames}`);
    const forDetector = await createImageBitmap(img);
    const result = await det.request({ type: 'frame', bitmap: forDetector, now, seq: ++state.seq }, [forDetector]);
    tracks = applyDetections(result, now);
    if (tracks.length) {
      const forAttr = await createImageBitmap(img);
      const data = await attr.request({ ...attributeJob(tracks, result, now, heads()), bitmap: forAttr }, [forAttr]);
      applyAttributes(data, now);
    }
  }
  const frame = await createImageBitmap(img);
  draw(frame, tracks, now);
  frame.close();
  showSummary(tracks, now);
  state.running = false;
  setButtons();
  setStatus(tracks.length
    ? `Done: ${tracks.length} ${tracks.length === 1 ? 'person' : 'people'} found. Summaries are below the picture.`
    : 'No person was found. People need to be at least partly visible as a body.');
}

function showSummary(tracks, now) {
  const summary = tracks.map((t) => t.summary(now));
  state.lastSummary = summary;
  $('ieReport').textContent = JSON.stringify(summary, null, 2);
  $('ieReportBox').hidden = !summary.length;
}

/* ----------------------------------------------------------------- drawing */

function textLines(lines, fontPx) {
  ctx.font = `${fontPx}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif`;
  const lineH = Math.round(fontPx * 1.45);
  const width = Math.max(...lines.map((s) => ctx.measureText(s).width)) + 12;
  return { width, height: lineH * lines.length + 6, lineH };
}

function panel(lines, x, y, color, fontPx, anchorBottom = false) {
  if (!lines.length) return;
  const { width, height, lineH } = textLines(lines, fontPx);
  if (anchorBottom) y -= height;
  x = Math.min(Math.max(x, 0), Math.max(0, canvas.width - width));
  y = Math.min(Math.max(y, 0), Math.max(0, canvas.height - height));
  ctx.fillStyle = 'rgba(0,0,0,0.62)';
  ctx.fillRect(x, y, width, height);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, width - 1, height - 1);
  ctx.fillStyle = '#fff';
  ctx.textBaseline = 'alphabetic';
  lines.forEach((s, i) => ctx.fillText(s, x + 6, y + (i + 1) * lineH - Math.round(fontPx * 0.25)));
}

// overlay._place_panel: above the person, beside the face, at the bottom of the box, inside.
function placePanel(w, h, box, faceBox) {
  const [x1, y1, , y2] = box;
  const options = [[x1, y1 - h - 4]];
  if (faceBox) options.push([faceBox[2] + 8, faceBox[1]], [faceBox[0] - w - 8, faceBox[1]]);
  options.push([x1, y2 - h - 4], [x1, y1 + 4]);
  for (const [x, y] of options) if (x >= 0 && x + w <= canvas.width && y >= 0 && y + h <= canvas.height) return [x, y];
  return options[options.length - 1];
}

// The stage takes the picture's shape, at most 78% of the window height.
function fitStage(w, h) {
  const stage = canvas.parentElement;
  stage.style.aspectRatio = `${w} / ${h}`;
  stage.style.width = `min(100%, calc(78vh * ${w / h}))`;
}

function draw(frame, tracks, now) {
  if (canvas.width !== frame.width || canvas.height !== frame.height) {
    canvas.width = frame.width;
    canvas.height = frame.height;
    fitStage(frame.width, frame.height);
  }
  ctx.drawImage(frame, 0, 0);
  const H = canvas.height;
  const fontPx = Math.round(Math.max(12, Math.min(22, H / 48)));
  const thick = Math.max(1, Math.round(H / 500));

  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgb(150,150,150)';
  for (const f of state.unmatched) ctx.strokeRect(f.box[0], f.box[1], f.box[2] - f.box[0], f.box[3] - f.box[1]);

  for (const t of tracks) {
    const color = PALETTE[t.id % PALETTE.length];
    const [x1, y1, x2, y2] = t.box;
    ctx.strokeStyle = color;
    ctx.lineWidth = thick;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (show.pose) {
      const kp = t.keypoints;
      ctx.beginPath();
      for (const [a, b] of SKELETON) {
        if (kp[a * 3 + 2] > 0.3 && kp[b * 3 + 2] > 0.3) {
          ctx.moveTo(kp[a * 3], kp[a * 3 + 1]);
          ctx.lineTo(kp[b * 3], kp[b * 3 + 1]);
        }
      }
      ctx.stroke();
      ctx.fillStyle = '#fff';
      for (let j = 0; j < 17; j++) {
        if (kp[j * 3 + 2] > 0.3) {
          ctx.beginPath();
          ctx.arc(kp[j * 3], kp[j * 3 + 1], thick + 1, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
    if (t.face) {
      ctx.lineWidth = 1;
      ctx.strokeRect(t.face.box[0], t.face.box[1], t.face.box[2] - t.face.box[0], t.face.box[3] - t.face.box[1]);
    }
    if (show.mesh && t.mesh && t.face) {
      ctx.fillStyle = 'rgb(220,220,220)';
      const pts = t.mesh.points;
      for (let i = 0; i < pts.length; i += 6) ctx.fillRect(pts[i] - 0.75, pts[i + 1] - 0.75, 1.5, 1.5);
    }
    const lines = core.trackLines(t, now, show);
    const { width, height } = textLines(lines, fontPx);
    const [px, py] = placePanel(width, height, t.box, t.face ? t.face.box : null);
    panel(lines, px, py, color, fontPx);
  }

  const hud = [`${state.kind === 'image' ? 'photo' : `${state.fps.toFixed(1)} fps`}   ${tracks.length} people   WebGPU`
    + (state.kind !== 'image' ? `   attributes ${state.workerRate.toFixed(1)}/s` : '')];
  if (show.timing) {
    for (const [k, v] of Object.entries(state.timing).sort()) hud.push(`${k.padEnd(11)}${v.toFixed(1).padStart(7)} ms`);
  }
  panel(hud, 8, 8, 'rgb(200,200,200)', fontPx);
  if (show.help) panel([HELP], 8, H - 8, 'rgb(200,200,200)', Math.round(fontPx * 0.9), true);
}

/* -------------------------------------------------------------- controls */

function setButtons() {
  $('ieCamera').disabled = state.running;
  $('ieOpen').disabled = state.running;
  $('ieStop').disabled = !state.running;
  $('ieSnapshot').disabled = !canvas.width;
}

function fail(error) {
  console.error(error);
  stop();
  setStatus(error && error.message ? error.message : String(error), true);
}

function stop(message) {
  state.running = false;
  if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; }
  video.pause();
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); video.load(); }
  setButtons();
  if (message) setStatus(message);
}

async function begin(kind) {
  state.kind = kind;
  state.running = true;
  state.store = new core.TrackStore();
  state.fps = 0;
  state.lastFrameAt = 0;
  state.workerRate = 0;
  state.lastAttrAt = 0;
  $('ieReportBox').hidden = true;
  $('iePlaceholder').hidden = true;
  setButtons();
  setStatus('Loading models…');
  await loadModels();
  if (show.bmi && !state.bmiReady) await enableBmi();
  det.post({ type: 'reset' });
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    state.stream = stream;
    await begin('camera');
    video.srcObject = stream;
    await video.play();
    state.t0 = performance.now() / 1000;
    setStatus('Running. Everything stays on this device.');
    await liveLoop();
  } catch (error) {
    if (error && error.name === 'NotAllowedError') fail(new Error('The browser was not allowed to use the camera.'));
    else fail(error);
  }
}

async function openFile(file) {
  if (!file) return;
  try {
    if (file.type.startsWith('image/')) {
      const img = await createImageBitmap(file);
      await begin('image');
      await runImage(img);
      img.close();
    } else if (file.type.startsWith('video/')) {
      await begin('video');
      video.srcObject = null;
      video.src = URL.createObjectURL(file);
      await video.play();
      setStatus('Playing the video. Frames are analysed as fast as this computer allows.');
      await liveLoop();
    } else {
      setStatus('Choose a photo or a video file.', true);
    }
  } catch (error) {
    fail(error);
  }
}

// Ticking BMI and pressing Start both ask for the BMI model; they share one load.
let bmiLoading = null;
function enableBmi() {
  if (!bmiLoading) {
    bmiLoading = (async () => {
      setStatus('Loading the BMI model (CLIP, about 176 MB)…');
      await loadModels();
      await attr.enableBmi();
      state.bmiReady = true;
      setStatus(state.running ? 'Running. Everything stays on this device.' : 'BMI model loaded.');
    })();
    bmiLoading.catch(() => { bmiLoading = null; });
  }
  return bmiLoading;
}

function snapshot() {
  canvas.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `snapshot_${new Date().toISOString().replace(/[:T]/g, '-').slice(0, 19)}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  }, 'image/png');
}

function toggle(name, value) {
  show[name] = value ?? !show[name];
  const box = document.querySelector(`[data-show="${name}"]`);
  if (box) box.checked = show[name];
  if (name === 'bmi' && show.bmi && !state.bmiReady) enableBmi().catch(fail);
}

$('ieCamera').addEventListener('click', startCamera);
$('ieOpen').addEventListener('click', () => $('ieFile').click());
$('ieFile').addEventListener('change', () => { openFile($('ieFile').files[0]); $('ieFile').value = ''; });
$('ieStop').addEventListener('click', () => stop('Stopped.'));
$('ieSnapshot').addEventListener('click', snapshot);
$('ieDownload').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(state.lastSummary, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'infereverything-report.json';
  a.click();
});
document.querySelectorAll('[data-show]').forEach((box) => {
  box.checked = show[box.dataset.show];
  box.addEventListener('change', () => toggle(box.dataset.show, box.checked));
});
window.addEventListener('keydown', (event) => {
  const target = event.target instanceof Element ? event.target : null;
  if ((target && target.closest('input, textarea, select')) || event.metaKey || event.ctrlKey || event.altKey) return;
  const keys = { p: 'pose', m: 'mesh', b: 'bmi', t: 'timing', h: 'help' };
  if (keys[event.key]) toggle(keys[event.key]);
  else if (event.key === 's' && canvas.width) snapshot();
  else if ((event.key === 'q' || event.key === 'Escape') && state.running) stop('Stopped.');
});

async function checkWebGPU() {
  const adapter = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  if (adapter && adapter.features.has('shader-f16')) return true;
  $('ieCamera').disabled = true;
  $('ieOpen').disabled = true;
  setStatus(adapter
    ? 'This browser has WebGPU but not 16-bit floats on this GPU, which the models need.'
    : 'This page needs WebGPU: a recent Chrome, Edge or Safari on a computer from the last few years.', true);
  return false;
}

setButtons();
checkWebGPU();
