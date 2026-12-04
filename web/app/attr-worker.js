// Attribute worker: the models that describe each person, on the newest frame it is given.
// Emotion (WebAssembly) and the MediaPipe face mesh run for every visible face on every step.
// Age and gender (MiVOLO, WebGPU) and the optional BMI guess (CLIP, WebGPU) run for the
// people the page names in `slow`. The worker thread of the Python app.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as core from './core.js';
import { bitmapPixels, createSession, fetchVerified, loadManifest, ort, timed, withOrt } from './models.js';
import { FaceLandmarker, FilesetResolver } from './vendor/mediapipe-tasks-vision-1.2.3/vision_bundle.mjs';

let base = null;
let manifest = null;
let emotion = null;
let landmarker = null;
let mivolo = null;
let mivoloMeta = null;
let clip = null;
let clipSpec = null;
const timing = {};

const progress = (label) => (loaded, total) => postMessage({ type: 'progress', label, loaded, total });

async function init(data) {
  base = data.base;
  manifest = await loadManifest(base, data.manifestSha256);
  const emotionBytes = await fetchVerified(base, manifest, 'emotion.onnx', progress('emotion model'));
  const meshBytes = await fetchVerified(base, manifest, 'face_landmarker.task', progress('face mesh'));
  const mivoloBytes = await fetchVerified(base, manifest, 'mivolo_v2.fp16.onnx', progress('age and gender model'));
  mivoloMeta = JSON.parse(new TextDecoder().decode(await fetchVerified(base, manifest, 'mivolo_v2.json')));
  await withOrt(async () => {
    emotion = await createSession(emotionBytes, true); // float32 on WebGPU, about 10 times faster than WebAssembly
    mivolo = await createSession(mivoloBytes, true);
    postMessage({ type: 'progress', label: 'preparing the GPU', loaded: 0, total: 0 });
    await emotion.run({ input: new ort.Tensor('float32', new Float32Array(3 * 224 * 224), [1, 3, 224, 224]) });
    const size = mivoloMeta.input_size;
    await mivolo.run({ input: new ort.Tensor('float32', new Float32Array(6 * size * size), [1, 6, size, size]) });
  });
  const wasm = new URL('./vendor/mediapipe-tasks-vision-1.2.3/wasm', import.meta.url).href;
  const fileset = await FilesetResolver.forVisionTasks(wasm, true);
  landmarker = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetBuffer: meshBytes, delegate: 'CPU' },
    runningMode: 'IMAGE',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
  postMessage({ type: 'ready' });
}

// One load at a time, however often the page asks.
let clipLoading = null;
async function enableBmi() {
  if (!clipLoading) {
    clipLoading = (async () => {
      const bytes = await fetchVerified(base, manifest, 'clip_vision.fp16.onnx', progress('BMI model (CLIP)'));
      const spec = JSON.parse(new TextDecoder().decode(await fetchVerified(base, manifest, 'bmi_text.json')));
      await withOrt(async () => {
        const session = await createSession(bytes, true);
        await session.run({ pixel_values: new ort.Tensor('float32', new Float32Array(3 * 224 * 224), [1, 3, 224, 224]) });
        clipSpec = spec;
        clip = session;
      });
    })();
    clipLoading.catch(() => { clipLoading = null; });
  }
  await clipLoading;
  postMessage({ type: 'bmi-ready' });
}

// heads.FaceMesh.process for one face: a square crop twice the face size, zero-padded at the
// frame edges, enlarged to 192 px if smaller, then the landmarks mapped back to the frame.
function faceMesh(img, box) {
  const [x1, y1, x2, y2] = box;
  const side = Math.max(x2 - x1, y2 - y1) * 2;
  const ox = core.pyRound((x1 + x2) / 2 - side / 2);
  const oy = core.pyRound((y1 + y2) / 2 - side / 2);
  const s = core.pyRound(side);
  const sx1 = Math.max(ox, 0), sy1 = Math.max(oy, 0);
  const sx2 = Math.min(ox + s, img.width), sy2 = Math.min(oy + s, img.height);
  if (sx2 <= sx1 || sy2 <= sy1 || s <= 0) return null;
  let patch = core.makeImage(s, s, 0);
  const part = core.cropPixels(img, sx1, sy1, sx2, sy2);
  for (let y = 0; y < part.height; y++) {
    patch.data.set(part.data.subarray(y * part.width * 4, (y + 1) * part.width * 4), ((sy1 - oy + y) * s + (sx1 - ox)) * 4);
  }
  let scale = 1;
  if (s < 192) {
    scale = 192 / s;
    patch = core.resizeBilinear(patch, 192, 192);
  }
  const result = landmarker.detect(new ImageData(patch.data, patch.width, patch.height));
  if (!result.faceLandmarks || !result.faceLandmarks.length) return null;
  const pw = patch.width, ph = patch.height;
  const points = new Float32Array(result.faceLandmarks[0].length * 2);
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  result.faceLandmarks[0].forEach((p, i) => {
    const x = p.x * pw / scale + ox;
    const y = p.y * ph / scale + oy;
    points[i * 2] = x;
    points[i * 2 + 1] = y;
    minX = Math.min(minX, x); minY = Math.min(minY, y); maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
  });
  const shapes = {};
  if (result.faceBlendshapes && result.faceBlendshapes.length) {
    for (const c of result.faceBlendshapes[0].categories) shapes[c.categoryName] = c.score;
  }
  let pitch = 0, yaw = 0, roll = 0;
  if (result.facialTransformationMatrixes && result.facialTransformationMatrixes.length) {
    [pitch, yaw, roll] = core.eulerDegrees(result.facialTransformationMatrixes[0].data, true);
  }
  return {
    box: [minX, minY, maxX, maxY],
    points,
    eyeClosure: ((shapes.eyeBlinkLeft || 0) + (shapes.eyeBlinkRight || 0)) / 2,
    jawOpen: shapes.jawOpen || 0,
    yaw, pitch, roll,
  };
}

async function runEmotion(faces) {
  const n = faces.length;
  const x = new Float32Array(n * 3 * 224 * 224);
  faces.forEach((f, i) => x.set(core.emotionInput(f), i * 3 * 224 * 224));
  const out = Object.values(await emotion.run({ input: new ort.Tensor('float32', x, [n, 3, 224, 224]) }))[0].data;
  return faces.map((_, i) => {
    const row = Array.from(out.subarray(i * 10, i * 10 + 10));
    return { probs: core.softmax(row.slice(0, 8)), va: row.slice(8, 10) };
  });
}

async function runAgeGender(face, body) {
  const size = mivoloMeta.input_size;
  const x = core.mivoloInput(face, body, size);
  const out = Object.values(await mivolo.run({ input: new ort.Tensor('float32', x, [1, 6, size, size]) }))[0].data;
  return core.mivoloOutput(out, mivoloMeta);
}

async function runBmi(body) {
  const x = core.clipInput(body, clipSpec);
  const out = Object.values(await clip.run({ pixel_values: new ort.Tensor('float32', x, [1, 3, clipSpec.size, clipSpec.size]) }))[0].data;
  return core.clipOutput(out, clipSpec);
}

// pipeline._attribute_step, given the frame, the people (with their face), every face box,
// and the slow model the page picked with the people it is due for.
async function step(img, job) {
  const t0 = performance.now();
  const faceCrops = new Map();
  for (const it of job.items) {
    if (!it.face) continue;
    const c = core.crop(img, it.face.box, 16);
    if (c) faceCrops.set(it.trackId, c);
  }
  const withFace = job.items.filter((it) => faceCrops.has(it.trackId));
  const result = { emotion: [], mesh: [], slow: null };
  if (withFace.length) {
    let t = performance.now();
    const em = await runEmotion(withFace.map((it) => faceCrops.get(it.trackId)));
    withFace.forEach((it, i) => result.emotion.push({ trackId: it.trackId, ...em[i] }));
    timed(timing, 'emotion', t);
    t = performance.now();
    for (const it of withFace) {
      const mesh = faceMesh(img, it.face.box);
      if (mesh) result.mesh.push({ trackId: it.trackId, mesh });
    }
    timed(timing, 'mesh', t);
  }
  if (job.slow) {
    const t = performance.now();
    const results = [];
    for (const trackId of job.slow.trackIds) {
      const it = job.items.find((x) => x.trackId === trackId);
      if (!it) continue;
      if (job.slow.head === 'age_gender') {
        const others = job.items.filter((o) => o !== it).map((o) => o.box);
        const body = core.mivoloBodyCrop(img, it.box, others, job.faceBoxes);
        const face = faceCrops.get(trackId) || null;
        if (!face && !body) { results.push({ trackId, skipped: true }); continue; }
        results.push({ trackId, ...(await runAgeGender(face, body)) });
      } else if (job.slow.head === 'bmi' && clip) {
        const body = core.crop(img, it.box, 32);
        results.push(body ? { trackId, ...(await runBmi(body)) } : { trackId, skipped: true });
      }
    }
    timed(timing, job.slow.head, t);
    result.slow = { head: job.slow.head, results };
  }
  timed(timing, 'worker', t0);
  return result;
}

// For the parity page: one model on given crops.
async function probe(data) {
  if (data.model === 'emotion') return runEmotion([data.face]);
  if (data.model === 'age_gender') return runAgeGender(data.face, data.body);
  if (data.model === 'bmi') return runBmi(data.body);
  if (data.model === 'mesh') return faceMesh(data.frame, data.box);
  throw new Error(`Unknown model ${data.model}`);
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') await init(data);
    else if (data.type === 'enable-bmi') await enableBmi();
    else if (data.type === 'job') {
      const img = data.pixels || bitmapPixels(data.bitmap);
      if (data.bitmap) data.bitmap.close();
      const result = await withOrt(() => step(img, data));
      postMessage({ type: 'attributes', seq: data.seq, now: data.now, ...result, timing });
    } else if (data.type === 'probe') {
      postMessage({ type: 'probe', id: data.id, result: await withOrt(() => probe(data)) });
    }
  } catch (error) {
    postMessage({ type: 'error', for: data.type, id: data.id, message: error && error.message ? error.message : String(error) });
  }
};
