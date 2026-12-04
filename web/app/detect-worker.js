// Detection worker: YOLO11s-pose (WebGPU) and YuNet (WebAssembly) on every frame it gets,
// tracking, and the matching of faces to people. The page's main loop in the Python app.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as core from './core.js';
import { bitmapPixels, createSession, fetchVerified, loadManifest, ort, timed, withOrt } from './models.js';

let yolo = null;
let yunet = null;
let tracker = new core.Tracker();
const timing = {};

async function init({ base, manifestSha256 }) {
  const manifest = await loadManifest(base, manifestSha256);
  const progress = (label) => (loaded, total) => postMessage({ type: 'progress', label, loaded, total });
  const yoloBytes = await fetchVerified(base, manifest, 'yolo11s-pose.fp16.onnx', progress('body pose model'));
  const yunetBytes = await fetchVerified(base, manifest, 'yunet.onnx', progress('face detector'));
  await withOrt(async () => {
    yolo = await createSession(yoloBytes, true);
    yunet = await createSession(yunetBytes, false);
    // The first WebGPU run compiles the shaders and can take seconds, so it happens here, as the
    // Python app's warmup() does, instead of on the first frame.
    postMessage({ type: 'progress', label: 'preparing the GPU', loaded: 0, total: 0 });
    await yolo.run({ images: new ort.Tensor('float32', new Float32Array(3 * 384 * 640), [1, 3, 384, 640]) });
    await yunet.run({ input: new ort.Tensor('float32', new Float32Array(3 * 288 * 480), [1, 3, 288, 480]) });
  });
  postMessage({ type: 'ready' });
}

async function detect(img, now) {
  let t0 = performance.now();
  const lb = core.letterboxYolo(img);
  const out = await yolo.run({ images: new ort.Tensor('float32', lb.tensor, [1, 3, lb.height, lb.width]) });
  const y = Object.values(out)[0];
  const detections = core.decodeYoloPose(y.data, y.dims, lb, img.width, img.height);
  const persons = tracker.update(detections, now);
  timed(timing, 'pose', t0);

  t0 = performance.now();
  const yn = core.yunetInput(img);
  const raw = await yunet.run({ input: new ort.Tensor('float32', yn.tensor, [1, 3, yn.padH, yn.padW]) });
  const outputs = Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, v.data]));
  const faces = core.decodeYunet(outputs, yn);
  timed(timing, 'faces', t0);

  core.matchFaces(persons, faces);
  return {
    persons: persons.map((p) => ({ trackId: p.trackId, box: p.box, conf: p.conf, keypoints: p.keypoints,
      face: p.face ? { box: p.face.box, landmarks: p.face.landmarks, score: p.face.score } : null })),
    faces: faces.map((f) => ({ box: f.box, score: f.score, personId: f.personId })),
  };
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') await init(data);
    else if (data.type === 'reset') tracker = new core.Tracker();
    else if (data.type === 'frame') {
      const img = data.pixels || bitmapPixels(data.bitmap);
      if (data.bitmap) data.bitmap.close();
      const result = await withOrt(() => detect(img, data.now));
      postMessage({ type: 'detections', seq: data.seq, now: data.now, ...result, timing });
    }
  } catch (error) {
    postMessage({ type: 'error', for: data.type, message: error && error.message ? error.message : String(error) });
  }
};
