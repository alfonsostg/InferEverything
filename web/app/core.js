// InferEverything in the browser: the parts that need neither the page nor the models.
// Image preparation, decoding of the model outputs, face-to-person matching, tracking and
// the per-person smoothing. Each function follows the Python code named in its comment, so
// the browser gets the same inputs and the same summaries as the Mac app.
//
// Images are { data: Uint8ClampedArray (RGBA), width, height }, like ImageData.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];
export const EMOTIONS = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise'];

// Python's round(): halves go to the even neighbour.
export function pyRound(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/* ------------------------------------------------------------------ images */

export function makeImage(width, height, fill = 0) {
  const data = new Uint8ClampedArray(width * height * 4);
  if (fill) data.fill(fill);
  for (let i = 3; i < data.length; i += 4) data[i] = 255;
  return { data, width, height };
}

// Copy of the pixels in [x1, x2) x [y1, y2). The box must lie inside the image.
export function cropPixels(img, x1, y1, x2, y2) {
  const w = x2 - x1;
  const h = y2 - y1;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const src = ((y1 + y) * img.width + x1) * 4;
    out.set(img.data.subarray(src, src + w * 4), y * w * 4);
  }
  return { data: out, width: w, height: h };
}

// util.clip_box and util.crop.
export function clipBox(box, width, height) {
  return [
    Math.max(0, pyRound(box[0])), Math.max(0, pyRound(box[1])),
    Math.min(width, pyRound(box[2])), Math.min(height, pyRound(box[3])),
  ];
}

export function crop(img, box, minSize = 8) {
  const [x1, y1, x2, y2] = clipBox(box, img.width, img.height);
  if (x2 - x1 < minSize || y2 - y1 < minSize) return null;
  return cropPixels(img, x1, y1, x2, y2);
}

// cv2.resize with INTER_LINEAR: pixel centres map as (x + 0.5) * scale - 0.5, edges clamp,
// no antialiasing.
export function resizeBilinear(img, newW, newH) {
  if (img.width === newW && img.height === newH) return img;
  const out = new Uint8ClampedArray(newW * newH * 4);
  const sx = img.width / newW;
  const sy = img.height / newH;
  const xs = new Int32Array(newW);
  const fxs = new Float32Array(newW);
  for (let x = 0; x < newW; x++) {
    let fx = (x + 0.5) * sx - 0.5;
    let ix = Math.floor(fx);
    fx -= ix;
    if (ix < 0) { ix = 0; fx = 0; }
    if (ix >= img.width - 1) { ix = img.width - 1; fx = 0; }
    xs[x] = ix;
    fxs[x] = fx;
  }
  const src = img.data;
  const stride = img.width * 4;
  for (let y = 0; y < newH; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    let iy = Math.floor(fy);
    fy -= iy;
    if (iy < 0) { iy = 0; fy = 0; }
    if (iy >= img.height - 1) { iy = img.height - 1; fy = 0; }
    const r0 = iy * stride;
    const r1 = Math.min(iy + 1, img.height - 1) * stride;
    for (let x = 0; x < newW; x++) {
      const ix = xs[x] * 4;
      const ix1 = Math.min(xs[x] + 1, img.width - 1) * 4;
      const fx = fxs[x];
      const o = (y * newW + x) * 4;
      for (let c = 0; c < 3; c++) {
        const top = src[r0 + ix + c] * (1 - fx) + src[r0 + ix1 + c] * fx;
        const bottom = src[r1 + ix + c] * (1 - fx) + src[r1 + ix1 + c] * fx;
        out[o + c] = top * (1 - fy) + bottom * fy + 0.5;
      }
      out[o + 3] = 255;
    }
  }
  return { data: out, width: newW, height: newH };
}

// PIL's Image.resize with BICUBIC (what transformers' CLIPImageProcessor uses): a = -0.5,
// support scaled up when shrinking (antialiasing), 22-bit fixed-point coefficients, rows first.
function pilCoefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = 2 * filterScale;
  const cubic = (x) => {
    const a = -0.5;
    x = Math.abs(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
  };
  const bounds = [];
  const weights = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const k = new Float64Array(xmax);
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const w = cubic((x + xmin - center + 0.5) / filterScale);
      k[x] = w;
      ww += w;
    }
    const fixed = new Int32Array(xmax);
    for (let x = 0; x < xmax; x++) {
      const v = ww ? k[x] / ww : 0;
      fixed[x] = Math.trunc(v * (1 << 22) + (v < 0 ? -0.5 : 0.5));
    }
    bounds.push(xmin);
    weights.push(fixed);
  }
  return { bounds, weights };
}

export function resizePilBicubic(img, newW, newH) {
  const clip8 = (v) => Math.min(255, Math.max(0, v >> 22));
  let cur = img;
  if (newW !== img.width) {
    const { bounds, weights } = pilCoefficients(img.width, newW);
    const out = new Uint8ClampedArray(newW * cur.height * 4);
    for (let y = 0; y < cur.height; y++) {
      for (let x = 0; x < newW; x++) {
        const k = weights[x];
        const base = (y * cur.width + bounds[x]) * 4;
        for (let c = 0; c < 3; c++) {
          let ss = 1 << 21;
          for (let i = 0; i < k.length; i++) ss += cur.data[base + i * 4 + c] * k[i];
          out[(y * newW + x) * 4 + c] = clip8(ss);
        }
        out[(y * newW + x) * 4 + 3] = 255;
      }
    }
    cur = { data: out, width: newW, height: cur.height };
  }
  if (newH !== cur.height) {
    const { bounds, weights } = pilCoefficients(cur.height, newH);
    const out = new Uint8ClampedArray(newW * newH * 4);
    for (let y = 0; y < newH; y++) {
      const k = weights[y];
      for (let x = 0; x < newW; x++) {
        for (let c = 0; c < 3; c++) {
          let ss = 1 << 21;
          for (let i = 0; i < k.length; i++) ss += cur.data[((bounds[y] + i) * newW + x) * 4 + c] * k[i];
          out[(y * newW + x) * 4 + c] = clip8(ss);
        }
        out[(y * newW + x) * 4 + 3] = 255;
      }
    }
    cur = { data: out, width: newW, height: newH };
  }
  return cur;
}

// Pastes img into a new canvas of size (w, h) at (left, top), filled with a grey level.
export function padImage(img, w, h, left, top, value) {
  const out = makeImage(w, h, value);
  for (let y = 0; y < img.height; y++) {
    const dst = ((top + y) * w + left) * 4;
    out.data.set(img.data.subarray(y * img.width * 4, (y + 1) * img.width * 4), dst);
  }
  return out;
}

// CHW float tensor in RGB order, scaled by 1/255 and optionally normalized.
export function toTensor(img, mean = null, std = null, out = null, offset = 0) {
  const n = img.width * img.height;
  const t = out || new Float32Array(3 * n);
  const d = img.data;
  for (let c = 0; c < 3; c++) {
    const m = mean ? mean[c] : 0;
    const s = std ? std[c] : 1;
    const base = offset + c * n;
    for (let i = 0; i < n; i++) t[base + i] = (d[i * 4 + c] / 255 - m) / s;
  }
  return t;
}

/* -------------------------------------------------------------------- pose */

// Ultralytics LetterBox for a PyTorch model in predict mode (auto=True, stride 32, centred),
// then BGR to RGB and / 255. The pose model is exported with free height and width.
export function letterboxYolo(img, size = 640, stride = 32) {
  const r = Math.min(size / img.height, size / img.width);
  const newW = Math.max(pyRound(img.width * r), 1);
  const newH = Math.max(pyRound(img.height * r), 1);
  const dw = ((size - newW) % stride) / 2;
  const dh = ((size - newH) % stride) / 2;
  const top = pyRound(dh - 0.1);
  const bottom = pyRound(dh + 0.1);
  const left = pyRound(dw - 0.1);
  const right = pyRound(dw + 0.1);
  const resized = resizeBilinear(img, newW, newH);
  const W = newW + left + right;
  const H = newH + top + bottom;
  const padded = padImage(resized, W, H, left, top, 114);
  return { tensor: toTensor(padded), width: W, height: H };
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  if (!inter) return 0;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}
export { iou as boxIou };

// Greedy NMS in descending score order (torchvision.ops.nms).
function nms(boxes, scores, iouThresh, maxDet = Infinity) {
  const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
  const keep = [];
  const removed = new Uint8Array(scores.length);
  for (const i of order) {
    if (removed[i]) continue;
    keep.push(i);
    if (keep.length >= maxDet) break;
    for (const j of order) if (!removed[j] && j !== i && iou(boxes[i], boxes[j]) > iouThresh) removed[j] = 1;
  }
  return keep;
}

// YOLO pose output [1, 56, N]: cx, cy, w, h, score, then 17 x (x, y, visibility), in input
// pixels. ultralytics.utils.ops.non_max_suppression with conf 0.35 and IoU 0.7, then
// scale_boxes and scale_coords back to the frame.
export function decodeYoloPose(output, dims, letterbox, frameW, frameH, conf = 0.35, iouThresh = 0.7, maxDet = 300) {
  const n = dims[2];
  const boxes = [];
  const scores = [];
  const index = [];
  for (let i = 0; i < n; i++) {
    const s = output[4 * n + i];
    if (s <= conf) continue;
    const cx = output[i], cy = output[n + i], w = output[2 * n + i], h = output[3 * n + i];
    boxes.push([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]);
    scores.push(s);
    index.push(i);
  }
  const keep = nms(boxes, scores, iouThresh, maxDet);
  const gain = Math.min(letterbox.height / frameH, letterbox.width / frameW);
  const newH = Math.max(pyRound(frameH * gain), 1);
  const newW = Math.max(pyRound(frameW * gain), 1);
  const gainY = newH / frameH;
  const gainX = newW / frameW;
  const padX = pyRound((letterbox.width - newW) / 2 - 0.1);
  const padY = pyRound((letterbox.height - newH) / 2 - 0.1);
  const clipX = (v) => Math.min(Math.max(v, 0), frameW);
  const clipY = (v) => Math.min(Math.max(v, 0), frameH);
  return keep.map((k) => {
    const b = boxes[k];
    const i = index[k];
    const kpts = new Float32Array(51);
    for (let j = 0; j < 17; j++) {
      kpts[j * 3] = clipX((output[(5 + j * 3) * n + i] - padX) / gainX);
      kpts[j * 3 + 1] = clipY((output[(6 + j * 3) * n + i] - padY) / gainY);
      kpts[j * 3 + 2] = output[(7 + j * 3) * n + i];
    }
    return {
      box: [clipX((b[0] - padX) / gainX), clipY((b[1] - padY) / gainY), clipX((b[2] - padX) / gainX), clipY((b[3] - padY) / gainY)],
      conf: scores[k],
      keypoints: kpts,
    };
  });
}

/* ------------------------------------------------------------------- faces */

// detect.FaceDetector: the frame is shrunk to a longest side of 480 (cv2.resize), then
// OpenCV's FaceDetectorYN pads it right and bottom to a multiple of 32 with zeros and feeds
// it as BGR values 0 to 255.
export function yunetInput(img, maxSide = 480) {
  const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
  const w = scale < 1 ? pyRound(img.width * scale) : img.width;
  const h = scale < 1 ? pyRound(img.height * scale) : img.height;
  const resized = scale < 1 ? resizeBilinear(img, w, h) : img;
  const padW = Math.floor((w - 1) / 32) * 32 + 32;
  const padH = Math.floor((h - 1) / 32) * 32 + 32;
  const n = padW * padH;
  const t = new Float32Array(3 * n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const s = (y * w + x) * 4;
      const d = y * padW + x;
      t[d] = resized.data[s + 2];
      t[n + d] = resized.data[s + 1];
      t[2 * n + d] = resized.data[s];
    }
  }
  return { tensor: t, padW, padH, scale: w / img.width, scaleY: h / img.height };
}

// FaceDetectorYN::postProcess for YuNet 2023mar, then NMSBoxes on integer rectangles.
// outputs: { cls_8, obj_8, bbox_8, kps_8, ... } as Float32Arrays.
export function decodeYunet(outputs, input, scoreThresh = 0.7, nmsThresh = 0.3, topK = 5000) {
  const faces = [];
  for (const s of [8, 16, 32]) {
    const cols = input.padW / s;
    const rows = input.padH / s;
    const cls = outputs[`cls_${s}`], obj = outputs[`obj_${s}`], bbox = outputs[`bbox_${s}`], kps = outputs[`kps_${s}`];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const clsScore = Math.min(Math.max(cls[idx], 0), 1);
        const objScore = Math.min(Math.max(obj[idx], 0), 1);
        const score = Math.sqrt(clsScore * objScore);
        if (score < scoreThresh) continue;
        const cx = (c + bbox[idx * 4]) * s;
        const cy = (r + bbox[idx * 4 + 1]) * s;
        const w = Math.exp(bbox[idx * 4 + 2]) * s;
        const h = Math.exp(bbox[idx * 4 + 3]) * s;
        const lm = new Float32Array(10);
        for (let k = 0; k < 5; k++) {
          lm[k * 2] = (kps[idx * 10 + k * 2] + c) * s;
          lm[k * 2 + 1] = (kps[idx * 10 + k * 2 + 1] + r) * s;
        }
        faces.push({ x: cx - w / 2, y: cy - h / 2, w, h, lm, score });
      }
    }
  }
  // OpenCV runs NMS on Rect2i boxes: each value truncated to an int.
  const rects = faces.map((f) => {
    const x = Math.trunc(f.x), y = Math.trunc(f.y);
    return [x, y, x + Math.trunc(f.w), y + Math.trunc(f.h)];
  });
  const keep = nms(rects, faces.map((f) => f.score), nmsThresh, topK);
  const sx = input.scale, sy = input.scaleY;
  return keep.map((i) => {
    const f = faces[i];
    const landmarks = [];
    for (let k = 0; k < 5; k++) landmarks.push([f.lm[k * 2] / sx, f.lm[k * 2 + 1] / sy]);
    return { box: [f.x / sx, f.y / sy, (f.x + f.w) / sx, (f.y + f.h) / sy], landmarks, score: f.score, personId: null };
  });
}

/* ------------------------------------------------------------ assignment */

// scipy.optimize.linear_sum_assignment for small matrices (Hungarian method). Returns
// [row, col] pairs minimizing the total cost; rectangular matrices are padded.
export function linearSumAssignment(cost) {
  const nRows = cost.length;
  const nCols = nRows ? cost[0].length : 0;
  if (!nRows || !nCols) return [];
  const n = Math.max(nRows, nCols);
  const big = 1e9;
  const a = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: n + 1 }, (_, j) => (
    i && j && i <= nRows && j <= nCols ? cost[i - 1][j - 1] : (i && j ? big : 0))));
  const u = new Float64Array(n + 1), v = new Float64Array(n + 1);
  const p = new Int32Array(n + 1), way = new Int32Array(n + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(n + 1).fill(Infinity);
    const used = new Uint8Array(n + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= n; j++) {
        if (used[j]) continue;
        const cur = a[i0][j] - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= n; j++) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const pairs = [];
  for (let j = 1; j <= n; j++) if (p[j] <= nRows && j <= nCols) pairs.push([p[j] - 1, j - 1]);
  return pairs.sort((x, y) => x[0] - y[0]);
}

// detect._head_point and detect.match_faces: each person gets at most one face, whose
// centre lies in the person box near the nose and eye keypoints (distance in face sizes).
function headPoint(person, kpConf = 0.3) {
  const pts = [0, 1, 2].map((k) => [person.keypoints[k * 3], person.keypoints[k * 3 + 1], person.keypoints[k * 3 + 2]])
    .filter((p) => p[2] > kpConf);
  if (pts.length) return [pts.reduce((s, p) => s + p[0], 0) / pts.length, pts.reduce((s, p) => s + p[1], 0) / pts.length];
  const [x1, y1, x2, y2] = person.box;
  return [(x1 + x2) / 2, y1 + 0.12 * (y2 - y1)];
}

export function matchFaces(persons, faces, maxDist = 1.5) {
  if (!persons.length || !faces.length) return;
  const cost = persons.map((person) => {
    const head = headPoint(person);
    const [x1, y1, x2, y2] = person.box;
    return faces.map((face) => {
      const [fx1, fy1, fx2, fy2] = face.box;
      const cx = (fx1 + fx2) / 2, cy = (fy1 + fy2) / 2;
      const size = Math.max(fx2 - fx1, fy2 - fy1, 1);
      const margin = 0.1 * size;
      if (!(x1 - margin <= cx && cx <= x2 + margin && y1 - margin <= cy && cy <= y2 + margin)) return 1e6;
      const dist = Math.hypot(cx - head[0], cy - head[1]) / size;
      return dist < maxDist ? dist : 1e6;
    });
  });
  for (const [i, j] of linearSumAssignment(cost)) {
    if (cost[i][j] < 1e5) {
      persons[i].face = faces[j];
      faces[j].personId = persons[i].trackId ?? i;
    }
  }
}

/* ---------------------------------------------------------------- tracking */

// A small ByteTrack: with detections already at conf >= 0.35 (above ByteTrack's high
// threshold), its second, low-score association never runs. Boxes are predicted with a
// constant-velocity step instead of a Kalman filter, matched by IoU fused with the score
// (cost 1 - IoU x score, at most 0.8), and a new track is reported from its second frame on,
// as ByteTrack does. A track lost for longer than `buffer` seconds is dropped.
export class Tracker {
  constructor({ matchThresh = 0.8, newThresh = 0.25, buffer = 2.0 } = {}) {
    this.matchThresh = matchThresh;
    this.newThresh = newThresh;
    this.buffer = buffer;
    this.tracks = [];
    this.nextId = 1;
    this.frames = 0;
  }

  update(detections, now) {
    this.frames++;
    const predicted = this.tracks.map((t) => {
      const dt = Math.min(now - t.lastSeen, 0.5);
      return t.box.map((v, k) => v + t.velocity[k] * dt);
    });
    const cost = this.tracks.map((_, i) => detections.map((d) => 1 - iou(predicted[i], d.box) * d.conf));
    const matchedDet = new Set();
    const matchedTrack = new Set();
    for (const [i, j] of linearSumAssignment(cost)) {
      if (cost[i][j] > this.matchThresh) continue;
      const t = this.tracks[i];
      const d = detections[j];
      const dt = now - t.lastSeen;
      if (dt > 0) t.velocity = d.box.map((v, k) => 0.5 * t.velocity[k] + 0.5 * (v - t.box[k]) / dt);
      t.box = d.box.slice();
      t.lastSeen = now;
      t.hits++;
      if (t.hits >= 2) t.activated = true;
      d.trackId = t.activated ? t.id : null;
      matchedDet.add(j);
      matchedTrack.add(i);
    }
    this.tracks = this.tracks.filter((t, i) => matchedTrack.has(i) || now - t.lastSeen <= this.buffer);
    detections.forEach((d, j) => {
      if (matchedDet.has(j) || d.conf < this.newThresh) return;
      const t = { id: this.nextId++, box: d.box.slice(), velocity: [0, 0, 0, 0], lastSeen: now, hits: 1,
        activated: this.frames === 1 };
      this.tracks.push(t);
      d.trackId = t.activated ? t.id : null;
    });
    return detections.filter((d) => d.trackId !== null);
  }
}

/* ---------------------------------------------------------- age, gender */

// heads.mivolo_body_crop (port of mivolo.structures.crop_object): the person box with every
// face and every overlapping other person blacked out. null if too small or mostly black.
export function mivoloBodyCrop(img, personBox, otherBoxes, faceBoxes) {
  const W = img.width, H = img.height;
  const [x1, y1, x2, y2] = personBox.map((v, k) => Math.min(Math.max(pyRound(v), 0), k % 2 ? H : W));
  if (x2 <= x1 || y2 <= y1) return null;
  const out = cropPixels(img, x1, y1, x2, y2);
  const ch = out.height, cw = out.width;
  if (ch < 50 || cw < 50) return null;
  const roundRate = 0.3;
  const blackout = (boxes, isPerson) => {
    for (const ob of boxes) {
      let ox1 = Math.max(Math.trunc(ob[0]) - x1, 0), oy1 = Math.max(Math.trunc(ob[1]) - y1, 0);
      let ox2 = Math.min(Math.trunc(ob[2]) - x1, cw), oy2 = Math.min(Math.trunc(ob[3]) - y1, ch);
      if (ox2 <= ox1 || oy2 <= oy1) continue;
      if (isPerson) {
        if (oy1 / ch < roundRate) oy1 = 0;
        if ((ch - oy2) / ch < roundRate) oy2 = ch;
        if (ox1 / cw < roundRate) ox1 = 0;
        if ((cw - ox2) / cw < roundRate) ox2 = cw;
      }
      for (let y = oy1; y < oy2; y++) {
        for (let x = ox1; x < ox2; x++) {
          const o = (y * cw + x) * 4;
          out.data[o] = 0; out.data[o + 1] = 0; out.data[o + 2] = 0;
        }
      }
    }
  };
  blackout(otherBoxes, true);
  blackout(faceBoxes, false);
  let nonzero = 0;
  for (let i = 0; i < out.data.length; i += 4) {
    nonzero += (out.data[i] !== 0) + (out.data[i + 1] !== 0) + (out.data[i + 2] !== 0);
  }
  if (nonzero / (cw * ch * 3) < 0.4) return null;
  return out;
}

// mivolo.data.misc.class_letterbox: fit into size x size, centred, black padding.
function classLetterbox(img, size) {
  if (img.width === size && img.height === size) return img;
  const r = Math.min(size / img.height, size / img.width);
  const newW = Math.trunc(pyRound(img.width * r));
  const newH = Math.trunc(pyRound(img.height * r));
  const dw = (size - newW) / 2;
  const dh = (size - newH) / 2;
  const resized = resizeBilinear(img, newW, newH);
  const top = pyRound(dh - 0.1);
  const left = pyRound(dw - 0.1);
  const bottom = pyRound(dh + 0.1);
  const right = pyRound(dw + 0.1);
  const out = padImage(resized, newW + left + right, newH + top + bottom, left, top, 0);
  return out;
}

// heads.AgeGender.predict input: face then body, 3 x 384 x 384 each, ImageNet-normalized.
// A missing crop is an all-zero image after normalization.
export function mivoloInput(face, body, size = 384) {
  const n = size * size;
  const t = new Float32Array(6 * n);
  [face, body].forEach((img, k) => {
    const offset = k * 3 * n;
    if (img) {
      toTensor(classLetterbox(img, size), IMAGENET_MEAN, IMAGENET_STD, t, offset);
    } else {
      for (let c = 0; c < 3; c++) t.fill((0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c], offset + c * n, offset + (c + 1) * n);
    }
  });
  return t;
}

export function mivoloOutput(out, meta) {
  const e0 = Math.exp(out[0] - Math.max(out[0], out[1]));
  const e1 = Math.exp(out[1] - Math.max(out[0], out[1]));
  return { age: out[2] * (meta.max_age - meta.min_age) + meta.avg_age, pFemale: e1 / (e0 + e1) };
}

/* ----------------------------------------------------------------- emotion */

// util.to_imagenet_tensor(face, 224): stretched to 224 x 224 with cv2.resize.
export function emotionInput(face) {
  return toTensor(resizeBilinear(face, 224, 224), IMAGENET_MEAN, IMAGENET_STD);
}

export function softmax(values) {
  const m = Math.max(...values);
  const e = values.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/* --------------------------------------------------------------------- BMI */

// heads.BodyBuild.predict: pad to a square with grey 114, then CLIPImageProcessor (PIL
// bicubic to 224 x 224, no crop needed on a square), CLIP mean and std.
export function clipInput(body, spec) {
  const side = Math.max(body.width, body.height);
  const top = Math.floor((side - body.height) / 2);
  const left = Math.floor((side - body.width) / 2);
  const square = padImage(body, side, side, left, top, 114);
  return toTensor(resizePilBicubic(square, spec.size, spec.size), spec.image_mean, spec.image_std);
}

export function clipOutput(embedding, spec) {
  const logits = spec.embeddings.map((row) => spec.scale * row.reduce((s, v, k) => s + v * embedding[k], 0));
  const probs = softmax(logits);
  return { probs, bmi: probs.reduce((s, p, k) => s + p * spec.bmi[k], 0) };
}

export function whoClass(bmi) {
  if (bmi < 18.5) return 'underweight';
  if (bmi < 25) return 'normal';
  if (bmi < 30) return 'overweight';
  return 'obese';
}

/* ------------------------------------------------------------ head pose */

// cv2.RQDecomp3x3 angles of MediaPipe's facial transformation matrix (column-major 4 x 4),
// as heads._euler_degrees: [pitch about x, yaw about y, roll about z] in degrees.
export function eulerDegrees(matrix4, columnMajor = true) {
  const at = (r, c) => (columnMajor ? matrix4[c * 4 + r] : matrix4[r * 4 + c]);
  const M = [0, 1, 2].map((r) => [0, 1, 2].map((c) => at(r, c)));
  const mul = (a, b) => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
  const EPS = 2.220446049250313e-16;
  const givens = (s, c) => {
    const z = 1 / Math.sqrt(c * c + s * s + EPS);
    return [s * z, c * z];
  };
  // OpenCV's RQDecomp3x3, step by step: R = M Qx, then Qy, then Qz.
  let [s, c] = givens(M[2][1], M[2][2]);
  const Qx = [[1, 0, 0], [0, c, s], [0, -s, c]];
  let R = mul(M, Qx);
  [s, c] = givens(-R[2][0], R[2][2]);
  const Qy = [[c, 0, -s], [0, 1, 0], [s, 0, c]];
  R = mul(R, Qy);
  [s, c] = givens(R[1][0], R[1][1]);
  const Qz = [[c, s, 0], [-s, c, 0], [0, 0, 1]];
  R = mul(R, Qz);
  // Keep the diagonal of R positive by turning one of the rotations by 180 degrees.
  if (R[0][0] < 0) {
    if (R[1][1] < 0) {
      Qz[0][0] *= -1; Qz[0][1] *= -1; Qz[1][0] *= -1; Qz[1][1] *= -1;
    } else {
      Qy[0][0] *= -1; Qy[0][2] *= -1; Qy[2][0] *= -1; Qy[2][2] *= -1;
    }
  } else if (R[1][1] < 0) {
    Qx[1][1] *= -1; Qx[1][2] *= -1; Qx[2][1] *= -1; Qx[2][2] *= -1;
  }
  const deg = 180 / Math.PI;
  const angle = (cosine, sign) => Math.acos(Math.max(-1, Math.min(1, cosine))) * (sign >= 0 ? 1 : -1) * deg;
  return [angle(Qx[1][1], Qx[1][2]), angle(Qy[0][0], Qy[2][0]), angle(Qz[0][0], Qz[0][1])];
}

/* --------------------------------------------------------------- smoothing */

const HISTORY = 40;
const EMOTION_ALPHA = 0.35;
const POSE_ALPHA = 0.5;
const BLINK_ON = 0.5, BLINK_OFF = 0.3;
const BLINK_WINDOW = 60;

function push(list, value, max) {
  list.push(value);
  if (list.length > max) list.shift();
}

// numpy.percentile with linear interpolation.
function percentile(values, q) {
  const s = [...values].sort((a, b) => a - b);
  const pos = (s.length - 1) * q / 100;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

// tracks.Track without ethnicity.
export class Track {
  constructor(id, now) {
    this.id = id;
    this.firstSeen = now;
    this.lastSeen = now;
    this.box = [0, 0, 0, 0];
    this.keypoints = new Float32Array(51);
    this.face = null;
    this.mesh = null;
    this.lastRun = {};
    this.ages = [];
    this.female = [];
    this.builds = [];
    this.bmis = [];
    this.emotion = null;
    this.va = null;
    this.yaw = null;
    this.pitch = null;
    this.eyesClosed = false;
    this.blinkTimes = [];
  }

  see(person, now) {
    this.box = person.box;
    this.keypoints = person.keypoints;
    this.face = person.face || null;
    this.lastSeen = now;
  }

  addAgeGender(age, pFemale) { push(this.ages, age, HISTORY); push(this.female, pFemale, HISTORY); }

  addEmotion(probs, va) {
    if (!this.emotion) { this.emotion = probs.slice(); this.va = va.slice(); return; }
    this.emotion = this.emotion.map((v, k) => (1 - EMOTION_ALPHA) * v + EMOTION_ALPHA * probs[k]);
    this.va = this.va.map((v, k) => (1 - EMOTION_ALPHA) * v + EMOTION_ALPHA * va[k]);
  }

  addBuild(probs, bmi) { push(this.builds, probs, HISTORY / 2); push(this.bmis, bmi, HISTORY / 2); }

  addMesh(mesh, now) {
    this.mesh = mesh;
    if (this.yaw === null) { this.yaw = mesh.yaw; this.pitch = mesh.pitch; } else {
      this.yaw = (1 - POSE_ALPHA) * this.yaw + POSE_ALPHA * mesh.yaw;
      this.pitch = (1 - POSE_ALPHA) * this.pitch + POSE_ALPHA * mesh.pitch;
    }
    if (!this.eyesClosed && mesh.eyeClosure > BLINK_ON) { this.eyesClosed = true; this.blinkTimes.push(now); }
    else if (this.eyesClosed && mesh.eyeClosure < BLINK_OFF) this.eyesClosed = false;
    while (this.blinkTimes.length && now - this.blinkTimes[0] > BLINK_WINDOW) this.blinkTimes.shift();
  }

  get age() {
    if (!this.ages.length) return null;
    const q1 = percentile(this.ages, 25), med = percentile(this.ages, 50), q3 = percentile(this.ages, 75);
    return [med, (q3 - q1) / 2];
  }

  get gender() {
    if (!this.female.length) return null;
    const p = this.female.reduce((a, b) => a + b, 0) / this.female.length;
    return p >= 0.5 ? ['female', p] : ['male', 1 - p];
  }

  get topEmotion() {
    if (!this.emotion) return null;
    const k = this.emotion.indexOf(Math.max(...this.emotion));
    return [EMOTIONS[k], this.emotion[k]];
  }

  get bmi() {
    if (!this.bmis.length) return null;
    const v = this.bmis.reduce((a, b) => a + b, 0) / this.bmis.length;
    return [v, whoClass(v)];
  }

  blinksPerMinute(now) {
    const span = Math.min(now - this.firstSeen, BLINK_WINDOW);
    if (span < 10 || this.yaw === null) return null;
    return this.blinkTimes.length * 60 / span;
  }

  get lookingAtCamera() {
    if (this.yaw === null) return null;
    return Math.abs(this.yaw) < 15 && Math.abs(this.pitch) < 15;
  }

  summary(now) {
    const r = (x, nd = 2) => (x === null || x === undefined ? null : Number(x.toFixed(nd)));
    const age = this.age, gender = this.gender, emo = this.topEmotion, bmi = this.bmi;
    return {
      id: this.id,
      seconds_in_view: r(now - this.firstSeen, 1),
      age: age ? r(age[0], 1) : null,
      age_iqr_half: age ? r(age[1], 1) : null,
      gender: gender ? gender[0] : null,
      gender_conf: gender ? r(gender[1]) : null,
      emotion: emo ? emo[0] : null,
      emotion_conf: emo ? r(emo[1]) : null,
      valence: this.va ? r(this.va[0]) : null,
      arousal: this.va ? r(this.va[1]) : null,
      bmi_zero_shot: bmi ? r(bmi[0], 1) : null,
      build: bmi ? bmi[1] : null,
      yaw: r(this.yaw, 1),
      pitch: r(this.pitch, 1),
      blinks_per_min: r(this.blinksPerMinute(now), 1),
      samples: { age_gender: this.ages.length, bmi: this.bmis.length },
    };
  }
}

// tracks.TrackStore: a track is forgotten 2 s after it was last seen.
export class TrackStore {
  constructor(ttl = 2.0) { this.ttl = ttl; this.tracks = new Map(); }

  sync(persons, now) {
    const visible = [];
    for (const p of persons) {
      let t = this.tracks.get(p.trackId);
      if (!t) { t = new Track(p.trackId, now); this.tracks.set(p.trackId, t); }
      t.see(p, now);
      visible.push(t);
    }
    for (const [id, t] of this.tracks) if (now - t.lastSeen > this.ttl) this.tracks.delete(id);
    return visible;
  }
}

// pipeline.INTERVALS and is_due: seconds between two runs of a slow model on one person.
export const INTERVALS = { age_gender: 0.4, bmi: 1.0 };
export const SLOW_PER_STEP = 2;

// pipeline._run_one_slow_head: the most overdue slow model, for up to two people.
export function pickSlowHead(items, heads, now) {
  const candidates = [];
  for (const head of heads) {
    const due = items.filter((it) => now - (it.track.lastRun[head] ?? -Infinity) >= INTERVALS[head]);
    if (due.length) {
      const overdue = Math.max(...due.map((it) => now - (it.track.lastRun[head] ?? -1e9) - INTERVALS[head]));
      candidates.push({ overdue, head, due });
    }
  }
  if (!candidates.length) return null;
  const best = candidates.reduce((a, b) => (b.overdue > a.overdue ? b : a));
  const due = best.due.sort((a, b) => (a.track.lastRun[best.head] ?? -1e9) - (b.track.lastRun[best.head] ?? -1e9))
    .slice(0, SLOW_PER_STEP);
  return { head: best.head, items: due };
}

/* ------------------------------------------------------------------ labels */

const pct = (p) => `${Math.round(100 * p)}%`;
const signed = (v, nd) => `${v >= 0 ? '+' : ''}${v.toFixed(nd)}`;

// overlay.track_lines without the ethnicity line.
export function trackLines(t, now, show) {
  const g = t.gender, a = t.age;
  let head = `#${t.id}`;
  head += g ? `  ${g[0]} ${pct(g[1])}` : '  gender ...';
  head += a ? `  age ${a[0].toFixed(0)} +/-${Math.max(a[1], 0.5).toFixed(0)}` : '  age ...';
  const lines = [head];
  const emo = t.topEmotion;
  if (emo) lines.push(`${emo[0]} ${pct(emo[1])}  val ${signed(t.va[0], 2)}  aro ${signed(t.va[1], 2)}`);
  else if (!t.face) lines.push('face not visible');
  if (show.bmi) {
    const b = t.bmi;
    if (b) lines.push(`BMI~${b[0].toFixed(0)} ${b[1]} (zero-shot)`);
  }
  if (t.yaw !== null) {
    let s = `yaw ${signed(t.yaw, 0)}  pitch ${signed(t.pitch, 0)}`;
    if (t.lookingAtCamera) s += '  looking';
    const bpm = t.blinksPerMinute(now);
    if (bpm !== null) s += `  ${bpm.toFixed(0)} blinks/min`;
    lines.push(s);
  }
  return lines;
}
