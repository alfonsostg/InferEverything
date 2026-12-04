// Compares web/app/core.js with the Python app's model inputs (web/make_fixtures.py).
//
//   node web/test_core.mjs
//
// Each line reports the largest absolute difference. Inputs are normalized tensors, where
// one grey level is about 0.004 to 0.017 depending on the normalization.

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import * as core from './app/core.js';

const here = dirname(fileURLToPath(import.meta.url));
const dir = join(here, 'parity', 'fixtures');
const index = JSON.parse(readFileSync(join(dir, 'fixtures.json'), 'utf8'));
const image = (name) => ({
  data: new Uint8ClampedArray(readFileSync(join(dir, `${name}.rgba`))),
  width: index[name].width,
  height: index[name].height,
});
const tensor = (name) => {
  const b = readFileSync(join(dir, `${name}.f32`));
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};

let failed = 0;
function compare(label, got, want, tol, step) {
  if (got.length !== want.length) {
    console.log(`FAIL ${label}: length ${got.length} vs ${want.length}`);
    failed++;
    return;
  }
  let max = 0, sum = 0, over = 0;
  for (let i = 0; i < got.length; i++) {
    const d = Math.abs(got[i] - want[i]);
    if (d > max) max = d;
    sum += d;
    if (d > step * 1.01) over++;
  }
  const ok = max <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}: max ${max.toExponential(2)}, mean ${(sum / got.length).toExponential(2)}, `
    + `${(100 * over / got.length).toFixed(2)}% of values off by more than one grey level`);
}

const frame = image('frame');
const lb = core.letterboxYolo(frame);
console.log(`YOLO input ${lb.width} x ${lb.height}`);
compare('YOLO letterbox', lb.tensor, tensor('yolo_input'), 1.5 / 255, 1 / 255);

const yn = core.yunetInput(frame);
console.log(`YuNet input ${yn.padW} x ${yn.padH}`);
// OpenCV's resize works in fixed point; at this 2.67x reduction a few values differ by two.
compare('YuNet blob', yn.tensor, tensor('yunet_input'), 2.5, 1);

const face = image('face'), body = image('body'), bmi = image('bmi');
compare('emotion input', core.emotionInput(face), tensor('emotion_input'), 1.5 / 255 / 0.224, 1 / 255 / 0.224);
compare('MiVOLO input', core.mivoloInput(face, body), tensor('mivolo_input'), 1.5 / 255 / 0.224, 1 / 255 / 0.224);
compare('MiVOLO input without a face', core.mivoloInput(null, body), tensor('mivolo_input_noface'), 1.5 / 255 / 0.224, 1 / 255 / 0.224);
const clipSpec = JSON.parse(readFileSync(join(here, 'dist', 'models', 'bmi_text.json'), 'utf8'));
compare('CLIP input', core.clipInput(bmi, clipSpec), tensor('clip_input'), 1.5 / 255 / 0.26, 1 / 255 / 0.26);

let worst = 0;
for (const c of index.euler.cases) {
  const got = core.eulerDegrees(c.matrix_row_major, false);
  worst = Math.max(worst, ...got.map((v, k) => Math.abs(v - c.angles[k])));
}
console.log(`${worst < 1e-6 ? 'ok  ' : 'FAIL'} Euler angles of ${index.euler.cases.length} rotations: max ${worst.toExponential(2)} degrees`);
if (worst >= 1e-6) failed++;

const pairs = core.linearSumAssignment([[4, 1, 3], [2, 0, 5], [3, 2, 2]]);
const total = pairs.reduce((s, [i, j]) => s + [[4, 1, 3], [2, 0, 5], [3, 2, 2]][i][j], 0);
console.log(`${total === 5 ? 'ok  ' : 'FAIL'} assignment cost ${total} (scipy gives 5)`);
if (total !== 5) failed++;

console.log(failed ? `\n${failed} check(s) failed` : '\nall checks passed');
process.exit(failed ? 1 : 0);
