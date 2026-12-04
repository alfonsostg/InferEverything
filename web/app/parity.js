// Parity check of the browser version against web/make_reference.py (see parity.html).
// SPDX-License-Identifier: AGPL-3.0-or-later

import { boxIou } from './core.js';

const MODELS = new URL('../dist/models/', location.href).href;
const PARITY = new URL('../parity/', location.href).href;
const logEl = document.getElementById('log');
const lines = [];
const log = (s = '') => { lines.push(s); logEl.textContent = lines.join('\n'); };
const results = { checks: [] };
window.__parity = results;

function check(label, value, tol, unit = '') {
  const ok = value <= tol;
  results.checks.push({ label, value, tol, ok });
  log(`${ok ? 'ok  ' : 'FAIL'} ${label}: ${value.toFixed(4)}${unit} (tolerance ${tol}${unit})`);
}

async function pixels(url) {
  const bitmap = await createImageBitmap(await (await fetch(url)).blob());
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const { data, width, height } = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  return { data, width, height };
}

async function exists(url) {
  return (await fetch(url, { method: 'HEAD' })).ok;
}

function worker(file) {
  const w = new Worker(new URL(file, import.meta.url), { type: 'module' });
  const waiting = new Map();
  let nextId = 1;
  let readyResolve;
  const ready = new Promise((resolve) => { readyResolve = resolve; });
  let bmiResolve;
  w.onmessage = ({ data }) => {
    if (data.type === 'ready') readyResolve();
    else if (data.type === 'bmi-ready') bmiResolve();
    else if (data.type === 'progress') logEl.textContent = `${lines.join('\n')}\n${data.label}: ${(data.loaded / 1e6).toFixed(1)} of ${(data.total / 1e6).toFixed(1)} MB`;
    else if (data.type === 'error') { log(`ERROR ${data.message}`); if (waiting.has(data.id)) waiting.get(data.id).reject(new Error(data.message)); }
    else if (waiting.has(data.id ?? 'frame')) { waiting.get(data.id ?? 'frame').resolve(data); waiting.delete(data.id ?? 'frame'); }
  };
  return {
    ready,
    init: () => w.postMessage({ type: 'init', base: MODELS, manifestSha256: null }),
    enableBmi: () => new Promise((resolve) => { bmiResolve = resolve; w.postMessage({ type: 'enable-bmi' }); }),
    frame: (img) => new Promise((resolve, reject) => { waiting.set('frame', { resolve, reject }); w.postMessage({ type: 'reset' }); w.postMessage({ type: 'frame', pixels: img, now: 0, seq: 0 }); }),
    probe: (msg) => new Promise((resolve, reject) => { const id = nextId++; waiting.set(id, { resolve, reject }); w.postMessage({ type: 'probe', id, ...msg }); }),
  };
}

const maxDiff = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

async function main() {
  if (!navigator.gpu) { log('This browser has no WebGPU.'); return; }
  const det = worker('./detect-worker.js');
  const attr = worker('./attr-worker.js');
  det.init();
  attr.init();
  await Promise.all([det.ready, attr.ready]);
  await attr.enableBmi();
  log('Models loaded.');

  for (const name of ['zidane', 'bus']) {
    const ref = await (await fetch(`${PARITY}${name}/reference.json`)).json();
    const frame = await pixels(`${PARITY}${name}/frame.png`);
    log(`\n== ${name} (${frame.width} x ${frame.height}): ${ref.people.length} people, ${ref.faces.length} faces in Python`);
    const t0 = performance.now();
    const got = await det.frame(frame);
    log(`detection: ${got.persons.length} people, ${got.faces.length} faces in ${(performance.now() - t0).toFixed(0)} ms (first run includes WebGPU set-up)`);
    check(`${name}: people found, difference in count`, Math.abs(got.persons.length - ref.people.length), 0);
    check(`${name}: faces found, difference in count`, Math.abs(got.faces.length - ref.faces.length), 0);

    for (const p of ref.people) {
      const tag = `${name} #${p.index}`;
      const match = got.persons.map((q) => ({ q, iou: boxIou(q.box, p.box) })).sort((a, b) => b.iou - a.iou)[0];
      if (match) {
        check(`${tag}: box, largest corner difference`, maxDiff(match.q.box, p.box), 3, ' px');
        check(`${tag}: score difference`, Math.abs(match.q.conf - p.conf), 0.02);
        const kp = p.keypoints;
        let worst = 0;
        for (let j = 0; j < 17; j++) if (kp[j * 3 + 2] > 0.5) worst = Math.max(worst, Math.hypot(match.q.keypoints[j * 3] - kp[j * 3], match.q.keypoints[j * 3 + 1] - kp[j * 3 + 1]));
        // With the same model output the float16 keypoints stay within 0.3 px of PyTorch. When
        // two overlapping anchors score within about 0.001 of each other, float16 rounding can
        // make NMS keep the neighbour, whose keypoints can sit about 12 px away (bus #2).
        check(`${tag}: visible keypoints, largest distance`, worst, 15, ' px');
        check(`${tag}: has a face in both or neither`, Number(Boolean(match.q.face) !== Boolean(p.face)), 0);
        if (match.q.face && p.face) check(`${tag}: face box, largest corner difference`, maxDiff(match.q.face.box, p.face.box), 3, ' px');
      }

      const base = `${PARITY}${name}/p${p.index}_`;
      const face = (await exists(`${base}face.png`)) ? await pixels(`${base}face.png`) : null;
      const body = (await exists(`${base}body.png`)) ? await pixels(`${base}body.png`) : null;
      if (p.emotion && face) {
        const [em] = (await attr.probe({ model: 'emotion', face })).result;
        check(`${tag}: emotion probabilities`, maxDiff(em.probs, p.emotion.probs), 0.02);
        check(`${tag}: valence and arousal`, maxDiff(em.va, p.emotion.va), 0.02);
      }
      if (p.age_gender) {
        const ag = (await attr.probe({ model: 'age_gender', face, body })).result;
        check(`${tag}: age (${ag.age.toFixed(1)} vs ${p.age_gender.age.toFixed(1)})`, Math.abs(ag.age - p.age_gender.age), 1, ' years');
        check(`${tag}: P(female)`, Math.abs(ag.pFemale - p.age_gender.p_female), 0.03);
      }
      if (p.bmi) {
        const bmiCrop = await pixels(`${base}bmi.png`);
        const b = (await attr.probe({ model: 'bmi', body: bmiCrop })).result;
        check(`${tag}: BMI (${b.bmi.toFixed(2)} vs ${p.bmi.bmi.toFixed(2)})`, Math.abs(b.bmi - p.bmi.bmi), 0.3);
      }
      if (p.mesh && p.face) {
        const m = (await attr.probe({ model: 'mesh', frame, box: p.face.box })).result;
        if (!m) { check(`${tag}: face mesh found`, 1, 0); continue; }
        check(`${tag}: yaw (${m.yaw.toFixed(1)} vs ${p.mesh.yaw.toFixed(1)})`, Math.abs(m.yaw - p.mesh.yaw), 2, ' deg');
        check(`${tag}: pitch (${m.pitch.toFixed(1)} vs ${p.mesh.pitch.toFixed(1)})`, Math.abs(m.pitch - p.mesh.pitch), 2, ' deg');
        check(`${tag}: eye closure`, Math.abs(m.eyeClosure - p.mesh.eye_closure), 0.05);
      }
    }
  }
  const failed = results.checks.filter((c) => !c.ok).length;
  results.done = true;
  log(`\n${failed ? `${failed} check(s) failed` : 'all checks passed'} (${results.checks.length} checks)`);
}

main().catch((e) => log(`ERROR ${e.message}\n${e.stack}`));
