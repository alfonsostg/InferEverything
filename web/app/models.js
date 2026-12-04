// Model loading for the two workers: verified downloads, the browser cache, ONNX Runtime.
//
// The page passes the base URL of the model files (a pinned Hugging Face revision) and the
// SHA-256 of manifest.json. The manifest holds the size and SHA-256 of every model file, so
// each file is checked before it is used. Checked files are kept in Cache Storage under a
// name that includes their hash.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as ort from './vendor/onnxruntime-web-1.31.1/ort.webgpu.min.mjs';

ort.env.wasm.wasmPaths = new URL('./vendor/onnxruntime-web-1.31.1/', import.meta.url).href;
ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers that threads need
ort.env.logLevel = 'error';

export { ort };

const CACHE_PREFIX = 'infereverything-';

export async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('');
}

export async function loadManifest(base, manifestSha256) {
  const resp = await fetch(base + 'manifest.json');
  if (!resp.ok) throw new Error(`Could not load the model list (HTTP ${resp.status}).`);
  const raw = new Uint8Array(await resp.arrayBuffer());
  if (manifestSha256 && (await sha256Hex(raw)) !== manifestSha256) {
    throw new Error('The model list failed its integrity check.');
  }
  return JSON.parse(new TextDecoder().decode(raw));
}

// Downloads one file, reporting progress, and checks its size and SHA-256.
export async function fetchVerified(base, manifest, name, onProgress = () => {}) {
  const expected = manifest[name];
  if (!expected) throw new Error(`${name} is not in the model list.`);
  const url = base + name;
  let cache = null;
  try {
    cache = await caches.open(CACHE_PREFIX + expected.sha256.slice(0, 16));
    const hit = await cache.match(url);
    if (hit) {
      const bytes = new Uint8Array(await hit.arrayBuffer());
      onProgress(bytes.length, expected.bytes);
      return bytes;
    }
  } catch {
    cache = null; // private windows may refuse Cache Storage
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Download of ${name} failed (HTTP ${resp.status}).`);
  const out = new Uint8Array(expected.bytes);
  let got = 0;
  const reader = resp.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > out.length) throw new Error(`${name} is larger than expected.`);
    out.set(value, got);
    got += value.length;
    onProgress(got, out.length);
  }
  if (got !== out.length) throw new Error(`${name} is incomplete (${got} of ${out.length} bytes).`);
  if ((await sha256Hex(out)) !== expected.sha256) throw new Error(`${name} failed its integrity check.`);
  if (cache) {
    try {
      await cache.put(url, new Response(out, { headers: { 'content-type': 'application/octet-stream' } }));
    } catch {
      // Over the storage quota: keep going without the cache.
    }
  }
  return out;
}

// ONNX Runtime keeps one WebAssembly instance per worker, and its WebGPU backend does not
// support two sessions being created or run at the same time: overlapping calls end in
// "setPipeline ... is not of type GPUComputePipeline" and then "memory access out of bounds".
// Every session creation and run in a worker goes through this queue. Downloads do not.
let ortQueue = Promise.resolve();
export function withOrt(fn) {
  const run = ortQueue.then(fn);
  ortQueue = run.catch(() => {});
  return run;
}

export async function createSession(bytes, gpu) {
  return ort.InferenceSession.create(bytes, {
    executionProviders: gpu ? ['webgpu'] : ['wasm'],
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3, // errors only: node-placement notes are expected with WebGPU
  });
}

// ImageBitmap to an RGBA image ({ data, width, height }).
export function bitmapPixels(bitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const { data, width, height } = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  return { data, width, height };
}

export function timed(timing, name, start) {
  const ms = performance.now() - start;
  timing[name] = timing[name] === undefined ? ms : 0.9 * timing[name] + 0.1 * ms;
}
