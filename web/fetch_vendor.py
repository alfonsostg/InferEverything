"""Fetch the two browser libraries into web/app/vendor/ (not committed).

    python3 web/fetch_vendor.py

Downloads the npm tarballs of onnxruntime-web 1.31.1 and @mediapipe/tasks-vision 1.2.3,
checks each against the SHA-512 integrity hash the npm registry publishes, and copies only
the files the page loads. MediaPipe 1.2.3 is used instead of 1.3.0, which was published on
the day this was written; both read the same face_landmarker.task.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parent / "app" / "vendor"

MIT_TEXT = """MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

PACKAGES = {
    "onnxruntime-web-1.31.1": {
        "name": "onnxruntime-web",
        "version": "1.31.1",
        "files": {
            "package/dist/ort.webgpu.min.mjs": "ort.webgpu.min.mjs",
            "package/dist/ort-wasm-simd-threaded.asyncify.mjs": "ort-wasm-simd-threaded.asyncify.mjs",
            "package/dist/ort-wasm-simd-threaded.asyncify.wasm": "ort-wasm-simd-threaded.asyncify.wasm",
        },
    },
    "mediapipe-tasks-vision-1.2.3": {
        "name": "@mediapipe/tasks-vision",
        "version": "1.2.3",
        "files": {
            "package/vision_bundle.mjs": "vision_bundle.mjs",
            "package/wasm/vision_wasm_module_internal.js": "wasm/vision_wasm_module_internal.js",
            "package/wasm/vision_wasm_module_internal.wasm": "wasm/vision_wasm_module_internal.wasm",
        },
    },
}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "fetch-vendor"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def main() -> None:
    for folder, spec in PACKAGES.items():
        meta = json.loads(get(f"https://registry.npmjs.org/{spec['name']}/{spec['version']}"))
        tarball = get(meta["dist"]["tarball"])
        algo, digest = meta["dist"]["integrity"].split("-", 1)
        assert algo == "sha512", algo
        if base64.b64encode(hashlib.sha512(tarball).digest()).decode() != digest:
            raise SystemExit(f"{spec['name']} {spec['version']}: tarball does not match the npm integrity hash")
        out = APP / folder
        if out.exists():
            shutil.rmtree(out)
        with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as tar:
            for member, target in spec["files"].items():
                data = tar.extractfile(member).read()
                dest = out / target
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
        if spec["name"] == "@mediapipe/tasks-vision":
            (out / "LICENSE").write_text(
                "@mediapipe/tasks-vision 1.2.3, Copyright Google LLC.\n"
                f"Licensed under the {meta.get('license', 'Apache-2.0')} licence: "
                "https://www.apache.org/licenses/LICENSE-2.0\n"
                f"npm integrity: {meta['dist']['integrity']}\n")
        else:
            # The npm package carries no LICENSE file; its package.json says MIT.
            (out / "LICENSE").write_text(
                f"ONNX Runtime Web {spec['version']} (npm package onnxruntime-web, https://github.com/microsoft/onnxruntime)\n"
                f"Licensed under the {meta.get('license', 'MIT')} licence.\n"
                f"npm integrity: {meta['dist']['integrity']}\n\n" + MIT_TEXT)
        size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        print(f"{folder}: {size / 1e6:.1f} MB, integrity checked")


if __name__ == "__main__":
    main()
