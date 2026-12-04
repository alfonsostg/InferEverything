"""Copy the browser app into the alfonsosantiago.me repository, pinned to one model revision.

    python3 web/publish_site.py --site ~/NCH/code/alfonsosantiago.me --revision <commit>

Writes <site>/InferEverything/ with the page, its scripts and web/app/vendor/ (run
fetch_vendor.py first). The page's data-models attribute points at the given revision of
the Hugging Face repository, and data-manifest-sha256 holds the hash of the local
web/dist/models/manifest.json, which must match the uploaded one. The parity page stays here.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

WEB = Path(__file__).resolve().parent
APP = WEB / "app"
REPO = "alfstg/infereverything-web"
FILES = ["index.html", "app.js", "core.js", "models.js", "detect-worker.js", "attr-worker.js"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()

    manifest_sha = hashlib.sha256((WEB / "dist" / "models" / "manifest.json").read_bytes()).hexdigest()
    out = args.site.expanduser() / "InferEverything"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in FILES:
        shutil.copy(APP / name, out / name)
    if not (APP / "vendor").exists():
        raise SystemExit("web/app/vendor is missing: run web/fetch_vendor.py first")
    shutil.copytree(APP / "vendor", out / "vendor")

    page = (out / "index.html").read_text()
    old = 'data-models="../dist/models/" data-manifest-sha256=""'
    if page.count(old) != 1:
        raise SystemExit("could not find the data attributes in index.html")
    base = f"https://huggingface.co/{REPO}/resolve/{args.revision}/"
    page = page.replace(old, f'data-models="{base}" data-manifest-sha256="{manifest_sha}"')
    page = page.replace("</title>", '</title>\n<link rel="canonical" href="https://alfonsosantiago.me/InferEverything/">', 1)
    (out / "index.html").write_text(page)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {size / 1e6:.1f} MB, models at {base}")


if __name__ == "__main__":
    main()
