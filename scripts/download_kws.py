"""Download and extract Google Speech Commands v0.02 into ``$ASCIM_DATA``.

Usage (long job; run it in the background, see README):
    python scripts/download_kws.py

Downloads the main archive (2.4 GB) and the separate test-set archive
(113 MB), extracts them to the directories named in ``configs/kws.yaml`` and
writes ``kws_download_manifest.json`` (URL, size, SHA-256 of each archive).
Archives and extractions that are already complete are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
import urllib.request
from pathlib import Path

from ascim.data.kws_config import load_kws_config

_BLOCK = 1 << 20
DONE_MARKER = ".extracted"


def download(url: str, target: Path) -> None:
    """Download ``url`` to ``target`` (via a ``.part`` file), printing progress."""
    part = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url) as response, part.open("wb") as out:  # noqa: S310
        total = int(response.headers.get("Content-Length", 0))
        done, last = 0, time.time()
        while block := response.read(_BLOCK):
            out.write(block)
            done += len(block)
            if time.time() - last > 30:
                last = time.time()
                print(f"  {target.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
    if total and done != total:
        raise OSError(f"{url}: got {done} bytes, expected {total}")
    part.rename(target)


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(_BLOCK):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None,
                        help="data root (default: $ASCIM_DATA)")
    args = parser.parse_args()
    cfg = load_kws_config()
    if args.root is None:
        from ascim.data.kws_config import data_root
        root = data_root(cfg)
    else:
        root = args.root
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    manifest = {}
    ds = cfg.dataset
    for url, directory in ((ds.train_url, ds.train_dir), (ds.test_url, ds.test_dir)):
        archive = downloads / url.rsplit("/", 1)[-1]
        if not archive.is_file():
            print(f"downloading {url}", flush=True)
            download(url, archive)
        digest = sha256(archive)
        print(f"{archive.name}: {archive.stat().st_size} bytes, sha256 {digest}", flush=True)
        target = root / directory
        if not (target / DONE_MARKER).is_file():
            print(f"extracting to {target}", flush=True)
            target.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive) as tar:
                tar.extractall(target, filter="data")
            (target / DONE_MARKER).write_text(digest + "\n")
        n_wav = sum(1 for _ in target.glob("*/*.wav"))
        print(f"{target}: {n_wav} wav files", flush=True)
        manifest[directory] = {"url": url, "bytes": archive.stat().st_size,
                               "sha256": digest, "wav_files": n_wav}
    (root / "kws_download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
