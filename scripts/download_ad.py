"""Download and extract the ToyCar anomaly-detection data into ``$ASCIM_DATA``.

Usage (long job; run it in the background):
    python scripts/download_ad.py

Downloads the two archives the MLPerf Tiny reference uses (``get_dataset.sh``):
the DCASE 2020 Task 2 development dataset of ToyCar (Zenodo record 3678171) and
the additional training dataset (Zenodo record 3727685), extracts both to the
directory named in ``configs/ad.yaml`` and writes ``ad_download_manifest.json``
(URL, size, MD5 and SHA-256 of each archive, the MD5 check against the Zenodo
values of ``configs/ad_checksums.yaml``, clip counts per machine ID and split).

An archive that is already in ``$ASCIM_DATA/downloads/`` is not downloaded
again, so the archives can also be put there by hand (same file names as in
the URLs) if the server refuses this machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import yaml

from ascim.data.ad_config import data_root, load_ad_config
from ascim.data.ad_splits import clip_counts, scan_files
from ascim.utils.config import CONFIG_DIR

_BLOCK = 1 << 20
DONE_MARKER = ".extracted_{name}"
MANIFEST = "ad_download_manifest.json"
CHECKSUMS = CONFIG_DIR / "ad_checksums.yaml"   # MD5 values listed on the Zenodo pages


def archive_name(url: str) -> str:
    """File name of the archive behind ``url`` (query string dropped)."""
    return Path(urllib.parse.urlparse(url).path).name


def download(url: str, target: Path) -> None:
    """Download ``url`` to ``target`` (via a ``.part`` file), printing progress."""
    part = target.with_suffix(target.suffix + ".part")
    try:
        response = urllib.request.urlopen(url)  # noqa: S310
    except urllib.error.HTTPError as err:
        raise SystemExit(
            f"{url}: HTTP {err.code} {err.reason}. If the server refuses this machine, download "
            f"the archive elsewhere, put it at {target} and run this script again.") from None
    with response, part.open("wb") as out:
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


def digests(path: Path) -> tuple[str, str]:
    """``(MD5, SHA-256)`` of a file. Zenodo publishes the MD5 of each archive."""
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(_BLOCK):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def main() -> None:
    """Download, extract and write the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None, help="data root (default: $ASCIM_DATA)")
    args = parser.parse_args()
    cfg = load_ad_config()
    root = args.root if args.root is not None else data_root(cfg)
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    target = root / cfg.dataset.directory
    target.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {"archives": {}}
    zenodo_md5 = yaml.safe_load(CHECKSUMS.read_text())["zenodo_md5"]
    for name, url in cfg.dataset.archives:
        archive = downloads / archive_name(url)
        if not archive.is_file():
            print(f"downloading {url}", flush=True)
            download(url, archive)
        md5, digest = digests(archive)
        print(f"{archive.name}: {archive.stat().st_size} bytes, md5 {md5}, sha256 {digest}",
              flush=True)
        expected = zenodo_md5.get(archive.name)
        if expected is not None and expected != md5:
            raise SystemExit(f"{archive}: MD5 {md5} differs from the Zenodo value {expected} "
                             f"({CHECKSUMS.name}); delete the archive and download it again")
        marker = target / DONE_MARKER.format(name=name)
        if not marker.is_file() or marker.read_text().strip() != digest:
            print(f"extracting to {target}", flush=True)
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(target)
            marker.write_text(digest + "\n")
        manifest["archives"][name] = {  # type: ignore[index]
            "url": url, "file": archive.name, "bytes": archive.stat().st_size, "md5": md5,
            "md5_zenodo": expected, "md5_verified_against_zenodo": expected == md5,
            "sha256": digest}
    files = scan_files(cfg, root)
    counts = clip_counts(files)
    manifest["clip_counts"] = counts
    manifest["ignored_files"] = len(files.ignored)
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    for split, per_id in counts.items():
        for machine_id, row in per_id.items():
            print(f"{split} id_{machine_id:02d}: {row['normal']} normal, {row['anomaly']} anomaly")
    print("done", flush=True)


if __name__ == "__main__":
    main()
