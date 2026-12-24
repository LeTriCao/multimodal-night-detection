"""Resumable multi-connection downloader, MD5 verifier, and extractor for STARSS23 Development Set.

Downloads ONLY the 3 required archives from Zenodo (Record 7880637):
    - metadata_dev.zip (~1.1 MB)
    - foa_dev.zip      (~3.17 GB)
    - video_dev.zip    (~3.82 GB)
(Intentionally skips `mic_dev.zip` per PLAN.md Section 1.2.)

Features:
    - Parallel multi-stream HTTP Range downloading (`--workers 6`, accelerates throttled Zenodo)
    - Automatic per-chunk resume on dropped connections / restarts
    - Strict MD5 checksum verification against Zenodo API metadata
    - Clean extraction into `data/starss23/` and optional real `SyncDataset` verification
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError

from tqdm import tqdm

from src.utils.power import prevent_system_sleep

ZENODO_RECORD_ID = "7880637"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
REQUIRED_FILES = ("metadata_dev.zip", "foa_dev.zip", "video_dev.zip")
CHUNK_SIZE = 1024 * 1024  # 1 MiB
PARALLEL_MIN_BYTES = 32 * 1024 * 1024  # Use multi-worker Range for files >= 32 MiB


def fetch_zenodo_file_manifest(record_id: str = ZENODO_RECORD_ID) -> Dict[str, dict]:
    """Query Zenodo REST API to get exact download URLs, sizes, and MD5 checksums."""
    api_url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "NCKH-STARSS23-Downloader/2.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    manifest: Dict[str, dict] = {}
    for entry in payload.get("files", []):
        key = str(entry.get("key", ""))
        url = entry.get("links", {}).get("self") or (
            f"https://zenodo.org/records/{record_id}/files/{key}?download=1"
        )
        checksum = str(entry.get("checksum", ""))
        md5_hex = checksum.split(":", 1)[1] if checksum.startswith("md5:") else ""
        manifest[key] = {
            "url": url,
            "size": int(entry.get("size", 0)),
            "md5": md5_hex,
        }
    return manifest


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_byte_range(
    url: str,
    part_path: Path,
    start_byte: int,
    end_byte: int,
    pbar: Optional[tqdm] = None,
    max_retries: int = 25,
) -> Path:
    """Download inclusive byte range `[start_byte, end_byte]` into `part_path` with auto-resume."""
    expected_len = end_byte - start_byte + 1
    attempt = 0

    while True:
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing > expected_len:
            part_path.unlink()
            existing = 0
        if existing == expected_len:
            return part_path

        req_start = start_byte + existing
        headers = {
            "User-Agent": "NCKH-STARSS23-Downloader/2.0",
            "Range": f"bytes={req_start}-{end_byte}",
        }
        req = urllib.request.Request(url, headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=60)
        except (HTTPError, URLError, OSError):
            attempt += 1
            if attempt > max_retries:
                raise
            time.sleep(min(15.0, 2.0 * attempt))
            continue

        if resp.status != 206 and existing > 0:
            # Server ignored Range header; restart this slice cleanly
            existing = 0
            mode = "wb"
        else:
            mode = "ab" if existing > 0 else "wb"

        try:
            with resp, part_path.open(mode) as out_f:
                remaining = expected_len - existing
                while remaining > 0:
                    data = resp.read(min(CHUNK_SIZE, remaining))
                    if not data:
                        break
                    out_f.write(data)
                    n_read = len(data)
                    remaining -= n_read
                    if pbar is not None:
                        pbar.update(n_read)
        except (URLError, OSError):
            pass

        cur_len = part_path.stat().st_size if part_path.exists() else 0
        if cur_len >= expected_len:
            return part_path

        attempt += 1
        if attempt > max_retries:
            raise IOError(
                f"Incomplete range [{start_byte}-{end_byte}] for {part_path.name}: "
                f"got {cur_len}/{expected_len} bytes after {max_retries} retries."
            )
        time.sleep(min(15.0, 2.0 * attempt))


def _download_parallel_ranges(
    url: str,
    dest_path: Path,
    expected_size: int,
    workers: int,
) -> Path:
    """Download a large file concurrently using `workers` resumable HTTP Range slices."""
    chunk_dir = dest_path.parent / f".{dest_path.name}.chunks_{workers}"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Compute exact inclusive [start, end] ranges
    base_slice = expected_size // workers
    ranges: List[Tuple[int, int, Path]] = []
    initial_done = 0
    for i in range(workers):
        s = i * base_slice
        e = (expected_size - 1) if (i == workers - 1) else ((i + 1) * base_slice - 1)
        p = chunk_dir / f"part_{i:02d}.bin"
        if p.exists():
            initial_done += min(p.stat().st_size, e - s + 1)
        ranges.append((s, e, p))

    with tqdm(
        total=expected_size,
        initial=initial_done,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=f"{dest_path.name} ({workers}x)",
    ) as pbar:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_download_byte_range, url, part_p, s, e, pbar)
                for (s, e, part_p) in ranges
            ]
            for fut in as_completed(futures):
                fut.result()

    # Stitch slices in order into `.part`
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    print(f"[STITCH] Assembling {workers} parts -> {dest_path.name} ...")
    with part_path.open("wb") as out_f:
        for _, _, part_p in ranges:
            with part_p.open("rb") as in_f:
                while True:
                    buf = in_f.read(4 * CHUNK_SIZE)
                    if not buf:
                        break
                    out_f.write(buf)

    for _, _, part_p in ranges:
        part_p.unlink(missing_ok=True)
    chunk_dir.rmdir()
    return part_path


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_size: int = 0,
    expected_md5: str = "",
    verify_md5: bool = True,
    workers: int = 1,
    max_retries: int = 25,
) -> Path:
    """Download a file with automatic HTTP Range resume (single or parallel) & MD5 verification."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    if dest_path.exists():
        if expected_size > 0 and dest_path.stat().st_size == expected_size:
            if not (verify_md5 and expected_md5) or compute_md5(dest_path) == expected_md5:
                print(f"[SKIP] Already downloaded & verified: {dest_path.name}")
                return dest_path
            print(f"[WARN] Checksum mismatch for {dest_path.name}; re-downloading...")
            dest_path.unlink()
        elif expected_size == 0:
            print(f"[SKIP] Already exists: {dest_path.name}")
            return dest_path

    if workers > 1 and expected_size >= PARALLEL_MIN_BYTES:
        part_path = _download_parallel_ranges(
            url=url,
            dest_path=dest_path,
            expected_size=expected_size,
            workers=workers,
        )
    else:
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        if expected_size > 0:
            with tqdm(
                total=expected_size,
                initial=min(existing_bytes, expected_size),
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest_path.name,
            ) as pbar:
                _download_byte_range(
                    url=url,
                    part_path=part_path,
                    start_byte=0,
                    end_byte=expected_size - 1,
                    pbar=pbar,
                    max_retries=max_retries,
                )
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "NCKH-STARSS23-Downloader/2.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, part_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out_f.write(chunk)

    if verify_md5 and expected_md5:
        print(f"[VERIFY] Computing MD5 for {dest_path.name}...")
        actual_md5 = compute_md5(part_path)
        if actual_md5 != expected_md5:
            raise ValueError(
                f"MD5 mismatch for {dest_path.name}: expected {expected_md5}, got {actual_md5}."
            )
        print(f"[OK] MD5 verified: {actual_md5}")

    part_path.replace(dest_path)
    return dest_path


def extract_zip_archive(zip_path: Path, dest_dir: Path, expected_subdir: str) -> None:
    """Safely extract zip archive into `dest_dir` if `expected_subdir` is not already populated."""
    target_sub = dest_dir / expected_subdir
    if target_sub.exists() and any(target_sub.rglob("*.*")):
        print(f"[SKIP] Already extracted: {target_sub}")
        return

    print(f"[EXTRACT] Extracting {zip_path.name} -> {dest_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for member in tqdm(members, desc=f"Unzip {zip_path.name}", unit="file"):
            zf.extract(member, path=dest_dir)
    print(f"[OK] Extracted {len(members)} entries from {zip_path.name}")


def verify_real_dataset(config_path: Path) -> None:
    """Instantiate real `SyncDataset` (train & val) and validate tensor shapes on 1 real clip."""
    from src.data.sync_loader import SyncDataset, load_config

    cfg = load_config(config_path)
    train_ds = SyncDataset(cfg, split="train", degradation_mode="clean", dummy_mode=False)
    val_ds = SyncDataset(cfg, split="val", degradation_mode="clean", dummy_mode=False)
    print(f"[VERIFY] Real STARSS23 clips indexed: train={len(train_ds)}, val={len(val_ds)}")

    sample = val_ds[0]
    assert sample["video"].shape == (20, 3, 224, 224), f"Unexpected video shape: {sample['video'].shape}"
    assert sample["audio"].shape == (7, 100, 64), f"Unexpected audio shape: {sample['audio'].shape}"
    assert sample["target"].shape == (20, 3), f"Unexpected target shape: {sample['target'].shape}"
    assert sample["pixel_uv"].shape == (20, 2), f"Unexpected pixel_uv shape: {sample['pixel_uv'].shape}"
    print(
        f"[OK] Verified real sample clip_id={sample['meta']['clip_id']} "
        f"start={sample['meta']['start_sec']}s — all shapes match PLAN.md Section 2!"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare STARSS23 Development Set.")
    parser.add_argument("--root-dir", type=str, default="data/starss23", help="Target STARSS23 root folder.")
    parser.add_argument(
        "--files",
        nargs="+",
        default=list(REQUIRED_FILES),
        choices=list(REQUIRED_FILES),
        help="Subset of archives to download (default: all 3 required dev archives).",
    )
    parser.add_argument("--workers", type=int, default=6, help="Parallel HTTP Range connections for large files.")
    parser.add_argument("--no-extract", action="store_true", help="Download archives without extracting.")
    parser.add_argument("--delete-zips", action="store_true", help="Remove .zip files after successful extraction.")
    parser.add_argument("--skip-md5", action="store_true", help="Skip MD5 checksum verification.")
    parser.add_argument("--verify-loader", action="store_true", help="Verify real SyncDataset after extraction.")
    parser.add_argument("--config", type=str, default="configs/dataset.yaml", help="Dataset config for verification.")
    parser.add_argument("--dry-run", action="store_true", help="Print Zenodo URLs and file sizes without downloading.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root_dir = Path(args.root_dir)
    zips_dir = root_dir / "_zips"

    try:
        manifest = fetch_zenodo_file_manifest(ZENODO_RECORD_ID)
    except (URLError, HTTPError, OSError) as exc:
        print(f"[ERROR] Failed to query Zenodo API ({ZENODO_API_URL}): {exc}", file=sys.stderr)
        return 1

    print(f"STARSS23 Zenodo Record {ZENODO_RECORD_ID} manifest:")
    total_bytes = 0
    for fname in args.files:
        info = manifest.get(fname)
        if not info:
            print(f"[ERROR] File '{fname}' not found in Zenodo record {ZENODO_RECORD_ID}.", file=sys.stderr)
            return 1
        total_bytes += info["size"]
        print(f"  - {fname:18s} | {info['size'] / (1024**3):6.2f} GB | md5={info['md5']} | {info['url']}")
    print(f"Total download size: {total_bytes / (1024**3):.2f} GB (workers={args.workers})")

    if args.dry_run:
        return 0

    subdir_map = {
        "metadata_dev.zip": "metadata_dev",
        "foa_dev.zip": "foa_dev",
        "video_dev.zip": "video_dev",
    }

    with prevent_system_sleep():
        for fname in args.files:
            info = manifest[fname]
            zip_path = zips_dir / fname
            download_file_resumable(
                url=info["url"],
                dest_path=zip_path,
                expected_size=info["size"],
                expected_md5=info["md5"],
                verify_md5=not args.skip_md5,
                workers=max(1, int(args.workers)),
            )
            if not args.no_extract:
                extract_zip_archive(zip_path, dest_dir=root_dir, expected_subdir=subdir_map[fname])
                if args.delete_zips and zip_path.exists():
                    zip_path.unlink()
                    print(f"[CLEAN] Deleted archive: {zip_path.name}")

        if args.verify_loader:
            verify_real_dataset(Path(args.config))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
