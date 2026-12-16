"""Resumable multi-connection PyTorch CUDA wheel installer for Windows/Linux.

Avoids losing gigabytes of progress when `pip`/`uv` single-stream downloads drop on
slow connections by downloading official PyTorch CUDA `.whl` files with parallel
HTTP Range chunks + automatic resume + SHA256 verification, then installing locally.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from scripts.download_starss23 import CHUNK_SIZE, download_file_resumable


class _WheelLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: List[Tuple[str, str]] = []
        self._cur_href: Optional[str] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self._cur_href = v

    def handle_data(self, data: str) -> None:
        if self._cur_href is not None:
            self.links.append((self._cur_href, data.strip()))
            self._cur_href = None


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(CHUNK_SIZE)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _parse_version_tuple(filename: str) -> Tuple[int, ...]:
    # Example: torch-2.6.0+cu126-cp312-cp312-win_amd64.whl
    parts = filename.split("-")
    ver_str = parts[1].split("+")[0] if len(parts) > 1 else "0"
    nums = []
    for tok in ver_str.split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    return tuple(nums)


def resolve_latest_wheel(
    pkg: str,
    cuda_tag: str = "cu126",
    py_tag: Optional[str] = None,
    platform_tag: Optional[str] = None,
) -> Dict[str, object]:
    """Fetch official PyTorch simple index and return URL, filename, size, and sha256."""
    if py_tag is None:
        py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if platform_tag is None:
        platform_tag = "win_amd64" if sys.platform.startswith("win") else "manylinux"

    index_url = f"https://download.pytorch.org/whl/{cuda_tag}/{pkg}/"
    req = urllib.request.Request(index_url, headers={"User-Agent": "NCKH-PyTorch-Installer/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    parser = _WheelLinkParser()
    parser.feed(html)

    candidates: List[Tuple[Tuple[int, ...], str, str, str]] = []
    for href, text in parser.links:
        fname = text or urllib.parse.unquote(href.split("#")[0].rsplit("/", 1)[-1])
        if not fname.endswith(".whl"):
            continue
        if f"+{cuda_tag}" not in fname:
            continue
        if platform_tag not in fname:
            continue
        if not (f"-{py_tag}-" in fname or "-abi3-" in fname):
            continue
        sha256 = ""
        if "#sha256=" in href:
            sha256 = href.split("#sha256=", 1)[1].strip()
        full_url = urllib.parse.urljoin(index_url, href.split("#")[0])
        candidates.append((_parse_version_tuple(fname), fname, full_url, sha256))

    if not candidates:
        raise RuntimeError(
            f"No matching wheel found for {pkg} (+{cuda_tag}, {py_tag}, {platform_tag}) at {index_url}"
        )

    candidates.sort(key=lambda item: item[0])
    _, fname, full_url, sha256 = candidates[-1]

    # HEAD request to get exact Content-Length for parallel HTTP Range slicing
    head_req = urllib.request.Request(full_url, method="HEAD", headers={"User-Agent": "NCKH-PyTorch-Installer/1.0"})
    with urllib.request.urlopen(head_req, timeout=30) as head_resp:
        size = int(head_resp.headers.get("Content-Length", "0") or "0")

    return {
        "package": pkg,
        "filename": fname,
        "url": full_url,
        "size": size,
        "sha256": sha256,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resumable parallel PyTorch CUDA wheel installer.")
    parser.add_argument("--cuda", type=str, default="cu126", help="PyTorch CUDA wheel tag (e.g. cu126, cu128).")
    parser.add_argument("--workers", type=int, default=6, help="Parallel HTTP Range connections.")
    parser.add_argument("--wheel-dir", type=str, default=".uv_cache/wheels_dl", help="Temporary download directory.")
    parser.add_argument("--keep-wheels", action="store_true", help="Do not delete downloaded .whl files after install.")
    parser.add_argument("--dry-run", action="store_true", help="Only print resolved wheel URLs and sizes.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    wheel_dir = Path(args.wheel_dir)

    resolved = [resolve_latest_wheel(pkg, cuda_tag=args.cuda) for pkg in ("torch", "torchvision", "torchaudio")]
    total_gb = sum(int(r["size"]) for r in resolved) / (1024**3)
    print(f"Resolved PyTorch +{args.cuda} wheels (total {total_gb:.2f} GB, workers={args.workers}):")
    for r in resolved:
        print(f"  - {r['filename']} ({int(r['size']) / (1024**2):.1f} MiB)")

    if args.dry_run:
        return 0

    local_wheels: List[Path] = []
    for r in resolved:
        dest = wheel_dir / str(r["filename"])
        download_file_resumable(
            url=str(r["url"]),
            dest_path=dest,
            expected_size=int(r["size"]),
            expected_md5="",
            verify_md5=False,
            workers=max(1, int(args.workers)),
        )
        expected_sha = str(r["sha256"])
        if expected_sha:
            print(f"[VERIFY] Computing SHA256 for {dest.name}...")
            actual_sha = compute_sha256(dest)
            if actual_sha != expected_sha:
                dest.unlink(missing_ok=True)
                raise ValueError(f"SHA256 mismatch for {dest.name}: expected {expected_sha}, got {actual_sha}")
            print(f"[OK] SHA256 verified: {actual_sha[:16]}...")
        local_wheels.append(dest)

    cmd = ["uv", "pip", "install", "--no-cache", "--python", sys.executable, "--reinstall", "--no-deps"] + [
        str(p) for p in local_wheels
    ]
    print(f"[INSTALL] Running: {' '.join(cmd)}")
    subprocess.check_call(cmd)

    if not args.keep_wheels:
        for p in local_wheels:
            p.unlink(missing_ok=True)

    subprocess.check_call(
        [
            sys.executable,
            "-c",
            "import torch; print('Installed:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')",
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
