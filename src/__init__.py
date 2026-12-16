"""Multimodal Nighttime Person Detection and Localization (NCKH).

Redirects all default cache and temporary directories (PyTorch Hub, CUDA JIT cache,
TorchInductor, Matplotlib, HuggingFace, pip/uv, OS TMP/TEMP) into `<repo_root>/.cache/`
on drive D: so zero training artifacts or temporary files touch drive C:.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CACHE_ROOT = _REPO_ROOT / ".cache"

for _sub in ("torch", "cuda", "inductor", "matplotlib", "huggingface", "uv", "pip", "tmp"):
    (_CACHE_ROOT / _sub).mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TORCH_HOME", str(_CACHE_ROOT / "torch"))
os.environ.setdefault("CUDA_CACHE_PATH", str(_CACHE_ROOT / "cuda"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE_ROOT / "inductor"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("HF_HOME", str(_CACHE_ROOT / "huggingface"))
os.environ.setdefault("UV_CACHE_DIR", str(_CACHE_ROOT / "uv"))
os.environ.setdefault("PIP_CACHE_DIR", str(_CACHE_ROOT / "pip"))
os.environ["TMP"] = str(_CACHE_ROOT / "tmp")
os.environ["TEMP"] = str(_CACHE_ROOT / "tmp")
