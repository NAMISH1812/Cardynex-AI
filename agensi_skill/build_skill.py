#!/usr/bin/env python3
"""Automated build script for the Cardynex Agensi Skill distribution (ZIP DEFLATE-9).

Stages a clean, self-contained `agensi_skill/runtime/` bundle containing only:
- Active runtime `cardynex_core` modules (excluding auth, training, calibration, tests, legacy UI)
- The 3 active production models (losslessly Joblib zlib-6 compressed in the staged bundle;
  original `models/*.pkl` files in the repository are NEVER modified)
- `dataset/processed.combined.data` (for SHAP background initialization)

Then packages `agensi_skill/dist/cardynex-agensi-skill.zip` using ZIP DEFLATE-9
and writes `agensi_skill/dist/manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set

import joblib

SKILL_DIR = Path(__file__).resolve().parent
REPO_ROOT = SKILL_DIR.parent
RUNTIME_DIR = SKILL_DIR / "runtime"
DIST_DIR = SKILL_DIR / "dist"
ZIP_PATH = DIST_DIR / "cardynex-agensi-skill.zip"
MANIFEST_PATH = DIST_DIR / "manifest.json"

# Active production models only (excludes legacy random_forest.pkl)
ACTIVE_MODELS: List[str] = [
    "wearable_logistic_regression.pkl",
    "clinical_soft_voting_ensemble.pkl",
    "decision_random_forest.pkl",
]

# Modules strictly excluded from the runtime skill bundle (auth, training, calibration benchmarks)
EXCLUDED_CORE_RELPATHS: Set[str] = {
    "storage/auth.py",
    "ml/training.py",
    "ml/calibration.py",
}

FORBIDDEN_SUBSTRINGS = (
    ".venv",
    ".git",
    "__pycache__",
    "auth.py",
    "training.py",
    "calibration.py",
    "random_forest.pkl",  # legacy model (decision_random_forest.pkl is explicitly checked by filename)
    ".env",
    "users.db",
    "tests/",
    "app/",
    "src/",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_runtime_bundle(joblib_compress: int = 6) -> List[Path]:
    """Build a fresh, clean `agensi_skill/runtime/` directory."""
    if RUNTIME_DIR.exists():
        shutil.rmtree(RUNTIME_DIR)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

    staged_files: List[Path] = []

    # 1. Copy runtime subset of cardynex_core/
    src_core = REPO_ROOT / "cardynex_core"
    dst_core = RUNTIME_DIR / "cardynex_core"
    for src_file in sorted(src_core.rglob("*.py")):
        if "__pycache__" in src_file.parts:
            continue
        rel = src_file.relative_to(src_core).as_posix()
        if rel in EXCLUDED_CORE_RELPATHS:
            continue
        dst_file = dst_core / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        staged_files.append(dst_file)

    # 2. Stage the 3 active models (losslessly compressed via Joblib zlib-6; originals untouched)
    src_models = REPO_ROOT / "models"
    dst_models = RUNTIME_DIR / "models"
    dst_models.mkdir(parents=True, exist_ok=True)
    for model_name in ACTIVE_MODELS:
        src_m = src_models / model_name
        if not src_m.exists():
            raise FileNotFoundError(f"Required active model missing: {src_m}")
        dst_m = dst_models / model_name
        model_obj = joblib.load(src_m)
        joblib.dump(model_obj, dst_m, compress=joblib_compress)
        staged_files.append(dst_m)

    # 3. Stage unified combined dataset (needed for SHAP background)
    src_ds = REPO_ROOT / "dataset" / "processed.combined.data"
    if not src_ds.exists():
        raise FileNotFoundError(f"Required combined dataset missing: {src_ds}")
    dst_ds = RUNTIME_DIR / "dataset" / "processed.combined.data"
    dst_ds.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_ds, dst_ds)
    staged_files.append(dst_ds)

    return staged_files


def build_zip_distribution() -> Dict[str, object]:
    """Stage runtime bundle and build ZIP DEFLATE-9 skill archive."""
    stage_runtime_bundle(joblib_compress=6)

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    include_files: List[Path] = [
        SKILL_DIR / "SKILL.md",
        SKILL_DIR / "requirements.txt",
        SKILL_DIR / "scripts" / "cardynex_cli.py",
    ]
    include_files.extend(sorted((SKILL_DIR / "samples").glob("*.json")))
    include_files.extend(
        sorted(f for f in RUNTIME_DIR.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    )

    # Safety audit: verify no forbidden dev/auth/training/legacy files are included
    for f in include_files:
        rel = f.relative_to(SKILL_DIR).as_posix()
        if f.name == "random_forest.pkl":
            raise RuntimeError(f"Legacy model must not be bundled: {rel}")
        for forbidden in (".venv", ".git", "__pycache__", "auth.py", "training.py", "calibration.py", ".env", "users.db"):
            if forbidden in rel:
                raise RuntimeError(f"Forbidden file detected in skill bundle: {rel}")

    raw_bytes = sum(f.stat().st_size for f in include_files)

    with zipfile.ZipFile(
        ZIP_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as zf:
        for f in include_files:
            arcname = f.relative_to(SKILL_DIR).as_posix()
            zf.write(f, arcname=arcname)

    zip_bytes = ZIP_PATH.stat().st_size
    manifest: Dict[str, object] = {
        "skill_name": "cardynex-cardiovascular-ai",
        "version": "0.1.0",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "compression": "ZIP_DEFLATED (level=9) + Joblib zlib-6 staged models",
        "archive_path": str(ZIP_PATH.relative_to(REPO_ROOT).as_posix()),
        "archive_size_bytes": zip_bytes,
        "archive_size_kb": round(zip_bytes / 1024.0, 2),
        "staged_raw_bytes": raw_bytes,
        "staged_raw_kb": round(raw_bytes / 1024.0, 2),
        "file_count": len(include_files),
        "sha256": _sha256(ZIP_PATH),
        "files": [f.relative_to(SKILL_DIR).as_posix() for f in include_files],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_zip_distribution()
    print(json.dumps(info, indent=2))
