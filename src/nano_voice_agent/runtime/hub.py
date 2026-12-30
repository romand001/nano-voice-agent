"""Hugging Face Hub ONNX bundle resolver, local cache, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

from nano_voice_agent.config import DEFAULT_HF_REPO, DEFAULT_MODEL_CACHE_DIR, REPO_ROOT

MODEL_SUBDIRS: dict[str, str] = {
    "trigger": "agentic/trigger",
    "planner": "agentic/stepper",
    "stepper": "agentic/stepper",
    "param": "agentic/set_state",
    "set_state": "agentic/set_state",
    "readout": "agentic/speak_state",
    "speak_state": "agentic/speak_state",
    "entity": "cascade/entity",
    "action": "cascade/action",
}

# Local directory lookup order checks preferred Scheme 1 subdirs first, then legacy on-disk subdirs.
_LOCAL_SUBDIR_CANDIDATES: dict[str, tuple[str, ...]] = {
    "trigger": ("agentic/trigger",),
    "planner": ("agentic/planner", "agentic/stepper"),
    "stepper": ("agentic/planner", "agentic/stepper"),
    "param": ("agentic/param", "agentic/set_state"),
    "set_state": ("agentic/param", "agentic/set_state"),
    "readout": ("agentic/readout", "agentic/speak_state"),
    "speak_state": ("agentic/readout", "agentic/speak_state"),
    "entity": ("cascade/entity",),
    "action": ("cascade/action",),
}

MODEL_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "trigger": ("AGENTIC_TRIGGER_MODEL_DIR", "TRIGGER_MODEL_DIR"),
    "planner": ("AGENTIC_PLANNER_MODEL_DIR", "AGENTIC_STEPPER_MODEL_DIR"),
    "stepper": ("AGENTIC_PLANNER_MODEL_DIR", "AGENTIC_STEPPER_MODEL_DIR"),
    "param": ("AGENTIC_PARAM_MODEL_DIR", "AGENTIC_SET_STATE_MODEL_DIR"),
    "set_state": ("AGENTIC_PARAM_MODEL_DIR", "AGENTIC_SET_STATE_MODEL_DIR"),
    "readout": ("AGENTIC_READOUT_MODEL_DIR", "AGENTIC_SPEAK_STATE_MODEL_DIR"),
    "speak_state": ("AGENTIC_READOUT_MODEL_DIR", "AGENTIC_SPEAK_STATE_MODEL_DIR"),
    "entity": ("CASCADE_ENTITY_MODEL_DIR", "ENTITY_MODEL_DIR"),
    "action": ("CASCADE_ACTION_MODEL_DIR", "ACTION_MODEL_DIR"),
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum for `path` in 1 MB streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle_checksums(model_dir: Path) -> bool:
    """Verify `weights_sha256` in `model_card.json` when present."""
    card_path = model_dir / "model_card.json"
    if not card_path.is_file():
        return True
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected = card.get("weights_sha256")
    if not expected:
        return True
    onnx_files = sorted(model_dir.glob("*.onnx"))
    if not onnx_files:
        return False
    data_files = sorted(model_dir.glob("*.onnx.data"))
    target = data_files[0] if data_files else onnx_files[0]
    return sha256_file(target) == expected


def resolve_local_model_dir(model_type: str, override: str | Path | None = None) -> Path | None:
    """Resolve an existing local ONNX bundle directory from override, env vars, local artifacts, or cache."""
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override))
    for env_key in MODEL_ENV_KEYS.get(model_type, ()):
        raw = (os.getenv(env_key) or "").strip()
        if raw:
            candidates.append(Path(raw))

    # Check local workspace exports first (preferred Scheme 1 subdir, then legacy), then user HF cache.
    subdirs = _LOCAL_SUBDIR_CANDIDATES.get(model_type, (MODEL_SUBDIRS.get(model_type, model_type),))
    for subdir in subdirs:
        candidates.extend([
            REPO_ROOT / "data" / "exported" / subdir,
            REPO_ROOT / "models_cache" / subdir,
            DEFAULT_MODEL_CACHE_DIR / subdir,
        ])
    for cand in candidates:
        if cand.is_dir() and (cand / "meta.json").is_file() and any(cand.glob("*.onnx")):
            return cand
    return None


def download_model_bundle(
    model_type: str,
    *,
    repo_id: str | None = None,
    cache_dir: Path | None = None,
    revision: str = "main",
) -> Path:
    """Download one ONNX bundle from Hugging Face Hub into the local cache and return its directory."""
    from huggingface_hub import snapshot_download

    hf_repo = (repo_id or os.getenv("NVA_HF_REPO") or DEFAULT_HF_REPO).strip()
    target_root = cache_dir or DEFAULT_MODEL_CACHE_DIR
    subdir = MODEL_SUBDIRS[model_type]
    local_root = Path(
        snapshot_download(
            repo_id=hf_repo,
            revision=revision,
            allow_patterns=[f"{subdir}/*"],
            local_dir=str(target_root),
        )
    )
    model_dir = local_root / subdir
    if not (model_dir / "meta.json").is_file():
        raise FileNotFoundError(f"Downloaded Hugging Face bundle missing meta.json at {model_dir}")
    if not verify_bundle_checksums(model_dir):
        raise ValueError(f"SHA-256 checksum verification failed for downloaded bundle at {model_dir}")
    return model_dir


def ensure_models(
    model_types: Iterable[str] = ("trigger", "stepper", "set_state", "speak_state"),
    *,
    repo_id: str | None = None,
    auto_download: bool = True,
) -> dict[str, Path]:
    """Resolve all requested model bundle directories, downloading from Hugging Face Hub if missing."""
    resolved: dict[str, Path] = {}
    for model_type in model_types:
        local = resolve_local_model_dir(model_type)
        if local is None:
            if not auto_download:
                raise FileNotFoundError(
                    f"Model bundle {model_type!r} not found locally and auto_download=False."
                )
            local = download_model_bundle(model_type, repo_id=repo_id)
        resolved[model_type] = local
    return resolved
