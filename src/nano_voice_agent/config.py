"""Typed runtime configuration, environment helpers, and safe atomic .env persistence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Literal

HarnessMode = Literal["agentic", "cascade"]
HARNESS_MODES: tuple[str, ...] = ("agentic", "cascade")
MODEL_BACKENDS: tuple[str, ...] = ("auto", "openvino", "cuda", "npu")
MODEL_BACKEND_DEFAULT = "auto"

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent.parent if (PACKAGE_ROOT.parent.parent / "pyproject.toml").is_file() else Path.cwd()
ROOT = REPO_ROOT
DEMO_CATALOG_PATH = REPO_ROOT / "configs" / "demo_house_catalog.json"
DEFAULT_HF_REPO = "romand001/nano-voice-agent-models"
DEFAULT_MODEL_CACHE_DIR = Path.home() / ".cache" / "nano-voice-agent" / "models"

TTS_HOST_DEFAULT = "127.0.0.1"
TTS_PORT_DEFAULT = 8002
STT_HOST_DEFAULT = "127.0.0.1"
STT_PORT_DEFAULT = 5005
PCM_PORT_DEFAULT = 5005
HASS_HOST_DEFAULT = ""
DEFAULT_WAKE_WORDS: tuple[str, ...] = ("assistant", "computer")
ENV_PATH = REPO_ROOT / ".env"

_AGENTIC_STAGE_ENVS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("trigger", ("AGENTIC_TRIGGER_MODEL_DIR", "TRIGGER_MODEL_DIR")),
    ("stepper", ("AGENTIC_PLANNER_MODEL_DIR", "AGENTIC_STEPPER_MODEL_DIR")),
    ("set_state", ("AGENTIC_PARAM_MODEL_DIR", "AGENTIC_SET_STATE_MODEL_DIR")),
    ("speak_state", ("AGENTIC_READOUT_MODEL_DIR", "AGENTIC_SPEAK_STATE_MODEL_DIR")),
)
_CASCADE_STAGE_ENVS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("trigger", ("AGENTIC_TRIGGER_MODEL_DIR", "TRIGGER_MODEL_DIR")),
    ("entity", ("CASCADE_ENTITY_MODEL_DIR", "ENTITY_MODEL_DIR")),
    ("action", ("CASCADE_ACTION_MODEL_DIR", "ACTION_MODEL_DIR")),
    ("speak_state", ("AGENTIC_READOUT_MODEL_DIR", "AGENTIC_SPEAK_STATE_MODEL_DIR")),
)
_AGENTIC_DIR_KEYS: tuple[str, ...] = tuple(env_keys[0] for _, env_keys in _AGENTIC_STAGE_ENVS)

SECRET_ENV_KEYS: tuple[str, ...] = ("HASS_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY")
_ENV_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_ENV_LOCK = threading.Lock()

# Default Cascade training & inference hyperparameters.
CASCADE_ENTITY_BASE = "jhu-clsp/ettin-encoder-32m"
CASCADE_ACTION_BASE = "jhu-clsp/ettin-encoder-32m"
CASCADE_ENTITY_DIM = 256
CASCADE_ENTITY_MAX_TOKENS = 256
CASCADE_RERANKER_MAX_TOKENS = 384
CASCADE_RERANKER_TOP_K = 6
CASCADE_MAX_SELECTED_ENTITIES = 4
CASCADE_ENTITY_THRESHOLD = 0.50
CASCADE_NONE_THRESHOLD = 0.50
CASCADE_STATUS_QUERY_THRESHOLD = 0.50

# Shared training, dataset, and export defaults.
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = DATA_DIR / "runs"
CATALOG_PATH = DEMO_CATALOG_PATH
VERIFIED_LABELLED_PATH = DATA_DIR / "datasets" / "labelled_verified.jsonl"
CASCADE_EXPORT_DIR = DATA_DIR / "exported" / "cascade"
INFER_THREADS = 4
SEED = 42
VALIDATION_FRACTION = 0.1
TEST_FRACTION = 0.1
MAX_GRAD_NORM = 1.0
WARMUP_FRACTION = 0.1
WANDB_PROJECT = "nano-voice-agent"
TEACHERS: frozenset[str] = frozenset({"synthetic", "oracle", "simulator", "local"})


class ConfigError(RuntimeError):
    """Raised when required configuration values are missing or malformed."""


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration validated once at startup."""

    harness_mode: HarnessMode = "agentic"
    llm_provider: str = "demo"
    hass_host: str = ""
    hass_token: str = ""
    port: int = PCM_PORT_DEFAULT
    tts_host: str = TTS_HOST_DEFAULT
    tts_port: int = TTS_PORT_DEFAULT
    model_backend: str = MODEL_BACKEND_DEFAULT
    wake_words: tuple[str, ...] = DEFAULT_WAKE_WORDS
    agentic_dirs: dict[str, str] = field(default_factory=dict)
    cascade_dirs: dict[str, str] = field(default_factory=dict)
    provider_keys: dict[str, str] = field(default_factory=dict)
    provider_extra: dict[str, str] = field(default_factory=dict)
    tts_speaker_url: str = ""
    hf_repo: str = DEFAULT_HF_REPO


def _blank(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def wake_words_from_env() -> tuple[str, ...]:
    """Read configured wake words from `WAKE_WORDS` (comma-separated), falling back to generic defaults."""
    raw = _blank(os.getenv("WAKE_WORDS"))
    if not raw:
        return DEFAULT_WAKE_WORDS
    parsed = tuple(w.strip().lower() for w in raw.split(",") if w.strip())
    return parsed or DEFAULT_WAKE_WORDS


def allowed_ips_from_env() -> list[str]:
    """Parse optional comma-separated `ALLOWED_IPS` entries from the environment."""
    raw = _blank(os.getenv("ALLOWED_IPS"))
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _port(value: Any, default: int, name: str) -> int:
    if value is None or value == "":
        return default
    try:
        port = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from exc
    if not 1 <= port <= 65535:
        raise ConfigError(f"{name} out of range: {port}")
    return port


def _unquote_env(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    return text


def read_env_file(path: Path = ENV_PATH) -> dict[str, str]:
    """Read key-value pairs from a dotenv file, ignoring comments and blank lines."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENV_LINE.match(stripped)
        if not match:
            continue
        values[match.group(1)] = _unquote_env(match.group(2))
    return values


def atomic_write(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to `path` via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_env_file(updates: Mapping[str, str], path: Path = ENV_PATH) -> None:
    """Update or append environment keys atomically while preserving existing comments."""
    with _ENV_LOCK:
        existing_lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        remaining = {str(k): str(v) for k, v in updates.items()}
        out_lines: list[str] = []
        for line in existing_lines:
            match = _ENV_LINE.match(line.strip())
            if match and match.group(1) in remaining:
                key = match.group(1)
                out_lines.append(f"{key}={remaining.pop(key)}")
            else:
                out_lines.append(line)
        for key, val in remaining.items():
            out_lines.append(f"{key}={val}")
        atomic_write(path, "\n".join(out_lines) + "\n")


def load_config(*, require_ha: bool = False) -> AppConfig:
    """Load and validate an `AppConfig` from environment variables (and `.env` if present)."""
    file_env = read_env_file()

    def get(key: str, default: str = "") -> str:
        return (os.getenv(key) if os.getenv(key) is not None else file_env.get(key, default)).strip()

    # Validate harness mode and inference backend.
    raw_mode = (get("HARNESS_MODE", "agentic") or "agentic").lower()
    if raw_mode not in HARNESS_MODES:
        raise ConfigError(f"HARNESS_MODE must be one of {HARNESS_MODES}, got {raw_mode!r}")
    harness_mode: HarnessMode = raw_mode  # type: ignore[assignment]

    raw_backend = (get("MODEL_BACKEND", MODEL_BACKEND_DEFAULT) or MODEL_BACKEND_DEFAULT).lower()
    if raw_backend == "cpu":
        raw_backend = "openvino"
    if raw_backend not in MODEL_BACKENDS:
        raise ConfigError(f"MODEL_BACKEND must be one of {MODEL_BACKENDS}, got {raw_backend!r}")

    # Validate optional Home Assistant credentials only when live HA mode is required.
    hass_host = get("HASS_HOST", HASS_HOST_DEFAULT).rstrip("/")
    hass_token = get("HASS_TOKEN", "")
    if require_ha and (not hass_host or not hass_token):
        raise ConfigError("Live Home Assistant mode requires HASS_HOST and HASS_TOKEN.")

    # Resolve explicit local model directory overrides (prefer Scheme 1 env vars, fall back to legacy).
    agentic_dirs: dict[str, str] = {}
    for stage, env_keys in _AGENTIC_STAGE_ENVS:
        val = next((v for key in env_keys if (v := get(key))), "")
        if val:
            agentic_dirs[stage] = val

    cascade_dirs: dict[str, str] = {}
    for stage, env_keys in _CASCADE_STAGE_ENVS:
        val = next((v for key in env_keys if (v := get(key))), "")
        if val:
            cascade_dirs[stage] = val

    # Collect optional LLM credentials and extras.
    llm_provider = (get("LLM_PROVIDER", "demo") or "demo").lower()
    provider_keys: dict[str, str] = {}
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        val = get(key)
        if val:
            provider_keys[key] = val
    provider_extra: dict[str, str] = {}
    for key in ("OPENAI_BASE_URL", "OPENAI_MODEL", "GEMINI_MODEL"):
        val = get(key)
        if val:
            provider_extra[key] = val

    return AppConfig(
        harness_mode=harness_mode,
        llm_provider=llm_provider,
        hass_host=hass_host,
        hass_token=hass_token,
        port=_port(get("PORT"), PCM_PORT_DEFAULT, "PORT"),
        tts_host=get("TTS_HOST", TTS_HOST_DEFAULT) or TTS_HOST_DEFAULT,
        tts_port=_port(get("TTS_PORT"), TTS_PORT_DEFAULT, "TTS_PORT"),
        model_backend=raw_backend,
        wake_words=wake_words_from_env(),
        agentic_dirs=agentic_dirs,
        cascade_dirs=cascade_dirs,
        provider_keys=provider_keys,
        provider_extra=provider_extra,
        tts_speaker_url=get("TTS_SPEAKER_URL", ""),
        hf_repo=get("NVA_HF_REPO", DEFAULT_HF_REPO) or DEFAULT_HF_REPO,
    )
