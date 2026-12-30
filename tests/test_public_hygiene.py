"""Automated public-repository privacy and hygiene guardrail.

Fails CI if private LAN IPs, private hostnames, household member names, local workstation paths,
legacy third-party codenames, or hardcoded personal wake words are accidentally committed.
"""

from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parent.parent

_SCAN_EXTS = {".py", ".md", ".html", ".json", ".toml", ".yml", ".yaml", ".txt", ".example"}
_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "data", "models_cache", "runs", "venv", "venv-rocm", ".venv", "build", "dist"}

_FORBIDDEN_PATTERNS: dict[str, re.Pattern[str]] = {
    "private_lan_ip": re.compile(r"\b192\.168\.(?!0\.0\b)\d{1,3}\.\d{1,3}\b"),
    "private_host": re.compile(r"\b(?:compute\.local|infserv|haos|voice-gpu|pve\.local)\b", re.IGNORECASE),
    "personal_household": re.compile(
        r"\b(?:nada|nighstant|circadian_night_mode|living_room_camera|living_room_speakers|tv_chill|dining_living_kitchen_on|bedroom_darie_speaker)\b",
        re.IGNORECASE,
    ),
    "local_machine_path": re.compile(r"(?:/home/darie|C:\\code\\smart-home|c:/code/smart-home|C:\\Users\\Darie)", re.IGNORECASE),
    "legacy_codename": re.compile(
        r"\b(?:jev|celeris|d1-ultra|d1_ultra|mammoth-1|baselabs|typesafe_sdk|TypeSafeClient)\b",
        re.IGNORECASE,
    ),
    "hardcoded_jarvis_wake": re.compile(r"\b(?:jarvis|jervis|jarvus|jardus)\b", re.IGNORECASE),
    "secret_token": re.compile(
        r"(?:AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9\-_]{20,}|ghp_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{20,}\.eyJ|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
    ),
}


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.name == "test_public_hygiene.py":
            continue
        if path.suffix.lower() in _SCAN_EXTS or path.name == "Dockerfile":
            files.append(path)
    return files


def test_zero_private_leaks_or_legacy_codenames() -> None:
    """Verify the entire repository contains zero secrets, private LAN IPs, personal names, or legacy codenames."""
    violations: list[str] = []
    for path in _iter_repo_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in _FORBIDDEN_PATTERNS.items():
                if label == "private_lan_ip" and rel.endswith("net.py"):
                    continue
                for match in rx.finditer(line):
                    violations.append(f"[{label}] {rel}:{lineno} matched {match.group(0)!r}")
    assert not violations, "Public hygiene violations detected:\n" + "\n".join(violations[:25])
