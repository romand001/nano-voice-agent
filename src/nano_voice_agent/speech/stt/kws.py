"""Always-on CPU keyword spotter (sherpa-onnx Zipformer KWS) for barge-in wake detection.

Runs continuously without Silero VAD gating (~1% of one CPU core, zero GPU VRAM)
alongside Nemotron streaming ASR so loud music or ongoing lyrics cannot block or
poison wake-word detection.
"""

from __future__ import annotations

import math
import os
import shutil
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000
FEATURE_DIM = 80
KWS_MODEL_NAME = 'sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01'
KWS_MODEL_ID = 'kws-zipformer-gigaspeech-3.3M'
KWS_MODEL_URL = (
    f'https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/{KWS_MODEL_NAME}.tar.bz2'
)
KWS_FILE_SETS: dict[str, tuple[str, str, str, str]] = {
    'int8': (
        'encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx',
        'decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx',
        'joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx',
        'tokens.txt',
    ),
    'fp32': (
        'encoder-epoch-12-avg-2-chunk-16-left-64.onnx',
        'decoder-epoch-12-avg-2-chunk-16-left-64.onnx',
        'joiner-epoch-12-avg-2-chunk-16-left-64.onnx',
        'tokens.txt',
    ),
}

DEFAULT_KWS_SCORE = 1.5
DEFAULT_KWS_THRESHOLD = 0.25
DEFAULT_KWS_THREADS = 1


def _kws_enabled() -> bool:
    raw = (os.environ.get('STT_KWS_ENABLED') or '1').strip().lower()
    return raw not in ('0', 'false', 'no', 'off')


def _kws_score(default: float = DEFAULT_KWS_SCORE) -> float:
    raw = (os.environ.get('STT_KWS_SCORE') or '').strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and 0.0 <= value <= 5.0 else default


def _kws_threshold(default: float = DEFAULT_KWS_THRESHOLD) -> float:
    raw = (os.environ.get('STT_KWS_THRESHOLD') or '').strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and 0.05 <= value <= 0.95 else default


def _kws_threads(default: int = DEFAULT_KWS_THREADS) -> int:
    try:
        value = int((os.environ.get('STT_KWS_THREADS') or '').strip())
    except ValueError:
        return default
    return value if value > 0 else default


def _has_files(directory: Path, names: tuple[str, ...]) -> bool:
    return all((directory / name).is_file() and (directory / name).stat().st_size > 0 for name in names)


def _resolve_model_files(directory: Path) -> tuple[str, str, str, str] | None:
    """Return ``(encoder, decoder, joiner, tokens)`` preferring int8 then fp32, or None."""
    for key in ('int8', 'fp32'):
        names = KWS_FILE_SETS[key]
        if _has_files(directory, names):
            return names
    return None


def default_kws_model_dir(model_name: str = KWS_MODEL_NAME) -> Path:
    configured = (os.environ.get('STT_KWS_MODEL_DIR') or '').strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / '.cache' / 'nemotron-stt' / model_name


def ensure_kws_model(
    model_dir: Path | None = None,
    *,
    url: str = KWS_MODEL_URL,
    model_name: str = KWS_MODEL_NAME,
) -> Path:
    """Return a directory containing the KWS ONNX files, downloading atomically if absent."""
    target = model_dir or default_kws_model_dir(model_name)
    if _resolve_model_files(target) is not None:
        return target

    # Stage download and extraction in a sibling temp dir so interrupted starts never corrupt cache.
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{target.name}.', dir=target.parent))
    archive = staging / f'{model_name}.tar.bz2'
    try:
        print(f'Downloading {model_name} into {target}...', flush=True)
        started = time.perf_counter()
        urllib.request.urlretrieve(url, archive)

        with tarfile.open(archive, 'r:bz2') as tar:
            try:
                tar.extractall(staging, filter='data')
            except TypeError:
                tar.extractall(staging)

        extracted = staging / model_name
        source = extracted if _resolve_model_files(extracted) is not None else staging
        if _resolve_model_files(source) is None:
            raise RuntimeError(f'Downloaded KWS archive is missing expected ONNX files in {source}')

        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(source), str(target))
        print(f'Downloaded {model_name} in {time.perf_counter() - started:.1f}s', flush=True)
        return target
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _greedy_bpe_pieces(word: str, vocab: set[str], *, uppercase: bool = False) -> list[str] | None:
    """Split a wake word into verified SentencePiece/BPE pieces present in `vocab`."""
    text = word.strip()
    if not text:
        return None
    target = f'▁{text.upper() if uppercase else text}'
    pieces: list[str] = []
    idx = 0
    while idx < len(target):
        matched = None
        for end in range(len(target), idx, -1):
            cand = target[idx:end]
            if cand in vocab:
                matched = cand
                idx = end
                break
        if matched is None:
            return None
        pieces.append(matched)
    return pieces


def prepare_keywords_file(
    tokens_path: Path,
    score: float,
    threshold: float,
    wake_words: tuple[str, ...] | None = None,
) -> Path:
    """Write a BPE keywords file matching configured wake words verified against ``tokens.txt``."""
    from nano_voice_agent.config import wake_words_from_env

    words = wake_words if wake_words else wake_words_from_env()
    vocab = {
        line.split()[0]
        for line in tokens_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    }
    lines: list[str] = []
    for word in words:
        pieces = _greedy_bpe_pieces(word, vocab, uppercase=True) or _greedy_bpe_pieces(word, vocab, uppercase=False)
        if pieces:
            lines.append(f"{' '.join(pieces)} :{score:g} #{threshold:g} @{word.lower()}")
    if not lines:
        raise RuntimeError(f'Could not tokenize any configured wake word ({words}) in {tokens_path}')

    content = '\n'.join(lines) + '\n'
    target = tokens_path.parent / 'wake_keywords.txt'
    try:
        if not target.is_file() or target.read_text(encoding='utf-8') != content:
            target.write_text(content, encoding='utf-8')
        return target
    except OSError:
        fd, tmp = tempfile.mkstemp(prefix='wake_keywords_', suffix='.txt')
        os.close(fd)
        Path(tmp).write_text(content, encoding='utf-8')
        return Path(tmp)


class KwsWakeSpotter:
    """Continuous streaming sherpa-onnx KeywordSpotter for barge-in wake detection."""

    SAMPLE_RATE = SAMPLE_RATE
    MODEL_ID = KWS_MODEL_ID

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        score: float | None = None,
        threshold: float | None = None,
        num_threads: int | None = None,
    ) -> None:
        if not hasattr(sherpa_onnx, 'KeywordSpotter'):
            raise RuntimeError('sherpa_onnx.KeywordSpotter is unavailable')

        self.score = _kws_score() if score is None else float(score)
        self.threshold = _kws_threshold() if threshold is None else float(threshold)
        self.num_threads = num_threads if (num_threads and num_threads > 0) else _kws_threads()

        started = time.perf_counter()
        path = ensure_kws_model(model_dir)
        files = _resolve_model_files(path)
        if files is None:
            raise RuntimeError(f'Missing KWS ONNX files in {path}')
        encoder, decoder, joiner, tokens = files
        precision = 'int8' if '.int8.' in encoder else 'fp32'
        self.MODEL_ID = f'{KWS_MODEL_ID}-{precision}'

        keywords_file = prepare_keywords_file(path / tokens, self.score, self.threshold)
        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(path / tokens),
            encoder=str(path / encoder),
            decoder=str(path / decoder),
            joiner=str(path / joiner),
            keywords_file=str(keywords_file),
            num_threads=self.num_threads,
            sample_rate=self.SAMPLE_RATE,
            feature_dim=FEATURE_DIM,
            max_active_paths=6,
            keywords_score=self.score,
            keywords_threshold=self.threshold,
            provider='cpu',
        )
        self._lock = threading.Lock()
        self._stream = self._spotter.create_stream()
        print(
            f'Loaded {self.MODEL_ID} (cpu, score={self.score:g}, threshold={self.threshold:g}, '
            f'{self.num_threads} thread) in {time.perf_counter() - started:.2f}s',
            flush=True,
        )

    @classmethod
    def maybe_load(cls) -> KwsWakeSpotter | None:
        """Load the always-on KWS spotter when enabled, returning None cleanly if disabled or unavailable."""
        if not _kws_enabled():
            print('KWS wake spotter disabled via STT_KWS_ENABLED', flush=True)
            return None
        if not hasattr(sherpa_onnx, 'KeywordSpotter'):
            return None
        try:
            return cls()
        except Exception as exc:
            print(f'KWS wake spotter disabled ({exc})', flush=True)
            return None

    def reset(self) -> None:
        """Reset streaming KWS state between voice turns."""
        with self._lock:
            if self._stream is not None:
                self._spotter.reset_stream(self._stream)

    def close(self) -> None:
        """Release the active streaming KWS handle."""
        with self._lock:
            self._stream = None

    def process(self, pcm: bytes) -> str | None:
        """Feed s16le mono PCM and return the matched keyword string immediately on detection."""
        usable = len(pcm) & ~1
        if not usable:
            return None
        samples = np.frombuffer(pcm[:usable], dtype='<i2').astype(np.float32) / 32768.0
        with self._lock:
            if self._stream is None:
                self._stream = self._spotter.create_stream()
            self._stream.accept_waveform(self.SAMPLE_RATE, samples)
            # Poll get_result after every decode step because sherpa-onnx clears triggers on subsequent frames.
            while self._spotter.is_ready(self._stream):
                self._spotter.decode_stream(self._stream)
                result = self._spotter.get_result(self._stream)
                if result:
                    self._spotter.reset_stream(self._stream)
                    return str(result).strip()
        return None
