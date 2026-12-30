"""Streaming Nemotron ASR recognizer backed by sherpa-onnx (CPU or CUDA).

Loads the quantized cache-aware FastConformer-RNNT model
(``nemotron-speech-streaming-en-0.6b-{chunk_ms}ms-int8``), downloads and caches
it automatically on first start, and emits monotonic spoken-number-normalized
transcripts with zero prefix flicker.
"""

from __future__ import annotations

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

from nano_voice_agent.speech.stt.itn import normalize_spoken_numbers

VALID_CHUNK_MS = (80, 160, 560, 1120)
DEFAULT_CHUNK_MS = 560
MODEL_RELEASE_DATE = '2026-04-25'
MODEL_NAME = f'sherpa-onnx-nemotron-speech-streaming-en-0.6b-{DEFAULT_CHUNK_MS}ms-int8-{MODEL_RELEASE_DATE}'
MODEL_ID = f'nemotron-speech-streaming-en-0.6b-{DEFAULT_CHUNK_MS}ms-int8'
MODEL_URL = f'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODEL_NAME}.tar.bz2'
MODEL_FILE_SETS: dict[str, tuple[str, str, str, str]] = {
    'int8': ('encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt'),
    'fp16': ('encoder.fp16.onnx', 'decoder.fp16.onnx', 'joiner.fp16.onnx', 'tokens.txt'),
    'fp32': ('encoder.onnx', 'decoder.onnx', 'joiner.onnx', 'tokens.txt'),
}
MODEL_FILES = MODEL_FILE_SETS['int8']

SAMPLE_RATE = 16000
FEATURE_DIM = 128
CHUNK_SEC = DEFAULT_CHUNK_MS / 1000.0


def _model_spec(chunk_ms: int) -> tuple[str, str, str, float]:
    """Return ``(model_name, model_id, download_url, chunk_sec)`` for a supported chunk size."""
    name = f'sherpa-onnx-nemotron-speech-streaming-en-0.6b-{chunk_ms}ms-int8-{MODEL_RELEASE_DATE}'
    model_id = f'nemotron-speech-streaming-en-0.6b-{chunk_ms}ms-int8'
    url = f'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{name}.tar.bz2'
    return name, model_id, url, chunk_ms / 1000.0


def _chunk_ms(default: int = DEFAULT_CHUNK_MS) -> int:
    """Read a supported streaming chunk size (ms) from STT_CHUNK_MS."""
    try:
        value = int((os.environ.get('STT_CHUNK_MS') or '').strip())
    except ValueError:
        return default
    return value if value in VALID_CHUNK_MS else default


def _provider(default: str = 'cpu') -> str:
    """Read the sherpa-onnx execution provider ('cpu' or 'cuda') from STT_PROVIDER."""
    raw = (os.environ.get('STT_PROVIDER') or '').strip().lower()
    return raw if raw in ('cpu', 'cuda') else default


def _decoding_method(default: str = 'greedy_search') -> str:
    """Read the transducer decoding method from STT_DECODING_METHOD."""
    raw = (os.environ.get('STT_DECODING_METHOD') or '').strip().lower()
    return raw if raw in ('greedy_search', 'modified_beam_search') else default


DEFAULT_WAKE_HOTWORD_SCORE = 1.5


def _precision(default: str = '') -> str:
    """Read an optional model precision ('int8', 'fp16', 'fp32') from STT_PRECISION."""
    raw = (os.environ.get('STT_PRECISION') or '').strip().lower()
    return raw if raw in MODEL_FILE_SETS else default


def _wake_hotword_score(default: float = DEFAULT_WAKE_HOTWORD_SCORE) -> float:
    """Read contextual wake-word beam-search bias score from STT_WAKE_HOTWORD_SCORE (0 disables)."""
    raw = (os.environ.get('STT_WAKE_HOTWORD_SCORE') or '').strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if 0.0 <= value <= 5.0 else default


def _resolved_precision(encoder_name: str) -> str:
    """Infer the active model precision label ('fp16', 'fp32', or 'int8') from the encoder filename."""
    if '.fp16.' in encoder_name:
        return 'fp16'
    if '.int8.' in encoder_name:
        return 'int8'
    return 'fp32'


def _prepare_wake_hotwords(tokens_path: Path, score: float) -> Path | None:
    """Write a BPE hotwords file biasing configured wake words for modified_beam_search."""
    from nano_voice_agent.config import wake_words_from_env
    from nano_voice_agent.speech.stt.kws import _greedy_bpe_pieces

    if score <= 0 or not tokens_path.is_file():
        return None
    try:
        vocab = {line.split()[0] for line in tokens_path.read_text(encoding='utf-8').splitlines() if line.strip()}
    except OSError:
        return None
    lines: list[str] = []
    for word in wake_words_from_env():
        for variant in (word.capitalize(), word.lower()):
            pieces = _greedy_bpe_pieces(variant, vocab, uppercase=False)
            if pieces:
                lines.append(f"{' '.join(pieces)} :{score:g}")
    if not lines:
        return None
    content = '\n'.join(lines) + '\n'
    target = tokens_path.parent / 'wake_hotwords.txt'
    try:
        if not target.is_file() or target.read_text(encoding='utf-8') != content:
            target.write_text(content, encoding='utf-8')
        return target
    except OSError:
        fd, tmp = tempfile.mkstemp(prefix='wake_hotwords_', suffix='.txt')
        os.close(fd)
        Path(tmp).write_text(content, encoding='utf-8')
        return Path(tmp)


def _tail_pad(chunk_sec: float = CHUNK_SEC) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * chunk_sec), dtype=np.float32)


def _num_threads(default: int = 2) -> int:
    """Read a positive integer thread count from STT_NUM_THREADS, falling back to default."""
    try:
        value = int(os.environ.get('STT_NUM_THREADS') or '')
    except ValueError:
        return default
    return value if value > 0 else default


def _has_files(directory: Path, names: tuple[str, ...]) -> bool:
    return all((directory / name).is_file() and (directory / name).stat().st_size > 0 for name in names)


def _resolve_model_files(directory: Path, precision: str | None = None) -> tuple[str, str, str, str] | None:
    """Return ``(encoder, decoder, joiner, tokens)`` filenames present in ``directory``, or None."""
    selected = precision if precision in MODEL_FILE_SETS else _precision()
    order: list[str] = []
    if selected:
        order.append(selected)
    for key in ('fp16', 'fp32', 'int8'):
        if key not in order:
            order.append(key)
    for key in order:
        names = MODEL_FILE_SETS[key]
        if _has_files(directory, names):
            return names
    return None


def _has_model_files(directory: Path) -> bool:
    return _resolve_model_files(directory) is not None


def default_model_dir(model_name: str = MODEL_NAME) -> Path:
    configured = (os.environ.get('NEMOTRON_MODEL_DIR') or '').strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / '.cache' / 'nemotron-stt' / model_name


def ensure_model(
    model_dir: Path | None = None,
    *,
    url: str = MODEL_URL,
    model_name: str = MODEL_NAME,
) -> Path:
    """Return a directory containing the quantized Nemotron ONNX files, downloading atomically if absent."""
    target = model_dir or default_model_dir(model_name)
    if _has_model_files(target):
        return target

    # Download and extract into a sibling staging directory so an interrupted run never corrupts cache.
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
        source = extracted if _has_model_files(extracted) else staging
        if not _has_model_files(source):
            raise RuntimeError(f'Downloaded archive is missing expected model files: {MODEL_FILES}')

        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(source), str(target))
        print(f'Downloaded {model_name} in {time.perf_counter() - started:.1f}s', flush=True)
        return target
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _extract_text(result) -> str:
    raw = result if isinstance(result, str) else getattr(result, 'text', '')
    collapsed = ' '.join((raw or '').split())
    return normalize_spoken_numbers(collapsed)


class NemotronTranscript:
    """One utterance's monotonic Nemotron stream. Blocking methods; call via asyncio.to_thread."""

    SAMPLE_RATE = SAMPLE_RATE

    def __init__(
        self,
        recognizer,
        stream,
        lock: threading.Lock,
        tail_pad: np.ndarray | None = None,
        *,
        chunk_bytes: int | None = None,
        log_interim: bool = True,
    ):
        self._recognizer = recognizer
        self._stream = stream
        self._lock = lock
        self._tail_pad = tail_pad if tail_pad is not None else _tail_pad()
        self._chunk_bytes = chunk_bytes if (chunk_bytes and chunk_bytes > 0) else len(self._tail_pad) * 2
        self.log_interim = log_interim
        self._last_text = ''
        self._bytes_since_change = 0
        self._finished = False

    @property
    def bytes_since_change(self) -> int:
        """PCM bytes pushed since the transcript text last changed."""
        return self._bytes_since_change

    @property
    def chunk_bytes(self) -> int:
        """PCM bytes corresponding to one streaming recognizer chunk."""
        return self._chunk_bytes

    def push_if_ready(self, pcm: bytes) -> tuple[str, bool]:
        """Feed one s16le PCM chunk and decode any ready frames, returning ``(text, decoded)``."""
        usable = len(pcm) & ~1
        if usable:
            samples = np.frombuffer(pcm[:usable], dtype='<i2').astype(np.float32) / 32768.0
        else:
            samples = None

        decoded = False
        with self._lock:
            if self._stream is None:
                return self._last_text, False
            if samples is not None:
                self._stream.accept_waveform(self.SAMPLE_RATE, samples)
                while self._recognizer.is_ready(self._stream):
                    self._recognizer.decode_stream(self._stream)
                    decoded = True
            # Skip get_result and ITN regex work unless a chunk decoded or this is an explicit empty poll.
            if decoded or samples is None:
                text = _extract_text(self._recognizer.get_result(self._stream))
            else:
                text = self._last_text

        # Track trailing unchanged audio length and log only when the transcript changes.
        if text != self._last_text:
            if self.log_interim:
                print(f'STT interim: {text}', flush=True)
            self._last_text = text
            self._bytes_since_change = 0
        else:
            self._bytes_since_change += usable
        return text, decoded

    def push(self, pcm: bytes) -> str:
        """Feed one s16le PCM chunk, decode any ready frames, and return the normalized transcript."""
        text, _decoded = self.push_if_ready(pcm)
        return text

    def finish(self) -> str:
        """Flush trailing lookahead frames and return the final transcript."""
        with self._lock:
            if self._stream is None or self._finished:
                return self._last_text
            self._finished = True
            self._stream.accept_waveform(self.SAMPLE_RATE, self._tail_pad)
            self._stream.input_finished()
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
            self._last_text = _extract_text(self._recognizer.get_result(self._stream))
        return self._last_text

    def close(self) -> None:
        with self._lock:
            self._stream = None


class NemotronRecognizer:
    """Process-wide Nemotron streaming recognizer. Serializes ONNX calls behind one lock."""

    MODEL_ID = MODEL_ID
    DEFAULT_NUM_THREADS = 2

    def __init__(self, model_dir: Path | None = None, *, num_threads: int | None = None):
        """Load the quantized model and warm up ONNX Runtime; construct via asyncio.to_thread."""
        self.num_threads = num_threads if (num_threads and num_threads > 0) else _num_threads(self.DEFAULT_NUM_THREADS)
        self.chunk_ms = _chunk_ms()
        self.provider = _provider()
        self.decoding_method = _decoding_method()
        self.precision = _precision()
        self.hotword_score = _wake_hotword_score()

        model_name, _default_model_id, model_url, chunk_sec = _model_spec(self.chunk_ms)
        self.chunk_bytes = int(SAMPLE_RATE * 2 * chunk_sec)

        started = time.perf_counter()
        path = ensure_model(model_dir, url=model_url, model_name=model_name)
        encoder, decoder, joiner, tokens = _resolve_model_files(path, self.precision or None) or MODEL_FILE_SETS.get(
            self.precision, MODEL_FILES
        )
        active_precision = _resolved_precision(encoder)
        self.MODEL_ID = f'nemotron-speech-streaming-en-0.6b-{self.chunk_ms}ms-{active_precision}'
        kwargs = dict(
            tokens=str(path / tokens),
            encoder=str(path / encoder),
            decoder=str(path / decoder),
            joiner=str(path / joiner),
            num_threads=self.num_threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=FEATURE_DIM,
            decoding_method=self.decoding_method,
            provider=self.provider,
        )
        hotwords_path = (
            _prepare_wake_hotwords(path / tokens, self.hotword_score)
            if self.decoding_method == 'modified_beam_search'
            else None
        )
        if hotwords_path is not None:
            kwargs['hotwords_file'] = str(hotwords_path)
            kwargs['hotwords_score'] = self.hotword_score
        try:
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)
        except Exception as exc:
            if self.provider != 'cuda':
                raise
            print(f'STT CUDA init failed ({exc}); falling back to CPU', flush=True)
            self.provider = 'cpu'
            kwargs['provider'] = 'cpu'
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)

        self._lock = threading.Lock()
        self._tail_pad = _tail_pad(chunk_sec)

        # Run a brief warmup pass so ONNX Runtime / CUDA arenas initialize before the first voice turn.
        warm = self._recognizer.create_stream()
        warm.accept_waveform(SAMPLE_RATE, self._tail_pad)
        while self._recognizer.is_ready(warm):
            self._recognizer.decode_stream(warm)

        hw_tag = f', hotwords={self.hotword_score:g}' if hotwords_path is not None else ''
        print(
            f'Loaded {self.MODEL_ID} ({self.provider}, {self.decoding_method}{hw_tag}, {self.num_threads} threads) '
            f'from {path} in {time.perf_counter() - started:.2f}s',
            flush=True,
        )

    def open(self, *, log_interim: bool = True) -> NemotronTranscript:
        """Open a fresh streaming transcript for a single voice turn or idle wake scan."""
        with self._lock:
            stream = self._recognizer.create_stream()
        return NemotronTranscript(
            self._recognizer,
            stream,
            self._lock,
            self._tail_pad,
            chunk_bytes=self.chunk_bytes,
            log_interim=log_interim,
        )
