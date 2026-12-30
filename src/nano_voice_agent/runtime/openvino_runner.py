"""Torch-free ONNX Runtime CUDA / OpenVINO CPU & NPU primitives shared across harness models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import concurrent.futures
from dataclasses import dataclass
import functools
import math
import os
from pathlib import Path
import threading
from typing import Any

_LFS_POINTER_PREFIX = b'version https://git-lfs.github.com/spec/'
DEFAULT_THREADS = 6
_VALID_BACKENDS = frozenset({'auto', 'cuda', 'openvino', 'cpu', 'npu'})
_SEQ_TENSOR_NAMES = frozenset({'input_ids', 'attention_mask', 'ctx_mask', 'token_type_ids'})
_DEFAULT_NPU_BUCKETS: tuple[tuple[int, int | None], ...] = ((64, None), (256, None))

_OV_CORE_LOCK = threading.Lock()
_OV_CORE: Any = None
_OV_CORE_CLS: Any = None

_CUDA_EXECUTOR_LOCK = threading.Lock()
_CUDA_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None


def _run_cuda(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run ONNX Runtime CUDA session creation and inference on one dedicated OS thread.

    ONNX Runtime's CUDAExecutionProvider allocates a persistent PerThreadContext per OS thread,
    so pinning all CUDA calls to one worker thread avoids VRAM bloat across thread-pool workers.
    """
    global _CUDA_EXECUTOR
    with _CUDA_EXECUTOR_LOCK:
        if _CUDA_EXECUTOR is None:
            _CUDA_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='ort-cuda')
        executor = _CUDA_EXECUTOR
    return executor.submit(func, *args, **kwargs).result()


def resolve_nlu_threads(threads: int | None = None) -> int:
    """Resolve OpenVINO CPU thread count from an explicit override, `NLU_THREADS`, or `DEFAULT_THREADS`."""
    if threads is not None:
        return max(1, int(threads))
    raw = (os.getenv('NLU_THREADS') or '').strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return DEFAULT_THREADS


def _resolve_backend() -> str:
    """Read and validate `MODEL_BACKEND` (`auto`, `npu`, `openvino`/`cpu`, or `cuda`)."""
    raw = (os.getenv('MODEL_BACKEND') or 'auto').strip().lower()
    if not raw:
        return 'auto'
    if raw not in _VALID_BACKENDS:
        raise ValueError(f'MODEL_BACKEND must be one of {sorted(_VALID_BACKENDS)}, got {raw!r}')
    return 'openvino' if raw == 'cpu' else raw


@dataclass(frozen=True)
class NpuBucketSpec:
    """Static NPU shape buckets and padding/slicing layout for one OpenVINO model."""

    buckets: tuple[tuple[int, int | None], ...]
    pad_id: int = 0
    marker_keys: tuple[str, ...] = ()
    marker_outputs: tuple[int, ...] = ()
    seq_outputs: tuple[int, ...] = ()


def strip_isnan_select(model: Any) -> int:
    """Bypass ModernBERT attention `Select(IsNaN(softmax), 0.0, softmax)` -> `softmax` for NPU speed.

    HuggingFace ModernBERT exports emit an `IsNaN` + `Select` guard over every `[1, H, S, S]`
    attention matrix to protect all-masked rows, which never occur when `[CLS]` is unmasked.
    Removing those dead guards keeps attention on the NPU DPU instead of spilling to SHAVE DSPs.
    """
    get_ops = getattr(model, 'get_ops', None)
    if not callable(get_ops):
        return 0
    replaced = 0
    for op in list(get_ops()):
        if op.get_type_name() != 'Select':
            continue
        if op.input_value(0).get_node().get_type_name() != 'IsNaN':
            continue
        softmax_out = op.input_value(2)
        for target in list(op.output(0).get_target_inputs()):
            target.replace_source_output(softmax_out)
        replaced += 1
    if replaced:
        model.validate_nodes_and_infer_types()
    return replaced


def _npu_cache_dir(onnx_path: Path, seq_len: int, marker_len: int | None) -> str | None:
    """Return a writable per-model, per-bucket OpenVINO NPU blob cache directory, or None."""
    raw = (os.getenv('OPENVINO_CACHE_DIR') or '').strip()
    base = Path(raw).expanduser() if raw else (Path.home() / '.cache' / 'nano-voice-agent' / 'ov-npu')
    subdir = base / f'{onnx_path.parent.name}_{onnx_path.stem}_s{seq_len}_m{marker_len or 0}'
    try:
        subdir.mkdir(parents=True, exist_ok=True)
        return str(subdir)
    except OSError:
        return None


def _build_npu_static_shapes(
    model: Any,
    spec: NpuBucketSpec,
    seq_len: int,
    marker_len: int | None,
) -> dict[str, list[int]]:
    """Build a static batch-1 shape map for `model.reshape()` covering sequence, marker, and fixed inputs."""
    shapes: dict[str, list[int]] = {}
    for port in getattr(model, 'inputs', ()):
        name = _ov_port_names((port,), 'input')[0]
        if name in _SEQ_TENSOR_NAMES:
            shapes[name] = [1, int(seq_len)]
        elif name in spec.marker_keys and marker_len is not None:
            shapes[name] = [1, int(marker_len)]
        else:
            ps = getattr(port, 'partial_shape', None)
            if ps is not None and getattr(ps, 'rank', None) is not None and ps.rank.is_static and ps.rank.get_length() == 2:
                if ps[1].is_static:
                    shapes[name] = [1, int(ps[1].get_length())]
    return shapes


def _pad_npu_feed(
    feed: dict,
    spec: NpuBucketSpec,
    seq_len: int,
    marker_len: int | None,
) -> dict:
    """Right-pad a batch-1 feed to a static `(seq_len, marker_len)` NPU bucket."""
    import numpy as np

    orig_s = int(np.asarray(feed['input_ids']).shape[1])
    orig_m = int(np.asarray(feed[spec.marker_keys[0]]).shape[1]) if spec.marker_keys and spec.marker_keys[0] in feed else None
    padded: dict = {}
    for key, val in feed.items():
        arr = np.asarray(val)
        if key in _SEQ_TENSOR_NAMES and arr.ndim == 2:
            if arr.shape[1] == seq_len:
                padded[key] = arr
            else:
                fill = spec.pad_id if key == 'input_ids' else 0
                out = np.full((1, seq_len), fill, dtype=arr.dtype)
                out[:, :orig_s] = arr
                padded[key] = out
        elif key in spec.marker_keys and marker_len is not None and arr.ndim == 2:
            if arr.shape[1] == marker_len:
                padded[key] = arr
            else:
                out = np.zeros((1, marker_len), dtype=arr.dtype)
                out[:, : orig_m or arr.shape[1]] = arr
                padded[key] = out
        else:
            padded[key] = arr
    return padded


def _slice_npu_outputs(
    outs: list[Any],
    spec: NpuBucketSpec,
    orig_s: int,
    orig_m: int | None,
    seq_len: int,
    marker_len: int | None,
) -> tuple:
    """Slice marker and sequence output axes back from padded NPU bucket sizes to original lengths."""
    sliced: list[Any] = []
    for idx, arr in enumerate(outs):
        if (
            idx in spec.marker_outputs
            and orig_m is not None
            and marker_len is not None
            and orig_m < marker_len
            and getattr(arr, 'ndim', 0) >= 2
            and arr.shape[1] == marker_len
        ):
            sliced.append((arr[:, :orig_m, ...] if arr.ndim > 2 else arr[:, :orig_m]).copy())
        elif (
            idx in spec.seq_outputs
            and orig_s < seq_len
            and getattr(arr, 'ndim', 0) >= 2
            and arr.shape[1] == seq_len
        ):
            sliced.append((arr[:, :orig_s, ...] if arr.ndim > 2 else arr[:, :orig_s]).copy())
        else:
            sliced.append(arr)
    return tuple(sliced)


def _compile_ov_cpu(core: Any, onnx_path: Path, threads: int | None) -> Any:
    """Compile an ONNX model on OpenVINO CPU (f32, unpinned latency mode)."""
    cfg = {
        'PERFORMANCE_HINT': 'LATENCY',
        'INFERENCE_NUM_THREADS': resolve_nlu_threads(threads),
        'ENABLE_HYPER_THREADING': False,
        'ENABLE_CPU_PINNING': False,
        'INFERENCE_PRECISION_HINT': 'f32',
    }
    return core.compile_model(core.read_model(str(onnx_path)), 'CPU', cfg)


def _get_ov_core():
    """Return the process-wide cached `openvino.Core`, refreshing if monkeypatched in tests."""
    global _OV_CORE, _OV_CORE_CLS
    import openvino as ov

    with _OV_CORE_LOCK:
        if _OV_CORE is None or _OV_CORE_CLS is not ov.Core:
            _OV_CORE = ov.Core()
            _OV_CORE_CLS = ov.Core
        return _OV_CORE


def _ov_port_names(ports: Sequence[Any], prefix: str) -> tuple[str, ...]:
    """Extract string names for OpenVINO input/output ports, falling back cleanly for test doubles."""
    names: list[str] = []
    for idx, port in enumerate(ports):
        getter = getattr(port, 'get_any_name', None)
        if callable(getter):
            try:
                names.append(str(getter()))
                continue
            except Exception:
                pass
        names.append(f'{prefix}_{idx}')
    return tuple(names)


def _try_init_ort_cuda(onnx_path: Path, backend: str):
    """Initialize an ONNX Runtime CUDA session when available; fail on `cuda` or return None on `auto`."""
    try:
        import onnxruntime as ort
    except Exception as exc:
        if backend == 'cuda':
            raise RuntimeError(f'MODEL_BACKEND=cuda requested, but onnxruntime could not be imported: {exc}') from exc
        return None

    available = ort.get_available_providers()
    if 'CUDAExecutionProvider' not in available:
        if backend == 'cuda':
            raise RuntimeError(
                f'MODEL_BACKEND=cuda requested, but CUDAExecutionProvider is unavailable (available: {available})'
            )
        return None

    # Configure CUDA arena sizing and heuristic cuDNN algorithm selection for low-latency small batches.
    try:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        providers = [
            (
                'CUDAExecutionProvider',
                {
                    'arena_extend_strategy': 'kSameAsRequested',
                    'cudnn_conv_algo_search': 'HEURISTIC',
                },
            ),
            'CPUExecutionProvider',
        ]
        session = _run_cuda(ort.InferenceSession, str(onnx_path), sess_options=opts, providers=providers)
        active = session.get_providers()
        if 'CUDAExecutionProvider' not in active:
            raise RuntimeError(f'CUDAExecutionProvider did not activate (active providers: {active})')
        return session
    except Exception as exc:
        if backend == 'cuda':
            raise RuntimeError(f'MODEL_BACKEND=cuda failed to initialize {onnx_path}: {exc}') from exc
        return None


def _pad_warmup_feed(feed: dict, target_len: int) -> dict:
    """Right-pad sequence tensors in `feed` up to `target_len` while keeping marker indices valid."""
    import numpy as np

    ids = feed.get('input_ids')
    if ids is None:
        return feed
    ids_arr = np.asarray(ids)
    if ids_arr.ndim != 2 or target_len <= ids_arr.shape[1]:
        return feed

    bsz, orig_len = ids_arr.shape
    mask = feed.get('attention_mask')
    pad_val = 0
    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.shape == ids_arr.shape:
            zeros = np.argwhere(mask_arr == 0)
            if zeros.size:
                pad_val = int(ids_arr[zeros[0][0], zeros[0][1]])

    padded: dict = {}
    for key, val in feed.items():
        arr = np.asarray(val)
        if key in _SEQ_TENSOR_NAMES and arr.ndim == 2 and arr.shape == (bsz, orig_len):
            fill = pad_val if key == 'input_ids' else 0
            out = np.full((bsz, target_len), fill, dtype=arr.dtype)
            out[:, :orig_len] = arr
            padded[key] = out
        else:
            padded[key] = val
    return padded


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid clamped to [-60, 60]."""
    clamped = float(max(-60.0, min(60.0, x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def softmax(vals) -> list[float]:
    """Numerically stable softmax returning a Python list of floats."""
    import numpy as np

    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return []
    shifted = arr - arr.max()
    exps = np.exp(shifted)
    return (exps / exps.sum()).tolist()


def check_not_lfs_pointer(weights_path: Path) -> None:
    """Fail fast with an actionable error if a weight file is an unfetched Git LFS pointer."""
    if not weights_path.is_file():
        return
    with weights_path.open('rb') as wf:
        if wf.read(len(_LFS_POINTER_PREFIX)).startswith(_LFS_POINTER_PREFIX):
            raise RuntimeError(
                f'{weights_path} is a Git LFS pointer, not the model weights. '
                "Install git-lfs and run 'git lfs install && git lfs pull' in the voice-harness repo."
            )


class FastTokenizer:
    """LRU-cached Rust `tokenizers.Tokenizer` wrapper emitting raw token IDs and optional char offsets."""

    def __init__(self, path: Path, cache_size: int = 4096):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        tok.no_truncation()
        tok.no_padding()
        self._tokenizer = tok
        self._encode = functools.lru_cache(maxsize=cache_size)(
            lambda text: tuple(tok.encode(text, add_special_tokens=False).ids)
        )
        self._encode_with_offsets = functools.lru_cache(maxsize=cache_size)(
            self._raw_encode_with_offsets
        )

    def _raw_encode_with_offsets(self, text: str) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        """Encode `text` without special tokens, returning `(ids, char_offsets)`."""
        enc = self._tokenizer.encode(text, add_special_tokens=False)
        return tuple(enc.ids), tuple((int(start), int(end)) for start, end in enc.offsets)

    def encode_with_offsets(self, text: str) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        """Return cached `(token_ids, char_offsets)` for `text` without special tokens."""
        return self._encode_with_offsets(text)

    def __call__(self, text: str) -> tuple[int, ...]:
        return self._encode(text)


class OpenVINORunner:
    """Thread-safe ONNX Runtime CUDA / OpenVINO CPU & NPU compiled model runner with latency-tuned settings."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        num_outputs: int | None = 1,
        threads: int | None = None,
        warmup_feed: dict | None = None,
        warmup_lengths: Sequence[int] | None = (64, 256),
        npu_buckets: NpuBucketSpec | None = None,
    ):
        # Verify neither the ONNX graph nor external data file is an unfetched LFS pointer.
        check_not_lfs_pointer(onnx_path)
        check_not_lfs_pointer(Path(f'{onnx_path}.data'))

        backend = _resolve_backend()
        self._onnx_path = Path(onnx_path)
        self._threads = threads
        self._ort_session = None
        self._req = None
        self._npu_spec: NpuBucketSpec | None = None
        self._npu_buckets: list[tuple[int, int | None, Any]] = []
        self._cpu_fallback_req = None
        self._lock = threading.Lock()

        # Select explicit NPU, ORT-CUDA (auto/cuda), or OpenVINO CPU.
        if backend == 'npu':
            self._init_npu(self._onnx_path, num_outputs=num_outputs, npu_buckets=npu_buckets)
        else:
            session = _try_init_ort_cuda(onnx_path, backend) if backend in ('auto', 'cuda') else None
            if session is not None:
                self._ort_session = session
                self.backend = 'cuda'
                self.input_names = tuple(inp.name for inp in session.get_inputs())
                self.output_names = tuple(out.name for out in session.get_outputs())
                self._num_outputs = len(self.output_names) if num_outputs is None else int(num_outputs)
            else:
                # Compile on the shared process-wide OpenVINO Core without thread pinning to avoid STT/LLM contention.
                compiled = _compile_ov_cpu(_get_ov_core(), self._onnx_path, threads)
                self._req = compiled.create_infer_request()
                self.backend = 'openvino'
                self.input_names = _ov_port_names(getattr(compiled, 'inputs', ()), 'input')
                self.output_names = _ov_port_names(getattr(compiled, 'outputs', ()), 'output')
                self._num_outputs = len(self.output_names) if num_outputs is None else int(num_outputs)

        self.num_outputs = self._num_outputs

        # Warm up realistic sequence shapes so CUDA arenas, NPU command lists, and JIT kernels are ready.
        if warmup_feed is not None:
            self.warmup(warmup_feed, lengths=warmup_lengths)

    def _init_npu(
        self,
        onnx_path: Path,
        *,
        num_outputs: int | None,
        npu_buckets: NpuBucketSpec | None,
    ) -> None:
        """Compile static NPU buckets with ModernBERT IsNaN stripping and persistent blob caching."""
        core = _get_ov_core()
        available = list(getattr(core, 'available_devices', ()))
        if 'NPU' not in available:
            raise RuntimeError(
                f'MODEL_BACKEND=npu requested, but OpenVINO NPU device is unavailable (available: {available})'
            )

        spec = npu_buckets or NpuBucketSpec(buckets=_DEFAULT_NPU_BUCKETS)
        if not spec.buckets:
            raise ValueError('npu_buckets.buckets must contain at least one static bucket')

        # Compile each static bucket sorted ascending so infer() picks the tightest fit first.
        sorted_buckets = sorted(spec.buckets, key=lambda pair: (pair[0], pair[1] or 0))
        first_compiled = None
        for seq_len, marker_len in sorted_buckets:
            model = core.read_model(str(onnx_path))
            strip_isnan_select(model)
            shapes = _build_npu_static_shapes(model, spec, seq_len, marker_len)
            if shapes and hasattr(model, 'reshape'):
                model.reshape(shapes)
            cfg: dict[str, Any] = {'PERFORMANCE_HINT': 'LATENCY', 'NPU_TURBO': 'YES'}
            cache_dir = _npu_cache_dir(onnx_path, seq_len, marker_len)
            if cache_dir is not None:
                cfg['CACHE_DIR'] = cache_dir
            compiled = core.compile_model(model, 'NPU', cfg)
            if first_compiled is None:
                first_compiled = compiled
            self._npu_buckets.append((int(seq_len), None if marker_len is None else int(marker_len), compiled.create_infer_request()))

        self._npu_spec = spec
        self.backend = 'npu'
        self.input_names = _ov_port_names(getattr(first_compiled, 'inputs', ()), 'input')
        self.output_names = _ov_port_names(getattr(first_compiled, 'outputs', ()), 'output')
        self._num_outputs = len(self.output_names) if num_outputs is None else int(num_outputs)

    def _get_cpu_fallback(self):
        """Lazily compile an OpenVINO CPU fallback for inputs exceeding static NPU buckets or batch > 1."""
        if self._cpu_fallback_req is None:
            compiled = _compile_ov_cpu(_get_ov_core(), self._onnx_path, self._threads)
            self._cpu_fallback_req = compiled.create_infer_request()
        return self._cpu_fallback_req

    def warmup(self, feed: dict, *, lengths: Sequence[int] | None = (64, 256)) -> None:
        """Run one or more warmup passes across realistic sequence lengths (or every NPU bucket)."""
        if self._npu_buckets and self._npu_spec is not None:
            import numpy as np

            orig_s = int(np.asarray(feed['input_ids']).shape[1])
            marker_key = self._npu_spec.marker_keys[0] if self._npu_spec.marker_keys else None
            orig_m = int(np.asarray(feed[marker_key]).shape[1]) if marker_key and marker_key in feed else None
            with self._lock:
                for s_b, m_b, req in self._npu_buckets:
                    if orig_s <= s_b and (orig_m is None or m_b is None or orig_m <= m_b):
                        req.infer(_pad_npu_feed(feed, self._npu_spec, s_b, m_b))
            return

        if lengths:
            for target_len in dict.fromkeys(int(n) for n in lengths if int(n) > 0):
                self.infer(_pad_warmup_feed(feed, target_len))
        else:
            self.infer(feed)

    def infer(self, feed: dict) -> tuple:
        """Execute one synchronous inference pass under a lock and return copied output arrays."""
        with self._lock:
            if self._ort_session is not None:
                out_names = list(self.output_names[: self._num_outputs])
                outs = _run_cuda(self._ort_session.run, out_names, feed)
                return tuple(out.copy() if hasattr(out, 'copy') else out for out in outs)

            if self._npu_buckets and self._npu_spec is not None:
                import numpy as np

                ids_arr = np.asarray(feed['input_ids'])
                bsz, orig_s = int(ids_arr.shape[0]), int(ids_arr.shape[1])
                marker_key = self._npu_spec.marker_keys[0] if self._npu_spec.marker_keys else None
                orig_m = int(np.asarray(feed[marker_key]).shape[1]) if marker_key and marker_key in feed else None

                if bsz == 1:
                    for s_b, m_b, req in self._npu_buckets:
                        if orig_s <= s_b and (orig_m is None or m_b is None or orig_m <= m_b):
                            req.infer(_pad_npu_feed(feed, self._npu_spec, s_b, m_b))
                            raw = [req.get_output_tensor(i).data.copy() for i in range(self._num_outputs)]
                            return _slice_npu_outputs(raw, self._npu_spec, orig_s, orig_m, s_b, m_b)

                # Batch > 1 (e.g. startup entity indexing) or oversized sequence falls back to OpenVINO CPU.
                fallback = self._get_cpu_fallback()
                fallback.infer(feed)
                return tuple(fallback.get_output_tensor(i).data.copy() for i in range(self._num_outputs))

            self._req.infer(feed)
            return tuple(self._req.get_output_tensor(i).data.copy() for i in range(self._num_outputs))


def pad_token_sequences(seqs: Sequence[Sequence[int]], pad_id: int) -> dict:
    """Right-pad variable-length token ID sequences into int64 `input_ids` and `attention_mask` arrays."""
    import numpy as np

    max_len = max((len(s) for s in seqs), default=0)
    input_ids = np.full((len(seqs), max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, seq in enumerate(seqs):
        n = len(seq)
        if n:
            input_ids[i, :n] = seq
            attention_mask[i, :n] = 1
    return {'input_ids': input_ids, 'attention_mask': attention_mask}


def left_truncate_encode(
    texts: Sequence[str],
    tokenizer: Callable[[str], Sequence[int]],
    *,
    max_tokens: int,
    cls_id: int,
    sep_id: int,
    pad_id: int,
) -> dict:
    """Tokenize texts keeping the newest `max_tokens - 2` tokens wrapped in `[cls_id, *body, sep_id]`."""
    budget = max(1, max_tokens - 2)
    seqs: list[list[int]] = []
    for text in texts:
        body = list(tokenizer(text))
        if len(body) > budget:
            body = body[-budget:]
        seqs.append([cls_id, *body, sep_id])
    return pad_token_sequences(seqs, pad_id)
