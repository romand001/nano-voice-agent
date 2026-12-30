"""Shared ONNX and OpenVINO export and parity verification utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class KwargWrapper(torch.nn.Module):
    """Wrap a kwargs callable as positional `forward(*args)` for ONNX export."""

    def __init__(self, inner: torch.nn.Module, keys: tuple[str, ...] | list[str], fn):
        super().__init__()
        self.inner = inner
        self.keys = list(keys)
        self.fn = fn

    def forward(self, *args):
        return self.fn(**dict(zip(self.keys, args)))


def export_onnx_model(
    module: torch.nn.Module,
    example: tuple[torch.Tensor, ...],
    path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_shapes: tuple[dict[int, Any], ...],
) -> Path:
    """Export `module` with dynamo ONNX exporter to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module.eval(),
        example,
        str(path),
        dynamo=True,
        dynamic_shapes=dynamic_shapes,
        input_names=input_names,
        output_names=output_names,
    )
    return path


def compile_openvino_cpu(onnx_path: Path):
    """Compile an exported ONNX model for OpenVINO CPU inference and return an InferRequest."""
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(onnx_path))
    return core.compile_model(
        model,
        'CPU',
        {'INFERENCE_PRECISION_HINT': 'f32'},
    ).create_infer_request()


def verify_openvino_parity(
    onnx_path: Path,
    cases: list[tuple[str, dict[str, np.ndarray], np.ndarray]],
    *,
    atol: float = 1e-3,
    label_prefix: str = 'onnx',
) -> dict[str, float]:
    """Run OpenVINO CPU inference on probe cases and assert close numerical parity with PyTorch."""
    req = compile_openvino_cpu(onnx_path)
    diffs: dict[str, float] = {}
    for label, feed, want in cases:
        req.infer(feed)
        have = req.get_output_tensor(0).data.copy()
        diff = float(np.abs(have - want).max())
        diffs[label] = diff
        print(f'{label_prefix} {label}: OpenVINO max|diff| {diff:.2e}')
        if diff >= atol:
            raise AssertionError(f'{label_prefix} {label} OpenVINO parity diff {diff:.2e} >= {atol:.2e}')
    return diffs


def write_export_meta(out_dir: Path, meta: dict[str, Any], filename: str = 'meta.json') -> Path:
    """Write export metadata JSON file under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / filename
    with meta_path.open('w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta_path


def load_checkpoint_cpu(path: Path) -> dict[str, Any]:
    """Load a PyTorch checkpoint safely onto CPU."""
    return torch.load(path, map_location='cpu', weights_only=True)


TOKENIZER_PARITY_SAMPLES = [
    'turn on the tv',
    'turn off the kitchen and living room',
    'hi.',
    'make the living room lamp 100 percent',
    'Is that it?',
]


def save_and_verify_tokenizer(
    hf_tokenizer,
    tok_path: Path,
    *,
    samples: list[str] | tuple[str, ...] = TOKENIZER_PARITY_SAMPLES,
    label: str = 'tokenizer',
) -> Path:
    """Save HF fast tokenizer JSON and assert raw `tokenizers.Tokenizer` encode parity."""
    from tokenizers import Tokenizer

    tok_path.parent.mkdir(parents=True, exist_ok=True)
    hf_tokenizer.backend_tokenizer.save(str(tok_path))
    raw_tok = Tokenizer.from_file(str(tok_path))
    raw_tok.no_truncation()
    raw_tok.no_padding()
    for text in samples:
        want_ids = hf_tokenizer.encode(text, add_special_tokens=False)
        got_ids = raw_tok.encode(text, add_special_tokens=False).ids
        if got_ids != want_ids:
            raise AssertionError(f'{label}: tokenizer mismatch on {text!r}: {got_ids} != {want_ids}')
    print(f'{label}: tokenizer parity verified')
    return tok_path


def verify_openvino_multi_output_parity(
    onnx_path: Path,
    cases: list[tuple[str, dict[str, np.ndarray], tuple[np.ndarray, ...]]],
    output_names: list[str] | tuple[str, ...],
    *,
    atol: float = 1e-3,
    label_prefix: str = 'onnx',
) -> dict[str, float]:
    """Run OpenVINO CPU inference on multi-output probe cases and assert parity on every output tensor."""
    req = compile_openvino_cpu(onnx_path)
    diffs: dict[str, float] = {}
    for label, feed, wants in cases:
        req.infer(feed)
        max_case_diff = 0.0
        for idx, (out_name, want) in enumerate(zip(output_names, wants)):
            have = req.get_output_tensor(idx).data.copy()
            diff = float(np.abs(have - want).max())
            diffs[f'{label}/{out_name}'] = diff
            max_case_diff = max(max_case_diff, diff)
            if diff >= atol:
                raise AssertionError(
                    f'{label_prefix} {label} ({out_name}) OpenVINO parity diff {diff:.2e} >= {atol:.2e}'
                )
        print(f'{label_prefix} {label}: OpenVINO max|diff| {max_case_diff:.2e}')
    return diffs
