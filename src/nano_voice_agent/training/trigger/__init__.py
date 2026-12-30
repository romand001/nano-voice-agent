"""Model 1 (Streaming Trigger Gate) model, evaluation, training, and lazy export package."""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, str] = {
    'ACTIONABLE_GATES': 'nano_voice_agent.training.trigger.evaluate',
    'CHITCHAT_CATEGORIES': 'nano_voice_agent.training.trigger.evaluate',
    'DEFAULT_MAX_FALSE_EARLY_DROP_RATE': 'nano_voice_agent.training.trigger.evaluate',
    'TriggerCalibration': 'nano_voice_agent.training.trigger.evaluate',
    'compute_trigger_metrics': 'nano_voice_agent.training.trigger.evaluate',
    'count_active_words': 'nano_voice_agent.training.trigger.evaluate',
    'decide_gate_action': 'nano_voice_agent.training.trigger.evaluate',
    'evaluate_trigger_model': 'nano_voice_agent.training.trigger.evaluate',
    'softmax': 'nano_voice_agent.training.trigger.evaluate',
    'sweep_trigger_thresholds': 'nano_voice_agent.training.trigger.evaluate',
    'DEFAULT_ACCIDENTAL_STREAM_THRESHOLD': 'nano_voice_agent.training.trigger.model',
    'DEFAULT_STREAM_THRESHOLD': 'nano_voice_agent.training.trigger.model',
    'DEFAULT_TURN_END_THRESHOLD': 'nano_voice_agent.training.trigger.model',
    'GATE_LABELS': 'nano_voice_agent.training.trigger.model',
    'GATE_TO_ID': 'nano_voice_agent.training.trigger.model',
    'MIN_ACCIDENTAL_WORDS': 'nano_voice_agent.training.trigger.model',
    'TRIGGER_BASE': 'nano_voice_agent.training.trigger.model',
    'TRIGGER_MAX_TOKENS': 'nano_voice_agent.training.trigger.model',
    'TriggerGateStudent': 'nano_voice_agent.training.trigger.model',
    'train_trigger_student': 'nano_voice_agent.training.trigger.train',
    'trigger_batch_loss': 'nano_voice_agent.training.trigger.train',
    'export_trigger': 'nano_voice_agent.training.trigger.export',
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str):
    """Lazily load PyTorch/export symbols so lightweight callers (e.g. `splits` or HTTP servers) never import torch."""
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        return getattr(mod, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
