"""Training, data generation, RL, and ONNX export for Agentic Loop specialists (`StepPlanner`, `ParamSelector`, `ReadoutSelector`)."""

from __future__ import annotations

from typing import Any

# Lazy student exports keep torch-free OpenVINO eval scripts from importing PyTorch at package init time.
_STUDENT_EXPORTS: tuple[str, ...] = (
    'StepPlannerStudent',
    'ParamSelectorStudent',
    'ReadoutSelectorStudent',
    'JointStepperStudent',
    'SetStateStudent',
    'SpeakStateStudent',
)

__all__ = list(_STUDENT_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily resolve student classes from `students.py` on demand."""
    if name in _STUDENT_EXPORTS:
        from nano_voice_agent.training.agentic import students

        return getattr(students, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
