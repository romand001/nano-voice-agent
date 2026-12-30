"""Base types and abstract provider interface for System One decision models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from nano_voice_agent.config import AppConfig


# Question types

@dataclass(frozen=True)
class ChoiceQuestion:
    """A multiple-choice System One question mapping option keys to descriptions."""

    name: str
    instructions: str
    criteria: dict[str, str]


@dataclass(frozen=True)
class NoulQuestion:
    """A binary yes/no System One question."""

    name: str
    instructions: str


Question: TypeAlias = ChoiceQuestion | NoulQuestion


# Answer types

@dataclass(frozen=True)
class Choice:
    """One scored candidate option returned by a `ChoiceQuestion`."""

    name: str
    confidence: float


class ChoiceAnswer:
    """Scored candidate choices returned for a `ChoiceQuestion`."""

    def __init__(self, choices: list[Choice], confidence_threshold: float | None = None):
        self.choices = choices
        if confidence_threshold is not None:
            self.confidence_threshold = confidence_threshold

    def best_choice(self, confidence_threshold: float | None = None) -> Choice | None:
        """Return the highest-confidence choice meeting the threshold without mutating this answer."""
        if not self.choices:
            return None
        best = max(self.choices, key=lambda choice: choice.confidence)
        threshold = confidence_threshold if confidence_threshold is not None else getattr(self, 'confidence_threshold', None)
        if threshold is not None and best.confidence < threshold:
            return None
        return best


class NoulAnswer:
    """Yes-confidence score returned for a `NoulQuestion`."""

    def __init__(self, noul: float, yes_confidence_threshold: float | None = None):
        self.noul = noul
        if yes_confidence_threshold is not None:
            self.yes_confidence_threshold = yes_confidence_threshold

    def is_yes(self, threshold: float | None = None) -> bool:
        """Return True when `noul` exceeds `threshold` (or the configured/default 0.5 threshold)."""
        eff = threshold if threshold is not None else getattr(self, 'yes_confidence_threshold', 0.5)
        return self.noul > eff

    def __bool__(self) -> bool:
        return self.is_yes()


class SpanAnswer:
    """Extracted text span and confidence score returned for a span question."""

    def __init__(
        self,
        text: str,
        confidence: float = 1.0,
        *,
        start_char: int | None = None,
        end_char: int | None = None,
    ):
        self.text = text
        self.confidence = float(confidence)
        self.start_char = start_char
        self.end_char = end_char

    def value(self, confidence_threshold: float = 0.0) -> str | None:
        """Return trimmed span text when non-empty and meeting `confidence_threshold`, else None."""
        cleaned = self.text.strip()
        if not cleaned or self.confidence < confidence_threshold:
            return None
        return cleaned


Answer: TypeAlias = ChoiceAnswer | NoulAnswer | SpanAnswer


# Query types

@dataclass(frozen=True)
class SystemOneQuery:
    """Input state and questions submitted to a `SystemOne` decision provider."""

    state: str
    questions: list[Question]


# Response types

class SystemOneResponse:
    """Container for System One choice and noul answers indexed by question name."""

    def __init__(self, qas: dict[str, Answer] | None = None, error: str | None = None):
        # Shallow-copy the mapping so callers cannot alias the internal dict without deepcopy overhead.
        self._qas: dict[str, Answer] = dict(qas) if qas else {}
        self.error = error
        self.choice_answers: dict[str, ChoiceAnswer] = {
            question_name: choice_answer
            for question_name, choice_answer in self._qas.items()
            if isinstance(choice_answer, ChoiceAnswer)
        }
        self.noul_answers: dict[str, NoulAnswer] = {
            question_name: noul
            for question_name, noul in self._qas.items()
            if isinstance(noul, NoulAnswer)
        }
        self.span_answers: dict[str, SpanAnswer] = {
            question_name: span
            for question_name, span in self._qas.items()
            if isinstance(span, SpanAnswer)
        }

    def __getitem__(self, question_name: str) -> Answer:
        return self._qas[question_name]

    def __setitem__(self, question_name: str, answer: Answer) -> None:
        self._qas[question_name] = answer
        if isinstance(answer, ChoiceAnswer):
            self.choice_answers[question_name] = answer
        elif isinstance(answer, NoulAnswer):
            self.noul_answers[question_name] = answer
        elif isinstance(answer, SpanAnswer):
            self.span_answers[question_name] = answer
        else:
            raise ValueError(f'Invalid answer type: {type(answer)}')

    def __iter__(self) -> Iterator[tuple[str, Answer]]:
        return iter(self._qas.items())

    def __len__(self) -> int:
        return len(self._qas)

    def get_choice(
        self,
        question_name: str,
        confidence_threshold: float = 1.0,
        default: Choice | None = None,
    ) -> Choice | None:
        """Return the best choice meeting `confidence_threshold`, or `default`, without mutating stored answers."""
        choice_answer = self.choice_answers[question_name]
        return choice_answer.best_choice(confidence_threshold=confidence_threshold) or default

    def get_noul(self, question_name: str, yes_confidence_threshold: float = 0.5) -> NoulAnswer:
        """Return a threshold-bound `NoulAnswer` for `question_name` without mutating the stored answer."""
        noul_answer = self.noul_answers[question_name]
        return NoulAnswer(noul_answer.noul, yes_confidence_threshold=yes_confidence_threshold)

    def get_span(self, question_name: str, confidence_threshold: float = 0.0) -> SpanAnswer | None:
        """Return `SpanAnswer` for `question_name` when present, non-empty, and above `confidence_threshold`."""
        span_answer = self.span_answers.get(question_name)
        if span_answer is None or span_answer.value(confidence_threshold) is None:
            return None
        return span_answer

    def __str__(self) -> str:
        # Format the best choice of each choice question, yes confidence of nouls, and extracted spans.
        choices = [
            f'{question_name}={best.name} ({best.confidence:.2%})'
            for question_name, choice_answer in self.choice_answers.items()
            if choice_answer.choices
            for best in [max(choice_answer.choices, key=lambda choice: choice.confidence)]
        ]
        nouls = [f'{question_name}={noul_answer.noul:.2%}' for question_name, noul_answer in self.noul_answers.items()]
        spans = [
            f'{question_name}={span_answer.text!r} ({span_answer.confidence:.2%})'
            for question_name, span_answer in self.span_answers.items()
        ]
        return ', '.join(choices + nouls + spans)


class SystemOne(ABC):
    """Abstract base class for System One decision model providers."""

    # provider name used in S1_PROVIDER, optional API key env var, and any non-secret env vars
    name: str
    key_env: str | None = None
    extra_envs: tuple[str, ...] = ()

    def __init__(self, model: str):
        self.model = model

    @classmethod
    def resolve_config(cls, env: Callable[[str], str | None], root: Path) -> dict[str, str]:
        """Resolve any non-secret settings this provider needs from the environment."""
        return {}

    @classmethod
    @abstractmethod
    def from_config(cls, config: AppConfig) -> SystemOne:
        pass

    @abstractmethod
    def query(self, query: SystemOneQuery) -> SystemOneResponse:
        pass

