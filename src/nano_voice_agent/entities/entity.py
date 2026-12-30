"""Core Home Assistant entity abstraction, property options, and decoded property intents."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping, Sequence
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Flag
from math import ceil
from typing import TYPE_CHECKING, Any, Callable, ClassVar, TypeAlias

from nano_voice_agent.runtime.types import SystemOneResponse

if TYPE_CHECKING:
    from nano_voice_agent.runtime.ha_adapter import HATools

EntityValue: TypeAlias = str | int | float | bool | list[str]
EntityData: TypeAlias = dict  # one read of an entity, as Home Assistant returns it: {'state': ..., 'attributes': {...}}
JsonChoices: TypeAlias = dict[str, dict[str, str | dict[str, str]]]

# confidence thresholds for the include_<name> nouls, choices, and extractive text spans
INCLUDE_THRESHOLD = 0.5
CHOICE_THRESHOLD = 0.5
SPAN_THRESHOLD = 0.05


def at(path: str, default: Any = None) -> Callable[[EntityData], Any]:
    """Return a reader that walks dot-separated keys in an entity's data dict."""
    def read(data: EntityData) -> Any:
        value = data
        for key in path.split('.'):
            value = value.get(key) if isinstance(value, dict) else None
        return default if value is None else value
    return read


def _resolve(value: Any, data: EntityData) -> Any:
    # an option that is either fixed or read from the entity's data
    return value(data) if callable(value) else value


# Options: the values a property can take, and how they are asked and answered

class Options(ABC):

    @abstractmethod
    def questions(self, name: str, subject: str, data: EntityData) -> JsonChoices:
        # the questions that pick a value, asked after include_<name>; {} means there is nothing to choose from
        # the subject names the entity and the property, such as 'Living Room Lamp brightness'
        ...

    @abstractmethod
    def parse(self, name: str, response: SystemOneResponse, data: EntityData) -> EntityValue | None:
        # the value from the answers to those questions, or None if the model is unsure
        ...

    @abstractmethod
    def valid(self, value: EntityValue, data: EntityData) -> bool:
        ...

    def format(self, value: Any) -> str:
        return str(value)


class ChoiceOptions(Options):
    # a value picked with one choice question

    @abstractmethod
    def choices(self, data: EntityData) -> dict[str, str]:
        # choice key -> description
        ...

    def convert(self, key: str) -> EntityValue:
        # choice key -> value
        return key

    def questions(self, name: str, subject: str, data: EntityData) -> JsonChoices:
        choices = self.choices(data)
        if not choices:
            return {}
        return {name: {
            'type': 'choice', 
            'question': f'What should the {subject} be set to?', 
            'choices': choices
        }}

    def parse(self, name: str, response: SystemOneResponse, data: EntityData) -> EntityValue | None:
        choice = response.get_choice(name, confidence_threshold=CHOICE_THRESHOLD)
        return self.convert(choice.name) if choice else None

    def valid(self, value: EntityValue, data: EntityData) -> bool:
        return any(self.convert(key) == value for key in self.choices(data))


class Enum(ChoiceOptions):
    # one of a list of strings; a dict maps each value to its description
    def __init__(self, values: list[str] | dict[str, str] | Callable[[EntityData], list[str] | dict[str, str]]):
        self.values = values

    def choices(self, data: EntityData) -> dict[str, str]:
        values = _resolve(self.values, data)
        return dict(values) if isinstance(values, dict) else {value: value for value in values}

    def format(self, value: Any) -> str:
        # values without a description, such as the current source, are shown as they are
        values = self.values if isinstance(self.values, dict) else {}
        return values.get(value, str(value))


class Range(ChoiceOptions):
    # a whole number from min to max, offered in steps
    def __init__(self, min: int | Callable[[EntityData], int], max: int | Callable[[EntityData], int], step: int = 1, unit: str = ''):
        self.min = min
        self.max = max
        self.step = step
        self.unit = unit

    def choices(self, data: EntityData) -> dict[str, str]:
        low, high = _resolve(self.min, data), _resolve(self.max, data)
        first = ceil(low / self.step) * self.step
        return {str(value): self.format(value) for value in range(first, high + 1, self.step)}

    def convert(self, key: str) -> int:
        return int(key)

    def valid(self, value: EntityValue, data: EntityData) -> bool:
        # any value in range can be written, not only the steps that are offered
        return isinstance(value, int) and not isinstance(value, bool) and _resolve(self.min, data) <= value <= _resolve(self.max, data)

    def format(self, value: Any) -> str:
        return f'{value}{self.unit}'


class Levels(ChoiceOptions):
    # a number picked by name, such as dim for 25%; each name maps to its number and its description
    def __init__(self, levels: dict[str, tuple[int, str]], unit: str = ''):
        self.levels = levels
        self.unit = unit

    def choices(self, data: EntityData) -> dict[str, str]:
        return {name: f'{description} ({self.format(number)})' for name, (number, description) in self.levels.items()}

    def convert(self, key: str) -> int:
        return self.levels[key][0]

    def valid(self, value: EntityValue, data: EntityData) -> bool:
        # any number between the levels can be written, not only the levels that are offered
        numbers = [number for number, _ in self.levels.values()]
        return isinstance(value, int) and not isinstance(value, bool) and min(numbers) <= value <= max(numbers)

    def format(self, value: Any) -> str:
        return f'{value}{self.unit}'


class Bool(ChoiceOptions):
    def __init__(self, true: str = 'on', false: str = 'off'):
        self.true = true
        self.false = false

    def choices(self, data: EntityData) -> dict[str, str]:
        return {self.true: self.true, self.false: self.false}

    def convert(self, key: str) -> bool:
        return key == self.true

    def format(self, value: Any) -> str:
        return self.true if value else self.false


class Multi(Options):
    # any number of a list of strings, asked with one yes/no question each; a dict maps each value to its description
    def __init__(self, values: list[str] | dict[str, str] | Callable[[EntityData], list[str] | dict[str, str]]):
        self.values = values

    def _values(self, data: EntityData) -> dict[str, str]:
        values = _resolve(self.values, data)
        return dict(values) if isinstance(values, dict) else {value: value for value in values}

    def questions(self, name: str, subject: str, data: EntityData) -> JsonChoices:
        return {
            f'{name}_{value}': {'type': 'noul', 'question': f'Should the {subject} include {label}?'}
            for value, label in self._values(data).items()
        }

    def parse(self, name: str, response: SystemOneResponse, data: EntityData) -> list[str]:
        return [
            value for value in self._values(data)
            if response.get_noul(f'{name}_{value}', yes_confidence_threshold=INCLUDE_THRESHOLD)
        ]

    def valid(self, value: EntityValue, data: EntityData) -> bool:
        return isinstance(value, list) and all(item in self._values(data) for item in value)

    def format(self, value: Any) -> str:
        return ', '.join(value)


class Trigger(Options):
    # no value: writing it makes something happen, such as activating a scene, so only include_<name> is asked
    def questions(self, name: str, subject: str, data: EntityData) -> JsonChoices:
        return {}

    def parse(self, name: str, response: SystemOneResponse, data: EntityData) -> bool:
        return True

    def valid(self, value: EntityValue, data: EntityData) -> bool:
        return value is True


class Text(Options):
    """Open-ended text extracted as a contiguous span from the active voice command."""

    def questions(self, name: str, subject: str, data: EntityData) -> JsonChoices:
        return {name: {
            'type': 'span',
            'question': f'What text in the command specifies the {subject}?',
        }}

    def parse(self, name: str, response: SystemOneResponse, data: EntityData) -> str | None:
        span = response.get_span(name, confidence_threshold=SPAN_THRESHOLD)
        return span.value(SPAN_THRESHOLD) if span is not None else None

    def valid(self, value: EntityValue, data: EntityData) -> bool:
        return isinstance(value, str) and bool(value.strip())


# Properties: what an entity can read and write

class Access(Flag):
    READ = 1
    WRITE = 2
    READ_WRITE = READ | WRITE


@dataclass(frozen=True)
class Property:
    name: str
    description: str                                    # used in the model's questions and in describe()
    access: Access
    options: Options | None = None                      # needed to write; formats the value when read
    path: str | None = None                             # READ: where the value is in the entity's read data
    service: str | Callable[[EntityValue], str] | None = None # WRITE: the service, or one picked by the value
    field: str | None = None                            # WRITE: the field of the service data; None means the service alone says it
    from_ha: Callable[[Any], EntityValue] | None = None       # READ: Home Assistant's value -> the property's value
    to_ha: Callable[[EntityValue, EntityData], Any] | None = None   # WRITE: the property's value -> Home Assistant's value
    required: bool = False                              # WRITE: always chosen, without asking include_<name>; not for a Trigger
    delay: float = 0                                    # WRITE: milliseconds to wait after writing it before the next call

    def format(self, value: Any) -> str:
        return self.options.format(value) if self.options else str(value)


# power as most entities have it: the state is on or off, and turn_on or turn_off sets it
POWER = Property('power', 'power', Access.READ_WRITE, Enum(['on', 'off']), path='state', service=lambda value: f'turn_{value}')


@dataclass(frozen=True)
class WriteResult:
    ok: bool            # False stops the command's later steps
    speech: str = ''    # spoken after the write; on failure, replaces the default error message when non-empty


@dataclass
class ServiceCall:
    service: str
    data: dict = field(default_factory=dict)
    delay: float = 0    # milliseconds to wait after it before the next call
    entity_id: str | None = None    # target entity when different from self.id
    domain: str | None = None       # target HA domain when different from self.domain


@dataclass(frozen=True)
class PropertyIntent:
    """Decoded property intent for one entity/domain prior to live-state resolution.

    Holds raw selected values (including relative tokens such as ``power='toggle'``,
    ``brightness_step='up'``, ``action='extend'``, or ``meridiem='unspecified'``),
    dynamic properties whose include gates fired and need runtime option matching,
    and true unshifted model probabilities for logging and reporting.
    """

    values: dict[str, Any] = field(default_factory=dict)
    dynamic_props: frozenset[str] = frozenset()
    confidences: dict[str, float] = field(default_factory=dict)
    include_scores: dict[str, float] = field(default_factory=dict)
    option_scores: dict[str, dict[str, float]] = field(default_factory=dict)

    def with_dynamic(
        self,
        values: Mapping[str, Any],
        *,
        confidences: Mapping[str, float] | None = None,
        option_scores: Mapping[str, Mapping[str, float]] | None = None,
    ) -> PropertyIntent:
        """Return a new `PropertyIntent` with matched dynamic option values and scores merged in."""
        merged_values = dict(self.values)
        for key, value in values.items():
            if value is not None:
                merged_values[key] = value
        merged_confidences = {**self.confidences, **(confidences or {})}
        merged_option_scores = {
            **self.option_scores,
            **{k: dict(v) for k, v in (option_scores or {}).items()},
        }
        resolved_keys = set(values) | set(option_scores or ())
        return PropertyIntent(
            values=merged_values,
            dynamic_props=self.dynamic_props - resolved_keys,
            confidences=merged_confidences,
            include_scores=dict(self.include_scores),
            option_scores=merged_option_scores,
        )

    @classmethod
    def from_response(
        cls,
        response: SystemOneResponse,
        *,
        include_threshold: float = INCLUDE_THRESHOLD,
        choice_threshold: float = CHOICE_THRESHOLD,
    ) -> PropertyIntent:
        """Convert a `SystemOneResponse` into a `PropertyIntent` without mutating `response`."""
        values: dict[str, Any] = {}
        dynamic_props: set[str] = set()
        confidences: dict[str, float] = {}
        include_scores: dict[str, float] = {}
        option_scores: dict[str, dict[str, float]] = {}

        # Track optional properties declared via include_<name> gates.
        included_names: set[str] = set()
        for q_name, noul_ans in response.noul_answers.items():
            if not q_name.startswith('include_'):
                continue
            prop_name = q_name[len('include_'):]
            include_scores[prop_name] = noul_ans.noul
            if noul_ans.is_yes(include_threshold):
                included_names.add(prop_name)

        # Decode choice answers for both included optional properties and required properties.
        for prop_name, choice_ans in response.choice_answers.items():
            best_raw = choice_ans.best_choice()
            if best_raw is not None:
                confidences[prop_name] = best_raw.confidence
            if prop_name in include_scores and prop_name not in included_names:
                continue
            best = choice_ans.best_choice(confidence_threshold=choice_threshold)
            if best is not None:
                values[prop_name] = best.name

        # Decode extractive span answers for included or required span properties.
        for prop_name, span_ans in response.span_answers.items():
            confidences[prop_name] = span_ans.confidence
            if prop_name in include_scores and prop_name not in included_names:
                continue
            extracted = span_ans.value(SPAN_THRESHOLD)
            if extracted is not None:
                values[prop_name] = extracted

        # Decode multi-option noul groups (e.g. rooms_<area_id>) or mark active include gates as dynamic.
        for prop_name in included_names:
            if prop_name in response.choice_answers or prop_name in response.span_answers:
                continue
            prefix = f'{prop_name}_'
            sub_nouls = {
                q_name[len(prefix):]: noul_ans
                for q_name, noul_ans in response.noul_answers.items()
                if q_name.startswith(prefix) and not q_name.startswith('include_')
            }
            if sub_nouls:
                option_scores[prop_name] = {opt: ans.noul for opt, ans in sub_nouls.items()}
                values[prop_name] = [opt for opt, ans in sub_nouls.items() if ans.is_yes(include_threshold)]
            else:
                dynamic_props.add(prop_name)

        return cls(
            values=values,
            dynamic_props=frozenset(dynamic_props),
            confidences=confidences,
            include_scores=include_scores,
            option_scores=option_scores,
        )


class Entity(ABC):
    """
    The base for every entity type. A subclass declares its Home Assistant domain and its properties.

    This class reads the entity once (fetch), takes every readable property's value from that read by its
    path (read, describe), builds the model's questions from the writable properties and turns the answers
    or decoded `PropertyIntent` into values (questions, parse, parse_intent, resolve_values), then writes
    those values with one service call per service (calls, write), and can best-effort undo writes (revert).

    Subclasses override fetch when their state is not one entity's state read (area lights, weather),
    calls when properties only make sense together (vacuum command and rooms), and resolve_values / revert
    for domain-specific relative adjustments and self-correction rollbacks.
    """

    domain: ClassVar[str]
    properties: ClassVar[list[Property]] = []

    def __init__(self, id: str, friendly_name: str, area_id: str | None, ha_tools: HATools | None):
        self.id = id
        self.friendly_name = friendly_name
        self.area_id = area_id
        self._hatools = ha_tools
        # Static capability metadata (modes, ranges, color modes) populated at catalog load for no-fetch writes.
        self.static_attrs: EntityData = {}

    @property
    def target_label(self) -> str:
        # how the entity is offered to the planner as a step's target
        return self.friendly_name

    @property
    def readable_properties(self) -> list[Property]:
        return [prop for prop in self.properties if Access.READ in prop.access]

    @property
    def writable_properties(self) -> list[Property]:
        return [prop for prop in self.properties if Access.WRITE in prop.access]

    def affected_entity_ids(self) -> frozenset[str]:
        """Return the physical entity IDs mutated when this entity is written."""
        return frozenset({self.id})

    def dynamic_option_candidates(self, data: EntityData) -> dict[str, tuple[bool, dict[str, str]]]:
        """Return live dynamic option candidates as `{prop_name: (is_multi, {id: label})}`."""
        result: dict[str, tuple[bool, dict[str, str]]] = {}
        for prop in self.writable_properties:
            opts = prop.options
            if isinstance(opts, Enum) and callable(opts.values):
                candidates = opts.choices(data)
                if candidates:
                    result[prop.name] = (False, candidates)
            elif isinstance(opts, Multi) and callable(opts.values):
                candidates = opts._values(data)
                if candidates:
                    result[prop.name] = (True, candidates)
        return result

    async def fetch(self) -> EntityData:
        return json.loads(await self._hatools.state(self.id))

    # Reading

    def read(self, data: EntityData) -> dict[str, EntityValue]:
        values = {}
        for prop in self.readable_properties:
            value = at(prop.path)(data)
            if value is not None:
                values[prop.name] = prop.from_ha(value) if prop.from_ha else value
        return values

    def describe(self, data: EntityData) -> str:
        # the state as text for the model, such as "Lamp:\n\tpower on\n\tbrightness 50%."
        properties = {prop.name: prop for prop in self.readable_properties}
        parts = [f'{properties[name].description} {properties[name].format(value)}' for name, value in self.read(data).items()]
        joined = '\n\t'.join(parts)
        return f'{self.friendly_name}:' + (f'\n\t{joined}.' if parts else ' no state available.')

    def describe_compact(self, data: EntityData) -> str:
        """Format a single-line compact `key=value` state summary for the agentic scratchpad."""
        properties = {prop.name: prop for prop in self.readable_properties}
        parts = [f'{name}={properties[name].format(value)}' for name, value in self.read(data).items()]
        return f'{self.friendly_name}: {", ".join(parts)}' if parts else f'{self.friendly_name}: no state'

    def speak_questions(self) -> JsonChoices:
        """Return `speak_<prop>` noul questions for each readable property of this entity."""
        return {
            f'speak_{prop.name}': {
                'type': 'noul',
                'question': f'Should the assistant speak the {self._subject(prop)}?',
            }
            for prop in self.readable_properties
        }

    def parse_speak(self, response: SystemOneResponse) -> list[str]:
        """Extract the ordered property names whose `speak_<prop>` noul exceeds `INCLUDE_THRESHOLD`."""
        selected: list[str] = []
        for qname in self.speak_questions():
            if not qname.startswith('speak_'):
                continue
            if qname in response.noul_answers and response.get_noul(qname, yes_confidence_threshold=INCLUDE_THRESHOLD):
                selected.append(qname.removeprefix('speak_'))
        return selected

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render the selected readable properties into a deterministic natural spoken sentence."""
        values = self.read(data)
        if not values:
            return f"I don't have the current state for {self.friendly_name}."
        chosen = [name for name in props if name in values] if props else list(values)
        if not chosen:
            chosen = list(values)
        prop_by_name = {prop.name: prop for prop in self.readable_properties}
        parts: list[str] = []
        for name in chosen:
            prop = prop_by_name.get(name)
            label = prop.description if prop else name
            formatted = prop.format(values[name]) if prop else str(values[name])
            if name == 'power' and formatted in ('on', 'off'):
                parts.append(formatted)
            else:
                parts.append(f'{label} is {formatted}')
        if len(parts) == 1 and parts[0] in ('on', 'off'):
            return f'{self.friendly_name} is {parts[0]}.'
        if parts and parts[0] in ('on', 'off'):
            rest = ', '.join(parts[1:])
            return f'{self.friendly_name} is {parts[0]}, with {rest}.'
        return f'{self.friendly_name}: {", ".join(parts)}.'

    def describe_action(self, values: dict[str, EntityValue], data: EntityData, result: WriteResult) -> str:
        # concise natural summary of a performed write, used to build continuation context in streaming mode
        if result.speech:
            return result.speech
        return self._describe_action(values, data)

    def _describe_action(self, values: dict[str, EntityValue], data: EntityData) -> str:
        parts = [self._describe_property(prop, values[prop.name]) for prop in self.writable_properties if prop.name in values]
        return f'{self.friendly_name} {", ".join(parts)}' if parts else f'{self.friendly_name} updated'

    @staticmethod
    def _describe_property(prop: Property, value: EntityValue) -> str:
        if prop.name == 'power' and value in ('on', 'off'):
            return f'turned {value}'
        if isinstance(prop.options, Trigger):
            return prop.description
        return f'{prop.description} set to {prop.format(value)}'

    # The model

    def _asked(self, data: EntityData) -> dict[str, JsonChoices]:
        # each writable property's questions, leaving out those with nothing to choose from (no modes, no sources)
        asked = {}
        for prop in self.writable_properties:
            questions = prop.options.questions(prop.name, self._subject(prop), data)
            if questions or isinstance(prop.options, Trigger):
                asked[prop.name] = questions
        return asked

    def _subject(self, prop: Property) -> str:
        # each question names the entity, so the model can tell the steps' questions apart
        return f'{self.friendly_name} {prop.description}'

    def questions(self, data: EntityData | None = None) -> JsonChoices:
        # for each property: whether to change it, unless it is required, then the questions that pick its value
        effective_data = self.static_attrs if data is None else data
        questions: JsonChoices = {}
        asked = self._asked(effective_data)
        for prop in self.writable_properties:
            if prop.name not in asked:
                continue
            if not prop.required:
                include = (
                    f'Should {self.friendly_name} {prop.description}?' if isinstance(prop.options, Trigger)
                    else f'Does the command specify any {self._subject(prop)}?' if isinstance(prop.options, Multi)
                    else f'Does the command ask to change the {self._subject(prop)}?'
                )
                questions[f'include_{prop.name}'] = {'type': 'noul', 'question': include}
            questions |= asked[prop.name]
        return questions

    def parse(self, response: SystemOneResponse, data: EntityData) -> dict[str, EntityValue]:
        # the value of each property the model chose to change
        values = {}
        asked = self._asked(data)
        for prop in self.writable_properties:
            if prop.name not in asked:
                continue
            if not prop.required and not response.get_noul(f'include_{prop.name}', yes_confidence_threshold=INCLUDE_THRESHOLD):
                continue
            value = prop.options.parse(prop.name, response, data)
            if value is not None:
                values[prop.name] = value
        return values

    def report(self, response: SystemOneResponse, data: EntityData) -> list[str]:
        # one line per asked property: written (+), skipped (-) or unsure of its value (?), with the model's confidences
        values = self.parse(response, data)
        lines = []
        for prop in self.writable_properties:
            if prop.name not in self._asked(data):
                continue
            include = None if prop.required else response.get_noul(f'include_{prop.name}', yes_confidence_threshold=INCLUDE_THRESHOLD)
            included = include is None or bool(include)
            shown =''
            details = ['required' if include is None else f'include ({include.noul:4.0%})']

            if isinstance(prop.options, ChoiceOptions):
                choices = response[prop.name].choices if prop.name in response.choice_answers else []
                if choices:
                    best = max(choices, key=lambda choice: choice.confidence)
                    shown = self._report_choice(prop, best.name)
                    if included:
                        details.append(f'choice ({best.confidence:4.0%})')
            elif isinstance(prop.options, Text):
                span = response.span_answers.get(prop.name)
                if span is not None and span.text.strip():
                    shown = span.text.strip()
                    if included:
                        details.append(f'span ({span.confidence:4.0%})')
            elif isinstance(prop.options, Multi) and included:
                scores = sorted(
                    ((value, response[f'{prop.name}_{value}'].noul) for value in prop.options._values(data)),
                    key=lambda score: score[1], reverse=True,
                )
                details.append(', '.join(f'{value} {noul:.0%}' for value, noul in scores[:3]) + (', ...' if len(scores) > 3 else ''))

            if prop.name in values:
                mark = '+'
                if isinstance(prop.options, Multi):
                    shown = prop.format(values[prop.name])
            else:
                mark = '?' if included else '-'
            gap = '  ' if len(shown) >= 12 else ''
            lines.append(f'{prop.name:<14}{mark} {shown:<12}{gap}{"  ".join(details)}')
        return lines

    def _report_choice(self, prop: Property, key: str) -> str:
        # how report shows a choice key; an entity whose keys are hard to read overrides it
        return key

    def _coerce_property_value(self, prop: Property, raw: Any, data: EntityData) -> EntityValue | None:
        """Convert one raw property value (string choice key or typed value) into a valid `EntityValue`."""
        opts = prop.options
        if opts is None:
            return None
        if isinstance(opts, Trigger):
            return True if raw is True else None
        if isinstance(opts, Text):
            if isinstance(raw, str):
                cleaned = raw.strip()
                return cleaned if opts.valid(cleaned, data) else None
            return None
        if isinstance(opts, Multi):
            if isinstance(raw, (list, tuple)):
                items = [str(item) for item in raw]
                return items if opts.valid(items, data) else None
            return None
        if isinstance(opts, Bool):
            if isinstance(raw, bool):
                return raw
            if isinstance(raw, str) and raw in (opts.true, opts.false):
                return opts.convert(raw)
            return None
        if isinstance(opts, ChoiceOptions):
            value = raw
            if isinstance(raw, str):
                try:
                    value = opts.convert(raw)
                except (KeyError, ValueError):
                    return None
            return value if opts.valid(value, data) else None
        return None

    def resolve_values(self, raw_values: dict[str, Any], data: EntityData) -> dict[str, EntityValue]:
        """Convert and validate raw predicted values against live `data` into concrete writable values."""
        resolved: dict[str, EntityValue] = {}
        for prop in self.writable_properties:
            if prop.name not in raw_values:
                continue
            coerced = self._coerce_property_value(prop, raw_values[prop.name], data)
            if coerced is not None:
                resolved[prop.name] = coerced
        return resolved

    def parse_intent(self, intent: PropertyIntent, data: EntityData) -> dict[str, EntityValue]:
        """Resolve a decoded `PropertyIntent` against live `data` into concrete writable values."""
        raw = dict(intent.values)
        # Trigger properties carry no choice value: an active include score (or dynamic mark) means True.
        for prop in self.writable_properties:
            if isinstance(prop.options, Trigger) and prop.name not in raw:
                if intent.include_scores.get(prop.name, 0.0) > INCLUDE_THRESHOLD or prop.name in intent.dynamic_props:
                    raw[prop.name] = True
        return self.resolve_values(raw, data)

    def _format_intent_value(self, prop: Property, value: EntityValue, intent: PropertyIntent, data: EntityData) -> str:
        """Format a resolved property value for `report_intent()` matching `report()` display conventions."""
        if isinstance(prop.options, Multi):
            return prop.format(value)
        if isinstance(prop.options, Trigger):
            return ''
        if isinstance(prop.options, Levels):
            for level_name, (number, _) in prop.options.levels.items():
                if number == value:
                    return level_name
            return str(value)
        if isinstance(prop.options, Bool):
            return prop.options.format(value)
        raw_key = intent.values.get(prop.name)
        if isinstance(raw_key, str) and isinstance(prop.options, ChoiceOptions) and raw_key in prop.options.choices(data):
            return self._report_choice(prop, raw_key)
        return self._report_choice(prop, str(value))

    def report_intent(self, intent: PropertyIntent, data: EntityData) -> list[str]:
        """Format one diagnostic line per asked property from a `PropertyIntent`, mirroring `report()`."""
        values = self.parse_intent(intent, data)
        asked = self._asked(data)
        lines: list[str] = []
        for prop in self.writable_properties:
            if prop.name not in asked:
                continue
            inc_score = intent.include_scores.get(prop.name)
            included = (
                prop.required
                or prop.name in values
                or prop.name in intent.dynamic_props
                or (inc_score is not None and inc_score > INCLUDE_THRESHOLD)
            )
            shown = ''
            if prop.required:
                details = ['required']
            elif prop.name in values and prop.name not in intent.values and not isinstance(prop.options, Trigger):
                details = ['resolved']
            elif inc_score is not None:
                details = [f'include ({inc_score:4.0%})']
            else:
                details = ['include (100%)' if included else 'include (  0%)']

            if prop.name in values:
                mark = '+'
                shown = self._format_intent_value(prop, values[prop.name], intent, data)
            else:
                mark = '?' if included else '-'
                raw_key = intent.values.get(prop.name)
                if isinstance(raw_key, str) and isinstance(prop.options, ChoiceOptions):
                    shown = self._report_choice(prop, raw_key)

            if isinstance(prop.options, ChoiceOptions) and included:
                conf = intent.confidences.get(prop.name)
                if conf is not None:
                    details.append(f'choice ({conf:4.0%})')
            elif isinstance(prop.options, Text) and included:
                conf = intent.confidences.get(prop.name)
                if conf is not None:
                    details.append(f'span ({conf:4.0%})')
            elif isinstance(prop.options, Multi) and included:
                opt_scores = intent.option_scores.get(prop.name)
                if opt_scores:
                    scores = sorted(opt_scores.items(), key=lambda item: item[1], reverse=True)
                    details.append(
                        ', '.join(f'{opt} {score:.0%}' for opt, score in scores[:3])
                        + (', ...' if len(scores) > 3 else '')
                    )

            gap = '  ' if len(shown) >= 12 else ''
            lines.append(f'{prop.name:<14}{mark} {shown:<12}{gap}{"  ".join(details)}')
        return lines

    # Writing

    def calls(self, values: dict[str, EntityValue], data: EntityData) -> list[ServiceCall]:
        # one call per service, holding the fields of every property it writes, in the order the properties are declared
        # a call waits as long as the longest delay of the properties it writes
        grouped: dict[str, ServiceCall] = {}
        for prop in self.writable_properties:
            if prop.name not in values:
                continue
            value = values[prop.name]
            service = prop.service(value) if callable(prop.service) else prop.service
            call = grouped.setdefault(service, ServiceCall(service))
            call.delay = max(call.delay, prop.delay)
            if prop.field:
                call.data[prop.field] = prop.to_ha(value, data) if prop.to_ha else value
        return list(grouped.values())

    async def _run_calls(self, calls: list[ServiceCall]) -> Exception | None:
        # runs each service call in order, returning the first exception rather than failing the turn
        for index, call in enumerate(calls):
            domain = call.domain or self.domain
            entity_id = call.entity_id or self.id
            try:
                await self._hatools.call(domain=domain, service=call.service, entity_id=entity_id, data=call.data)
            except Exception as e:
                print(f'{entity_id} {domain}.{call.service} failed: {e}')
                return e
            if call.delay and index < len(calls) - 1 and not getattr(self._hatools, 'is_simulated', False):
                await asyncio.sleep(call.delay / 1000)
        return None

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
    ) -> WriteResult:
        if data is None:
            data = await self.fetch() if allow_fetch else self.static_attrs

        # keep only values this entity can write
        properties = {prop.name: prop for prop in self.writable_properties}
        values = {name: value for name, value in values.items() if name in properties and properties[name].options.valid(value, data)}
        calls = self.calls(values, data)
        if not calls:
            return WriteResult(False)

        # a refused call is reported instead of failing the turn
        return WriteResult(await self._run_calls(calls) is None)

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Best-effort undo a previous write from its pre-write snapshot; return True if a revert ran."""
        return False


class Entities:
    def __init__(self, entities: dict[str, Entity] | None = None):

        # map entity ID to object
        self.entities: dict[str, Entity] = entities or {}

    def __getitem__(self, id: str) -> Entity:
        return self.entities[id]

    def __setitem__(self, id: str, entity: Entity):
        self.entities[id] = entity

    def __delitem__(self, id: str):
        del self.entities[id]

    def __len__(self) -> int:
        return len(self.entities)

    def __contains__(self, id: object) -> bool:
        return id in self.entities

    def __iter__(self) -> Iterator[Entity]:
        return iter(self.entities.values())

    def in_area(self, area_id: str) -> 'Entities':
        # subset of entities that are in the given area
        return Entities({
            id: entity for id, entity in self.entities.items() if entity.area_id == area_id
        })
