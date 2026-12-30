"""Derive exact-house 3-Stage Cascade training datasets directly from shared `OracleEpisode` bundles.

Consumes the exact same `OracleEpisode` train/val/test splits used by Agentic Loop
(`dataset_bundle.pt`) and replays each episode against `SimulatedHATools` to emit:
- `CascadeEntityExample`: Stage 2 multi-entity selection targets (`0..N` entity IDs or empty = `none`)
- `CascadeActionExample`: Stage 3 state-aware action targets with compressed `H:/Q:/G:` + peer `G:` context
  and `is_status_query` supervision (writes, writable status queries, conditional-false no-ops, and peer no-ops)
- `ReadoutSelector` (`SpeakStateExample`) negatives: all-False `speak_*` targets for `answer`-ending weather/comparison queries
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass
import io
from pathlib import Path
import re
from typing import Any

import torch

from nano_voice_agent.entities.entity import Entity, EntityData, Entities
from nano_voice_agent.runtime.agentic.types import format_agentic_entity_texts
from nano_voice_agent.runtime.cascade.types import (
    CASCADE_CONTEXT_MODE,
    STATUS_QUERY_QUESTION_NAME,
    format_cascade_action_context,
    format_cascade_entity_context,
    format_cascade_speak_context,
)
from nano_voice_agent.sim.ha_sim import SimulatedHATools
from nano_voice_agent.training.agentic.data_gen import OracleEpisode, SpeakStateExample

_PRONOUN_CONSEQUENT_RE = re.compile(r'\b(it|them|that|those)\b', re.IGNORECASE)
_GENERIC_CURRENT_PROMPTS: tuple[str, ...] = (
    "what's the weather like right now?",
    'how is the weather outside?',
    "what's the current weather?",
    'tell me the weather',
    "how's the weather today?",
    'what is it like outside right now?',
    'give me the current weather report',
    'weather?',
)
_GENERIC_HOURLY_PROMPTS: tuple[str, ...] = (
    "what's the hourly forecast?",
    'give me the hourly weather forecast',
    'what is the weather forecast for the next few hours?',
    'how does the weather look over the next several hours?',
    'read me the hourly forecast',
    "what's the forecast for the rest of today?",
)
_GENERIC_DAILY_PROMPTS: tuple[str, ...] = (
    "what's the daily forecast?",
    'give me the daily weather forecast',
    "what's the weather forecast for this week?",
    'what is the forecast for tomorrow and the rest of the week?',
    'read me the daily forecast',
    "how's the weather looking for the next couple days?",
)


@dataclass(frozen=True)
class CascadeEntityExample:
    """One supervised Stage 2 example (`context -> 0..N exact-house entity IDs`)."""

    context: str
    target_entity_ids: tuple[str, ...]
    entity_texts: Mapping[str, str]
    family: str
    source: str = 'sim'


@dataclass(frozen=True)
class CascadeActionExample:
    """One supervised Stage 3 example with live target + peer `G:` state and `is_status_query`."""

    context: str
    questions: dict[str, Any]
    targets: dict[str, Any]
    entity_id: str
    entity_domain: str
    is_status_query: bool
    family: str
    source: str = 'sim'


@dataclass
class CascadeDatasetBundle:
    """Aligned train/val/test Cascade datasets plus shared `OracleEpisode` splits and `ReadoutSelector` negatives."""

    train_entity: list[CascadeEntityExample]
    train_action: list[CascadeActionExample]
    train_speak_neg: list[SpeakStateExample]
    val_entity: list[CascadeEntityExample]
    val_action: list[CascadeActionExample]
    val_speak_neg: list[SpeakStateExample]
    test_entity: list[CascadeEntityExample]
    test_action: list[CascadeActionExample]
    test_speak_neg: list[SpeakStateExample]
    entity_texts: dict[str, str]
    area_names: dict[str, str]


def _build_name_lookup(entities: Entities, catalog: Any | None) -> list[tuple[str, str]]:
    """Build `(lowercased_phrase, entity_id)` pairs sorted longest-first for consequent-clause resolution."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(phrase: str, eid: str) -> None:
        cleaned = re.sub(r'\s+', ' ', (phrase or '').strip().lower())
        if len(cleaned) < 3 or (cleaned, eid) in seen:
            return
        seen.add((cleaned, eid))
        pairs.append((cleaned, eid))

    for ent in entities:
        _add(ent.friendly_name, ent.id)

    if catalog is not None:
        for spec in getattr(catalog, 'entities', ()):
            eid = str(getattr(spec, 'entity_id', ''))
            if eid not in entities:
                continue
            _add(str(getattr(spec, 'friendly_name', '')), eid)
            for alias in getattr(spec, 'aliases', ()):
                _add(str(alias), eid)
        for area in getattr(catalog, 'areas', ()):
            aid = str(getattr(area, 'area_id', ''))
            if aid in entities:
                aname = str(getattr(area, 'name', ''))
                _add(f'{aname} lights', aid)
                _add(f'{aname} light', aid)

    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def _infer_conditional_consequent_entity(
    command: str,
    condition_entity_id: str,
    name_lookup: Sequence[tuple[str, str]],
) -> str | None:
    """Resolve the second entity named in a `conditional_false` consequent clause so Stage 2 labels stay consistent."""
    # Extract consequent clause after the first comma (or `then`).
    tail = ''
    if ',' in command:
        tail = command.split(',', 1)[1].strip()
    elif ' then ' in command.lower():
        idx = command.lower().index(' then ')
        tail = command[idx + 6 :].strip()
    if not tail:
        return None

    low_tail = f' {re.sub(r"[^a-z0-9 ]+", " ", tail.lower())} '
    low_tail = re.sub(r'\s+', ' ', low_tail)
    for phrase, eid in name_lookup:
        if eid == condition_entity_id:
            continue
        if f' {phrase} ' in low_tail:
            return eid

    # Pronoun-only consequent ("put it in sleep mode") refers back to the condition entity.
    if _PRONOUN_CONSEQUENT_RE.search(tail):
        return None
    return None


def _noop_action_targets(entity: Entity, questions: Mapping[str, Any], *, is_status_query: bool) -> dict[str, Any]:
    """Build Stage 3 ground-truth targets representing either a status query or a clean no-op."""
    targets: dict[str, Any] = {STATUS_QUERY_QUESTION_NAME: bool(is_status_query)}
    for qname, qspec in questions.items():
        if qspec.get('type') == 'noul':
            targets[qname] = False
        elif qspec.get('type') == 'span':
            targets[qname] = ''
    # Vacuum requires an explicit `command` choice; `'none'` encodes no write.
    if entity.domain == 'vacuum' and 'command' in questions:
        choices = questions['command'].get('choices') or {}
        if 'none' in choices:
            targets['command'] = 'none'
    return targets


def _derive_single_episode_sync(
    episode: OracleEpisode,
    entities: Entities,
    entity_texts: Mapping[str, str],
    name_lookup: Sequence[tuple[str, str]],
    fetched_map: Mapping[str, EntityData],
) -> tuple[CascadeEntityExample, list[CascadeActionExample], list[SpeakStateExample]]:
    """Convert one `OracleEpisode` + pre-fetched initial entity states into Cascade Stage 2/3 & Speak negatives."""
    cmd = episode.scenario.command
    history = episode.scenario.history
    entity_ctx = format_cascade_entity_context(cmd, history)

    # 1. Determine ordered unique target entities for Stage 2 without leaking hidden state on area_filter_action.
    step_entities: list[str] = []
    set_targets_by_id: dict[str, dict[str, Any]] = {}
    speak_entity_ids: set[str] = set()
    get_entity_ids: list[str] = []
    has_answer = any(s.op == 'answer' for s in episode.oracle_steps)

    for step in episode.oracle_steps:
        if step.entity_id and step.entity_id in entities:
            if step.entity_id not in step_entities:
                step_entities.append(step.entity_id)
            if step.op == 'set_state':
                # Merge multiple sequential writes to the same entity if any exist.
                merged = dict(set_targets_by_id.get(step.entity_id) or {})
                merged.update(step.property_targets)
                set_targets_by_id[step.entity_id] = merged
            elif step.op == 'speak_state':
                speak_entity_ids.add(step.entity_id)
            elif step.op == 'get_state':
                if step.entity_id not in get_entity_ids:
                    get_entity_ids.append(step.entity_id)

    if episode.family == 'area_filter_action' and get_entity_ids:
        # Stage 2 sees only text, so supervise only the named area entity (not the hidden-state child light).
        stage2_targets = [get_entity_ids[0]]
    elif episode.family == 'conditional_false' and len(step_entities) == 1:
        # Match conditional_true by also naming the consequent entity from the text after the comma.
        consequent_eid = _infer_conditional_consequent_entity(cmd, step_entities[0], name_lookup)
        stage2_targets = [step_entities[0], consequent_eid] if consequent_eid else [step_entities[0]]
    else:
        stage2_targets = list(step_entities)

    entity_ex = CascadeEntityExample(
        context=entity_ctx,
        target_entity_ids=tuple(stage2_targets),
        entity_texts=entity_texts,
        family=episode.family,
        source=episode.source,
    )

    # 2. Build Stage 3 action examples for every writable selected entity, injecting peer G: states.
    action_examples: list[CascadeActionExample] = []
    compact_by_id: dict[str, str] = {}
    for eid in stage2_targets:
        if eid in fetched_map and eid in entities:
            compact_by_id[eid] = entities[eid].describe_compact(fetched_map[eid])

    for eid in stage2_targets:
        if eid not in entities or eid not in fetched_map:
            continue
        ent = entities[eid]
        if not ent.writable_properties:
            continue
        data = fetched_map[eid]
        questions = ent.questions(data)
        if not questions:
            continue
        compact = compact_by_id[eid]
        peers = [compact_by_id[other] for other in stage2_targets if other != eid and other in compact_by_id]
        act_ctx = format_cascade_action_context(cmd, ent.friendly_name, compact, history, peer_states=peers)

        if eid in set_targets_by_id:
            targets = dict(set_targets_by_id[eid])
            targets[STATUS_QUERY_QUESTION_NAME] = False
            action_examples.append(
                CascadeActionExample(
                    context=act_ctx,
                    questions=questions,
                    targets=targets,
                    entity_id=eid,
                    entity_domain=ent.domain,
                    is_status_query=False,
                    family=episode.family,
                    source=episode.source,
                )
            )
        elif eid in speak_entity_ids or (has_answer and eid in get_entity_ids):
            # Writable status query or writable entity queried for LLM comparison -> `is_status_query=True`.
            targets = _noop_action_targets(ent, questions, is_status_query=True)
            action_examples.append(
                CascadeActionExample(
                    context=act_ctx,
                    questions=questions,
                    targets=targets,
                    entity_id=eid,
                    entity_domain=ent.domain,
                    is_status_query=True,
                    family=episode.family,
                    source=episode.source,
                )
            )
        else:
            # Condition source entity, cross-entity match source, or conditional-false target -> clean no-op.
            if episode.family == 'area_filter_action':
                # Area entity in `area_filter_action` is not a clean Cascade single-step write; skip noisy label.
                continue
            targets = _noop_action_targets(ent, questions, is_status_query=False)
            action_examples.append(
                CascadeActionExample(
                    context=act_ctx,
                    questions=questions,
                    targets=targets,
                    entity_id=eid,
                    entity_domain=ent.domain,
                    is_status_query=False,
                    family=episode.family,
                    source=episode.source,
                )
            )

    # 3. Emit all-False ReadoutSelector negatives for speakable entities routed to LLM (`answer`).
    speak_neg_examples: list[SpeakStateExample] = []
    if has_answer:
        for eid in stage2_targets:
            if eid not in entities:
                continue
            ent = entities[eid]
            speak_qs = ent.speak_questions()
            if not speak_qs:
                continue
            speak_ctx = format_cascade_speak_context(cmd, ent.friendly_name, history)
            speak_neg_examples.append(
                SpeakStateExample(
                    context=speak_ctx,
                    questions=speak_qs,
                    targets={qname: False for qname in speak_qs},
                    family=f'{episode.family}_neg_speak',
                    source=episode.source,
                )
            )

    return entity_ex, action_examples, speak_neg_examples


def derive_cascade_datasets(
    episodes: Sequence[OracleEpisode],
) -> tuple[list[CascadeEntityExample], list[CascadeActionExample], list[SpeakStateExample], dict[str, str], dict[str, str]]:
    """Derive exact-house Cascade Stage 2, Stage 3, and `ReadoutSelector`-negative datasets from `OracleEpisode`s."""

    async def _run_all() -> tuple[
        list[CascadeEntityExample],
        list[CascadeActionExample],
        list[SpeakStateExample],
        dict[str, str],
        dict[str, str],
    ]:
        entity_examples: list[CascadeEntityExample] = []
        action_examples: list[CascadeActionExample] = []
        speak_neg_examples: list[SpeakStateExample] = []
        shared_entity_texts: dict[str, str] = {}
        shared_area_names: dict[str, str] = {}
        name_lookup: list[tuple[str, str]] = []

        if episodes:
            first_ep = episodes[0]
            with contextlib.redirect_stdout(io.StringIO()):
                tmp_sim = SimulatedHATools(first_ep.scenario.initial_states, first_ep.scenario.forecasts)
                tmp_ents = first_ep.home.build_entities(tmp_sim)
                shared_area_names = dict(first_ep.home.area_names)
                shared_entity_texts = format_agentic_entity_texts(
                    tmp_ents,
                    shared_area_names,
                    context_mode=CASCADE_CONTEXT_MODE,
                )
                name_lookup = _build_name_lookup(tmp_ents, getattr(first_ep.home, 'catalog', None))
                if 'harness.timer' in tmp_ents:
                    timers = tmp_ents['harness.timer']._timers
                    while timers.cancel_next() is not None:
                        pass

        for ep in episodes:
            sim = SimulatedHATools(
                ep.scenario.initial_states,
                ep.scenario.forecasts,
                faults=ep.scenario.faults,
                valid_vacuum_areas=ep.scenario.valid_vacuum_areas,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                ents = ep.home.build_entities(sim)
            try:
                # Determine which entities need initial live state fetched (including conditional_false consequents).
                needed: list[str] = []
                for step in ep.oracle_steps:
                    if step.entity_id and step.entity_id in ents and step.entity_id not in needed:
                        needed.append(step.entity_id)
                if ep.family == 'conditional_false' and len(needed) == 1:
                    cons = _infer_conditional_consequent_entity(ep.scenario.command, needed[0], name_lookup)
                    if cons and cons in ents and cons not in needed:
                        needed.append(cons)

                fetched: dict[str, EntityData] = {}
                if needed:
                    datas = await asyncio.gather(*(ents[eid].fetch() for eid in needed))
                    fetched = dict(zip(needed, datas))

                ent_ex, act_exs, sp_negs = _derive_single_episode_sync(
                    ep,
                    ents,
                    shared_entity_texts,
                    name_lookup,
                    fetched,
                )
                entity_examples.append(ent_ex)
                action_examples.extend(act_exs)
                speak_neg_examples.extend(sp_negs)
            finally:
                if 'harness.timer' in ents:
                    with contextlib.redirect_stdout(io.StringIO()):
                        timers = ents['harness.timer']._timers
                        while timers.cancel_next() is not None:
                            pass

        return entity_examples, action_examples, speak_neg_examples, shared_entity_texts, shared_area_names

    return asyncio.run(_run_all())


def augment_speak_examples_with_answer_negatives(
    speak_examples: Sequence[SpeakStateExample],
    speak_neg_examples: Sequence[SpeakStateExample],
    episodes: Sequence[OracleEpisode],
    *,
    neg_repeat: int = 4,
    include_generic_forecast_positives: bool = True,
) -> list[SpeakStateExample]:
    """Combine standard `ReadoutSelector` positives with LLM-answer negatives and generic forecast positives."""
    combined = list(speak_examples)

    # Oversample rare `answer`-ending weather/comparison negatives so ReadoutSelector learns clean LLM escalation.
    for _ in range(max(1, int(neg_repeat))):
        combined.extend(speak_neg_examples)

    # Add generic hourly/daily forecast positives matching the exact house weather entities if present.
    if include_generic_forecast_positives and episodes:
        first_ep = episodes[0]
        with contextlib.redirect_stdout(io.StringIO()):
            sim = SimulatedHATools(first_ep.scenario.initial_states, first_ep.scenario.forecasts)
            # Only weather entities are inspected here; skip timer task creation so sync callers need no event loop.
            ents = first_ep.home.catalog.build_entities(sim, include_timer=False)
        try:
            for ent in ents:
                if ent.domain != 'weather':
                    continue
                qs = ent.speak_questions()
                if 'speak_temperature' in qs and 'speak_cloudiness' in qs:
                    for prompt in _GENERIC_CURRENT_PROMPTS:
                        combined.append(
                            SpeakStateExample(
                                context=format_cascade_speak_context(prompt, ent.friendly_name),
                                questions=qs,
                                targets={
                                    'speak_temperature': True,
                                    'speak_feels_like': True,
                                    'speak_rain': True,
                                    'speak_cloudiness': True,
                                },
                                family='generic_weather_current',
                                source='sim',
                            )
                        )
                elif 'speak_hourly' in qs:
                    for prompt in _GENERIC_HOURLY_PROMPTS:
                        combined.append(
                            SpeakStateExample(
                                context=format_cascade_speak_context(prompt, ent.friendly_name),
                                questions=qs,
                                targets={'speak_hourly': True},
                                family='generic_weather_hourly',
                                source='sim',
                            )
                        )
                elif 'speak_daily' in qs:
                    for prompt in _GENERIC_DAILY_PROMPTS:
                        combined.append(
                            SpeakStateExample(
                                context=format_cascade_speak_context(prompt, ent.friendly_name),
                                questions=qs,
                                targets={'speak_daily': True},
                                family='generic_weather_daily',
                                source='sim',
                            )
                        )
        finally:
            if 'harness.timer' in ents:
                with contextlib.redirect_stdout(io.StringIO()):
                    timers = ents['harness.timer']._timers
                    while timers.cancel_next() is not None:
                        pass

    return combined


def load_or_build_cascade_bundle(
    agentic_bundle_path: Path,
    *,
    cache_path: Path | None = None,
    force_rebuild: bool = False,
) -> tuple[CascadeDatasetBundle, dict[str, Any]]:
    """Derive (or load cached) Cascade datasets directly from an Agentic `dataset_bundle.pt`."""
    agentic_raw = torch.load(agentic_bundle_path, map_location='cpu', weights_only=False)
    if cache_path is not None and cache_path.is_file() and not force_rebuild:
        cached = torch.load(cache_path, map_location='cpu', weights_only=False)
        if isinstance(cached, CascadeDatasetBundle):
            return cached, agentic_raw

    tr_e, tr_a, tr_sn, entity_texts, area_names = derive_cascade_datasets(agentic_raw['train_eps'])
    va_e, va_a, va_sn, _, _ = derive_cascade_datasets(agentic_raw['val_eps'])
    te_e, te_a, te_sn, _, _ = derive_cascade_datasets(agentic_raw['test_eps'])

    bundle = CascadeDatasetBundle(
        train_entity=tr_e,
        train_action=tr_a,
        train_speak_neg=tr_sn,
        val_entity=va_e,
        val_action=va_a,
        val_speak_neg=va_sn,
        test_entity=te_e,
        test_action=te_a,
        test_speak_neg=te_sn,
        entity_texts=entity_texts,
        area_names=area_names,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bundle, cache_path)
    return bundle, agentic_raw


def summarize_cascade_bundle(bundle: CascadeDatasetBundle) -> dict[str, Any]:
    """Return concise split and class-balance statistics for logging and MLOps manifests."""
    def _ent_stats(rows: Sequence[CascadeEntityExample]) -> dict[str, Any]:
        counts = Counter(len(r.target_entity_ids) for r in rows)
        return {
            'total': len(rows),
            'none': counts.get(0, 0),
            'single': counts.get(1, 0),
            'multi': sum(v for k, v in counts.items() if k >= 2),
        }

    def _act_stats(rows: Sequence[CascadeActionExample]) -> dict[str, Any]:
        status_n = sum(1 for r in rows if r.is_status_query)
        noop_n = sum(
            1
            for r in rows
            if not r.is_status_query
            and not any(v for k, v in r.targets.items() if k != STATUS_QUERY_QUESTION_NAME and v not in (False, '', 'none'))
        )
        return {
            'total': len(rows),
            'writes': len(rows) - status_n - noop_n,
            'status_queries': status_n,
            'noops': noop_n,
        }

    return {
        'catalog_entities': len(bundle.entity_texts),
        'train_entity': _ent_stats(bundle.train_entity),
        'val_entity': _ent_stats(bundle.val_entity),
        'test_entity': _ent_stats(bundle.test_entity),
        'train_action': _act_stats(bundle.train_action),
        'val_action': _act_stats(bundle.val_action),
        'test_action': _act_stats(bundle.test_action),
        'train_speak_neg': len(bundle.train_speak_neg),
        'val_speak_neg': len(bundle.val_speak_neg),
        'test_speak_neg': len(bundle.test_speak_neg),
    }
