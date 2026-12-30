"""Stage 2 incremental log curation & augmentation: blind sharding, diffing, sim verification, and snapshot commit."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nano_voice_agent.training.common.dataset import read_jsonl, write_jsonl
from nano_voice_agent.training.trigger.splits import VALID_SPLITS, categorize_record, fuzzy_canonical_command
from nano_voice_agent.mlops.store import StageStore, git_short_sha, hash_file, utc_now_iso

from nano_voice_agent.config import DEMO_CATALOG_PATH, REPO_ROOT

DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parent / 'rubrics' / 'agentic_curate.md'
DEFAULT_VOICE_HARNESS_ROOT = REPO_ROOT
DEFAULT_HOUSE_CATALOG_PATH = DEMO_CATALOG_PATH

VALID_VERDICTS: frozenset[str] = frozenset({'accept', 'reject', 'escalate', 'harness_gap'})
VALID_GATES: frozenset[str] = frozenset({'execute_now', 'conversation', 'accidental', 'wait'})
VALID_OPS: frozenset[str] = frozenset({'get_state', 'set_state', 'speak_state', 'answer', 'stop'})
TERMINAL_OPS: frozenset[str] = frozenset({'stop', 'answer'})
ENTITY_REQUIRED_OPS: frozenset[str] = frozenset({'get_state', 'set_state', 'speak_state'})

DEFAULT_MAX_QUARANTINE_RATE = 0.25
DEFAULT_MIN_BATCH_FOR_ABORT = 8

# Provenance denylists: strip any runtime external LLM answer fields or events before curation.
_FORBIDDEN_PROVIDER_SUBSTRS: tuple[str, ...] = ('claude', 'anthropic', 'sonnet', 'opus', 'haiku', 'openai', 'gpt-')
_FORBIDDEN_EVENT_TYPES: frozenset[str] = frozenset({
    'claude', 'llm', 'llm_reply', 'answer', 'reply', 'assistant', 'tts', 'speak', 'speech',
})
_SAFE_EVENT_KEYS: frozenset[str] = frozenset({
    'type', 't_ms', 'ms', 'purpose', 'action', 'op', 'target', 'entity_id',
    'service', 'domain', 'ok', 'error', 'clause', 'partial', 'turn_end',
    'acted', 'dropped', 'hard_error', 'should_trigger', 'confidence', 'provider',
})
_TRIGGER_EVENT_TYPES: frozenset[str] = frozenset({'trigger', 'stream_trigger', 'agentic_trigger'})
_ENTITY_EVENT_TYPES: frozenset[str] = frozenset({
    'ha_call', 'step', 'stepper', 'agentic_step',
    'speak_state', 'agentic_speak_state', 'set_state', 'agentic_set_state', 'get_state',
})

_CONTINUATION_PREFIX_RE = re.compile(
    r'^\s*(to|at|for|by|until|in|on|into|from|with|and|or)\b',
    re.IGNORECASE,
)
_CONDITIONAL_CMD_RE = re.compile(r'\b(if|unless)\b', re.IGNORECASE)
_RAW_TOOL_ACTION_RE = re.compile(
    r'^\s*(?:set_state|get_state|speak_state|answer|stop)\s*(?:\(.*\))?\s*$',
    re.IGNORECASE | re.DOTALL,
)
_HIST_NONWORD_RE = re.compile(r'[^\w\s]')

# Reusable JSON Schemas for Python validation and `run_workflow` `agent(..., schema=...)` calls.
VERDICT_ITEM_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {
        'turn_id': {'type': 'string'},
        'verdict': {'type': 'string', 'enum': ['accept', 'reject', 'escalate', 'harness_gap']},
        'expected_gate': {'type': 'string', 'enum': ['execute_now', 'conversation', 'accidental', 'wait']},
        'reason': {'type': 'string'},
        'error_type': {'type': 'string'},
        'command': {'type': 'string'},
        'family': {'type': 'string'},
        'history': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'text': {'type': 'string'},
                    'actions': {'type': 'array', 'items': {'type': 'string'}},
                },
                'required': ['text', 'actions'],
            },
        },
        'oracle_steps': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'op': {'type': 'string', 'enum': ['get_state', 'set_state', 'speak_state', 'answer', 'stop']},
                    'entity_id': {'type': 'string'},
                    'property_targets': {'type': 'object'},
                },
                'required': ['op'],
            },
        },
        'expected_states': {'type': 'object'},
        'expected_spoken_substrings': {'type': 'array', 'items': {'type': 'string'}},
        'initial_state_overrides': {'type': 'object'},
        'worker_model': {'type': 'string'},
        'failure_types': {'type': 'array', 'items': {'type': 'string'}},
        'premature_prefix': {'type': 'string'},
    },
    'required': ['turn_id', 'verdict', 'reason', 'oracle_steps'],
}

SHARD_VERDICT_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {
        'verdicts': {
            'type': 'array',
            'items': VERDICT_ITEM_SCHEMA,
        },
    },
    'required': ['verdicts'],
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write UTF-8 JSON to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f'.{path.name}.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_forbidden_provider(value: Any) -> bool:
    """Return True if a provider or model string references external LLM/Claude/Anthropic."""
    text = str(value or '').strip().lower()
    return bool(text) and any(tok in text for tok in _FORBIDDEN_PROVIDER_SUBSTRS)


def _norm_hist_text(text: str) -> str:
    """Normalize history/command text for duplicate-echo comparison."""
    return ' '.join(_HIST_NONWORD_RE.sub('', text.lower()).split())


def _sanitize_history(raw_history: Any, *, command: str = '') -> list[dict[str, Any]]:
    """Extract clean `{text, actions}` history entries while dropping echoes, `user_utterance`, and raw tool calls."""
    if not isinstance(raw_history, list):
        return []
    norm_cmd = _norm_hist_text(command) if command else ''
    cleaned: list[dict[str, Any]] = []
    for item in raw_history:
        if isinstance(item, dict):
            text = str(item.get('text') or item.get('command') or '').strip()
            raw_actions = item.get('actions') or []
            if isinstance(raw_actions, str):
                actions = [raw_actions.strip()] if raw_actions.strip() else []
            elif isinstance(raw_actions, list):
                actions = [str(a).strip() for a in raw_actions if str(a).strip()]
            else:
                actions = []
        elif isinstance(item, str) and item.strip():
            text = item.strip()
            actions = []
        else:
            continue

        if not text:
            continue
        # Drop self-echo history entries matching the current command or tagged with `user_utterance`.
        if norm_cmd and _norm_hist_text(text) == norm_cmd:
            continue
        if any(a.lower() == 'user_utterance' for a in actions):
            continue

        # Strip raw tool-call syntax (e.g. `set_state(...)`, `speak_state(...)`, `get_state(...)`) from actions.
        clean_actions = [a for a in actions if not _RAW_TOOL_ACTION_RE.match(a)]
        cleaned.append({'text': text, 'actions': clean_actions})
    return cleaned


def _sanitize_events(raw_events: Any) -> list[dict[str, Any]]:
    """Summarize turn events while strictly stripping all external LLM/Claude events and reply text."""
    if not isinstance(raw_events, list):
        return []
    summary: list[dict[str, Any]] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get('type') or '').strip().lower()
        if ev_type in _FORBIDDEN_EVENT_TYPES:
            continue
        if _is_forbidden_provider(ev.get('provider')) or _is_forbidden_provider(ev.get('model')):
            continue

        # Copy only allow-listed structural telemetry fields; never forward answers, prompts, or replies.
        clean_ev: dict[str, Any] = {}
        for key in _SAFE_EVENT_KEYS:
            if key not in ev or ev[key] is None:
                continue
            val = ev[key]
            if isinstance(val, (str, int, float, bool)):
                clean_ev[key] = val
        if clean_ev:
            summary.append(clean_ev)
    return summary


def extract_turn_for_curation(raw_row: dict[str, Any]) -> dict[str, Any]:
    """Extract compact, Clean-Provenance-sanitized turn fields for Stage 2 curation and diffing."""
    if not isinstance(raw_row, dict):
        raise ValueError('raw_row must be a dict')

    # Resolve canonical day and turn_id across both Stage 1 ingest rows and raw voice-harness logs.
    at = str(raw_row.get('at') or '')
    day = str(raw_row.get('day') or (at[:10] if len(at) >= 10 else '')).strip()
    raw_tid = raw_row.get('turn_id') or raw_row.get('turn')
    if raw_tid:
        turn_id = str(raw_tid).strip()
    else:
        short_id = str(raw_row.get('id') or '').strip()
        turn_id = f'{day}/{short_id}' if (day and short_id) else short_id
    if not day and '/' in turn_id:
        day = turn_id.split('/', 1)[0]

    # Resolve transcript, command, source, and catalog hash without touching any external LLM/reply fields.
    transcript = str(
        raw_row.get('transcript')
        or raw_row.get('input')
        or raw_row.get('command')
        or raw_row.get('text')
        or ''
    ).strip()
    command = str(raw_row.get('command') or transcript).strip()
    harness = raw_row.get('harness') if isinstance(raw_row.get('harness'), dict) else {}
    source = str(raw_row.get('source') or harness.get('source') or '').strip()
    catalog_hash = str(raw_row.get('catalog_hash') or raw_row.get('catalog') or '').strip()
    raw_verdict = raw_row.get('verdict')
    verdict = str(raw_verdict).strip() if isinstance(raw_verdict, str) else None

    raw_events = raw_row.get('events_summary') if raw_row.get('events_summary') is not None else raw_row.get('events')
    return {
        'turn_id': turn_id,
        'day': day,
        'transcript': transcript,
        'command': command,
        'verdict': verdict,
        'source': source,
        'history': _sanitize_history(raw_row.get('history'), command=command),
        'catalog_hash': catalog_hash,
        'events_summary': _sanitize_events(raw_events),
    }


def extract_blind_turn(turn: dict[str, Any]) -> dict[str, Any]:
    """Strip all runtime model telemetry (`events_summary`, `verdict`, `source`) for zero-anchoring Phase 1 shards."""
    return {
        'turn_id': str(turn.get('turn_id') or ''),
        'day': str(turn.get('day') or ''),
        'transcript': str(turn.get('transcript') or ''),
        'command': str(turn.get('command') or ''),
        'history': list(turn.get('history') or []),
    }


def extract_actual_trace(turn: dict[str, Any]) -> dict[str, Any]:
    """Extract sanitized runtime telemetry stored separately from blind shards for deterministic diffing."""
    return {
        'turn_id': str(turn.get('turn_id') or ''),
        'day': str(turn.get('day') or ''),
        'command': str(turn.get('command') or ''),
        'verdict': turn.get('verdict'),
        'source': str(turn.get('source') or ''),
        'events_summary': list(turn.get('events_summary') or []),
    }


def infer_expected_gate(
    verdict: str,
    oracle_steps: list[dict[str, Any]],
    error_type: str = '',
) -> str:
    """Derive the canonical `TriggerGate` class (`execute_now|conversation|accidental|wait`) for a verdict."""
    if verdict == 'accept':
        if len(oracle_steps) == 1 and oracle_steps[0].get('op') == 'answer':
            return 'conversation'
        return 'execute_now'
    if verdict == 'harness_gap':
        return 'execute_now'
    et = (error_type or '').strip().lower()
    if et in ('truncated_utterance', 'incomplete'):
        return 'wait'
    if et in ('accidental_wake', 'background_chatter', 'stt_garbage'):
        return 'accidental'
    return 'accidental'


def _strict_prefix_remainder(full_text: str, prefix: str) -> str | None:
    """Return non-empty remainder text when `prefix` matches the start of `full_text` on a word boundary."""
    full = full_text.strip()
    pref = prefix.strip()
    if not pref or len(pref) >= len(full) or not full.lower().startswith(pref.lower()):
        return None
    rest = full[len(pref):]
    if rest and rest[0].isalnum():
        return None
    rem = rest.lstrip(' ,.;:!?-')
    return rem or None


def detect_premature_trigger(actual_trace: dict[str, Any]) -> str | None:
    """Detect premature mid-utterance `execute_now` triggers from sanitized runtime events.

    Returns the premature prefix string that should have been labeled `wait`, or None.
    """
    events = actual_trace.get('events_summary') or []
    full_cmd = str(actual_trace.get('command') or '').strip()
    if not events or not full_cmd:
        return None

    # Look for a mid-utterance `execute_now` on a strict prefix followed by continuation or stranded tail text.
    early_clauses: list[str] = []
    first_rem_lower = ''
    continuation_found = False
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get('type') or '').lower()
        clause = str(ev.get('clause') or ev.get('partial') or '').strip()
        turn_end = ev.get('turn_end')
        action = str(ev.get('action') or '').lower()
        is_early_exec = (
            ev_type in ('trigger', 'stream_trigger', 'agentic_trigger', 'clause')
            and turn_end is False
            and action in ('execute_now', 'execute', '')
            and ev.get('should_trigger') is not False
            and ev.get('acted') is not False
        )
        if is_early_exec:
            rem = _strict_prefix_remainder(full_cmd, clause)
            if rem is not None and clause not in early_clauses:
                early_clauses.append(clause)
                if not first_rem_lower:
                    first_rem_lower = rem.lower()
                continue
        if early_clauses and clause and clause.lower() != early_clauses[0].lower():
            if _CONTINUATION_PREFIX_RE.match(clause) or (first_rem_lower and clause.lower() in first_rem_lower):
                continuation_found = True

    if not early_clauses:
        return None

    prefix = early_clauses[0]
    if continuation_found:
        return prefix

    # Fallback: single early clause whose unconsumed remainder starts with a continuation preposition/conjunction.
    rem = _strict_prefix_remainder(full_cmd, prefix)
    if rem and _CONTINUATION_PREFIX_RE.match(rem):
        return prefix
    return None


def diff_oracle_vs_actual(
    verdict_rec: dict[str, Any],
    actual_trace: dict[str, Any] | None,
) -> dict[str, Any]:
    """Deterministically diff a blind oracle verdict against sanitized runtime telemetry to tag concrete failures."""
    if not actual_trace or not isinstance(actual_trace, dict):
        return {'mismatch': False, 'failure_types': [], 'premature_prefix': None, 'actual_summary': {}}

    events = actual_trace.get('events_summary') or []
    verdict = str(verdict_rec.get('verdict') or '')
    expected_gate = str(verdict_rec.get('expected_gate') or infer_expected_gate(
        verdict, verdict_rec.get('oracle_steps') or [], verdict_rec.get('error_type') or ''
    ))
    oracle_steps = verdict_rec.get('oracle_steps') or []

    # Extract actual trigger decision (execution > accidental drop > wait/ignore), ops, and targets.
    executed_gate: str | None = None
    dropped_gate: str | None = None
    fallback_gate: str | None = None
    actual_ops: list[str] = []
    actual_entities: list[str] = []
    had_error = False
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get('type') or '').lower()
        if ev_type in _TRIGGER_EVENT_TYPES:
            act = str(ev.get('action') or '').strip().lower()
            if ev.get('dropped') is True or act == 'accidental':
                dropped_gate = 'accidental'
            elif act in ('execute_now', 'execute_prev', 'execute') and ev.get('should_trigger') is not False:
                executed_gate = 'execute_now'
            elif act == 'conversation' and ev.get('should_trigger') is not False:
                executed_gate = 'conversation'
            elif act:
                fallback_gate = act
        op = str(ev.get('op') or '').strip()
        if op in VALID_OPS:
            actual_ops.append(op)
        eid = str(ev.get('entity_id') or ev.get('target') or '').strip()
        if eid and (op in ENTITY_REQUIRED_OPS or ev_type in _ENTITY_EVENT_TYPES):
            if not actual_entities or actual_entities[-1] != eid:
                actual_entities.append(eid)
        if ev.get('ok') is False or ev.get('error') or ev.get('hard_error') is True:
            had_error = True

    actual_gate = executed_gate or dropped_gate or fallback_gate
    raw_verdict = str(actual_trace.get('verdict') or '').strip().lower()
    if actual_gate is None and raw_verdict in ('dropped', 'drop', 'ignored', 'wait'):
        actual_gate = 'wait'

    failure_types: list[str] = []
    premature_prefix = detect_premature_trigger(actual_trace)
    if premature_prefix:
        failure_types.append('trigger_premature')

    if verdict == 'accept':
        # 1. Trigger gate mismatches (`trigger_miss` / `trigger_wrong_class`).
        if actual_gate in ('wait', 'ignore', 'drop', 'accidental') and expected_gate in ('execute_now', 'conversation'):
            failure_types.append('trigger_miss')
        elif actual_gate == 'conversation' and expected_gate == 'execute_now':
            failure_types.append('trigger_wrong_class')
        elif actual_gate == 'execute_now' and expected_gate == 'conversation':
            failure_types.append('trigger_wrong_class')

        # 2. Stepper entity & op mismatches across the full trajectory.
        oracle_non_term = [s for s in oracle_steps if s.get('op') in ENTITY_REQUIRED_OPS]
        oracle_entities = [str(s.get('entity_id') or '') for s in oracle_non_term if s.get('entity_id')]
        oracle_ops = [str(s.get('op') or '') for s in oracle_non_term]
        actual_non_term_ops = [o for o in actual_ops if o in ENTITY_REQUIRED_OPS]

        if oracle_entities and actual_entities and set(oracle_entities) != set(actual_entities):
            failure_types.append('stepper_wrong_entity')
        elif not oracle_entities and actual_entities:
            failure_types.append('stepper_wrong_entity')

        if oracle_ops and actual_non_term_ops and oracle_ops[0] != actual_non_term_ops[0]:
            failure_types.append('stepper_wrong_op')
        elif oracle_ops and not actual_non_term_ops and 'answer' in actual_ops:
            failure_types.append('stepper_wrong_op')
        elif oracle_steps and oracle_steps[-1].get('op') == 'answer' and actual_ops and 'answer' not in actual_ops:
            failure_types.append('stepper_wrong_op')

        if had_error and not failure_types:
            failure_types.append('specialist_wrong_props')
    elif verdict == 'reject' and expected_gate == 'accidental':
        if actual_gate == 'execute_now' or actual_entities:
            failure_types.append('trigger_false_positive')

    dedup_types = list(dict.fromkeys(failure_types))
    return {
        'mismatch': bool(dedup_types),
        'failure_types': dedup_types,
        'premature_prefix': premature_prefix,
        'actual_summary': {
            'actual_gate': actual_gate,
            'actual_ops': actual_ops[:8],
            'actual_entities': actual_entities[:8],
            'had_error': had_error,
        },
    }


def _resolve_snapshot_dir(snapshot: dict[str, Any]) -> Path:
    """Resolve the filesystem directory of a committed snapshot record."""
    for key in ('path', 'dir', 'snapshot_dir', 'artifact_dir'):
        val = snapshot.get(key)
        if val:
            return Path(val)
    raise ValueError(f"Snapshot record is missing directory path: {snapshot!r}")


def _find_raw_turns_path(snapshot: dict[str, Any]) -> Path:
    """Locate the raw turns JSONL artifact inside a Stage 1 (`01_raw_ingest`) snapshot."""
    snap_dir = _resolve_snapshot_dir(snapshot)
    for name in ('raw_turns.jsonl', 'turns.jsonl', 'ingested.jsonl', 'raw.jsonl'):
        cand = snap_dir / name
        if cand.is_file():
            return cand
    jsonls = sorted(snap_dir.glob('*.jsonl'))
    if jsonls:
        return jsonls[0]
    raise FileNotFoundError(f'No raw turns JSONL found in Stage 1 snapshot directory {snap_dir}')


def _unwrap_cached_verdict(row: dict[str, Any]) -> dict[str, Any]:
    """Extract the normalized curated verdict dict from a `StageStore` verdict_cache row."""
    payload = row.get('payload')
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, dict):
        merged = dict(payload)
        for key in ('turn_id', 'verdict', 'reason', 'error_type', 'worker_model'):
            if key not in merged and row.get(key) is not None:
                merged[key] = row[key]
        return merged
    return dict(row)


def _validate_verdict_record(obj: Any, *, source: str) -> dict[str, Any]:
    """Strictly validate one verdict record from Phase 1, Phase 2, or augmented JSONL output."""
    if not isinstance(obj, dict):
        raise ValueError(f'Invalid verdict object in {source}: expected dict, got {type(obj).__name__}')

    turn_id = str(obj.get('turn_id') or '').strip()
    if not turn_id:
        raise ValueError(f'Verdict missing turn_id in {source}: {obj!r}')

    verdict = str(obj.get('verdict') or '').strip()
    if verdict not in VALID_VERDICTS:
        raise ValueError(f'Unknown verdict {verdict!r} for {turn_id!r} in {source}')

    reason = str(obj.get('reason') or '').strip()
    error_type = str(obj.get('error_type') or '').strip()
    if verdict in ('reject', 'harness_gap') and not reason:
        raise ValueError(f'{verdict} verdict missing reason for {turn_id!r} in {source}')

    command = str(obj.get('command') or '').strip()
    overrides = obj.get('initial_state_overrides')
    if overrides is None:
        overrides = {}
    elif not isinstance(overrides, dict):
        raise ValueError(f'initial_state_overrides must be dict for {turn_id!r} in {source}')

    # Validate oracle_steps strictly on `accept` verdicts.
    raw_steps = obj.get('oracle_steps')
    steps: list[dict[str, Any]] = []
    if verdict == 'accept':
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError(f'Accept verdict missing non-empty oracle_steps for {turn_id!r} in {source}')
        for idx, step in enumerate(raw_steps):
            if not isinstance(step, dict):
                raise ValueError(f'oracle_steps[{idx}] must be an object for {turn_id!r} in {source}')
            op = str(step.get('op') or '').strip()
            if op not in VALID_OPS:
                raise ValueError(f'oracle_steps[{idx}] has unknown op {op!r} for {turn_id!r} in {source}')

            is_last = idx == len(raw_steps) - 1
            if op in TERMINAL_OPS and not is_last:
                raise ValueError(f'Terminal op {op!r} must be final step for {turn_id!r} in {source}')

            clean_step: dict[str, Any] = {'op': op}
            if op in ENTITY_REQUIRED_OPS:
                eid = str(step.get('entity_id') or '').strip()
                if not eid:
                    raise ValueError(f'oracle_steps[{idx}] op={op!r} missing entity_id for {turn_id!r} in {source}')
                clean_step['entity_id'] = eid
            if 'property_targets' in step and step['property_targets'] is not None:
                if not isinstance(step['property_targets'], dict):
                    raise ValueError(f'oracle_steps[{idx}].property_targets must be dict for {turn_id!r} in {source}')
                if op in ('set_state', 'speak_state'):
                    clean_step['property_targets'] = dict(step['property_targets'])
            elif op in ('set_state', 'speak_state'):
                clean_step['property_targets'] = {}
            steps.append(clean_step)

        if steps[-1]['op'] not in TERMINAL_OPS:
            raise ValueError(
                f"Accept oracle_steps must end in a terminal op ({sorted(TERMINAL_OPS)}), "
                f"got {steps[-1]['op']!r} for {turn_id!r} in {source}"
            )

        # Reject structurally malformed accept trajectories: bare stop, unconditional silent fetch, and double reply.
        op_seq = tuple(s['op'] for s in steps)
        if op_seq == ('stop',):
            raise ValueError(f'Accept oracle_steps cannot be bare [stop] for {turn_id!r} in {source}')
        if (
            len(op_seq) >= 2
            and op_seq[-1] == 'stop'
            and all(op == 'get_state' for op in op_seq[:-1])
            and not (overrides or _CONDITIONAL_CMD_RE.search(command))
        ):
            raise ValueError(
                f'Accept oracle_steps cannot silently get_state->stop without a conditional override/clause '
                f'for {turn_id!r} in {source}'
            )
        if 'speak_state' in op_seq and op_seq[-1] == 'answer':
            raise ValueError(
                f'Accept oracle_steps cannot combine speak_state with terminal answer (double reply) '
                f'for {turn_id!r} in {source}'
            )

    raw_gate = str(obj.get('expected_gate') or '').strip()
    expected_gate = raw_gate if raw_gate in VALID_GATES else infer_expected_gate(verdict, steps, error_type)
    if verdict == 'accept' and expected_gate in ('wait', 'accidental'):
        raise ValueError(
            f'Accept verdict cannot have expected_gate={expected_gate!r} for {turn_id!r} in {source}'
        )

    expected_states = obj.get('expected_states')
    if expected_states is None:
        expected_states = {}
    elif not isinstance(expected_states, dict):
        raise ValueError(f'expected_states must be dict for {turn_id!r} in {source}')

    spoken = obj.get('expected_spoken_substrings')
    if spoken is None:
        spoken = []
    elif not isinstance(spoken, list) or not all(isinstance(s, str) for s in spoken):
        raise ValueError(f'expected_spoken_substrings must be list[str] for {turn_id!r} in {source}')

    failure_types = obj.get('failure_types')
    clean_failures = [str(f) for f in failure_types if str(f).strip()] if isinstance(failure_types, list) else []

    out: dict[str, Any] = {
        'turn_id': turn_id,
        'command': command,
        'family': str(obj.get('family') or 'real_log').strip() or 'real_log',
        'verdict': verdict,
        'expected_gate': expected_gate,
        'reason': reason,
        'error_type': (
            ''
            if verdict == 'accept'
            else (error_type or ('harness_gap' if verdict == 'harness_gap' else ('rejected' if verdict == 'reject' else 'escalated')))
        ),
        'history': _sanitize_history(obj.get('history'), command=command),
        'oracle_steps': steps,
        'expected_states': dict(expected_states),
        'expected_spoken_substrings': list(spoken),
        'initial_state_overrides': dict(overrides),
        'worker_model': str(obj.get('worker_model') or '').strip(),
        'failure_types': clean_failures,
    }
    if obj.get('premature_prefix'):
        out['premature_prefix'] = str(obj['premature_prefix']).strip()
    if obj.get('capability_tag'):
        out['capability_tag'] = str(obj['capability_tag']).strip()
    if obj.get('source_kind'):
        out['source_kind'] = str(obj['source_kind']).strip()
    if obj.get('split'):
        out['split'] = str(obj['split']).strip()
    if obj.get('parent_turn_id'):
        out['parent_turn_id'] = str(obj['parent_turn_id']).strip()
    if obj.get('cluster_key'):
        out['cluster_key'] = str(obj['cluster_key']).strip()
    if obj.get('domain'):
        out['domain'] = str(obj['domain']).strip()
    if obj.get('pattern'):
        out['pattern'] = str(obj['pattern']).strip()
    if obj.get('category'):
        out['category'] = str(obj['category']).strip()
    return out


def _load_verdict_dirs(*directories: Path) -> dict[str, dict[str, Any]]:
    """Read `*.jsonl` verdict files across `directories` in order, overriding by `turn_id` before strict validation."""
    raw_by_id: dict[str, tuple[Any, str]] = {}
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob('*.jsonl')):
            for line_no, raw_line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                source = f'{path}:{line_no}'
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Malformed JSON in {source}: {exc}') from exc
                if not isinstance(parsed, dict):
                    raise ValueError(f'Invalid verdict object in {source}: expected dict, got {type(parsed).__name__}')
                turn_id = str(parsed.get('turn_id') or '').strip()
                if not turn_id:
                    raise ValueError(f'Verdict missing turn_id in {source}: {parsed!r}')
                raw_by_id[turn_id] = (parsed, source)
    return {
        tid: _validate_verdict_record(raw_obj, source=source)
        for tid, (raw_obj, source) in raw_by_id.items()
    }


def _load_verdict_dir(directory: Path) -> dict[str, dict[str, Any]]:
    """Read and strictly validate every `*.jsonl` verdict file in `directory`."""
    return _load_verdict_dirs(directory)


def _load_augmented_dir_with_sources(directory: Path) -> list[tuple[dict[str, Any], str]]:
    """Read and validate augmented JSONL files, returning `(validated_record, filename)` pairs."""
    if not directory.is_dir():
        return []
    valid: list[tuple[dict[str, Any], str]] = []
    seen_ids: set[str] = set()
    for path in sorted(directory.glob('*.jsonl')):
        for line_no, raw_line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
                validated = _validate_verdict_record(parsed, source=f'{path}:{line_no}')
            except (json.JSONDecodeError, ValueError):
                continue
            if validated['turn_id'] in seen_ids:
                continue
            seen_ids.add(validated['turn_id'])
            valid.append((validated, path.name))
    return valid


def _load_augmented_dir(directory: Path) -> list[dict[str, Any]]:
    """Read and validate augmented episode JSONL files, quarantining malformed items softly."""
    return [rec for rec, _ in _load_augmented_dir_with_sources(directory)]


def _normalize_split_name(raw: Any) -> str:
    sp = str(raw or '').strip().lower()
    if sp == 'golden_real':
        return 'test'
    return sp if sp in VALID_SPLITS else ''


def _resolve_fail_parent_turn_id(rec: Mapping[str, Any], filename: str = '') -> str | None:
    """Resolve the parent real `turn_id` (`YYYY-MM-DD/HHMMSS-xxxx`) for a `fail_*` sibling record."""
    explicit = str(rec.get('parent_turn_id') or '').strip()
    if explicit:
        return explicit
    reason = str(rec.get('reason') or '').strip()
    if reason.startswith('failure_sibling:'):
        cand = reason.split(':', 1)[1].strip()
        if cand:
            return cand
    if filename.startswith('fail_') and filename.endswith('.jsonl'):
        stem = filename[len('fail_'):-len('.jsonl')]
        if '_' in stem:
            return stem.replace('_', '/', 1)
    tid = str(rec.get('turn_id') or '').strip()
    if tid.startswith('fail_'):
        body = re.sub(r'_\d{3,}$', '', tid[len('fail_'):])
        if '_' in body:
            return body.replace('_', '/', 1)
    return None


def _assign_split_metadata(
    records: Sequence[dict[str, Any]],
    store: StageStore,
    *,
    track: str = 'agentic',
    val_pct: float = 10.0,
    test_pct: float = 10.0,
    seed: int = 42,
    force_splits: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, tuple[str, str]]]:
    """Fuzzy-cluster, 2-axis categorize, and persist sticky `(domain, pattern)`-stratified splits for real turns."""
    categories_by_cluster: dict[str, tuple[str, str]] = {}
    forced_clusters: dict[str, str] = {}
    forced_in = force_splits or {}
    priority = {'test': 3, 'val': 2, 'train': 1}

    precomputed: list[tuple[dict[str, Any], str, tuple[str, str]]] = []
    for idx, rec in enumerate(records):
        tid = str(rec.get('turn_id') or rec.get('id') or f'real_{idx}')
        ck = fuzzy_canonical_command(str(rec.get('command') or '')) or tid
        dom, pat = categorize_record(rec)
        # Prefer `accept` records when choosing the canonical category for a shared fuzzy cluster.
        if ck not in categories_by_cluster or rec.get('verdict') == 'accept':
            categories_by_cluster[ck] = (dom, pat)
        raw_force = forced_in.get(tid) or forced_in.get(ck)
        if raw_force:
            sp = _normalize_split_name(raw_force)
            if sp:
                prev = forced_clusters.get(ck)
                if prev is None or priority[sp] > priority[prev]:
                    forced_clusters[ck] = sp
        precomputed.append((rec, ck, (dom, pat)))

    train_pct = max(0.0, 100.0 - float(val_pct) - float(test_pct))
    cluster_splits = store.get_or_assign_splits(
        track,
        list(categories_by_cluster.keys()),
        ratios=(train_pct, float(val_pct), float(test_pct)),
        seed=seed,
        force_splits=forced_clusters or None,
        categories=categories_by_cluster,
    )

    annotated: list[dict[str, Any]] = []
    for rec, ck, (dom, pat) in precomputed:
        eff_dom, eff_pat = categories_by_cluster.get(ck, (dom, pat))
        sp = cluster_splits.get(ck, 'train')
        annotated.append({
            **rec,
            'split': sp,
            'cluster_key': ck,
            'domain': eff_dom,
            'pattern': eff_pat,
            'category': f'{eff_dom}:{eff_pat}',
        })
    return annotated, dict(cluster_splits), categories_by_cluster


def _bind_augmented_splits(
    aug_items: Sequence[tuple[dict[str, Any], str]],
    *,
    real_turn_splits: Mapping[str, str],
    cluster_splits: dict[str, str],
    store: StageStore,
    track: str = 'agentic',
    val_pct: float = 10.0,
    test_pct: float = 10.0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bind `cap_*` via sticky clustering and `fail_*` 1-to-1 to parent split, dropping cross-split fuzzy collisions."""
    cap_items: list[tuple[dict[str, Any], str, str, tuple[str, str]]] = []
    fail_items: list[tuple[dict[str, Any], str, str, tuple[str, str]]] = []

    for rec, fname in aug_items:
        tid = str(rec.get('turn_id') or '')
        skind = str(rec.get('source_kind') or '')
        ck = fuzzy_canonical_command(str(rec.get('command') or '')) or tid
        dom, pat = categorize_record(rec)
        if skind == 'llm_failure_sibling' or tid.startswith('fail_') or fname.startswith('fail_'):
            fail_items.append((rec, fname, ck, (dom, pat)))
        else:
            cap_items.append((rec, fname, ck, (dom, pat)))

    # 1. Assign sticky stratified splits to unseen `cap_*` clusters first (never overriding real clusters).
    unseen_cap_cats: dict[str, tuple[str, str]] = {}
    for _, _, ck, cat in cap_items:
        if ck not in cluster_splits and ck not in unseen_cap_cats:
            unseen_cap_cats[ck] = cat

    if unseen_cap_cats:
        train_pct = max(0.0, 100.0 - float(val_pct) - float(test_pct))
        new_cap_splits = store.get_or_assign_splits(
            track,
            list(unseen_cap_cats.keys()),
            ratios=(train_pct, float(val_pct), float(test_pct)),
            seed=seed,
            categories=unseen_cap_cats,
        )
        cluster_splits.update(new_cap_splits)

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for rec, fname, ck, (dom, pat) in cap_items:
        sp = cluster_splits.get(ck, 'train')
        explicit_sp = _normalize_split_name(rec.get('split'))
        # If an explicit split tag conflicts with an already-claimed cluster owner, keep the cluster owner.
        if explicit_sp and ck in cluster_splits and explicit_sp != sp:
            sp = cluster_splits[ck]
        kept.append({
            **rec,
            'split': sp,
            'cluster_key': ck,
            'domain': dom,
            'pattern': pat,
            'category': f'{dom}:{pat}',
            **({'source_kind': 'llm_capability_diff'} if (fname.startswith('cap_') and not rec.get('source_kind')) else {}),
        })

    # 2. Bind every `fail_*` sibling 1-to-1 to its parent turn's split and drop cross-split fuzzy collisions.
    for rec, fname, ck, (dom, pat) in fail_items:
        parent_tid = _resolve_fail_parent_turn_id(rec, fname)
        parent_split = (
            real_turn_splits.get(parent_tid, '')
            if parent_tid
            else ''
        ) or _normalize_split_name(rec.get('split')) or 'train'

        owner = cluster_splits.get(ck)
        if owner is not None and owner != parent_split:
            dropped.append({
                'turn_id': rec.get('turn_id'),
                'parent_turn_id': parent_tid or '',
                'source_file': fname,
                'command': rec.get('command'),
                'cluster_key': ck,
                'expected_split': parent_split,
                'collided_split': owner,
                'reason': 'cross_split_fuzzy_collision',
            })
            continue

        cluster_splits.setdefault(ck, parent_split)
        kept.append({
            **rec,
            'split': parent_split,
            'cluster_key': ck,
            'domain': dom,
            'pattern': pat,
            'category': f'{dom}:{pat}',
            **({'parent_turn_id': parent_tid} if parent_tid else {}),
            **({'source_kind': 'llm_failure_sibling'} if not rec.get('source_kind') else {}),
        })

    return kept, dropped


def _resolve_voice_harness_python(voice_harness_root: Path) -> str:
    """Return a Python executable capable of running `real_episodes.py` / `capability_digest.py`, else `sys.executable`."""
    candidates = [
        REPO_ROOT / 'venv' / 'Scripts' / 'python.exe',
        REPO_ROOT / 'venv' / 'bin' / 'python',
        REPO_ROOT / 'venv-rocm' / 'Scripts' / 'python.exe',
        REPO_ROOT / 'venv-rocm' / 'bin' / 'python',
        voice_harness_root / 'venv' / 'Scripts' / 'python.exe',
        voice_harness_root / 'venv' / 'bin' / 'python',
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return sys.executable


def _generate_harness_digest(
    *,
    voice_harness_root: Path,
    catalog_path: Path | None,
    digest_out: Path,
    diff_out: Path,
    prev_digest_path: Path | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Invoke `voice-harness/training/agentic/capability_digest.py` to build and diff `harness_digest.json`."""
    script = voice_harness_root / 'training' / 'agentic' / 'capability_digest.py'
    if not script.is_file():
        return None, None
    py_exe = _resolve_voice_harness_python(voice_harness_root)
    cmd = [py_exe, str(script), '--out', str(digest_out), '--diff-out', str(diff_out)]
    if catalog_path is not None and catalog_path.is_file():
        cmd.extend(['--catalog', str(catalog_path)])
    if prev_digest_path is not None and prev_digest_path.is_file():
        cmd.extend(['--diff-against', str(prev_digest_path)])
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(voice_harness_root),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except Exception:
        return None, None
    if proc.returncode != 0 or not digest_out.is_file():
        return None, None
    digest = json.loads(digest_out.read_text(encoding='utf-8'))
    diff = json.loads(diff_out.read_text(encoding='utf-8')) if diff_out.is_file() else None
    return digest, diff


def prepare_stage2(
    store: StageStore,
    *,
    track: str = 'agentic',
    raw_snapshot_id: str | None = None,
    rubric_path: Path = DEFAULT_RUBRIC_PATH,
    out_dir: Path | None = None,
    shard_size: int = 25,
    max_bytes: int = 32_000,
    house_catalog_path: Path | None = None,
    voice_harness_root: Path | None = None,
    ignore_cache: bool = False,
    val_pct: float = 10.0,
    test_pct: float = 10.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Prepare blind byte-bounded shards, `harness_digest.json`, `digest_diff.json`, and `manifest.json`."""
    rubric_file = Path(rubric_path)
    if not rubric_file.is_file():
        raise FileNotFoundError(f'Rubric file not found: {rubric_file}')

    vh_root = Path(voice_harness_root) if voice_harness_root is not None else DEFAULT_VOICE_HARNESS_ROOT

    # 1. Resolve Stage 1 raw ingest snapshot and load unique sanitized turns.
    raw_snap = (
        store.get_snapshot(raw_snapshot_id)
        if raw_snapshot_id is not None
        else store.get_latest(track, '01_raw_ingest')
    )
    if raw_snap is None:
        raise FileNotFoundError(
            f"Stage 1 snapshot not found (track={track!r}, raw_snapshot_id={raw_snapshot_id!r})"
        )
    resolved_raw_id = str(raw_snap['id'])
    raw_turns_path = _find_raw_turns_path(raw_snap)
    raw_rows = read_jsonl(raw_turns_path)

    # 2. Compute rubric and default house catalog hashes.
    rubric_hash = hash_file(rubric_file)
    resolved_catalog_path = (
        Path(house_catalog_path)
        if house_catalog_path is not None
        else (vh_root / 'training' / 'agentic' / 'house_catalog.json' if (vh_root / 'training' / 'agentic' / 'house_catalog.json').is_file() else (DEFAULT_HOUSE_CATALOG_PATH if DEFAULT_HOUSE_CATALOG_PATH.is_file() else None))
    )
    default_catalog_hash = (
        hash_file(resolved_catalog_path)
        if (resolved_catalog_path is not None and resolved_catalog_path.is_file())
        else 'default'
    )

    # Deduplicate raw rows by turn_id in stable order while applying Clean-Provenance sanitization.
    clean_turns: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in raw_rows:
        turn = extract_turn_for_curation(row)
        tid = turn['turn_id']
        if not tid or tid in seen_ids:
            continue
        seen_ids.add(tid)
        if not turn['catalog_hash']:
            turn['catalog_hash'] = default_catalog_hash
        clean_turns.append(turn)

    # Assign sticky `(domain, pattern)`-stratified cluster splits upfront so Phase 3 is split-bound.
    clean_turns, cluster_splits, _ = _assign_split_metadata(
        clean_turns,
        store,
        track=track,
        val_pct=val_pct,
        test_pct=test_pct,
        seed=seed,
    )
    turn_splits = {t['turn_id']: t['split'] for t in clean_turns}
    heldout_fuzzy_keys = sorted(ck for ck, sp in cluster_splits.items() if sp in ('val', 'test'))

    # 3. Query persistent SQLite verdict cache and keep uncached (and previous `harness_gap`) turns.
    key_by_turn = {
        t['turn_id']: store.make_verdict_key(t['turn_id'], rubric_hash, t['catalog_hash'])
        for t in clean_turns
    }
    cached_map = {} if ignore_cache else (store.get_verdicts_by_keys(list(key_by_turn.values())) if key_by_turn else {})

    uncached_turns: list[dict[str, Any]] = []
    cached_count = 0
    for turn in clean_turns:
        vkey = key_by_turn[turn['turn_id']]
        cached_row = cached_map.get(vkey)
        if not ignore_cache and cached_row is not None and _unwrap_cached_verdict(cached_row).get('verdict') in ('accept', 'reject'):
            cached_count += 1
        else:
            uncached_turns.append(turn)

    # 4. Prepare work dirs, auto-generated capability digest + diff, and separate actual_traces.json.
    work_dir = (
        Path(out_dir)
        if out_dir is not None
        else Path(store.cache_dir) / 'stage2_work' / f'{resolved_raw_id}_{rubric_hash[:8]}'
    )
    verdicts_dir = work_dir / 'verdicts'
    escalations_dir = work_dir / 'escalations'
    augmented_dir = work_dir / 'augmented'
    augmented_cache_dir = Path(store.cache_dir) / 'augmented_cache'
    for d in (work_dir, verdicts_dir, escalations_dir, augmented_dir, augmented_cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    for stale in work_dir.glob('shard_*.jsonl'):
        stale.unlink()

    # Build live Harness Capability Digest & diff against previous Stage 2 snapshot digest if present.
    prev_s2 = store.get_latest(track, '02_curate_swarm')
    prev_digest_path = (Path(prev_s2['artifact_dir']) / 'harness_digest.json') if prev_s2 is not None else None
    digest_path = work_dir / 'harness_digest.json'
    diff_path = work_dir / 'digest_diff.json'
    digest, digest_diff = _generate_harness_digest(
        voice_harness_root=vh_root,
        catalog_path=resolved_catalog_path,
        digest_out=digest_path,
        diff_out=diff_path,
        prev_digest_path=prev_digest_path,
    )

    # Persist sanitized runtime telemetry separately so Phase 1 blind shards never see it.
    actual_traces = {t['turn_id']: extract_actual_trace(t) for t in clean_turns}
    actual_traces_path = work_dir / 'actual_traces.json'
    _atomic_write_json(actual_traces_path, actual_traces)

    # 5. Write byte-bounded BLIND JSONL shards (zero events_summary) for uncached turns.
    shards: list[dict[str, Any]] = []
    cur_lines: list[str] = []
    cur_ids: list[str] = []
    cur_bytes = 0

    def _flush() -> None:
        nonlocal cur_lines, cur_ids, cur_bytes
        if not cur_lines:
            return
        idx = len(shards) + 1
        shard_id = f'shard_{idx:02d}'
        shard_path = work_dir / f'{shard_id}.jsonl'
        payload = '\n'.join(cur_lines) + '\n'
        shard_path.write_text(payload, encoding='utf-8')
        shards.append({
            'shard_id': shard_id,
            'path': str(shard_path),
            'count': len(cur_lines),
            'bytes': len(payload.encode('utf-8')),
            'turn_ids': list(cur_ids),
        })
        cur_lines = []
        cur_ids = []
        cur_bytes = 0

    for turn in uncached_turns:
        blind_turn = extract_blind_turn(turn)
        line = json.dumps(blind_turn, ensure_ascii=False)
        line_bytes = len((line + '\n').encode('utf-8'))
        if line_bytes > max_bytes:
            raise ValueError(f"Single turn {turn['turn_id']!r} ({line_bytes} bytes) exceeds max_bytes={max_bytes}")
        if cur_lines and (len(cur_lines) >= shard_size or cur_bytes + line_bytes > max_bytes):
            _flush()
        cur_lines.append(line)
        cur_ids.append(turn['turn_id'])
        cur_bytes += line_bytes
    _flush()

    # 6. Persist manifest.json with all paths for workflow execution & completion monitoring.
    manifest_path = work_dir / 'manifest.json'
    manifest: dict[str, Any] = {
        'track': track,
        'raw_snapshot_id': resolved_raw_id,
        'raw_turns_path': str(raw_turns_path),
        'rubric_path': str(rubric_file),
        'rubric_hash': rubric_hash,
        'house_catalog_path': str(resolved_catalog_path) if resolved_catalog_path is not None else None,
        'default_catalog_hash': default_catalog_hash,
        'harness_digest_path': str(digest_path) if digest is not None else None,
        'digest_diff_path': str(diff_path) if digest_diff is not None else None,
        'digest_hash': str(digest.get('digest_hash') or '') if digest is not None else '',
        'digest_changed_groups': list(
            (digest_diff.get('added_groups') or []) + (digest_diff.get('changed_groups') or [])
        ) if isinstance(digest_diff, dict) else [],
        'actual_traces_path': str(actual_traces_path),
        'total_raw_turns': len(clean_turns),
        'cached_count': cached_count,
        'uncached_count': len(uncached_turns),
        'reprocess_all': bool(ignore_cache),
        'val_pct': float(val_pct),
        'test_pct': float(test_pct),
        'seed': int(seed),
        'turn_splits': turn_splits,
        'cluster_splits': cluster_splits,
        'heldout_fuzzy_keys': heldout_fuzzy_keys,
        'shards': shards,
        'verdicts_dir': str(verdicts_dir),
        'escalations_dir': str(escalations_dir),
        'augmented_dir': str(augmented_dir),
        'augmented_cache_dir': str(augmented_cache_dir),
        'voice_harness_root': str(vh_root),
        'voice_harness_python': _resolve_voice_harness_python(vh_root),
        'swarm_heartbeat_path': str(work_dir / 'swarm_heartbeat.json'),
        'swarm_complete_path': str(work_dir / 'swarm_complete.json'),
        'manifest_path': str(manifest_path),
        'prepared_at': utc_now_iso(),
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _verify_accepted_in_sim(
    accepted_records: list[dict[str, Any]],
    *,
    staging_dir: Path,
    voice_harness_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run `voice-harness/training/agentic/real_episodes.py verify-real` to filter invalid oracle steps."""
    script = voice_harness_root / 'training' / 'agentic' / 'real_episodes.py'
    if not script.is_file():
        return accepted_records, [], {'ran': False, 'reason': f'real_episodes.py not found at {script}'}

    cand_in = staging_dir / '_sim_candidates.jsonl'
    cand_valid = staging_dir / '_sim_valid.jsonl'
    sim_report_path = staging_dir / '_sim_verify_report.json'
    write_jsonl(cand_in, accepted_records)

    py_exe = _resolve_voice_harness_python(voice_harness_root)
    cmd = [
        py_exe,
        str(script),
        'verify-real',
        '--in', str(cand_in),
        '--out-valid', str(cand_valid),
        '--report-out', str(sim_report_path),
        '--allow-failures',
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(voice_harness_root),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except Exception as exc:
        return accepted_records, [], {'ran': False, 'reason': f'subprocess error: {exc}'}
    finally:
        cand_in.unlink(missing_ok=True)

    if proc.returncode != 0 or not sim_report_path.is_file():
        cand_valid.unlink(missing_ok=True)
        sim_report_path.unlink(missing_ok=True)
        err_tail = (proc.stderr or proc.stdout or '').strip()[-500:]
        return accepted_records, [], {'ran': False, 'reason': f'verify-real exited {proc.returncode}: {err_tail}'}

    report = json.loads(sim_report_path.read_text(encoding='utf-8'))
    valid_records = read_jsonl(cand_valid) if cand_valid.is_file() else []
    cand_valid.unlink(missing_ok=True)
    sim_report_path.unlink(missing_ok=True)

    # Identify failing records and attach concrete simulator failure reasons.
    valid_ids = {str(r['turn_id']) for r in valid_records}
    failure_by_id = {
        str(f.get('turn_id')): f
        for f in (report.get('failures') or [])
        if isinstance(f, dict) and f.get('turn_id') is not None
    }
    sim_rejected: list[dict[str, Any]] = []
    for rec in accepted_records:
        tid = str(rec['turn_id'])
        if tid in valid_ids:
            continue
        detail = failure_by_id.get(tid, {})
        err_msg = str(detail.get('error') or detail.get('stage') or 'failed simulator oracle verification')
        sim_rejected.append({
            **rec,
            'verdict': 'reject',
            'error_type': 'sim_oracle_failed',
            'reason': f"{rec.get('reason', '')} [sim_oracle_failed: {err_msg}]".strip(),
            'sim_failure': detail,
        })

    return valid_records, sim_rejected, {
        'ran': True,
        'total': int(report.get('total', len(accepted_records))),
        'passed': len(valid_records),
        'failed': len(sim_rejected),
        'failures': (report.get('failures') or [])[:50],
    }


def _check_consistency_via_cli(
    records: list[dict[str, Any]],
    *,
    staging_dir: Path,
    voice_harness_root: Path,
) -> dict[str, Any]:
    """Run `real_episodes.py check-consistency` on accepted + augmented records."""
    script = voice_harness_root / 'training' / 'agentic' / 'real_episodes.py'
    if not script.is_file() or not records:
        return {'ran': False, 'ok': True, 'flagged_turn_ids': [], 'conflicts': [], 'semantic_violations': []}

    cand_in = staging_dir / '_consistency_in.jsonl'
    rep_out = staging_dir / '_consistency_report.json'
    write_jsonl(cand_in, records)
    py_exe = _resolve_voice_harness_python(voice_harness_root)
    cmd = [
        py_exe,
        str(script),
        'check-consistency',
        '--in', str(cand_in),
        '--report-out', str(rep_out),
        '--allow-conflicts',
    ]
    try:
        proc = subprocess.run(cmd, cwd=str(voice_harness_root), capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode == 0 and rep_out.is_file():
            data = json.loads(rep_out.read_text(encoding='utf-8'))
            data['ran'] = True
            return data
    except Exception:
        pass
    finally:
        cand_in.unlink(missing_ok=True)
        rep_out.unlink(missing_ok=True)
    return {'ran': False, 'ok': True, 'flagged_turn_ids': [], 'conflicts': [], 'semantic_violations': []}


def apply_stage2(
    store: StageStore,
    *,
    manifest_path: Path,
    verdicts_dir: Path | None = None,
    verify_in_sim: bool = True,
    voice_harness_root: Path | None = None,
    run_id: str | None = None,
    engine: Any | None = None,
    resume_downstream: bool = False,
    max_quarantine_rate: float = DEFAULT_MAX_QUARANTINE_RATE,
    min_batch_for_abort: int = DEFAULT_MIN_BATCH_FOR_ABORT,
    val_pct: float | None = None,
    test_pct: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Validate verdicts & augmented episodes, run sim/consistency gates, commit Stage 2, and optionally resume."""
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))

    track = str(manifest['track'])
    raw_snapshot_id = str(manifest['raw_snapshot_id'])
    rubric_hash = str(manifest['rubric_hash'])
    default_catalog_hash = str(manifest.get('default_catalog_hash') or 'default')
    eff_verdicts_dir = Path(verdicts_dir) if verdicts_dir is not None else Path(manifest['verdicts_dir'])
    eff_escalations_dir = Path(manifest['escalations_dir'])
    eff_augmented_dir = Path(manifest['augmented_dir']) if manifest.get('augmented_dir') else (manifest_file.parent / 'augmented')
    eff_augmented_cache_dir = Path(manifest['augmented_cache_dir']) if manifest.get('augmented_cache_dir') else (Path(store.cache_dir) / 'augmented_cache')

    # 1. Reload all raw turns from the referenced Stage 1 snapshot so final pool is 100% complete.
    raw_snap = store.get_snapshot(raw_snapshot_id)
    if raw_snap is None:
        raise FileNotFoundError(f'Referenced Stage 1 snapshot {raw_snapshot_id!r} not found in store')
    raw_turns_path = _find_raw_turns_path(raw_snap)
    clean_turns: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in read_jsonl(raw_turns_path):
        turn = extract_turn_for_curation(row)
        tid = turn['turn_id']
        if not tid or tid in seen_ids:
            continue
        seen_ids.add(tid)
        if not turn['catalog_hash']:
            turn['catalog_hash'] = default_catalog_hash
        clean_turns.append(turn)
    raw_by_id = {t['turn_id']: t for t in clean_turns}

    # 2. Load Phase 1 verdicts + Phase 2 Critic/Phase 4 repair overrides, validating the final merged record per turn.
    merged_new = _load_verdict_dirs(eff_verdicts_dir, eff_escalations_dir)

    # Check for unknown turn IDs and missing uncached turns from the manifest.
    unknown_ids = sorted(tid for tid in merged_new if tid not in raw_by_id)
    if unknown_ids:
        raise ValueError(f'Verdicts reference unknown turn_id(s) not in {raw_snapshot_id}: {unknown_ids[:10]}')

    expected_uncached = [tid for sh in (manifest.get('shards') or []) for tid in (sh.get('turn_ids') or [])]
    missing_uncached = [tid for tid in expected_uncached if tid not in merged_new]
    if missing_uncached:
        raise ValueError(
            f'Missing verdict(s) for {len(missing_uncached)} uncached turn(s): {missing_uncached[:10]}'
        )

    # 3. Run deterministic actual-vs-oracle diffing on newly curated turns and upsert into SQLite cache.
    if merged_new:
        cache_rows: list[dict[str, Any]] = []
        for tid, rec in merged_new.items():
            raw_turn = raw_by_id[tid]
            cat_hash = raw_turn['catalog_hash']
            vkey = store.make_verdict_key(tid, rubric_hash, cat_hash)
            diff_info = diff_oracle_vs_actual(rec, extract_actual_trace(raw_turn))
            merged_failures = list(dict.fromkeys([*(rec.get('failure_types') or []), *diff_info['failure_types']]))
            enriched_cmd = rec['command'] or raw_turn['command']
            enriched = {
                **rec,
                'command': enriched_cmd,
                'history': _sanitize_history(
                    rec['history'] if rec['history'] else raw_turn['history'],
                    command=enriched_cmd,
                ),
                'failure_types': merged_failures,
            }
            if diff_info.get('premature_prefix') and not enriched.get('premature_prefix'):
                enriched['premature_prefix'] = diff_info['premature_prefix']
            cache_rows.append({
                'cache_key': vkey,
                'turn_id': tid,
                'rubric_hash': rubric_hash,
                'catalog_hash': cat_hash,
                'verdict': enriched['verdict'],
                'worker_model': enriched['worker_model'],
                'payload': enriched,
            })
        store.put_verdicts(cache_rows)

    # 4. Reconstruct full curated pool across ALL turns in Stage 1 from verdict_cache.
    key_by_turn = {
        t['turn_id']: store.make_verdict_key(t['turn_id'], rubric_hash, t['catalog_hash'])
        for t in clean_turns
    }
    all_cached = store.get_verdicts_by_keys(list(key_by_turn.values())) if key_by_turn else {}

    accepted_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    harness_gap_records: list[dict[str, Any]] = []
    failure_records: list[dict[str, Any]] = []
    unresolved_escalations = 0

    for turn in clean_turns:
        tid = turn['turn_id']
        cached_row = all_cached.get(key_by_turn[tid])
        if cached_row is None:
            raise ValueError(f'Turn {tid!r} missing from verdict_cache after upsert')
        rec = _unwrap_cached_verdict(cached_row)
        cmd = str(rec.get('command') or turn['command']).strip()
        hist = _sanitize_history(
            rec.get('history') if isinstance(rec.get('history'), list) and rec.get('history') else turn['history'],
            command=cmd,
        )
        expected_gate = str(rec.get('expected_gate') or infer_expected_gate(
            str(rec.get('verdict') or ''), rec.get('oracle_steps') or [], str(rec.get('error_type') or '')
        ))
        ftypes = list(rec.get('failure_types') or [])
        if ftypes or rec.get('premature_prefix'):
            failure_records.append({
                'turn_id': tid,
                'command': cmd,
                'verdict': rec.get('verdict'),
                'expected_gate': expected_gate,
                'failure_types': ftypes,
                'premature_prefix': rec.get('premature_prefix', ''),
            })

        if rec.get('verdict') == 'accept':
            accepted_records.append({
                'turn_id': tid,
                'command': cmd,
                'family': str(rec.get('family') or 'real_log'),
                'verdict': 'accept',
                'expected_gate': expected_gate,
                'reason': str(rec.get('reason') or ''),
                'history': hist,
                'oracle_steps': rec.get('oracle_steps') or [],
                'expected_states': rec.get('expected_states') or {},
                'expected_spoken_substrings': rec.get('expected_spoken_substrings') or [],
                'initial_state_overrides': rec.get('initial_state_overrides') or {},
                'worker_model': str(rec.get('worker_model') or ''),
                'failure_types': ftypes,
                **({'premature_prefix': rec['premature_prefix']} if rec.get('premature_prefix') else {}),
            })
        elif rec.get('verdict') == 'harness_gap':
            harness_gap_records.append({
                'turn_id': tid,
                'command': cmd,
                'family': str(rec.get('family') or 'real_log'),
                'verdict': 'harness_gap',
                'expected_gate': expected_gate,
                'error_type': str(rec.get('error_type') or 'harness_gap'),
                'reason': str(rec.get('reason') or ''),
                'history': hist,
                'worker_model': str(rec.get('worker_model') or ''),
            })
        elif rec.get('verdict') == 'escalate':
            unresolved_escalations += 1
            rejected_records.append({
                'turn_id': tid,
                'command': cmd,
                'family': str(rec.get('family') or 'real_log'),
                'verdict': 'reject',
                'expected_gate': expected_gate,
                'error_type': 'unresolved_escalation',
                'reason': str(rec.get('reason') or 'Escalated in Phase 1 without Phase 2 resolution'),
                'history': hist,
                'worker_model': str(rec.get('worker_model') or ''),
            })
        else:
            rejected_records.append({
                'turn_id': tid,
                'command': cmd,
                'family': str(rec.get('family') or 'real_log'),
                'verdict': 'reject',
                'expected_gate': expected_gate,
                'error_type': str(rec.get('error_type') or 'rejected'),
                'reason': str(rec.get('reason') or ''),
                'history': hist,
                'worker_model': str(rec.get('worker_model') or ''),
            })

    # 5. Gather cached + newly generated LLM-augmented episodes (Capability-Diff + Failure-Driven).
    aug_pool_by_id: dict[str, tuple[dict[str, Any], str]] = {}
    for aug_src_dir in (eff_augmented_cache_dir, eff_augmented_dir):
        for rec, fname in _load_augmented_dir_with_sources(aug_src_dir):
            prev_pair = aug_pool_by_id.get(rec['turn_id'])
            # Preserve cache filename (`fail_*` / `cap_*`) if `augmented_new.jsonl` overrides an earlier record.
            eff_fname = prev_pair[1] if (prev_pair and fname == 'augmented_new.jsonl') else fname
            aug_pool_by_id[rec['turn_id']] = (rec, eff_fname)
    aug_fname_by_id = {tid: fname for tid, (_, fname) in aug_pool_by_id.items()}
    aug_candidates = [r for r, _ in aug_pool_by_id.values() if r.get('verdict') == 'accept']
    aug_rejected: list[dict[str, Any]] = [r for r, _ in aug_pool_by_id.values() if r.get('verdict') != 'accept']

    # 6. Stage outputs, verify accepted real + augmented episodes in simulator, and lint consistency.
    staging_dir = Path(store.create_staging_dir(track, '02_curate_swarm'))
    vh_root = Path(voice_harness_root) if voice_harness_root is not None else DEFAULT_VOICE_HARNESS_ROOT

    sim_info: dict[str, Any] = {'ran': False, 'passed': 0, 'failed': 0}
    if verify_in_sim and accepted_records:
        total_before_sim = len(accepted_records)
        accepted_records, sim_rejected, sim_info = _verify_accepted_in_sim(
            accepted_records,
            staging_dir=staging_dir,
            voice_harness_root=vh_root,
        )
        rejected_records.extend(sim_rejected)
        # Abort if an unacceptably large fraction of a non-trivial batch failed verification (>25%).
        if (
            sim_info.get('ran')
            and total_before_sim >= min_batch_for_abort
            and (len(sim_rejected) / total_before_sim) > max_quarantine_rate
        ):
            raise RuntimeError(
                f'Stage 2 sim verification quarantine threshold exceeded: '
                f'{len(sim_rejected)}/{total_before_sim} ({len(sim_rejected) / total_before_sim:.1%}) '
                f'> {max_quarantine_rate:.0%}'
            )

    aug_sim_info: dict[str, Any] = {'ran': False, 'passed': 0, 'failed': 0}
    aug_accepted: list[dict[str, Any]] = list(aug_candidates)
    if verify_in_sim and aug_candidates:
        aug_accepted, aug_sim_rejected, aug_sim_info = _verify_accepted_in_sim(
            aug_candidates,
            staging_dir=staging_dir,
            voice_harness_root=vh_root,
        )
        aug_rejected.extend(aug_sim_rejected)

    # Cross-turn consistency lint across accepted + augmented episodes; quarantine flagged semantic errors.
    consistency_info = _check_consistency_via_cli(
        [*accepted_records, *aug_accepted],
        staging_dir=staging_dir,
        voice_harness_root=vh_root,
    )
    flagged_ids = set(consistency_info.get('flagged_turn_ids') or [])
    if flagged_ids:
        kept_real: list[dict[str, Any]] = []
        for rec in accepted_records:
            if rec['turn_id'] in flagged_ids:
                rejected_records.append({
                    **rec,
                    'verdict': 'reject',
                    'error_type': 'consistency_conflict',
                    'reason': f"{rec.get('reason', '')} [quarantined by consistency lint]".strip(),
                })
            else:
                kept_real.append(rec)
        accepted_records = kept_real

        kept_aug: list[dict[str, Any]] = []
        for rec in aug_accepted:
            if rec['turn_id'] in flagged_ids:
                aug_rejected.append({
                    **rec,
                    'verdict': 'reject',
                    'error_type': 'consistency_conflict',
                    'reason': f"{rec.get('reason', '')} [quarantined by consistency lint]".strip(),
                })
            else:
                kept_aug.append(rec)
        aug_accepted = kept_aug

    # Assign sticky `(domain, pattern)`-stratified splits across ALL real turns, bind `fail_*` to parent
    # split and `cap_*` to sticky clusters, and drop any cross-split fuzzy collisions.
    eff_val_pct = float(val_pct if val_pct is not None else manifest.get('val_pct', 10.0))
    eff_test_pct = float(test_pct if test_pct is not None else manifest.get('test_pct', 10.0))
    eff_seed = int(seed if seed is not None else manifest.get('seed', 42))

    real_annotated, cluster_splits, _ = _assign_split_metadata(
        [*accepted_records, *rejected_records, *harness_gap_records],
        store,
        track=track,
        val_pct=eff_val_pct,
        test_pct=eff_test_pct,
        seed=eff_seed,
    )
    accepted_records = [r for r in real_annotated if r.get('verdict') == 'accept']
    harness_gap_records = [r for r in real_annotated if r.get('verdict') == 'harness_gap']
    rejected_records = [r for r in real_annotated if r.get('verdict') not in ('accept', 'harness_gap')]
    real_turn_splits = {str(r['turn_id']): str(r['split']) for r in real_annotated}

    aug_bound, aug_dropped_collisions = _bind_augmented_splits(
        [(r, aug_fname_by_id.get(r['turn_id'], '')) for r in (*aug_accepted, *aug_rejected)],
        real_turn_splits=real_turn_splits,
        cluster_splits=cluster_splits,
        store=store,
        track=track,
        val_pct=eff_val_pct,
        test_pct=eff_test_pct,
        seed=eff_seed,
    )
    aug_accepted = [r for r in aug_bound if r.get('verdict') == 'accept']
    aug_rejected = [r for r in aug_bound if r.get('verdict') != 'accept']

    write_jsonl(staging_dir / 'accepted_real.jsonl', accepted_records)
    write_jsonl(staging_dir / 'rejected_real.jsonl', rejected_records)
    write_jsonl(staging_dir / 'harness_gaps.jsonl', harness_gap_records)
    write_jsonl(staging_dir / 'augmented_episodes.jsonl', aug_accepted)
    write_jsonl(staging_dir / 'rejected_augmented.jsonl', aug_rejected)

    # Carry forward `harness_digest.json` snapshot so the next Stage 2 run computes an exact diff.
    digest_src = Path(manifest['harness_digest_path']) if manifest.get('harness_digest_path') else None
    if digest_src is not None and digest_src.is_file():
        (staging_dir / 'harness_digest.json').write_text(digest_src.read_text(encoding='utf-8'), encoding='utf-8')

    failure_type_counts = dict(
        Counter(ft for rec in failure_records for ft in (rec.get('failure_types') or [])).most_common()
    )
    _atomic_write_json(
        staging_dir / 'failure_summary.json',
        {
            'total_failures': len(failure_records),
            'failure_type_counts': failure_type_counts,
            'failures': failure_records,
        },
    )

    sim_verified_passed = int(sim_info.get('passed', 0)) if sim_info.get('ran') else 0
    sim_verified_failed = int(sim_info.get('failed', 0)) if sim_info.get('ran') else 0

    total_turns = len(clean_turns)
    newly_curated = len(merged_new)
    cached_hits = max(0, total_turns - newly_curated)
    accepted_count = len(accepted_records)
    rejected_count = len(rejected_records)
    harness_gap_count = len(harness_gap_records)
    acceptance_rate = round(accepted_count / total_turns, 4) if total_turns else 0.0

    metrics: dict[str, Any] = {
        'total_turns': total_turns,
        'cached_hits': cached_hits,
        'newly_curated': newly_curated,
        'accepted': accepted_count,
        'rejected': rejected_count,
        'harness_gaps': harness_gap_count,
        'augmented_accepted': len(aug_accepted),
        'augmented_rejected': len(aug_rejected),
        'real_failures_detected': len(failure_records),
        'acceptance_rate': acceptance_rate,
        'unresolved_escalations': unresolved_escalations,
        'sim_verified_passed': sim_verified_passed,
        'sim_verified_failed': sim_verified_failed,
        'consistency_flagged': len(flagged_ids),
    }
    report: dict[str, Any] = {
        'track': track,
        'raw_snapshot_id': raw_snapshot_id,
        'rubric_hash': rubric_hash,
        'digest_hash': str(manifest.get('digest_hash') or ''),
        'metrics': metrics,
        'split_counts': {
            'real_accepted': dict(Counter(r.get('split', 'train') for r in accepted_records)),
            'real_rejected': dict(Counter(r.get('split', 'train') for r in rejected_records)),
            'harness_gaps': dict(Counter(r.get('split', 'train') for r in harness_gap_records)),
            'augmented_accepted': dict(Counter(r.get('split', 'train') for r in aug_accepted)),
            'augmented_rejected': dict(Counter(r.get('split', 'train') for r in aug_rejected)),
        },
        'dropped_collisions': aug_dropped_collisions,
        'error_type_counts': dict(Counter(r.get('error_type') or 'unknown' for r in rejected_records).most_common()),
        'failure_type_counts': failure_type_counts,
        'harness_gaps': harness_gap_records[:50],
        'sim_verification': sim_info,
        'augmented_sim_verification': aug_sim_info,
        'consistency_check': consistency_info,
        'applied_at': utc_now_iso(),
    }
    _atomic_write_json(staging_dir / 'curate_report.json', report)

    # 7. Commit immutable Stage 2 snapshot and optionally resume downstream Stages 3-6.
    validation: dict[str, Any] = {
        'ok': True,
        'total_turns': total_turns,
        'accounted_turns': accepted_count + rejected_count + harness_gap_count,
        'sim_verification_ran': bool(sim_info.get('ran')),
        'sim_verified_failed': sim_verified_failed,
    }
    stage2_code_fp = ''
    try:
        from nano_voice_agent.mlops.tracks.agentic import CurateSwarmStage

        stage2_code_fp = CurateSwarmStage().code_fingerprint()
    except Exception:
        stage2_code_fp = ''

    snapshot = store.commit_snapshot(
        track,
        '02_curate_swarm',
        staging_dir,
        upstream_refs={'01_raw_ingest': raw_snapshot_id},
        code_sha=git_short_sha(REPO_ROOT),
        code_fingerprint=stage2_code_fp,
        config_hash=rubric_hash,
        params={'reprocess_all': bool(manifest.get('reprocess_all', False))},
        metrics=metrics,
        validation=validation,
    )

    resumed_run: Any = None
    if run_id and engine is not None and resume_downstream:
        resumed_run = engine.resume_after_stage(run_id, '02_curate_swarm', snapshot['id'])

    return {
        'snapshot': snapshot,
        'metrics': metrics,
        'harness_gaps': harness_gap_records,
        'resumed_run': resumed_run,
    }


def migrate_stage2_splits(
    store: StageStore,
    *,
    source_snapshot_dir: Path | None = None,
    augmented_cache_dir: Path | None = None,
    track: str = 'agentic',
    val_pct: float = 10.0,
    test_pct: float = 10.0,
    seed: int = 42,
    verify_in_sim: bool = False,
    commit_snapshot: bool = True,
    rewrite_cache_files: bool = False,
    voice_harness_root: Path | None = None,
) -> dict[str, Any]:
    """Re-split existing Stage 2 real turns and all `augmented_cache` files at $0 LLM cost.

    Merges Phase 4 repaired records from `source_snapshot_dir` onto `augmented_cache` by `turn_id`
    (recovering records whose raw Phase 3 cache lacked terminal `'stop'`), assigns sticky
    `(domain, pattern)`-stratified fuzzy-cluster splits across `accepted + rejected + harness_gaps`,
    binds `fail_*.jsonl` 1-to-1 to parent `turn_id` splits, clusters `cap_*.jsonl`, and drops
    cross-split fuzzy collisions.
    """
    src_snap_record: dict[str, Any] | None = None
    if source_snapshot_dir is None:
        src_snap_record = store.get_latest(track, '02_curate_swarm')
        if src_snap_record is None:
            raise FileNotFoundError(f'No Stage 2 snapshot found in store for track={track!r}')
        src_dir = Path(src_snap_record['artifact_dir'])
    else:
        src_dir = Path(source_snapshot_dir)

    cache_dir = Path(augmented_cache_dir) if augmented_cache_dir is not None else (Path(store.cache_dir) / 'augmented_cache')
    vh_root = Path(voice_harness_root) if voice_harness_root is not None else DEFAULT_VOICE_HARNESS_ROOT

    accepted_raw = read_jsonl(src_dir / 'accepted_real.jsonl') if (src_dir / 'accepted_real.jsonl').is_file() else []
    rejected_raw = read_jsonl(src_dir / 'rejected_real.jsonl') if (src_dir / 'rejected_real.jsonl').is_file() else []
    gaps_raw = read_jsonl(src_dir / 'harness_gaps.jsonl') if (src_dir / 'harness_gaps.jsonl').is_file() else []

    # Load Phase 4 repaired records from the Stage 2 snapshot so raw cache rows missing `stop` are recovered.
    snap_aug_acc = read_jsonl(src_dir / 'augmented_episodes.jsonl') if (src_dir / 'augmented_episodes.jsonl').is_file() else []
    snap_aug_rej = read_jsonl(src_dir / 'rejected_augmented.jsonl') if (src_dir / 'rejected_augmented.jsonl').is_file() else []
    repaired_by_id: dict[str, dict[str, Any]] = {}
    for rec in (*snap_aug_acc, *snap_aug_rej):
        tid = str(rec.get('turn_id') or '').strip()
        if tid:
            repaired_by_id[tid] = rec

    aug_items_with_src: list[tuple[dict[str, Any], str]] = []
    raw_cache_files_processed = 0
    recovered_from_snapshot = 0
    invalid_quarantined = 0
    seen_aug_ids: set[str] = set()
    file_to_turn_ids: dict[Path, list[str]] = {}

    if cache_dir.is_dir():
        for path in sorted(cache_dir.glob('*.jsonl')):
            raw_cache_files_processed += 1
            file_ids: list[str] = []
            for line_no, raw_line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    raw_obj = json.loads(stripped)
                except json.JSONDecodeError:
                    invalid_quarantined += 1
                    continue
                if not isinstance(raw_obj, dict):
                    invalid_quarantined += 1
                    continue
                tid = str(raw_obj.get('turn_id') or '').strip()
                merged_obj = raw_obj
                if tid and tid in repaired_by_id:
                    repaired_obj = dict(repaired_by_id[tid])
                    # Preserve source_kind/capability_tag/parent_turn_id from raw cache if absent on repaired record.
                    for carry_key in ('source_kind', 'capability_tag', 'parent_turn_id'):
                        if raw_obj.get(carry_key) and not repaired_obj.get(carry_key):
                            repaired_obj[carry_key] = raw_obj[carry_key]
                    merged_obj = repaired_obj
                try:
                    validated = _validate_verdict_record(merged_obj, source=f'{path}:{line_no}')
                except ValueError:
                    invalid_quarantined += 1
                    continue
                if merged_obj is not raw_obj:
                    try:
                        _validate_verdict_record(raw_obj, source=f'{path}:{line_no}')
                    except ValueError:
                        recovered_from_snapshot += 1
                if validated['turn_id'] in seen_aug_ids:
                    continue
                seen_aug_ids.add(validated['turn_id'])
                aug_items_with_src.append((validated, path.name))
                file_ids.append(validated['turn_id'])
            file_to_turn_ids[path] = file_ids

    # Include any snapshot augmented records that did not appear in cache_dir.
    for tid, rec in repaired_by_id.items():
        if tid in seen_aug_ids:
            continue
        try:
            validated = _validate_verdict_record(rec, source=f'{src_dir}:{tid}')
        except ValueError:
            invalid_quarantined += 1
            continue
        seen_aug_ids.add(tid)
        aug_items_with_src.append((validated, ''))

    # 1. Assign sticky `(domain, pattern)`-stratified splits across ALL real turns.
    real_annotated, cluster_splits, _ = _assign_split_metadata(
        [*accepted_raw, *rejected_raw, *gaps_raw],
        store,
        track=track,
        val_pct=val_pct,
        test_pct=test_pct,
        seed=seed,
    )
    accepted_records = [r for r in real_annotated if r.get('verdict') == 'accept']
    harness_gap_records = [r for r in real_annotated if r.get('verdict') == 'harness_gap']
    rejected_records = [r for r in real_annotated if r.get('verdict') not in ('accept', 'harness_gap')]
    real_turn_splits = {str(r['turn_id']): str(r['split']) for r in real_annotated}

    # 2. Bind `cap_*` and `fail_*` augmented episodes and drop cross-split fuzzy collisions.
    aug_bound, dropped_collisions = _bind_augmented_splits(
        aug_items_with_src,
        real_turn_splits=real_turn_splits,
        cluster_splits=cluster_splits,
        store=store,
        track=track,
        val_pct=val_pct,
        test_pct=test_pct,
        seed=seed,
    )

    if rewrite_cache_files and file_to_turn_ids:
        kept_by_id = {str(r['turn_id']): r for r in aug_bound}
        for path, tids in file_to_turn_ids.items():
            updated_rows = [kept_by_id[tid] for tid in tids if tid in kept_by_id]
            write_jsonl(path, updated_rows)

    aug_accepted = [r for r in aug_bound if r.get('verdict') == 'accept']
    aug_rejected = [r for r in aug_bound if r.get('verdict') != 'accept']

    sim_info: dict[str, Any] = {'ran': False, 'passed': 0, 'failed': 0}
    aug_sim_info: dict[str, Any] = {'ran': False, 'passed': 0, 'failed': 0}
    snapshot: dict[str, Any] | None = None

    real_split_counts = dict(Counter(r['split'] for r in accepted_records))
    aug_split_counts = dict(Counter(r['split'] for r in aug_accepted))
    category_counts: dict[str, dict[str, int]] = {}
    for r in accepted_records:
        sp = str(r['split'])
        cat = str(r['category'])
        category_counts.setdefault(sp, {})[cat] = category_counts.get(sp, {}).get(cat, 0) + 1

    metrics: dict[str, Any] = {
        'total_turns': len(real_annotated),
        'accepted': len(accepted_records),
        'rejected': len(rejected_records),
        'harness_gaps': len(harness_gap_records),
        'augmented_accepted': len(aug_accepted),
        'augmented_rejected': len(aug_rejected),
        'dropped_collisions': len(dropped_collisions),
        'recovered_from_snapshot': recovered_from_snapshot,
        'invalid_quarantined': invalid_quarantined,
        'cache_files_processed': raw_cache_files_processed,
    }

    if commit_snapshot:
        staging_dir = Path(store.create_staging_dir(track, '02_curate_swarm'))
        if verify_in_sim and accepted_records:
            accepted_records, sim_rej, sim_info = _verify_accepted_in_sim(
                accepted_records,
                staging_dir=staging_dir,
                voice_harness_root=vh_root,
            )
            rejected_records.extend(sim_rej)
        if verify_in_sim and aug_accepted:
            aug_accepted, aug_sim_rej, aug_sim_info = _verify_accepted_in_sim(
                aug_accepted,
                staging_dir=staging_dir,
                voice_harness_root=vh_root,
            )
            aug_rejected.extend(aug_sim_rej)

        write_jsonl(staging_dir / 'accepted_real.jsonl', accepted_records)
        write_jsonl(staging_dir / 'rejected_real.jsonl', rejected_records)
        write_jsonl(staging_dir / 'harness_gaps.jsonl', harness_gap_records)
        write_jsonl(staging_dir / 'augmented_episodes.jsonl', aug_accepted)
        write_jsonl(staging_dir / 'rejected_augmented.jsonl', aug_rejected)

        for aux_name in ('harness_digest.json', 'failure_summary.json'):
            aux_src = src_dir / aux_name
            if aux_src.is_file():
                (staging_dir / aux_name).write_text(aux_src.read_text(encoding='utf-8'), encoding='utf-8')

        src_report = json.loads((src_dir / 'curate_report.json').read_text(encoding='utf-8')) if (src_dir / 'curate_report.json').is_file() else {}
        report_payload: dict[str, Any] = {
            'track': track,
            'migrated_from': src_dir.name,
            'raw_snapshot_id': str(src_report.get('raw_snapshot_id') or ''),
            'rubric_hash': str(src_report.get('rubric_hash') or ''),
            'digest_hash': str(src_report.get('digest_hash') or ''),
            'metrics': metrics,
            'split_counts': {
                'real_accepted': real_split_counts,
                'real_rejected': dict(Counter(r['split'] for r in rejected_records)),
                'harness_gaps': dict(Counter(r['split'] for r in harness_gap_records)),
                'augmented_accepted': aug_split_counts,
                'augmented_rejected': dict(Counter(r['split'] for r in aug_rejected)),
            },
            'category_counts': category_counts,
            'dropped_collisions': dropped_collisions,
            'sim_verification': sim_info,
            'augmented_sim_verification': aug_sim_info,
            'migrated_at': utc_now_iso(),
        }
        _atomic_write_json(staging_dir / 'curate_report.json', report_payload)

        upstream_refs = dict(src_snap_record.get('upstream_refs') or {}) if src_snap_record else {}
        if not upstream_refs and src_report.get('raw_snapshot_id'):
            upstream_refs = {'01_raw_ingest': str(src_report['raw_snapshot_id'])}

        stage2_code_fp = ''
        try:
            from nano_voice_agent.mlops.tracks.agentic import CurateSwarmStage

            stage2_code_fp = CurateSwarmStage().code_fingerprint()
        except Exception:
            stage2_code_fp = ''

        snapshot = store.commit_snapshot(
            track,
            '02_curate_swarm',
            staging_dir,
            upstream_refs=upstream_refs,
            code_sha=git_short_sha(REPO_ROOT),
            code_fingerprint=stage2_code_fp,
            config_hash=str(src_report.get('rubric_hash') or ''),
            params={'migrated_from': src_dir.name, 'val_pct': float(val_pct), 'test_pct': float(test_pct), 'seed': int(seed)},
            metrics=metrics,
            validation={
                'ok': True,
                'total_turns': len(real_annotated),
                'accounted_turns': len(accepted_records) + len(rejected_records) + len(harness_gap_records),
                'migrated': True,
            },
            note=f'Split-first $0 migration from {src_dir.name}',
        )

    return {
        'snapshot': snapshot,
        'metrics': metrics,
        'real_counts': {
            'total': len(real_annotated),
            'accepted': len(accepted_records),
            'rejected': len(rejected_records),
            'harness_gaps': len(harness_gap_records),
            'by_split': real_split_counts,
        },
        'augmented_counts': {
            'accepted': len(aug_accepted),
            'rejected': len(aug_rejected),
            'by_split': aug_split_counts,
        },
        'category_counts': category_counts,
        'dropped_collisions': dropped_collisions,
        'recovered_from_snapshot': recovered_from_snapshot,
        'invalid_quarantined': invalid_quarantined,
        'cache_files_processed': raw_cache_files_processed,
    }
