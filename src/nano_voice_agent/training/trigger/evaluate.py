"""Per-word and trajectory-level evaluation plus 5-class threshold calibration for Model 1 (Trigger Gate)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from nano_voice_agent.training.common.train_utils import autocast_context, student_device
from nano_voice_agent.training.trigger.splits import DOMAINS, PATTERNS, categorize_episode
from nano_voice_agent.training.trigger.model import (
    DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    DEFAULT_STREAM_THRESHOLD,
    DEFAULT_TURN_END_THRESHOLD,
    GATE_LABELS,
    GATE_TO_ID,
    MIN_ACCIDENTAL_WORDS,
)

CHITCHAT_CATEGORIES: frozenset[str] = frozenset({'chitchat', 'ambient', 'accidental'})
ACTIONABLE_GATES: frozenset[str] = frozenset({'execute_now', 'execute_prev', 'conversation'})
DEFAULT_MAX_FALSE_EARLY_DROP_RATE = 0.005
_CONT_MARKER = 'User continues the command as such:'


@dataclass(frozen=True)
class TriggerCalibration:
    """Calibrated Stage 1 thresholds and corresponding validation metrics."""

    stream_threshold: float = DEFAULT_STREAM_THRESHOLD
    turn_end_threshold: float = DEFAULT_TURN_END_THRESHOLD
    accidental_stream_threshold: float = DEFAULT_ACCIDENTAL_STREAM_THRESHOLD
    min_accidental_words: int = MIN_ACCIDENTAL_WORDS
    metrics: dict[str, Any] = field(default_factory=dict)


def _is_chitchat_row(row: Mapping[str, Any]) -> bool:
    """Return True if any category tag on `row` belongs to `CHITCHAT_CATEGORIES`."""
    return (
        str(row.get('trigger_category') or '') in CHITCHAT_CATEGORIES
        or str(row.get('input_type') or '') in CHITCHAT_CATEGORIES
        or str(row.get('category') or '') in CHITCHAT_CATEGORIES
    )


def _is_accidental_row(row: Mapping[str, Any]) -> bool:
    """Return True if a row represents accidental/false-wake speech."""
    return (
        str(row.get('gate') or '') == 'accidental'
        or str(row.get('trigger_category') or '') == 'accidental'
        or str(row.get('input_type') or '') == 'accidental'
        or str(row.get('category') or '') == 'accidental'
    )


def _resolve_trajectory_domain_pattern(traj: Sequence[tuple[int, dict[str, Any]]]) -> tuple[str, str]:
    """Resolve consistent `(domain, pattern)` for a trajectory from explicit metadata or `categorize_episode`."""
    for _, r in reversed(traj):
        dom = str(r.get('domain') or '').strip()
        pat = str(r.get('pattern') or '').strip()
        if dom in DOMAINS and pat in PATTERNS:
            return dom, pat
        cat = str(r.get('category') or '').strip()
        if ':' in cat:
            c_dom, c_pat = cat.split(':', 1)
            if c_dom in DOMAINS and c_pat in PATTERNS:
                return c_dom, c_pat

    last_row = traj[-1][1]
    state = str(last_row.get('state') or '')
    has_hist = bool(last_row.get('has_history')) or (_CONT_MARKER in state)
    active_utt = state.rsplit(_CONT_MARKER, 1)[-1].strip() if _CONT_MARKER in state else state.strip()
    fam = str(last_row.get('trigger_category') or last_row.get('input_type') or last_row.get('category') or '')
    return categorize_episode(
        active_utt,
        history=(('prev',) if has_hist else ()),
        expected_gate=str(last_row.get('gate') or ''),
        family=fam,
    )


def count_active_words(state: str) -> int:
    """Count whitespace-delimited words in the latest unacted clause of a streaming state string."""
    text = state.rsplit(_CONT_MARKER, 1)[-1] if _CONT_MARKER in state else state
    return len(text.split())


def softmax(vals: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis of a NumPy array."""
    arr = np.asarray(vals, dtype=np.float64)
    shifted = arr - arr.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def decide_gate_action(
    gate_probs: np.ndarray,
    *,
    stream_threshold: float = DEFAULT_STREAM_THRESHOLD,
    turn_end: bool = False,
    turn_end_threshold: float = DEFAULT_TURN_END_THRESHOLD,
    accidental_stream_threshold: float = DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    min_accidental_words: int = MIN_ACCIDENTAL_WORDS,
    word_count: int | None = None,
    allow_execute_prev: bool = True,
) -> tuple[str, float]:
    """Select a 5-class streaming gate action from calibrated class probabilities."""
    probs = np.asarray(gate_probs, dtype=np.float64).reshape(-1)
    if probs.size not in (4, len(GATE_LABELS)):
        raise ValueError(f'Expected 4 or {len(GATE_LABELS)} gate probabilities, got {probs.size}')

    p_wait = float(probs[0])
    p_acc = float(probs[4]) if probs.size > 4 else 0.0

    # At turn end, collapse execute_prev into execute_now and drop accidental silently instead of leaking.
    if turn_end:
        exec_score = float(probs[1] + probs[2])
        conv_score = float(probs[3])
        if probs.size > 4 and p_acc >= exec_score and p_acc >= conv_score and (1.0 - p_wait) >= turn_end_threshold:
            return 'accidental', p_acc
        actionable_prob = exec_score + conv_score
        if actionable_prob < turn_end_threshold:
            return 'wait', p_wait
        if conv_score > exec_score:
            return 'conversation', conv_score
        return 'execute_now', exec_score

    # Mid-stream, check eligible actionable classes against stream_threshold and accidental against its stricter gate.
    best_idx: int | None = None
    best_p = -1.0
    candidates = (1, 2, 3) if allow_execute_prev else (1, 3)
    for idx in candidates:
        p = float(probs[idx])
        if p >= stream_threshold and p > best_p:
            best_idx = idx
            best_p = p

    acc_allowed = probs.size > 4 and (word_count is None or word_count >= min_accidental_words)
    if acc_allowed and p_acc >= accidental_stream_threshold and p_acc > best_p:
        best_idx = 4
        best_p = p_acc

    if best_idx is not None:
        return GATE_LABELS[best_idx], best_p
    return 'wait', p_wait


def _safe_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Return `(precision, recall, f1)` safely handling zero denominators."""
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return prec, rec, f1


def _compute_per_gate_metrics(
    rows: Sequence[dict[str, Any]],
    pred_gates: Sequence[str],
) -> dict[str, dict[str, float | int]]:
    """Compute per-class precision/recall/F1/accuracy and support for all 5 gate labels."""
    by_gate: dict[str, dict[str, float | int]] = {}
    true_gates = [str(r['gate']) for r in rows]
    for label in GATE_LABELS:
        tp = sum(1 for t, p in zip(true_gates, pred_gates) if t == label and p == label)
        fp = sum(1 for t, p in zip(true_gates, pred_gates) if t != label and p == label)
        fn = sum(1 for t, p in zip(true_gates, pred_gates) if t == label and p != label)
        support = sum(1 for t in true_gates if t == label)
        pred_count = sum(1 for p in pred_gates if p == label)
        prec, rec, f1 = _safe_f1(tp, fp, fn)
        by_gate[label] = {
            'support': support,
            'pred_count': pred_count,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'accuracy': (tp / support) if support else 0.0,
        }
    return by_gate


def _compute_trigger_nll(rows: Sequence[dict[str, Any]], g_probs: np.ndarray) -> float:
    """Compute unweighted mean cross-entropy (nats) matching `trigger_batch_loss`'s exact target distribution."""
    if not rows:
        return 0.0
    total = 0.0
    n_classes = int(g_probs.shape[-1]) if g_probs.ndim >= 2 else len(GATE_LABELS)
    for i, row in enumerate(rows):
        gate_id = int(row.get('gate_id', GATE_TO_ID[str(row['gate'])]))
        if gate_id == 0 and row.get('is_turn_end_valid') and n_classes >= 2:
            p0 = max(1e-12, min(1.0, float(g_probs[i, 0])))
            p1 = max(1e-12, min(1.0, float(g_probs[i, 1])))
            total += -(0.75 * math.log(p0) + 0.25 * math.log(p1))
        else:
            p = max(1e-12, min(1.0, float(g_probs[i, gate_id])))
            total += -math.log(p)
    return total / len(rows)


def _compute_trigger_scalar_metrics(
    rows: Sequence[dict[str, Any]],
    g_probs: np.ndarray,
    *,
    stream_threshold: float = DEFAULT_STREAM_THRESHOLD,
    turn_end_threshold: float = DEFAULT_TURN_END_THRESHOLD,
    accidental_stream_threshold: float = DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    min_accidental_words: int = MIN_ACCIDENTAL_WORDS,
    prefix: str = 'val',
) -> tuple[dict[str, Any], list[str], list[list[tuple[int, dict[str, Any]]]]]:
    """Compute flat per-word and trajectory-level trigger metrics on pre-computed probabilities."""
    n = len(rows)
    kp = f'{prefix}/' if prefix else ''

    # 1. Score per-word classification, binary actionable trigger F1, exact action F1, accidental F1, and negative FPRs.
    gate_correct = 0
    trig_tp = trig_fp = trig_fn = 0
    act_tp = act_fp = act_fn = 0
    acc_tp = acc_fp = acc_fn = 0
    wait_total = wait_fp = 0
    bneg_total = bneg_fp = 0
    chitchat_total = chitchat_fp = 0
    pred_gates: list[str] = []

    for i, row in enumerate(rows):
        true_gate = str(row['gate'])
        wc = count_active_words(str(row.get('state') or ''))
        # `execute_prev` is strictly a mid-stream clause boundary (never a VAD turn-end flush).
        use_turn_end = bool(row.get('is_turn_end', False)) and true_gate != 'execute_prev'
        pred_gate, _ = decide_gate_action(
            g_probs[i],
            stream_threshold=stream_threshold,
            turn_end=use_turn_end,
            turn_end_threshold=turn_end_threshold,
            accidental_stream_threshold=accidental_stream_threshold,
            min_accidental_words=min_accidental_words,
            word_count=wc,
        )
        pred_gates.append(pred_gate)

        if pred_gate == true_gate:
            gate_correct += 1

        true_actionable = true_gate in ACTIONABLE_GATES
        pred_actionable = pred_gate in ACTIONABLE_GATES

        # Binary actionable trigger metrics (pred in ACTIONABLE_GATES vs true in ACTIONABLE_GATES).
        if true_actionable and pred_actionable:
            trig_tp += 1
        elif not true_actionable and pred_actionable:
            trig_fp += 1
        elif true_actionable and not pred_actionable:
            trig_fn += 1

        # Exact actionable class metrics (execute_now, execute_prev, conversation).
        if true_actionable and pred_gate == true_gate:
            act_tp += 1
        elif pred_actionable and pred_gate != true_gate:
            act_fp += 1
        if true_actionable and pred_gate != true_gate:
            act_fn += 1

        # Exact per-word accidental class metrics.
        if true_gate == 'accidental' and pred_gate == 'accidental':
            acc_tp += 1
        elif pred_gate == 'accidental' and true_gate != 'accidental':
            acc_fp += 1
        elif true_gate == 'accidental' and pred_gate != 'accidental':
            acc_fn += 1

        # Wait, boundary-negative, and chitchat/ambient/accidental false positive rates.
        if true_gate == 'wait':
            wait_total += 1
            is_fp = pred_gate != 'wait'
            if is_fp:
                wait_fp += 1
            if row.get('is_boundary_neg'):
                bneg_total += 1
                if is_fp:
                    bneg_fp += 1
        if not true_actionable and _is_chitchat_row(row):
            chitchat_total += 1
            if pred_actionable:
                chitchat_fp += 1

    # 2. Group rows by trajectory_id sorted by word_index and simulate word-by-word streaming.
    trajectories: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for i, row in enumerate(rows):
        tid = str(row.get('trajectory_id') or row.get('turn') or f'row_{i}')
        trajectories.setdefault(tid, []).append((i, row))

    sorted_trajs: list[list[tuple[int, dict[str, Any]]]] = []
    actionable_total = 0
    actionable_triggered = 0
    actionable_premature = 0
    actionable_exact = 0
    actionable_false_early_drop = 0
    delays: list[int] = []
    neg_total = 0
    neg_fp = 0
    neg_conv_leak = 0
    acc_traj_total = 0
    acc_traj_early_dropped = 0
    acc_traj_cleanly_dropped = 0
    acc_traj_conv_leak = 0

    for traj_entries in trajectories.values():
        traj = sorted(traj_entries, key=lambda pair: (int(pair[1].get('word_index', pair[0])), pair[0]))
        sorted_trajs.append(traj)
        gt_positions = [pos for pos, (_, r) in enumerate(traj) if str(r['gate']) in ACTIONABLE_GATES]
        final_turn_end_valid = bool(traj[-1][1].get('is_turn_end_valid', False))
        is_actionable = bool(gt_positions) or final_turn_end_valid
        is_accidental_traj = (not is_actionable) and any(_is_accidental_row(r) for _, r in traj)

        # Simulate mid-stream word-by-word, stopping on accidental early drop or actionable trigger.
        pred_first_pos: int | None = None
        pred_action = 'wait'
        early_dropped = False
        for pos, (row_idx, r) in enumerate(traj):
            wc = count_active_words(str(r.get('state') or ''))
            act, _ = decide_gate_action(
                g_probs[row_idx],
                stream_threshold=stream_threshold,
                turn_end=False,
                accidental_stream_threshold=accidental_stream_threshold,
                min_accidental_words=min_accidental_words,
                word_count=wc,
            )
            if act == 'accidental':
                early_dropped = True
                pred_action = 'accidental'
                break
            if act in ACTIONABLE_GATES:
                pred_first_pos = pos
                pred_action = act
                break

        # Flush final unacted prefix at turn end unless already triggered or early-dropped.
        if pred_first_pos is None and not early_dropped:
            last_row_idx = traj[-1][0]
            act, _ = decide_gate_action(
                g_probs[last_row_idx],
                stream_threshold=stream_threshold,
                turn_end=True,
                turn_end_threshold=turn_end_threshold,
                accidental_stream_threshold=accidental_stream_threshold,
                min_accidental_words=min_accidental_words,
            )
            pred_action = act
            if act in ACTIONABLE_GATES:
                pred_first_pos = len(traj) - 1

        if is_actionable:
            actionable_total += 1
            gt_first_pos = gt_positions[0] if gt_positions else (len(traj) - 1)
            if early_dropped:
                actionable_false_early_drop += 1
            if pred_first_pos is not None:
                actionable_triggered += 1
                if pred_first_pos < gt_first_pos:
                    actionable_premature += 1
                else:
                    delay = pred_first_pos - gt_first_pos
                    delays.append(delay)
                    if delay == 0:
                        actionable_exact += 1
        else:
            neg_total += 1
            if pred_first_pos is not None:
                neg_fp += 1
                if pred_action == 'conversation':
                    neg_conv_leak += 1
            if is_accidental_traj:
                acc_traj_total += 1
                if early_dropped:
                    acc_traj_early_dropped += 1
                if pred_first_pos is None:
                    acc_traj_cleanly_dropped += 1
                if pred_action == 'conversation':
                    acc_traj_conv_leak += 1

    # 3. Aggregate per-word and trajectory-level metrics into the prefixed dictionary.
    trig_prec, trig_rec, trig_f1 = _safe_f1(trig_tp, trig_fp, trig_fn)
    act_prec, act_rec, act_f1 = _safe_f1(act_tp, act_fp, act_fn)
    acc_prec, acc_rec, acc_f1 = _safe_f1(acc_tp, acc_fp, acc_fn)
    mean_nll = _compute_trigger_nll(rows, g_probs)
    perplexity = math.exp(max(0.0, min(20.0, mean_nll)))

    out: dict[str, Any] = {
        f'{kp}perplexity': float(perplexity),
        f'{kp}gate_accuracy': gate_correct / n,
        f'{kp}trigger_precision': trig_prec,
        f'{kp}trigger_recall': trig_rec,
        f'{kp}trigger_f1': trig_f1,
        f'{kp}action_precision': act_prec,
        f'{kp}action_recall': act_rec,
        f'{kp}action_f1': act_f1,
        f'{kp}accidental_precision': acc_prec,
        f'{kp}accidental_recall': acc_rec,
        f'{kp}accidental_f1': acc_f1,
        f'{kp}wait_fpr': wait_fp / max(1, wait_total),
        f'{kp}boundary_fpr': bneg_fp / bneg_total if bneg_total else 0.0,
        f'{kp}traj_premature_rate': actionable_premature / actionable_total if actionable_total else 0.0,
        f'{kp}traj_exact_boundary_rate': actionable_exact / actionable_total if actionable_total else 0.0,
        f'{kp}traj_trigger_recall': actionable_triggered / actionable_total if actionable_total else 0.0,
        f'{kp}traj_false_early_drop_rate': (
            actionable_false_early_drop / actionable_total if actionable_total else 0.0
        ),
        f'{kp}traj_accidental_early_drop_recall': (
            acc_traj_early_dropped / acc_traj_total if acc_traj_total else 0.0
        ),
        f'{kp}traj_accidental_drop_recall': (
            acc_traj_cleanly_dropped / acc_traj_total if acc_traj_total else 0.0
        ),
        f'{kp}traj_accidental_conv_leak_rate': (
            acc_traj_conv_leak / acc_traj_total
            if acc_traj_total
            else (neg_conv_leak / neg_total if neg_total else 0.0)
        ),
        f'{kp}traj_mean_delay_words': float(np.mean(delays)) if delays else 0.0,
        f'{kp}traj_p95_delay_words': float(np.percentile(delays, 95)) if delays else 0.0,
        f'{kp}traj_neg_fpr': neg_fp / neg_total if neg_total else 0.0,
    }
    if chitchat_total:
        out[f'{kp}chitchat_fpr'] = chitchat_fp / chitchat_total
    return out, pred_gates, sorted_trajs


def compute_trigger_metrics(
    rows: Sequence[dict[str, Any]],
    gate_logits: np.ndarray,
    *,
    stream_threshold: float = DEFAULT_STREAM_THRESHOLD,
    turn_end_threshold: float = DEFAULT_TURN_END_THRESHOLD,
    accidental_stream_threshold: float = DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    min_accidental_words: int = MIN_ACCIDENTAL_WORDS,
    prefix: str = 'val',
    include_breakdowns: bool = True,
) -> dict[str, Any]:
    """Compute per-word, trajectory-level, per-gate, and per-(domain, pattern) streaming metrics."""
    if not rows:
        return {}
    g_probs = softmax(gate_logits)
    out, pred_gates, sorted_trajs = _compute_trigger_scalar_metrics(
        rows,
        g_probs,
        stream_threshold=stream_threshold,
        turn_end_threshold=turn_end_threshold,
        accidental_stream_threshold=accidental_stream_threshold,
        min_accidental_words=min_accidental_words,
        prefix=prefix,
    )
    if not include_breakdowns:
        return out

    out[f'{prefix}/by_gate'] = _compute_per_gate_metrics(rows, pred_gates)

    dp_indices: dict[str, list[int]] = {}
    dom_indices: dict[str, list[int]] = {}
    pat_indices: dict[str, list[int]] = {}
    dp_traj_counts: dict[str, int] = {}
    dom_traj_counts: dict[str, int] = {}
    pat_traj_counts: dict[str, int] = {}

    for traj in sorted_trajs:
        dom, pat = _resolve_trajectory_domain_pattern(traj)
        dp_key = f'{dom}:{pat}'
        dp_traj_counts[dp_key] = dp_traj_counts.get(dp_key, 0) + 1
        dom_traj_counts[dom] = dom_traj_counts.get(dom, 0) + 1
        pat_traj_counts[pat] = pat_traj_counts.get(pat, 0) + 1
        idxs = [row_idx for row_idx, _ in traj]
        dp_indices.setdefault(dp_key, []).extend(idxs)
        dom_indices.setdefault(dom, []).extend(idxs)
        pat_indices.setdefault(pat, []).extend(idxs)

    def _build_slice_map(
        bucket_indices: dict[str, list[int]],
        traj_counts: dict[str, int],
    ) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for key in sorted(bucket_indices):
            idxs = bucket_indices[key]
            slice_rows = [rows[i] for i in idxs]
            slice_probs = g_probs[np.asarray(idxs, dtype=np.int64)]
            slice_m, _, _ = _compute_trigger_scalar_metrics(
                slice_rows,
                slice_probs,
                stream_threshold=stream_threshold,
                turn_end_threshold=turn_end_threshold,
                accidental_stream_threshold=accidental_stream_threshold,
                min_accidental_words=min_accidental_words,
                prefix='',
            )
            slice_m['rows'] = len(slice_rows)
            slice_m['trajectories'] = traj_counts.get(key, 0)
            result[key] = slice_m
        return result

    out[f'{prefix}/by_domain_pattern'] = _build_slice_map(dp_indices, dp_traj_counts)
    out[f'{prefix}/by_domain'] = _build_slice_map(dom_indices, dom_traj_counts)
    out[f'{prefix}/by_pattern'] = _build_slice_map(pat_indices, pat_traj_counts)
    return out


def sweep_trigger_thresholds(
    rows: Sequence[dict[str, Any]],
    gate_logits: np.ndarray,
    *,
    stream_candidates: Sequence[float] | None = None,
    turn_end_candidates: Sequence[float] | None = None,
    accidental_stream_candidates: Sequence[float] | None = None,
    min_accidental_words_candidates: Sequence[int] | None = None,
    max_false_early_drop_rate: float = DEFAULT_MAX_FALSE_EARLY_DROP_RATE,
) -> TriggerCalibration:
    """Calibrate Stage 1 thresholds sequentially on validation logits with `< 0.5%` false early-drop constraint."""
    if not rows:
        return TriggerCalibration()

    stream_grid = (
        [float(t) for t in stream_candidates]
        if stream_candidates is not None
        else [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97]
    )
    acc_grid = (
        [float(t) for t in accidental_stream_candidates]
        if accidental_stream_candidates is not None
        else [0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99]
    )
    min_words_grid = (
        [int(w) for w in min_accidental_words_candidates]
        if min_accidental_words_candidates is not None
        else [MIN_ACCIDENTAL_WORDS, MIN_ACCIDENTAL_WORDS + 1, MIN_ACCIDENTAL_WORDS + 2]
    )
    turn_end_grid = (
        [float(t) for t in turn_end_candidates]
        if turn_end_candidates is not None
        else [round(0.10 + 0.05 * i, 2) for i in range(14)]
    )

    # 1. Sweep stream_threshold optimizing trajectory-level streaming accuracy and premature/FPR tradeoffs.
    def _stream_score(m: dict[str, float]) -> tuple[float, float, float]:
        return (
            m.get('val/traj_exact_boundary_rate', 0.0)
            - 0.5 * m.get('val/traj_premature_rate', 0.0)
            - 0.3 * m.get('val/traj_neg_fpr', 0.0),
            m.get('val/action_f1', 0.0),
            -m.get('val/boundary_fpr', m.get('val/wait_fpr', 0.0)),
        )

    best_stream_t = float(DEFAULT_STREAM_THRESHOLD)
    best_m = compute_trigger_metrics(
        rows,
        gate_logits,
        stream_threshold=best_stream_t,
        turn_end_threshold=DEFAULT_TURN_END_THRESHOLD,
        accidental_stream_threshold=DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
        min_accidental_words=MIN_ACCIDENTAL_WORDS,
        prefix='val',
        include_breakdowns=False,
    )
    best_s_score = _stream_score(best_m)
    for t in stream_grid:
        m = compute_trigger_metrics(
            rows,
            gate_logits,
            stream_threshold=t,
            turn_end_threshold=DEFAULT_TURN_END_THRESHOLD,
            accidental_stream_threshold=DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
            min_accidental_words=MIN_ACCIDENTAL_WORDS,
            prefix='val',
            include_breakdowns=False,
        )
        score = _stream_score(m)
        if score > best_s_score:
            best_s_score = score
            best_stream_t = float(t)
            best_m = m

    # 2. Calibrate (accidental_stream_threshold, min_accidental_words) keeping false early-drop rate < 0.5%.
    acc_evals: list[tuple[float, int, dict[str, float]]] = []
    for min_w in min_words_grid:
        for t_acc in acc_grid:
            m = compute_trigger_metrics(
                rows,
                gate_logits,
                stream_threshold=best_stream_t,
                turn_end_threshold=DEFAULT_TURN_END_THRESHOLD,
                accidental_stream_threshold=t_acc,
                min_accidental_words=min_w,
                prefix='val',
                include_breakdowns=False,
            )
            acc_evals.append((t_acc, min_w, m))

    safe_evals = [
        item
        for item in acc_evals
        if item[2].get('val/traj_false_early_drop_rate', 0.0) < max_false_early_drop_rate
    ]
    if safe_evals:
        best_acc_t, best_min_w, best_m = max(
            safe_evals,
            key=lambda item: (
                item[2].get('val/traj_accidental_early_drop_recall', 0.0),
                -item[2].get('val/traj_false_early_drop_rate', 0.0),
                1 if item[0] >= DEFAULT_ACCIDENTAL_STREAM_THRESHOLD else 0,
                -abs(item[0] - DEFAULT_ACCIDENTAL_STREAM_THRESHOLD),
                -item[1],
            ),
        )
    else:
        # Fallback when no candidate clears the strict cap: pick lowest false early-drop, most conservative gate.
        best_acc_t, best_min_w, best_m = max(
            acc_evals,
            key=lambda item: (
                -item[2].get('val/traj_false_early_drop_rate', 1.0),
                item[0],
                item[1],
            ),
        )

    # 3. Sweep turn_end_threshold maximizing recall minus neg FPR while minimizing accidental->conversation leakage.
    def _turn_end_score(m: dict[str, float]) -> tuple[float, float, float]:
        return (
            m.get('val/traj_trigger_recall', 0.0) - m.get('val/traj_neg_fpr', 0.0),
            -m.get('val/traj_accidental_conv_leak_rate', 0.0),
            -m.get('val/traj_neg_fpr', 0.0),
        )

    best_turn_end_t = float(DEFAULT_TURN_END_THRESHOLD)
    best_te_score = _turn_end_score(best_m)
    for t in turn_end_grid:
        m = compute_trigger_metrics(
            rows,
            gate_logits,
            stream_threshold=best_stream_t,
            turn_end_threshold=t,
            accidental_stream_threshold=best_acc_t,
            min_accidental_words=best_min_w,
            prefix='val',
            include_breakdowns=False,
        )
        score = _turn_end_score(m)
        if score > best_te_score:
            best_te_score = score
            best_turn_end_t = float(t)
            best_m = m

    final_metrics = compute_trigger_metrics(
        rows,
        gate_logits,
        stream_threshold=float(best_stream_t),
        turn_end_threshold=float(best_turn_end_t),
        accidental_stream_threshold=float(best_acc_t),
        min_accidental_words=int(best_min_w),
        prefix='val',
        include_breakdowns=True,
    )

    return TriggerCalibration(
        stream_threshold=float(best_stream_t),
        turn_end_threshold=float(best_turn_end_t),
        accidental_stream_threshold=float(best_acc_t),
        min_accidental_words=int(best_min_w),
        metrics=final_metrics,
    )


def evaluate_trigger_model(
    student,
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int = 256,
    stream_threshold: float = DEFAULT_STREAM_THRESHOLD,
    turn_end_threshold: float = DEFAULT_TURN_END_THRESHOLD,
    accidental_stream_threshold: float = DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    min_accidental_words: int = MIN_ACCIDENTAL_WORDS,
    cpu_bf16: bool = False,
    precision: str = 'auto',
    prefix: str = 'eval',
    include_breakdowns: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run batched inference over `rows` with `TriggerGateStudent` and return `(metrics, gate_logits)`."""
    if not rows:
        return {}, np.zeros((0, len(GATE_LABELS)), dtype=np.float32)

    was_training = student.training
    student.eval()
    dev = student_device(student)
    encoded = student.encode_texts([r['state'] for r in rows])

    # Sort by token length to minimize padding waste during inference, then restore original order.
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    sorted_seqs = [encoded[i] for i in order]
    chunks: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(sorted_seqs), batch_size):
                batch = {
                    k: v.to(dev)
                    for k, v in student.collate_ids(sorted_seqs[start:start + batch_size]).items()
                }
                with autocast_context(dev, cpu_bf16=cpu_bf16, precision=precision):
                    g_log = student(**batch)
                chunks.append(g_log.float().cpu().numpy())
    finally:
        student.train(was_training)

    g_sorted = np.concatenate(chunks, axis=0)
    g_all = np.empty_like(g_sorted)
    g_all[np.asarray(order, dtype=np.int64)] = g_sorted

    metrics = compute_trigger_metrics(
        rows,
        g_all,
        stream_threshold=stream_threshold,
        turn_end_threshold=turn_end_threshold,
        accidental_stream_threshold=accidental_stream_threshold,
        min_accidental_words=min_accidental_words,
        prefix=prefix,
        include_breakdowns=include_breakdowns,
    )
    return metrics, g_all
