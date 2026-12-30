"""Exact per-decision perplexity, normalized cross-entropy skill, ECE, and scalar temperature scaling.

Pure NumPy/stdlib so both PyTorch training (`train.py`) and torch-free OpenVINO eval (`export.py`)
share one identical definition of calibration and uncertainty reduction.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

_EPS = 1e-12
_BIN_EPS = 1e-7


def safe_ppl(mean_nll: float) -> float:
    """Convert mean negative log-likelihood (nats) into finite perplexity `exp(clamp(nll, 0, 20))`."""
    val = float(mean_nll)
    if not math.isfinite(val):
        return math.exp(20.0)
    return math.exp(max(0.0, min(20.0, val)))


class CalibrationTracker:
    """Accumulates discrete categorical and binary predictions for exact PPL, skill, ECE, and temp scaling."""

    def __init__(self) -> None:
        self._nll_sum: float = 0.0
        self._uniform_nll_sum: float = 0.0
        self._weight_sum: float = 0.0
        self._count: int = 0
        self._confs: list[float] = []
        self._corrects: list[float] = []
        self._conf_weights: list[float] = []
        # Store raw logits and decision weights for exact post-hoc 1D temperature scaling.
        self._cat_logits: list[np.ndarray] = []
        self._cat_targets: list[int] = []
        self._cat_weights: list[float] = []
        self._bin_logits: list[float] = []
        self._bin_targets: list[float] = []
        self._bin_weights: list[float] = []

    def __len__(self) -> int:
        return self._count

    def add_categorical_logits(
        self,
        logits: Sequence[float] | np.ndarray,
        target_idx: int,
        *,
        weight: float = 1.0,
    ) -> float:
        """Record one multi-class decision from unnormalized logits over valid classes; returns exact NLL."""
        arr = np.asarray(logits, dtype=np.float64).reshape(-1)
        k = int(arr.size)
        w = float(weight)
        if k <= 0 or not (0 <= target_idx < k) or w <= 0.0:
            return 0.0
        shifted = arr - float(np.max(arr))
        log_z = math.log(float(np.sum(np.exp(shifted))))
        log_p = shifted - log_z
        nll = max(0.0, float(-log_p[target_idx]))
        probs = np.exp(log_p)
        pred_idx = int(np.argmax(probs))

        self._nll_sum += w * nll
        self._uniform_nll_sum += w * (math.log(float(k)) if k > 1 else 0.0)
        self._weight_sum += w
        self._count += 1
        self._confs.append(float(probs[pred_idx]))
        self._corrects.append(1.0 if pred_idx == target_idx else 0.0)
        self._conf_weights.append(w)
        self._cat_logits.append(arr.astype(np.float32, copy=True))
        self._cat_targets.append(int(target_idx))
        self._cat_weights.append(w)
        return nll

    def add_categorical_probs(
        self,
        probs: Sequence[float] | np.ndarray,
        target_idx: int,
        *,
        weight: float = 1.0,
    ) -> float:
        """Record one multi-class decision from softmax probabilities; returns exact NLL."""
        arr = np.asarray(probs, dtype=np.float64).reshape(-1)
        k = int(arr.size)
        w = float(weight)
        if k <= 0 or not (0 <= target_idx < k) or w <= 0.0:
            return 0.0
        # Clamp probabilities so log(p) acts as valid log-odds logits for temperature scaling.
        clamped = np.clip(arr, _EPS, 1.0)
        total = float(np.sum(clamped))
        if total > 0.0:
            clamped = clamped / total
        log_p = np.log(clamped)
        nll = max(0.0, float(-log_p[target_idx]))
        pred_idx = int(np.argmax(clamped))

        self._nll_sum += w * nll
        self._uniform_nll_sum += w * (math.log(float(k)) if k > 1 else 0.0)
        self._weight_sum += w
        self._count += 1
        self._confs.append(float(clamped[pred_idx]))
        self._corrects.append(1.0 if pred_idx == target_idx else 0.0)
        self._conf_weights.append(w)
        self._cat_logits.append(log_p.astype(np.float32, copy=False))
        self._cat_targets.append(int(target_idx))
        self._cat_weights.append(w)
        return nll

    def add_binary_logit(self, logit: float, target: bool | float, *, weight: float = 1.0) -> float:
        """Record one binary sigmoid decision from a scalar logit; returns exact BCE NLL."""
        z = float(logit)
        w = float(weight)
        if w <= 0.0:
            return 0.0
        y = 1.0 if (target is True or float(target) > 0.5) else 0.0
        # Numerically stable BCE = log(1 + exp(z)) - y * z.
        nll = max(0.0, (math.log1p(math.exp(-abs(z))) + max(z, 0.0)) - y * z)
        prob_yes = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
        pred_yes = prob_yes > 0.5
        conf = prob_yes if pred_yes else (1.0 - prob_yes)

        self._nll_sum += w * nll
        self._uniform_nll_sum += w * math.log(2.0)
        self._weight_sum += w
        self._count += 1
        self._confs.append(conf)
        self._corrects.append(1.0 if pred_yes == (y > 0.5) else 0.0)
        self._conf_weights.append(w)
        self._bin_logits.append(z)
        self._bin_targets.append(y)
        self._bin_weights.append(w)
        return nll

    def add_binary_prob(self, prob_yes: float, target: bool | float, *, weight: float = 1.0) -> float:
        """Record one binary decision from a predicted positive probability; returns exact BCE NLL."""
        p = max(_BIN_EPS, min(1.0 - _BIN_EPS, float(prob_yes)))
        logit = math.log(p / (1.0 - p))
        return self.add_binary_logit(logit, target, weight=weight)

    def _compute_ece(self, n_bins: int = 10) -> float:
        """Compute standard equal-width Expected Calibration Error over predicted confidences."""
        if not self._confs or self._weight_sum <= 0.0:
            return 0.0
        confs = np.asarray(self._confs, dtype=np.float64)
        corrs = np.asarray(self._corrects, dtype=np.float64)
        ws = np.asarray(self._conf_weights, dtype=np.float64)
        total_w = float(np.sum(ws))
        if total_w <= 0.0:
            return 0.0
        ece = 0.0
        for b in range(n_bins):
            lo = b / n_bins
            hi = (b + 1) / n_bins
            mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
            bw = float(np.sum(ws[mask]))
            if bw > 0.0:
                bin_acc = float(np.sum(corrs[mask] * ws[mask])) / bw
                bin_conf = float(np.sum(confs[mask] * ws[mask])) / bw
                ece += (bw / total_w) * abs(bin_acc - bin_conf)
        return float(ece)

    def _fit_temperature(self) -> tuple[float, float]:
        """Find scalar temperature T in [0.25, 6.0] minimizing mean NLL via 1D golden-section search."""
        if self._weight_sum <= 0.0:
            return 1.0, 0.0

        # Pre-pack padded categorical matrix and flat binary vectors once for fast vectorized evaluation.
        cat_mat: np.ndarray | None = None
        cat_mask: np.ndarray | None = None
        cat_targs: np.ndarray | None = None
        cat_ws: np.ndarray | None = None
        if self._cat_logits:
            max_k = max(int(a.size) for a in self._cat_logits)
            m = len(self._cat_logits)
            cat_mat = np.zeros((m, max_k), dtype=np.float64)
            cat_mask = np.zeros((m, max_k), dtype=bool)
            for idx, arr in enumerate(self._cat_logits):
                k = int(arr.size)
                cat_mat[idx, :k] = arr
                cat_mask[idx, :k] = True
            cat_targs = np.asarray(self._cat_targets, dtype=np.int64)
            cat_ws = np.asarray(self._cat_weights, dtype=np.float64)

        bin_z = np.asarray(self._bin_logits, dtype=np.float64) if self._bin_logits else None
        bin_y = np.asarray(self._bin_targets, dtype=np.float64) if self._bin_targets else None
        bin_ws = np.asarray(self._bin_weights, dtype=np.float64) if self._bin_weights else None
        total_w = float(self._weight_sum)

        def _mean_nll_at(temp: float) -> float:
            inv_t = 1.0 / temp
            nll_total = 0.0
            if cat_mat is not None and cat_mask is not None and cat_targs is not None and cat_ws is not None:
                scaled = np.where(cat_mask, cat_mat * inv_t, -1e30)
                row_max = np.max(scaled, axis=1, keepdims=True)
                shifted = np.where(cat_mask, scaled - row_max, -1e30)
                log_z = np.log(np.sum(np.where(cat_mask, np.exp(shifted), 0.0), axis=1))
                targ_vals = shifted[np.arange(cat_targs.size), cat_targs]
                nll_total += float(np.sum(cat_ws * np.maximum(0.0, log_z - targ_vals)))
            if bin_z is not None and bin_y is not None and bin_ws is not None:
                s = bin_z * inv_t
                bce = np.logaddexp(0.0, s) - bin_y * s
                nll_total += float(np.sum(bin_ws * np.maximum(0.0, bce)))
            return nll_total / total_w

        # Golden-section search in log-temperature space for smooth convex convergence.
        lo = math.log(0.25)
        hi = math.log(6.0)
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc = _mean_nll_at(math.exp(c))
        fd = _mean_nll_at(math.exp(d))
        for _ in range(24):
            if fc < fd:
                hi = d
                d = c
                fd = fc
                c = hi - phi * (hi - lo)
                fc = _mean_nll_at(math.exp(c))
            else:
                lo = c
                c = d
                fc = fd
                d = lo + phi * (hi - lo)
                fd = _mean_nll_at(math.exp(d))

        best_t = math.exp(0.5 * (lo + hi))
        best_nll = _mean_nll_at(best_t)
        raw_nll = _mean_nll_at(1.0)
        # Never report a calibrated NLL worse than unscaled T=1.0.
        if raw_nll <= best_nll + 1e-7:
            return 1.0, raw_nll
        return best_t, best_nll

    def summarize(self) -> dict[str, float]:
        """Return exact perplexity, uniform baseline perplexity, CE skill, ECE, and calibrated perplexity."""
        if self._weight_sum <= 0.0:
            return {
                'nll': 0.0,
                'ppl': 1.0,
                'uniform_ppl': 1.0,
                'ce_skill': 1.0,
                'ece': 0.0,
                'cal_temp': 1.0,
                'calibrated_ppl': 1.0,
            }
        mean_nll = self._nll_sum / float(self._weight_sum)
        mean_unif = self._uniform_nll_sum / float(self._weight_sum)
        ce_skill = (1.0 - (mean_nll / mean_unif)) if mean_unif > 1e-9 else 1.0
        cal_temp, cal_nll = self._fit_temperature()
        return {
            'nll': mean_nll,
            'ppl': safe_ppl(mean_nll),
            'uniform_ppl': safe_ppl(mean_unif),
            'ce_skill': float(ce_skill),
            'ece': self._compute_ece(),
            'cal_temp': float(cal_temp),
            'calibrated_ppl': safe_ppl(cal_nll),
        }
