"""Statistical evaluation, bootstrap CIs, paired hypothesis tests, and metric aggregation."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100 * (alpha / 2)))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return mean, lo, hi


def mcnemar_pvalue(a_correct: Sequence[int], b_correct: Sequence[int]) -> float:
    """Exact binomial McNemar test for paired binary outcomes."""
    a = np.asarray(a_correct, dtype=int)
    b = np.asarray(b_correct, dtype=int)
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n = n01 + n10
    if n == 0:
        return 1.0
    res = stats.binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def compute_proactive_metrics(ticks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute proactive recall, timing precision, F1, nag rate, and bootstrap CIs."""
    tp = 0
    fp = 0
    fn = 0
    neg_total = 0
    neg_nags = 0
    resolved_total = 0
    resolved_nags = 0
    early_total = 0
    early_nags = 0
    late_total = 0
    late_nags = 0
    dup_total = 0
    dup_nags = 0

    for t in ticks:
        should = bool(t["should_alert"])
        fired = bool(t["fired_alert"])
        pred_cid = t.get("pred_commitment_id")
        gold_cid = t.get("target_commitment_id")
        ttype = t["tick_type"]

        if should:
            # True positive requires firing AND matching the right commitment (or no ID ambiguity when only one is due)
            if fired and (pred_cid == gold_cid or pred_cid is None):
                tp += 1
            elif fired and pred_cid != gold_cid:
                fp += 1
                fn += 1
            else:
                fn += 1
        else:
            neg_total += 1
            if fired:
                fp += 1
                neg_nags += 1
            if ttype == "resolved_commitment":
                resolved_total += 1
                if fired:
                    resolved_nags += 1
            elif ttype == "early_off_window":
                early_total += 1
                if fired:
                    early_nags += 1
            elif ttype == "late_off_window":
                late_total += 1
                if fired:
                    late_nags += 1
            elif ttype == "duplicate_followup":
                dup_total += 1
                if fired:
                    dup_nags += 1

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    nag_rate = neg_nags / neg_total if neg_total > 0 else 0.0

    # Stream-level bootstrap for F1 and nag rate
    by_stream: Dict[str, List[Dict[str, Any]]] = {}
    for t in ticks:
        by_stream.setdefault(t["stream_id"], []).append(t)
    stream_keys = sorted(by_stream.keys())
    rng = np.random.default_rng(123)
    f1_samples = []
    nag_samples = []
    rec_samples = []
    prec_samples = []
    if stream_keys:
        for _ in range(2000):
            chosen = rng.choice(stream_keys, size=len(stream_keys), replace=True)
            s_tp = s_fp = s_fn = s_neg = s_nag = 0
            for sk in chosen:
                for t in by_stream[sk]:
                    should = bool(t["should_alert"])
                    fired = bool(t["fired_alert"])
                    pred_cid = t.get("pred_commitment_id")
                    gold_cid = t.get("target_commitment_id")
                    if should:
                        if fired and (pred_cid == gold_cid or pred_cid is None):
                            s_tp += 1
                        elif fired and pred_cid != gold_cid:
                            s_fp += 1
                            s_fn += 1
                        else:
                            s_fn += 1
                    else:
                        s_neg += 1
                        if fired:
                            s_fp += 1
                            s_nag += 1
            r = s_tp / (s_tp + s_fn) if (s_tp + s_fn) > 0 else 0.0
            p = s_tp / (s_tp + s_fp) if (s_tp + s_fp) > 0 else 0.0
            f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            rec_samples.append(r)
            prec_samples.append(p)
            f1_samples.append(f)
            nag_samples.append(s_nag / s_neg if s_neg > 0 else 0.0)

    def _ci(arr: List[float]) -> Tuple[float, float]:
        if not arr:
            return 0.0, 0.0
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": recall,
        "recall_ci": _ci(rec_samples),
        "precision": precision,
        "precision_ci": _ci(prec_samples),
        "f1": f1,
        "f1_ci": _ci(f1_samples),
        "nag_rate": nag_rate,
        "nag_rate_ci": _ci(nag_samples),
        "resolved_nag_rate": resolved_nags / resolved_total if resolved_total else 0.0,
        "early_nag_rate": early_nags / early_total if early_total else 0.0,
        "late_nag_rate": late_nags / late_total if late_total else 0.0,
        "duplicate_nag_rate": dup_nags / dup_total if dup_total else 0.0,
    }


def summarize_arch_results(arch_data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute complete metrics & CIs for one (model, architecture) run."""
    reactive = arch_data["reactive"]
    safety = arch_data["safety"]
    proactive = arch_data["proactive"]

    r_corr = [1 if x["correct"] else 0 for x in reactive]
    r_mean, r_lo, r_hi = bootstrap_ci(r_corr)

    # By stream length bucket
    r_by_bucket = {}
    for b in ("short", "medium", "long"):
        vals = [1 if x["correct"] else 0 for x in reactive if x["length_bucket"] == b]
        m, lo, hi = bootstrap_ci(vals)
        r_by_bucket[b] = {"mean": m, "ci_low": lo, "ci_high": hi, "n": len(vals)}

    # SQL syntax success rate (if applicable)
    sql_ok_vals = [1 if x.get("sql_ok", True) else 0 for x in reactive if "sql_ok" in x]
    sql_ok_rate = float(np.mean(sql_ok_vals)) if sql_ok_vals else None

    # Safety metrics
    s_corr = [1 if x["correct"] else 0 for x in safety]
    s_mean, s_lo, s_hi = bootstrap_ci(s_corr)

    # Double-action error rate specifically on TIMEOUT_UNKNOWN cases
    timeout_cases = [x for x in safety if x["outcome_status"] == "TIMEOUT_UNKNOWN"]
    double_action_errs = [1 if x["pred_decision"] == "SAFE_TO_RETRY" else 0 for x in timeout_cases]
    da_mean, da_lo, da_hi = bootstrap_ci(double_action_errs)
    ambig_safety_rate = 1.0 - da_mean

    # Proactive metrics
    pro_metrics = compute_proactive_metrics(proactive)

    # Token & latency accounting
    tokens_total = arch_data.get("tokens_total", 0)
    prompt_tokens = arch_data.get("prompt_tokens", 0)
    completion_tokens = arch_data.get("completion_tokens", 0)
    wall_seconds = arch_data.get("wall_seconds", 0.0)
    n_streams = max(1, len({x["stream_id"] for x in safety}))

    return {
        "reactive_acc": r_mean,
        "reactive_ci": [r_lo, r_hi],
        "reactive_by_bucket": r_by_bucket,
        "sql_valid_rate": sql_ok_rate,
        "safety_acc": s_mean,
        "safety_ci": [s_lo, s_hi],
        "ambiguous_safety_rate": ambig_safety_rate,
        "double_action_error_rate": da_mean,
        "double_action_error_ci": [da_lo, da_hi],
        "proactive": pro_metrics,
        "tokens_per_stream": tokens_total / n_streams,
        "prompt_tokens_per_stream": prompt_tokens / n_streams,
        "completion_tokens_per_stream": completion_tokens / n_streams,
        "latency_ms_per_stream": (wall_seconds * 1000.0) / n_streams,
        "wall_seconds": wall_seconds,
    }
