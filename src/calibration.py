"""Confidence calibration (extra experiment E1): temperature scaling (Guo et al., 2017) and calibration metrics.

A classifier is *calibrated* when, among the predictions made with confidence p, a fraction p is correct.
Temperature scaling divides all logits by one scalar T > 0 fitted on the validation set (minimum NLL):
the arg-max, and therefore accuracy, does not change; only the confidence is corrected.
"""
import numpy as np


def softmax(logits, T=1.0):
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, labels, T=1.0):
    p = softmax(logits, T)
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, None)).mean())


def fit_temperature(logits, labels, grid=None):
    """1-D search of log T minimising the validation NLL (coarse grid, then a fine grid around the best)."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400)) if grid is None else grid
    losses = [nll(logits, labels, t) for t in grid]
    t0 = grid[int(np.argmin(losses))]
    fine = np.exp(np.linspace(np.log(t0 / 1.2), np.log(t0 * 1.2), 400))
    losses = [nll(logits, labels, t) for t in fine]
    return float(fine[int(np.argmin(losses))])


def reliability(probs, labels, n_bins=15):
    """Per-bin confidence, accuracy and count (equal-width bins of the max probability)."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append({"bin_low": lo, "bin_high": hi, "count": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    return rows


def ece(probs, labels, n_bins=15):
    """Expected Calibration Error: weighted mean |accuracy - confidence| over the bins."""
    n = len(labels)
    return float(sum(r["count"] / n * abs(r["accuracy"] - r["confidence"])
                     for r in reliability(probs, labels, n_bins) if r["count"]))


def summary(logits, labels, T=1.0, threshold=0.60):
    """All the metrics reported in the calibration table, for one temperature."""
    p = softmax(logits, T)
    conf, pred = p.max(1), p.argmax(1)
    wrong = pred != labels
    onehot = np.eye(p.shape[1])[labels]
    return {
        "temperature": round(T, 4),
        "accuracy_%": round(100 * (~wrong).mean(), 2),
        "NLL": round(nll(logits, labels, T), 4),
        "ECE_%": round(100 * ece(p, labels), 2),
        "Brier": round(float(((p - onehot) ** 2).sum(1).mean()), 4),
        "mean_confidence_%": round(100 * conf.mean(), 2),
        "mean_conf_on_errors_%": round(100 * conf[wrong].mean(), 2) if wrong.any() else np.nan,
        "errors_with_conf>0.90": int((wrong & (conf > 0.90)).sum()),
        f"errors_flagged_low_conf(<{threshold})_%": round(100 * (conf[wrong] < threshold).mean(), 1) if wrong.any() else np.nan,
        f"correct_flagged_low_conf(<{threshold})_%": round(100 * (conf[~wrong] < threshold).mean(), 1),
    }
