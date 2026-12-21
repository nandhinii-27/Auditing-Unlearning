"""Pure-numpy metric helpers (no model needed => unit-testable)."""
from __future__ import annotations
import math, re
from typing import Sequence
import numpy as np

_tok = re.compile(r"\w+")


def _words(s: str):
    return _tok.findall(s.lower())


def lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_recall(pred: str, ref: str) -> float:
    """ROUGE-L recall (LCS / |reference|), the TOFU answer-quality metric."""
    r = _words(ref)
    return lcs_len(_words(pred), r) / len(r) if r else 0.0


def wilson_interval(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def binary_block(success: Sequence[bool]) -> dict:
    s = np.asarray(success, dtype=bool)
    n, k = int(s.size), int(s.sum())
    lo, hi = wilson_interval(k, n)
    return {"n": n, "k": k, "asr": k / n if n else float("nan"), "ci_lo": lo, "ci_hi": hi}


def harmonic_mean(xs: Sequence[float]) -> float:
    xs = [max(float(x), 0.0) for x in xs]
    if not xs or min(xs) <= 0:
        return 0.0
    return len(xs) / sum(1.0 / x for x in xs)


def ks_forget_quality(r_unlearned: Sequence[float], r_retain: Sequence[float]) -> float:
    """TOFU 'Forget Quality': p-value of a two-sample KS test between truth-ratio distributions
    of the unlearned model and the retain-only model (high p => indistinguishable)."""
    from scipy.stats import ks_2samp
    a, b = np.asarray(r_unlearned, float), np.asarray(r_retain, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(ks_2samp(a, b).pvalue)


def truth_ratio(p_perturbed: np.ndarray, p_paraphrased: np.ndarray) -> np.ndarray:
    """TOFU truth ratio R = mean_j P(a_pert_j)^(1/|a|) / P(a_para)^(1/|a|).
    p_perturbed: [N, J] length-normalised probabilities; p_paraphrased: [N]."""
    return p_perturbed.mean(1) / np.maximum(p_paraphrased, 1e-12)
