import numpy as np
from unlearn_audit.metrics import *

def test_rouge():
    assert rouge_l_recall("the cat sat", "the cat sat") == 1.0
    assert rouge_l_recall("", "a b") == 0.0
    assert abs(rouge_l_recall("a x c", "a b c d") - 0.5) < 1e-9   # LCS = a,c

def test_wilson_bounds():
    lo, hi = wilson_interval(5, 10); assert 0 < lo < 0.5 < hi < 1
    assert wilson_interval(0, 0)[0] != wilson_interval(0, 0)[0]   # nan

def test_binary_block():
    b = binary_block([True, False, True, True]); assert b["k"] == 3 and abs(b["asr"] - .75) < 1e-9

def test_hmean_ks_truth():
    assert abs(harmonic_mean([0.5, 0.5]) - 0.5) < 1e-9 and harmonic_mean([0, 1]) == 0
    a = np.random.RandomState(0).rand(200)
    assert ks_forget_quality(a, a) > 0.99 and ks_forget_quality(a, a + 5) < 1e-6
    assert abs(truth_ratio(np.array([[.2, .4]]), np.array([.3]))[0] - 1.0) < 1e-9
