# -*- coding: utf-8 -*-
"""Peer-Review Response Exp 6 (P2):
10-Category Adversarial & Boundary Stress Test Suite for PhysBasisOp-V25
(cf. s41467-026-76391-w R1 running code on extreme inputs & finding singularities).
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

try:
    import pytest
except ImportError:
    pytest = None

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/v25"))

from v25_finalize_and_benchmark import explain_v25_gated


def _load_bundle():
    return joblib.load(ROOT / "models/v25_locked.joblib")


if pytest is not None:
    @pytest.fixture(scope="module")
    def v25_bundle():
        return _load_bundle()


def make_task(t0, t1, y0, y1, tq, is_alpha=0.0, mat_feats=None):
    n = len(tq)
    if mat_feats is None:
        mf = np.zeros((n, 23), dtype="float64")
    else:
        mf_in = np.asarray(mat_feats, dtype="float64")
        if mf_in.shape[-1] < 23:
            mf_in = np.pad(mf_in, (0, 23 - mf_in.shape[-1]))
        mf = np.broadcast_to(mf_in[:23], (n, 23)).copy()
    return {
        "support_T": np.tile(np.array([[t0, t1]], dtype="float64"), (n, 1)),
        "support_logalpha": np.tile(np.array([[y0, y1]], dtype="float64"), (n, 1)),
        "query_T": np.asarray(tq, dtype="float64"),
        "target": np.zeros(n, dtype="float64"),
        "mat_feats": mf,
        "is_alpha": np.full(n, is_alpha, dtype="float64"),
        "sup_elec": np.zeros((n, 6), dtype="float64"),
        "q_elec": np.zeros((n, 6), dtype="float64"),
        "sup_wave": np.zeros((n, 18), dtype="float64"),
        "mids": np.zeros(n, dtype=int),
    }


def run_pred(bundle, a):
    return explain_v25_gated(
        bundle["model"], a, bundle["wk"], bundle["wa4"],
        bundle["ood_model"], bundle["ood_s0"], bundle["cp_gamma"], bundle["cp_q90"]
    )


def assert_finite_and_bounded(out):
    for key in ("logalpha", "dy_pred", "epistemic_std", "causal_ood_score", "ci90_half_width_log"):
        arr = out[key]
        assert np.all(np.isfinite(arr)), f"Non-finite values in {key}: {arr}"
    assert np.all(out["ci90_half_width_log"] > 0.0)
    assert np.all(np.abs(out["dy_pred"]) < 10.0), f"Unbounded blow-up in dy_pred: {out['dy_pred']}"


def test_01_exact_anchor_identity_kappa_and_alpha(v25_bundle):
    for is_a in (0.0, 1.0):
        a = make_task(300.0, 350.0, np.log(2.5), np.log(2.1), [350.0], is_alpha=is_a)
        out = run_pred(v25_bundle, a)
        assert_finite_and_bounded(out)
        assert float(np.max(np.abs(out["dy_pred"]))) == 0.0


def test_02_near_coincident_support_temperatures(v25_bundle):
    # T1 - T0 = 1e-6 K (near division-by-zero slope singularity)
    a = make_task(300.0, 300.0 + 1e-6, np.log(5.0), np.log(4.9), [400.0, 600.0, 900.0])
    out = run_pred(v25_bundle, a)
    assert_finite_and_bounded(out)


def test_03_extreme_high_temperature_2500K(v25_bundle):
    a = make_task(300.0, 350.0, np.log(3.0), np.log(2.6), [1000.0, 1500.0, 2000.0, 2500.0])
    out = run_pred(v25_bundle, a)
    assert_finite_and_bounded(out)


def test_04_cryogenic_and_backward_temperature_query(v25_bundle):
    a = make_task(100.0, 150.0, np.log(10.0), np.log(12.0), [80.0, 150.0, 300.0, 600.0])
    out = run_pred(v25_bundle, a)
    assert_finite_and_bounded(out)
    assert abs(float(out["dy_pred"][1])) == 0.0


def test_05_extreme_cold_slope_pm20(v25_bundle):
    # Artificial noisy spike causing raw slope >> 1.8
    a_pos = make_task(300.0, 310.0, np.log(1.0), np.log(2.0), [400.0, 700.0, 1000.0])
    a_neg = make_task(300.0, 310.0, np.log(2.0), np.log(1.0), [400.0, 700.0, 1000.0])
    assert_finite_and_bounded(run_pred(v25_bundle, a_pos))
    assert_finite_and_bounded(run_pred(v25_bundle, a_neg))


def test_06_extreme_conductivity_magnitudes(v25_bundle):
    # Aerogel (0.01 W/mK) to diamond-like (2000 W/mK)
    a_low = make_task(300.0, 350.0, np.log(0.01), np.log(0.012), [500.0, 800.0])
    a_high = make_task(300.0, 350.0, np.log(2000.0), np.log(1600.0), [500.0, 800.0])
    assert_finite_and_bounded(run_pred(v25_bundle, a_low))
    assert_finite_and_bounded(run_pred(v25_bundle, a_high))


def test_07_composition_blind_alpha_channel(v25_bundle):
    a = make_task(305.0, 345.0, np.log(1.5), np.log(1.35), [450.0, 600.0, 773.0], is_alpha=1.0, mat_feats=np.zeros(22))
    out = run_pred(v25_bundle, a)
    assert_finite_and_bounded(out)


def test_08_extreme_ood_chemical_features(v25_bundle):
    # Out-of-range chemical descriptors (+/- 1e4) clipped safely by [-4, 4] scaler guard
    a = make_task(300.0, 350.0, np.log(2.0), np.log(1.8), [500.0, 800.0], mat_feats=np.full(22, 1e4))
    out = run_pred(v25_bundle, a)
    assert_finite_and_bounded(out)


def test_09_nan_and_inf_input_sanitization(v25_bundle):
    mf = np.zeros(22, dtype="float64")
    mf[0] = np.nan
    mf[1] = np.inf
    mf[2] = -np.inf
    a = make_task(300.0, 350.0, np.log(2.0), np.log(1.9), [450.0, 700.0], mat_feats=mf)
    out = run_pred(v25_bundle, a)
    assert_finite_and_bounded(out)


def test_10_deterministic_repeatability(v25_bundle):
    a = make_task(300.0, 350.0, np.log(2.2), np.log(1.95), [400.0, 550.0, 700.0, 850.0])
    out1 = run_pred(v25_bundle, a)
    out2 = run_pred(v25_bundle, a)
    assert np.allclose(out1["logalpha"], out2["logalpha"], atol=0.0, rtol=0.0)
    assert np.allclose(out1["ci90_half_width_log"], out2["ci90_half_width_log"], atol=0.0, rtol=0.0)


if __name__ == "__main__":
    import json
    bundle = _load_bundle()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    results = []
    passed = 0
    for fn in tests:
        try:
            fn(bundle)
            print(f"[PASS] {fn.__name__}")
            results.append({"test": fn.__name__, "status": "PASS"})
            passed += 1
        except Exception as e:
            print(f"[FAIL] {fn.__name__}: {e}")
            results.append({"test": fn.__name__, "status": f"FAIL: {e}"})
    out_p = ROOT / "outputs/peerreview_response/exp6_stress_fuzz_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"passed": passed, "total": len(tests), "tests": results}, indent=2), encoding="utf-8")
    print(f"\nSTRESS SUITE RESULT: {passed}/{len(tests)} PASSED")
    if passed != len(tests):
        sys.exit(1)
