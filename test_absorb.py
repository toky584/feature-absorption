"""Unit tests for absorb.py.

Two kinds of check:

PINNED VALUES, hand-derived independently of the module (2026-08-21):
the soft-threshold closed form, the exact E|cos| formula (checked at d=3
where the density is uniform and E|t| = 1/2 by inspection, and at d=16
against the Gamma-function expression evaluated by hand), a safetensors
round-trip on a byte blob constructed in this file, the JumpReLU forward
pass on a 2x3 fixture worked on paper, and an encoder/decoder cosine
fixture with known angles.

BEHAVIOURAL BOUNDS: the canonical toy run (seed 20260904, the exact run
shipped in the notebook and figure). Training numbers vary slightly with
PyTorch version, so these pin BOUNDS with margin, not floats; the margins
also hold across spike seeds 0-3. The section takes ~10 s of CPU.

Run: python3 test_absorb.py   (exit 0 = pass). Needs numpy + torch.
Code licence: Apache 2.0.
"""

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

import absorb as ab

FAILURES = []
N_CHECKS = 0


def check(name, got, expected, tol=1e-4):
    global N_CHECKS
    N_CHECKS += 1
    ok = abs(got - expected) <= tol
    if not ok:
        FAILURES.append(f"{name}: got {got!r}, expected {expected!r} (tol {tol})")
    print(("  ok  " if ok else "  FAIL") + f"  {name}: {got}")


def check_true(name, cond):
    global N_CHECKS
    N_CHECKS += 1
    if not cond:
        FAILURES.append(f"{name}: condition false")
    print(("  ok  " if cond else "  FAIL") + f"  {name}")


# ---- A. analytic pinned values ------------------------------------
print("A. analytic closed forms")
check("soft_threshold(1.0, 0.3) = 1 - 0.15", ab.soft_threshold(1.0, 0.3), 0.85)
check("soft_threshold(0.1, 0.3) hits zero", ab.soft_threshold(0.1, 0.3), 0.0)
check("soft_threshold(1.0, 0.0) unshrunk", ab.soft_threshold(1.0, 0.0), 1.0)
# d=3: cos is uniform on [-1,1], so E|cos| = 1/2 exactly.
check("mean_abs_cos(3) = 1/2", ab.mean_abs_cos(3), 0.5, tol=1e-12)
# d=16: 2*Gamma(8) / (15*sqrt(pi)*Gamma(7.5)) = 0.20261, evaluated by hand.
check("mean_abs_cos(16) hand value", ab.mean_abs_cos(16), 0.20261, tol=2e-4)
_rng = np.random.default_rng(0)
_u = _rng.standard_normal((4000, 16))
_u /= np.linalg.norm(_u, axis=1, keepdims=True)
_mc = float(np.abs((_u[:2000] * _u[2000:]).sum(1)).mean())
check("mean_abs_cos(16) vs Monte Carlo", _mc, ab.mean_abs_cos(16), tol=0.01)

# ---- B. safetensors reader round-trip -----------------------------
print("B. safetensors reader (blob constructed here, offline)")
_t1 = np.arange(6, dtype=np.float32).reshape(2, 3) * 0.5
_t2 = np.array([7, -3, 0, 12], dtype=np.int32)
_hdr = {"a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
        "b": {"dtype": "I32", "shape": [4], "data_offsets": [24, 40]}}
_hjson = json.dumps(_hdr).encode()
_blob = struct.pack("<Q", len(_hjson)) + _hjson + _t1.tobytes() + _t2.tobytes()
with tempfile.TemporaryDirectory() as _tmp:
    _p = Path(_tmp) / "t.safetensors"
    _p.write_bytes(_blob)
    _r = ab.read_safetensors(_p)
check_true("read_safetensors: tensor 'a' exact", np.array_equal(_r["a"], _t1))
check_true("read_safetensors: tensor 'b' exact", np.array_equal(_r["b"], _t2))
check_true("read_safetensors: dtypes kept",
           _r["a"].dtype == np.float32 and _r["b"].dtype == np.int32)

# fetch_tensor / safetensors_header, with http_get faked to honour Range
_orig_http_get = ab.http_get
def _fake_http_get(url, start=None, end=None, timeout=0):
    return _blob if start is None else _blob[start:end + 1]
ab.http_get = _fake_http_get
try:
    _n, _h = ab.safetensors_header("fake://blob")
    check_true("safetensors_header: names", sorted(_h) == ["a", "b"])
    check_true("fetch_tensor: 'a' via Range math",
               np.array_equal(ab.fetch_tensor("fake://blob", "a"), _t1))
    check_true("fetch_tensor: 'b' via Range math",
               np.array_equal(ab.fetch_tensor("fake://blob", "b", (_n, _h)), _t2))
finally:
    ab.http_get = _orig_http_get

# ---- C. JumpReLU forward pass, worked on paper --------------------
print("C. JumpReLU fixture (d_in=2, 3 latents)")
_params = {
    "w_enc": np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    "b_enc": np.array([0.0, -0.5, 1.0], dtype=np.float32),
    "threshold": np.array([0.5, 0.2, 10.0], dtype=np.float32),
    "w_dec": np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32),
    "b_dec": np.array([0.1, -0.1], dtype=np.float32),
}
_sae = ab.JumpReluSAE(_params)
# x=[1,1]: z = [1, 0.5, 3]; gates: 1>0.5 keep, 0.5>0.2 keep, 3>10 zero.
_f = _sae.encode(np.array([1.0, 1.0], dtype=np.float32))
check_true("encode: f = [1, 0.5, 0] (survivors UNSHRUNK)",
           np.allclose(_f, [1.0, 0.5, 0.0]))
check_true("encode: below-threshold latent exactly zero", _f[2] == 0.0)
# xhat = f @ w_dec + b_dec = [1.0, 0.5] + [0.1, -0.1] = [1.1, 0.4]
check_true("decode: xhat = [1.1, 0.4]",
           np.allclose(_sae.decode(_f), [1.1, 0.4]))

# ---- D. encoder-vs-decoder cosines fixture ------------------------
print("D. enc/dec cosine fixture")
_p2 = {"w_enc": np.array([[3.0, 0.0], [0.0, 2.0]], dtype=np.float32),
       "w_dec": np.array([[2.0, 0.0], [1.0, 0.0]], dtype=np.float32)}
_cos = ab.enc_dec_cosines(_p2)
check("cos latent 0 (aligned) = 1", float(_cos[0]), 1.0)
check("cos latent 1 (orthogonal) = 0", float(_cos[1]), 0.0)

# ---- E. the toy data-generating process ---------------------------
print("E. toy DGP invariants")
_V, _Atr, _Xtr, _Ate, _Xte = ab.toy_data()
check_true("shapes: X_train (60000, 16)", _Xtr.shape == (60_000, 16))
check_true("hierarchy: child NEVER active without parent",
           bool((_Atr[:, 0] >= _Atr[:, 1:5].max(1)).all()))
# P(parent) = P(any child) + p_alone*(1 - P(any child))
#           = 0.24 + 0.12*0.76 = 0.3312, by hand.
check("P(parent) = 0.3312", float(_Atr[:, 0].mean()), 0.3312, tol=0.008)

# ---- F. absorption: behavioural bounds on the canonical run -------
print("F. canonical toy run (seed 20260904; ~10 s)")
_van = ab.train_sae(_Xtr, ab.TOY["m_sae"], ab.TOY["lam"], ab.RNG_SEED,
                    epochs=ab.TOY["epochs"])
_mat = ab.train_sae(_Xtr, ab.TOY["m_sae"], ab.TOY["lam"], ab.RNG_SEED,
                    epochs=ab.TOY["epochs"], matryoshka=True)
_rv = ab.absorption_report(_van, _Xte, _Ate, _V)
_rm = ab.absorption_report(_mat, _Xte, _Ate, _V)
check_true("vanilla: parent works alone (recall >= 0.7)",
           _rv["recall_alone"] >= 0.7)
check_true("vanilla: absorption exists (min child recall <= 0.2)",
           _rv["min_child"] <= 0.2)
check_true("vanilla: absorption broad (mean child recall <= 0.45)",
           _rv["mean_child"] <= 0.45)
check_true("vanilla: children carry the parent direction (mean cos >= 0.35)",
           _rv["mean_absorbed"] >= 0.35)
check_true("vanilla: the dashboard looks CLEAN (child frac <= 0.15)",
           _rv["dashboard_child_frac"] <= 0.15)
check_true("vanilla: parent latent never matched as a child latent",
           _rv["parent_latent"] not in _rv["child_latents"])
check_true("matryoshka: absorption reduced (mean child recall >= 0.5)",
           _rm["mean_child"] >= 0.5)
check_true("matryoshka: improvement >= 0.2 over vanilla",
           _rm["mean_child"] - _rv["mean_child"] >= 0.2)
check_true("matryoshka: parent still works alone (recall >= 0.7)",
           _rm["recall_alone"] >= 0.7)
_l0v, _msev = ab.l0_mse(_van, _Xte)
check_true("vanilla frontier sane (L0 < 8, MSE < 0.1)",
           _l0v < 8 and _msev < 0.1)

# ---- tally ---------------------------------------------------------
# N_CHECKS is counted by check()/check_true(), never hand-typed.
print()
if FAILURES:
    print(f"FAIL: {len(FAILURES)} of {N_CHECKS} checks failed")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print(f"PASS: all checks passed ({N_CHECKS} assertions)")
