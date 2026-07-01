"""Adversarial 'real user' simulation. Every case must EITHER give a sensible
result OR raise a clear, intentional error -- never crash cryptically."""
import warnings
import numpy as np
import pandas as pd
import shiftshap

rng = np.random.default_rng(0)
results = []
def check(name, fn, expect_error=False):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = fn()
        if expect_error:
            results.append((name, "FAIL", "expected an error but none raised"))
        else:
            results.append((name, "OK", str(out.summary() if hasattr(out,'summary') else out)[:60]))
    except Exception as e:
        if expect_error:
            results.append((name, "OK", f"clean error: {type(e).__name__}: {str(e)[:50]}"))
        else:
            results.append((name, "FAIL", f"{type(e).__name__}: {str(e)[:70]}"))

base_ref = rng.normal(0, 1, (500, 4))
base_cur = rng.normal(0, 1, (500, 4))

# --- Normal / friendly inputs ---
check("plain numpy 2D", lambda: shiftshap.compare(base_ref, base_cur))
check("python lists", lambda: shiftshap.compare(base_ref.tolist(), base_cur.tolist()))
check("pandas DataFrame", lambda: shiftshap.compare(pd.DataFrame(base_ref), pd.DataFrame(base_cur)))
check("different sample counts", lambda: shiftshap.compare(rng.normal(size=(300,4)), rng.normal(size=(900,4))))
check("single feature (1D)", lambda: shiftshap.compare(rng.normal(size=200), rng.normal(size=200)))
check("many features (50)", lambda: shiftshap.compare(rng.normal(size=(400,50)), rng.normal(size=(400,50))))
check("identical ref==cur (expect ~0 drift)", lambda: shiftshap.compare(base_ref, base_ref))

# --- Multi-class 3D SHAP (the big real-world gap) ---
check("3D multiclass aggregate", lambda: shiftshap.compare(rng.normal(size=(300,4,3)), rng.normal(size=(300,4,3))))
check("3D multiclass class_index=1", lambda: shiftshap.compare(rng.normal(size=(300,4,3)), rng.normal(size=(300,4,3)), class_index=1))
check("3D bad class_index", lambda: shiftshap.compare(rng.normal(size=(300,4,3)), rng.normal(size=(300,4,3)), class_index=9), expect_error=True)

# --- Small / edge sample sizes ---
check("tiny n=3", lambda: shiftshap.compare(rng.normal(size=(3,4)), rng.normal(size=(3,4))))
check("single sample n=1", lambda: shiftshap.compare(rng.normal(size=(1,4)), rng.normal(size=(1,4))))

# --- Messy values ---
nan_ref = base_ref.copy(); nan_ref[::20, 1] = np.nan
check("NaN present (should warn+handle)", lambda: shiftshap.compare(nan_ref, base_cur))
zero_ref = base_ref.copy(); zero_ref[:,2] = 0.0
check("zero-variance feature", lambda: shiftshap.compare(zero_ref, base_cur))
check("all-zero everything", lambda: shiftshap.compare(np.zeros((100,4)), np.zeros((100,4))))

# --- Inputs that SHOULD fail clearly ---
inf_ref = base_ref.copy(); inf_ref[0,0] = np.inf
check("inf present", lambda: shiftshap.compare(inf_ref, base_cur), expect_error=True)
check("feature count mismatch", lambda: shiftshap.compare(rng.normal(size=(100,3)), rng.normal(size=(100,5))), expect_error=True)
check("empty array", lambda: shiftshap.compare(np.array([]), np.array([])), expect_error=True)
check("wrong feature_names length", lambda: shiftshap.compare(base_ref, base_cur, feature_names=["a","b"]), expect_error=True)
check("bad psi_thresholds order", lambda: shiftshap.compare(base_ref, base_cur, psi_thresholds=(0.3,0.1)), expect_error=True)
check("4D nonsense", lambda: shiftshap.compare(rng.normal(size=(2,2,2,2)), rng.normal(size=(2,2,2,2))), expect_error=True)

# --- Report methods must all work ---
def report_methods():
    r = shiftshap.compare(base_ref, base_cur)
    _ = r.to_frame(); _ = r.summary(); _ = r.details(); _ = repr(r)
    _ = shiftshap.metric_definitions()
    return r
check("all report methods run", report_methods)

# print
print(f"{'CASE':<42} {'RESULT':<6} DETAIL")
print("-"*100)
n_fail = 0
for name, res, detail in results:
    print(f"{name:<42} {res:<6} {detail}")
    if res == "FAIL": n_fail += 1
print("-"*100)
print(f"{len(results)} cases, {n_fail} FAIL")
