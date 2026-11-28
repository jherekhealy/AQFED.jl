#!/usr/bin/env python3
"""Summary tables of altmodels_benchmark.jl: A pricing, B synthetic calibrations per model, C SPX corpus calibrations, BV/CV the same with the control variate pricers."""
import csv, math, os, sys
from collections import defaultdict

D = os.path.dirname(os.path.abspath(__file__))
MODELS = ["heston", "hestontd", "bates", "hestonkou", "cgmy", "rough"]
f = lambda x: float(x) if x not in ("", "NaN") else math.nan
def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else math.nan

def pricing(model):
    path = os.path.join(D, f"altmodels_pricing_{model}.csv")
    if not os.path.exists(path): return
    rows = list(csv.DictReader(open(path)))
    sets = {r["set"] for r in rows}
    rows = [r for r in rows if f(r["refcheck"]) < 1e-6]
    kept = {r["set"] for r in rows}
    taus = sorted({r["tau"] for r in rows}, key=float)
    by = defaultdict(list)
    for r in rows: by[r["method"]].append(r)
    print(f"\nA {model}: {len(kept)}/{len(sets)} sets with reference checked to 1e-6; max implied-vol error per set; share < 1e-4 per maturity")
    print(f"{'method':20s} {'median':>8s} {'p90':>8s} {'max':>8s} {'<1e-4':>6s} {'<1e-6':>6s} {'fail':>4s} {'ms med':>7s} " + " ".join(f"{'T='+format(float(t),'.3g'):>7s}" for t in taus))
    for m, rs in by.items():
        e = [f(r["max_iv_err"]) for r in rs]
        t = [1e3 * f(r["seconds"]) for r in rs]
        share = lambda xs, thr: sum(x < thr for x in xs) / len(xs) if xs else math.nan
        pert = [share([f(r["max_iv_err"]) for r in rs if r["tau"] == tau], 1e-4) for tau in taus]
        print(f"{m:20s} {q(e,.5):8.1e} {q(e,.9):8.1e} {max(e):8.1e} {share(e,1e-4):6.0%} {share(e,1e-6):6.0%} {sum(not math.isfinite(x) for x in e):4d} {q(t,.5):7.2f} " + " ".join(f"{p:7.0%}" for p in pert))

def calibration(model, suffix=""):
    path = os.path.join(D, f"altmodels_calibration{suffix}_{model}.csv")
    if not os.path.exists(path): return
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(list)
    for r in rows: by[(r["method"], r["jacobian"])].append(r)
    n = len({r["surface"] for r in rows})
    print(f"\nB {model}: {n} synthetic surfaces; excess = RMSE/best - 1 with RMSE from FCC 1e-12 (vol, 25bp noise)")
    print(f"{'method':20s} {'jac':3s} {'s med':>7s} {'s p90':>7s} {'it med':>6s} {'cap':>4s} {'excess med':>10s} {'p90':>8s} {'max':>8s} {'>1e-3':>5s} {'fail':>4s}")
    for (m, j), rs in by.items():
        ok = [r for r in rs if math.isfinite(f(r["rmse_ref"])) and math.isfinite(f(r["seconds"]))]
        t = [f(r["seconds"]) for r in ok]
        it = [int(r["iterations"]) for r in ok]
        ex = [f(r["rmse_ref"]) / f(r["rmse_ref_best"]) - 1 for r in ok]
        if not ok:
            print(f"{m:20s} {j:3s} {'n/a':>7s}"); continue
        print(f"{m:20s} {j:3s} {q(t,.5):7.3f} {q(t,.9):7.3f} {q(it,.5):6d} {sum(i>=200 for i in it):4d} {q(ex,.5):10.1e} {q(ex,.9):8.1e} {max(ex):8.1e} {sum(x>1e-3 for x in ex):5d} {len(rs)-len(ok):4d}")

def spx(suffix=""):
    path = os.path.join(D, f"altmodels_spx_calibration{suffix}.csv")
    if not os.path.exists(path): return
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(list)
    for r in rows: by[r["method"]].append(r)
    print(f"\nC Heston on the SPX corpus, {len(rows)//len(by)} surfaces, ForwardDiff Jacobian; excess = RMSE/best - 1 with FCC 1e-12")
    print(f"{'method':20s} {'s med':>7s} {'s p90':>7s} {'it med':>6s} {'cap':>4s} {'excess med':>10s} {'p90':>8s} {'max':>8s} {'>1e-4':>5s} {'fail':>4s}")
    for m, rs in by.items():
        ok = [r for r in rs if math.isfinite(f(r["rmse_ref"]))]
        t = [f(r["seconds"]) for r in ok]
        it = [int(r["iterations"]) for r in ok]
        ex = [f(r["rmse_ref"]) / f(r["rmse_ref_best"]) - 1 for r in ok]
        print(f"{m:20s} {q(t,.5):7.3f} {q(t,.9):7.3f} {q(it,.5):6d} {sum(i>=200 for i in it):4d} {q(ex,.5):10.1e} {q(ex,.9):8.1e} {max(ex):8.1e} {sum(x>1e-4 for x in ex):5d} {len(rs)-len(ok):4d}")

if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C"]
    if "A" in parts:
        for m in MODELS: pricing(m)
    if "B" in parts:
        for m in MODELS: calibration(m)
    if "C" in parts: spx()
    if "BV" in parts:
        for m in MODELS: calibration(m, "_cv")
    if "CV" in parts: spx("_cv")
