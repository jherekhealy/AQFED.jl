#!/usr/bin/env python3
"""Summary tables of lewis_vs_cos_benchmark.jl (pricing, calibration, stress CSV files in book/)."""
import csv, math, statistics as st, sys, os
from collections import defaultdict

D = os.path.dirname(os.path.abspath(__file__))
f = lambda x: float(x) if x not in ("", "NaN") else math.nan
def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else math.nan

def pricing():
    rows = list(csv.DictReader(open(os.path.join(D, "lewis_vs_cos_pricing.csv"))))
    for point in ("fit", "start"):
        R = [r for r in rows if r["point"] == point and f(r["refcheck_AL400"]) < 1e-6]
        by = defaultdict(list)
        for r in R: by[r["method"]].append(r)
        nsurf = len({(r["source"], r["case"]) for r in R})
        print(f"\nA. pricing at the {point} parameters, {nsurf} surfaces (|delta|>=0.1%), max implied-vol error per surface vs FCC 1e-13")
        print(f"{'method':22s} {'median':>9s} {'p90':>9s} {'max':>9s} {'<1e-4':>6s} {'<1e-6':>6s} {'<1e-8':>6s} {'ms med':>7s} {'ms p90':>7s}")
        for m, rs in by.items():
            e = [f(r["max_iv_err"]) for r in rs]
            t = [1e3 * f(r["seconds"]) for r in rs]
            frac = lambda thr: sum(x < thr for x in e) / len(e)
            print(f"{m:22s} {q(e,.5):9.1e} {q(e,.9):9.1e} {max(e):9.1e} {frac(1e-4):6.0%} {frac(1e-6):6.0%} {frac(1e-8):6.0%} {q(t,.5):7.2f} {q(t,.9):7.2f}")

def calibration():
    rows = list(csv.DictReader(open(os.path.join(D, "lewis_vs_cos_calibration.csv"))))
    by = defaultdict(list)
    for r in rows: by[r["method"]].append(r)
    print(f"\nB. LM calibrations with ForwardDiff, {len(rows)//len(by)} surfaces; RMSE scored with FCC 1e-12, excess = rmse/best - 1")
    print(f"{'method':20s} {'s med':>7s} {'s p90':>7s} {'it med':>6s} {'cap':>4s} {'excess med':>10s} {'p90':>9s} {'max':>9s} {'>1e-4':>6s} {'fail':>4s}")
    for m, rs in by.items():
        ok = [r for r in rs if math.isfinite(f(r["rmse_ref"]))]
        t = [f(r["seconds"]) for r in ok]
        it = [int(r["iterations"]) for r in ok]
        ex = [f(r["rmse_ref"]) / f(r["rmse_ref_best"]) - 1 for r in ok]
        print(f"{m:20s} {q(t,.5):7.3f} {q(t,.9):7.3f} {q(it,.5):6d} {sum(i>=200 for i in it):4d} {q(ex,.5):10.1e} {q(ex,.9):9.1e} {max(ex):9.1e} {sum(x>1e-4 for x in ex):6d} {len(rs)-len(ok):4d}")

def stress():
    rows = [r for r in csv.DictReader(open(os.path.join(D, "lewis_vs_cos_stress.csv"))) if f(r["refcheck_AL1000"]) < 1e-6]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows: by[r["method"]][r["tau"]].append(f(r["max_iv_err"]))
    taus = sorted({r["tau"] for r in rows}, key=float)
    nsets = len(rows) // len(by)
    print(f"\nC. Andersen-Lake ranges, {nsets} parameter sets with a converged reference: share with max implied-vol error < 1e-4 (and < 1e-6 overall)")
    print(f"{'method':22s} " + " ".join(f"{'T='+t:>8s}" for t in taus) + f" {'all':>6s} {'<1e-6':>6s}")
    for m, d in by.items():
        allv = [x for t in taus for x in d[t]]
        print(f"{m:22s} " + " ".join(f"{sum(x<1e-4 for x in d[t])/len(d[t]):8.0%}" for t in taus) + f" {sum(x<1e-4 for x in allv)/len(allv):6.0%} {sum(x<1e-6 for x in allv)/len(allv):6.0%}")

if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C"]
    for p, fn in (("A", pricing), ("B", calibration), ("C", stress)):
        if p in parts and os.path.exists(os.path.join(D, f"lewis_vs_cos_{dict(A='pricing',B='calibration',C='stress')[p]}.csv")):
            fn()
