"""Plot paired COS-256 (L=8) vs scaled JY-128 corpus calibrations."""
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/aqfed-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
with (ROOT / "cos256_vs_jy_corpus.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))

paired = {}
for r in rows:
    paired.setdefault((r["source"], r["case"], r["variant"]), {})[r["method"]] = r
points = []
for key, methods in paired.items():
    jy, cos = methods["JY128"], methods["COS256_L8"]
    points.append((key, float(jy["vol_rmse"]), float(cos["vol_rmse"]),
                   jy["status"] != "ok" or cos["status"] != "ok"))
all_ratio = np.median([cos / jy for _, jy, cos, _ in points])
ok_ratio = np.median([cos / jy for _, jy, cos, capped in points if not capped])

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
ax = axes[0]
groups = [
    ("SPX corpus, both converged", lambda k, c: k[0] == "corpus" and not c, "#2878B5", "o"),
    ("Projected cases, both converged", lambda k, c: k[0] == "quotes_proj" and "nocut" not in k[1] and not c, "#2A9D70", "o"),
    ("No-cut projected cases", lambda k, c: k[0] == "quotes_proj" and "nocut" in k[1], "#C44536", "D"),
    ("Other surfaces with an iteration cap", lambda k, c: c and "nocut" not in k[1], "#D79B27", "x"),
]
for label, predicate, color, marker in groups:
    p = [(jy, cos) for key, jy, cos, capped in points if predicate(key, capped)]
    if p:
        ax.scatter([x for x, _ in p], [y for _, y in p], s=22, alpha=.72,
                   c=color, marker=marker, label=f"{label} (n={len(p)})", linewidths=.8)
lo = min(min(jy, cos) for _, jy, cos, _ in points) * .8
hi = max(max(jy, cos) for _, jy, cos, _ in points) * 1.2
ax.plot([lo, hi], [lo, hi], color="black", lw=1, ls="--", label="equal fit RMSE")
ax.plot([lo, hi], [lo * 1.1, hi * 1.1], color="gray", lw=.7, ls=":")
ax.plot([lo, hi], [lo / 1.1, hi / 1.1], color="gray", lw=.7, ls=":")
ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
       xlabel="JY-128 market-vol RMSE", ylabel="COS-256, L=8 market-vol RMSE",
       title="Final calibration fit on 341 quote surfaces")
ax.grid(True, which="both", alpha=.17)
ax.legend(fontsize=8, loc="upper left", frameon=True)

ax = axes[1]
ordered = sorted(points, key=lambda p: p[1] and np.log10(p[2] / p[1]))
for xidx, (key, jy, cos, capped) in enumerate(ordered):
    color = "#C44536" if "nocut" in key[1] else ("#D79B27" if capped else "#2878B5")
    ax.scatter(xidx, np.log10(cos / jy), s=11, color=color, alpha=.7,
               marker="x" if capped else "o", linewidths=.7)
ax.axhline(0, color="black", lw=1, ls="--")
ax.axhline(np.log10(1.1), color="gray", lw=.7, ls=":")
ax.axhline(-np.log10(1.1), color="gray", lw=.7, ls=":")
ax.set(xlabel="Surfaces sorted by COS/JY RMSE ratio",
       ylabel="log₁₀(COS RMSE / JY RMSE)",
       title=f"Paired ratio: median {all_ratio:.6f} overall; {ok_ratio:.6f} if both converged")
ax.grid(True, axis="y", alpha=.2)
ax.text(.02, .98, "Above zero: JY fits better   |   Below zero: COS fits better\n"
        "Orange/red: cap/no-cut cases", transform=ax.transAxes, va="top", fontsize=8)

fig.suptitle("COS-256 (L=8) vs scaled JY-128 · common Forde guess and forward-FD Jacobian", fontsize=12)
fig.savefig(ROOT / "figures" / "cos256_vs_jy_corpus.png", dpi=180)
fig.savefig(ROOT / "figures" / "cos256_vs_jy_corpus.svg")
