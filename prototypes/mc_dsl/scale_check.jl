# Scaling of the parallel pipelines: priceStream (Gaussian and Heston) and priceBermudanParallel, timed and
# checked for the same answer at every thread count. Run once per thread count (Julia fixes the threads at start).
include(joinpath(@__DIR__, "heston_adapter.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve
using Statistics
obs = [0.25, 0.5, 0.75, 1.0]
ac = PL.autocall(obs=obs, coupon=0.02, barrier=1.0)
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
ds, _ = PL.compileProduct(ac)
hg = hestonGen(hm, 100.0, ds)
bd = PL.bermudan(exDates=obs, intrinsic=(S, t) -> max(100.0 - S[1], 0.0),
    basis=(S, t, X) -> (x = S[1] / 100; v = X[1] / 0.04; [1.0, x, x^2, x^3, v, v * x, v^2]))
n = 1_000_000
nb = 200_000
PL.priceStream(PL.Digital(), ac, gm, 20_000)          # warm up
PL.priceStream(PL.Digital(), ac, hg, 20_000)
PL.priceBermudanParallel(bd, hestonGen(hm, 100.0, obs), 20_000)
tG = @elapsed rG = PL.priceStream(PL.Digital(), ac, gm, n)
tH = @elapsed rH = PL.priceStream(PL.Digital(), ac, hg, n)
hgB = hestonGen(hm, 100.0, obs)
tB = @elapsed rB = PL.priceBermudanParallel(bd, hgB, nb)
println("threads=", Threads.nthreads(),
    "  gaussian ", round(tG, digits=3), " s (", round(rG[1], digits=6), ")",
    "  heston ", round(tH, digits=3), " s (", round(rH[1], digits=6), ")",
    "  bermudan ", round(tB, digits=3), " s (", round(rB[1], digits=6), ")")
