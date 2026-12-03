# Parallel Bermudan against the serial one: identical for the Gaussian model (pseudo-random and Sobol), and
# statistically consistent for the Heston model (streamed paths).
include(joinpath(@__DIR__, "heston_adapter.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve
using Statistics
n = 40_000
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
bdG = PL.bermudanBasket(exDates=[0.25, 0.5, 0.75, 1.0], weights=[0.5, 0.5], strike=95.0)
for qmc in (false, true)
    a = PL.priceBermudan(bdG, gm, n; qmc=qmc)
    b = PL.priceBermudanParallel(bdG, gm, n; qmc=qmc)
    println("Gaussian basket Bermudan qmc=$qmc: serial ", round(a[1], digits=6), "  parallel ", round(b[1], digits=6), "  identical: ", a[1] == b[1])
end
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
exD = [0.25, 0.5, 0.75, 1.0]
bdH = PL.bermudan(exDates=exD, intrinsic=(S, t) -> max(100.0 - S[1], 0.0),
    basis=(S, t, X) -> (x = S[1] / 100; v = X[1] / 0.04; [1.0, x, x^2, x^3, v, v * x, v^2]))
hg = hestonGen(hm, 100.0, exD)
pa = PL.priceBermudanParallel(bdH, hg, n)
pb = PL.priceBermudan(bdH, hestonMC(hm, 100.0, exD, n), n)
println("Heston put Bermudan: parallel ", round(pa[1], digits=4), " +- ", round(pa[2], digits=4), "   serial stored ", round(pb[1], digits=4), " +- ", round(pb[2], digits=4))
