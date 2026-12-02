# Bermudan put on a single Heston asset (flat curves): the same priceBermudan on the Heston adapter's paths.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.TermStructure: ConstantRateCurve

r, spot, K, nPaths = 0.03, 100.0, 100.0, 40_000
model = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
intr = (S, t) -> max(K - S[1], 0.0)
basis = (S, t) -> (x = S[1] / K; [1.0, x, x^2, x^3])
for exDates in ([1.0], [0.25, 0.5, 0.75, 1.0])
    bd = PL.bermudan(exDates=exDates, intrinsic=intr, basis=basis)
    hm = hestonMC(model, spot, exDates, nPaths)
    p, se = PL.priceBermudan(bd, hm, nPaths)
    println("Heston put, exercise dates ", length(exDates), ": ", round(p, digits=4), " +- ", round(se, digits=4))
end
