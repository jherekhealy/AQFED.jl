# Bermudan options on Heston: regression on the spot only, and on the spot and the variance, on the same paths.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.TermStructure: ConstantRateCurve

r, spot, K, nPaths = 0.03, 100.0, 100.0, 100_000
model = HestonModel(0.09, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))   # v0 high: variance matters
exDates = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
hm = hestonMC(model, spot, exDates, nPaths)
spotBasis(x) = [1.0, x, x^2, x^3]
for (name, sign) in (("put", -1.0), ("call", 1.0))
    intr = (S, t) -> max(sign * (S[1] - K), 0.0)
    bdSpot = PL.bermudan(exDates=exDates, intrinsic=intr, basis=(S, t, X) -> spotBasis(S[1] / K))
    bdVar = PL.bermudan(exDates=exDates, intrinsic=intr,
        basis=(S, t, X) -> (v = X[1] / 0.04; x = S[1] / K; vcat(spotBasis(x), v, v * x, v^2)))
    pS, seS = PL.priceBermudan(bdSpot, hm, nPaths)
    pV, seV = PL.priceBermudan(bdVar, hm, nPaths)
    println(rpad(name, 6), "spot basis ", round(pS, digits=4), " +- ", round(seS, digits=4),
        "   spot + variance ", round(pV, digits=4), " +- ", round(seV, digits=4), "   difference ", round(pV - pS, digits=4))
end
