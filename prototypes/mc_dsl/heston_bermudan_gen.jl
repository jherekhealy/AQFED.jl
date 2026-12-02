# Bermudan puts on Heston with the spot-and-variance regression, for each path generator, on the same model.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.TermStructure: ConstantRateCurve

r, spot, K, nPaths = 0.03, 100.0, 100.0, 60_000
model = HestonModel(0.09, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
exDates = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
intr = (S, t) -> max(K - S[1], 0.0)
bdSpot = PL.bermudan(exDates=exDates, intrinsic=intr, basis=(S, t, X) -> [1.0, S[1]/K, (S[1]/K)^2, (S[1]/K)^3])
bdVar = PL.bermudan(exDates=exDates, intrinsic=intr,
    basis=(S, t, X) -> (x = S[1] / K; v = X[1] / 0.04; [1.0, x, x^2, x^3, v, v * x, v^2]))
for meth in (MC.FullTruncation(), MC.QE(), MC.IVI(), MC.DVSS2X(), MC.Alfonsi2())
    hm = hestonMC(model, spot, exDates, nPaths; method=meth)
    pS, _ = PL.priceBermudan(bdSpot, hm, nPaths)
    pV, _ = PL.priceBermudan(bdVar, hm, nPaths)
    println(rpad(string(nameof(typeof(meth))), 16), "spot basis ", round(pS, digits=4), "   spot + variance ", round(pV, digits=4),
        "   difference ", round(pV - pS, digits=4))
end
