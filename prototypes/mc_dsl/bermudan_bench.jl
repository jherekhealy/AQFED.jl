include(joinpath(@__DIR__, "heston_adapter.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve
exD = [0.25, 0.5, 0.75, 1.0]
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
bd = PL.bermudan(exDates=exD, intrinsic=(S, t) -> max(100.0 - S[1], 0.0),
    basis=(S, t, X) -> (x = S[1] / 100; v = X[1] / 0.04; [1.0, x, x^2, x^3, v, v * x, v^2]))
hg = hestonGen(hm, 100.0, exD)
n = 200_000
PL.priceBermudanParallel(bd, hg, 10_000)
t1 = @elapsed a = PL.priceBermudanParallel(bd, hg, n)
println("parallel Bermudan, $n paths: ", round(t1, digits=2), " s, price ", round(a[1], digits=4))
