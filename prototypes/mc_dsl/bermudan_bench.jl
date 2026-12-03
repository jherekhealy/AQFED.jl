# Timing of the parallel Bermudan: a Heston put with the variance in the regression basis.
include(joinpath(@__DIR__, "setup.jl"))
using AQFED.PathLib: bermudan, exercise
exD = [0.25, 0.5, 0.75, 1.0]
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
bd = bermudan(exercise=exercise(exD) do st, m
    x, v = m.S / 100, m.aux[1] / 0.04
    max(100.0 - m.S, 0.0), (1.0, x, x^2, x^3, v, v * x, v^2)
end)
hg = hestonGen(hm, 100.0, exD)
n = 200_000
NL.priceBermudan(Digital(), bd, hg, 10_000)
t1 = @elapsed a = NL.priceBermudan(Digital(), bd, hg, n)
println("parallel Bermudan, $n paths: ", round(t1, digits=2), " s, price ", round(a[1], digits=4))
