include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
d = exp(-0.03)
z = PL.assetModel([100.0, 120.0], [0.0, 0.0], 0.03, 0.0, [1.0 0 0; 0 1.0 0; 0 0 1.0])
best = PL.price(PL.Digital(), PL.rainbow(T=1.0, strike=1.0, kind=:best), z, 4)[1]
worst = PL.price(PL.Digital(), PL.rainbow(T=1.0, strike=1.0, kind=:worst), z, 4)[1]
println("best  got ", best, "  expected ", max(120 - 100d, 0.0))
println("worst got ", worst, "  expected ", max(100 - 100d, 0.0))
