# The original Heston Bermudan put (heston_bermudan.jl: v0 = 0.04, spot-only regression) against the PDE.
include(joinpath(@__DIR__, "pde_compare.jl"))
using Statistics

model0 = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
spot, K, T, nPaths = 100.0, 100.0, 1.0, 200_000
intr = (S, t) -> max(K - S[1], 0.0)
spotOnly = (S, t, X) -> (x = S[1] / K; [1.0, x, x^2, x^3])

println("PDE European put:  ", round(pdePrice(model0, spot, K, T, false; M=201, L=51, N=400), digits=4))
hm1 = hestonMC(model0, spot, [T], nPaths; dt=1/400)
p1, s1 = PL.priceBermudan(PL.bermudan(exDates=[T], intrinsic=intr, basis=spotOnly), hm1, nPaths)
println("MC European put:   ", round(p1, digits=4), " +- ", round(s1, digits=4))

println("PDE American put:  ", round(pdePrice(model0, spot, K, T, true; M=201, L=51, N=400), digits=4))
exDates = [0.25, 0.5, 0.75, 1.0]
hm4 = hestonMC(model0, spot, exDates, nPaths; dt=1/400)
p4, s4 = PL.priceBermudan(PL.bermudan(exDates=exDates, intrinsic=intr, basis=spotOnly), hm4, nPaths)
println("MC Bermudan, 4 dates: ", round(p4, digits=4), " +- ", round(s4, digits=4))
