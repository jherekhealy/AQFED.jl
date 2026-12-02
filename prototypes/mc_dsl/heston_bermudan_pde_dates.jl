# Original Heston Bermudan put (v0 = 0.04): PDE and Monte Carlo with the same exercise dates.
include(joinpath(@__DIR__, "pde_compare.jl"))
import AQFED.FDM: priceFDM2D, BermudanFDM2DPayoff
using Statistics

function pdeBermudan(model, spot, K, T, exTimes; M=201, L=51, N=400)
    p = HestonParams(model.v0, model.κ, model.θ, model.ρ, model.σ)
    fc = t -> discountFactor(model.driftCurve, t)
    dc = t -> discountFactor(model.discountCurve, t)
    payoff = BermudanFDM2DPayoff(T, exTimes, [K], [false], [zeros(M, L)])
    S, V, vals = priceFDM2D(payoff, p, spot, fc, dc, N; method="RKG2")
    return gridValue(S, V, vals[1], spot, model.v0)
end

model0 = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
spot, K, T, nPaths = 100.0, 100.0, 1.0, 200_000
intr = (S, t) -> max(K - S[1], 0.0)
spotOnly = (S, t, X) -> (x = S[1] / K; [1.0, x, x^2, x^3])
withVar = (S, t, X) -> (x = S[1] / K; v = X[1] / 0.04; [1.0, x, x^2, x^3, v, v * x, v^2])

println("PDE European put:  ", round(pdeBermudan(model0, spot, K, T, [T]; N=400), digits=4))
for nD in (4, 12, 52)
    exDates = collect(range(T / nD, T, length=nD))
    pde = pdeBermudan(model0, spot, K, T, exDates; N=400)
    hm = hestonMC(model0, spot, exDates, nPaths; dt=1/400)
    p0, s0 = PL.priceBermudan(PL.bermudan(exDates=exDates, intrinsic=intr, basis=spotOnly), hm, nPaths)
    p1, s1 = PL.priceBermudan(PL.bermudan(exDates=exDates, intrinsic=intr, basis=withVar), hm, nPaths)
    println("$nD dates: PDE ", round(pde, digits=4), "   MC spot ", round(p0, digits=4), " +- ", round(s0, digits=4),
        "   MC spot+var ", round(p1, digits=4), " +- ", round(s1, digits=4))
end
