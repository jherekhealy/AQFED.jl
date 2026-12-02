# Heston PDE (AQFED RKG, FDM.priceFDM2D) against the DSL Monte Carlo: European put, then Bermudan (dates) vs American.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.FDM: priceFDM2D, VanillaFDM2DPayoff, VanillaAmericanFDM2DPayoff
import AQFED.TermStructure: HestonParams, discountFactor, ConstantRateCurve

# bilinear interpolation of the PDE values on the (S, V) grid at (spot, v)
function gridValue(S, V, F, s, v)
    i = clamp(searchsortedlast(S, s), 1, length(S) - 1)
    j = clamp(searchsortedlast(V, v), 1, length(V) - 1)
    a = (s - S[i]) / (S[i+1] - S[i])
    b = (v - V[j]) / (V[j+1] - V[j])
    return (1 - a) * (1 - b) * F[i, j] + a * (1 - b) * F[i+1, j] + (1 - a) * b * F[i, j+1] + a * b * F[i+1, j+1]
end

function pdePrice(model, spot, K, T, isAmerican; M=201, L=51, N=200, method="RKG2")
    p = HestonParams(model.v0, model.κ, model.θ, model.ρ, model.σ)
    fc = t -> discountFactor(model.driftCurve, t)
    dc = t -> discountFactor(model.discountCurve, t)
    value = [zeros(M, L)]
    payoff = isAmerican ? VanillaAmericanFDM2DPayoff(T, [K], [false], value) : VanillaFDM2DPayoff(T, [K], [false], value)
    S, V, vals = priceFDM2D(payoff, p, spot, fc, dc, N; method=method)
    return gridValue(S, V, vals[1], spot, model.v0)
end

r, spot, K, T = 0.03, 100.0, 100.0, 1.0
model = HestonModel(0.09, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
println("PDE European put: ", round(pdePrice(model, spot, K, T, false), digits=4))
hm = hestonMC(model, spot, [T], 200_000)
mc, se = PL.priceBermudan(PL.bermudan(exDates=[T], intrinsic=(S, t) -> max(K - S[1], 0.0), basis=(S, t, X) -> [1.0]), hm, 200_000)
println("MC European put:  ", round(mc, digits=4), " +- ", round(se, digits=4))
