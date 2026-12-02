# Each Heston path generator (including Alfonsi2) and double Heston, with flat curves: the DSL autocall against the
# raw payoff on the same paths, and the discounted-spot martingale check.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.TermStructure: ConstantRateCurve, HestonParams, DoubleHestonParams

spot, r, coupon, barrier, nPaths = 100.0, 0.03, 0.05, 1.0, 50_000
obs = collect(0.25:0.25:2.0)
prod = PL.autocall(obs=obs, coupon=coupon, barrier=barrier)
fwd = PL.forward(T=2.0, asset=1)
flatCurves() = (ConstantRateCurve(r), ConstantRateCurve(r))   # discount, drift = r - q with q = 0
hestonFlat() = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
h1 = HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)
h2 = HestonParams(0.02, 0.8, 0.03, -0.3, 0.3)
models = [
    "Heston FullTruncation" => (hestonFlat(), MC.FullTruncation()),
    "Heston QE" => (hestonFlat(), MC.QE()),
    "Heston IVI" => (hestonFlat(), MC.IVI()),
    "Heston DVSS2X" => (hestonFlat(), MC.DVSS2X()),
    "Heston Alfonsi2" => (hestonFlat(), MC.Alfonsi2()),
    "Double Heston" => (DoubleHestonModel(DoubleHestonParams(h1, h2), ConstantRateCurve(r), ConstantRateCurve(r)), MC.FullTruncation()),
]
for (name, (model, method)) in models
    fm, fse, _ = hestonPrice(fwd, model, spot, nPaths; method=method)
    ds, entries = PL.compileProduct(prod)
    hm = hestonMC(model, spot, ds, nPaths; method=method)
    gidx = [findfirst(==(t), ds) for t in obs]
    dsl = [PL.pathPayoff(PL.Digital(), prod, entries, hm, ds, Array{Float64,3}(undef, 0, 0, 0), p) for p in 1:nPaths]
    raw = rawAutocall(hm, gidx, obs, coupon, barrier, nPaths)
    println(rpad(name, 24), " martingale ", round(fm, digits=2), " +- ", round(fse, digits=2),
        "   autocall DSL ", round(mean(dsl), digits=4), " raw ", round(mean(raw), digits=4),
        "   max path diff ", maximum(abs.(dsl .- raw)))
end
