# Heston with piecewise-constant discount and drift curves: martingale check and DSL against raw autocall.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics

spot, nPaths = 100.0, 50_000
disc = PiecewiseRateCurve([1.0, Inf], [0.03, 0.05])     # discount rate 3% in the first year, 5% after
drift = PiecewiseRateCurve([1.0, Inf], [0.01, 0.02])    # r - q: 1% then 2%
model = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, drift, disc)
exactFwd = spot / discountFactor(drift, 2.0) * discountFactor(disc, 2.0)
mu, se, _ = hestonPrice(PL.forward(T=2.0, asset=1), model, spot, nPaths)
println("martingale with curves: ", round(mu, digits=3), " +- ", round(se, digits=3), "  exact ", round(exactFwd, digits=3))

obs = collect(0.25:0.25:2.0)
prod = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
ds, entries = PL.compileProduct(prod)
hm = hestonMC(model, spot, ds, nPaths)
gidx = [findfirst(==(t), ds) for t in obs]
dsl = [PL.pathPayoff(PL.Digital(), prod, entries, hm, ds, Array{Float64,3}(undef, 0, 0, 0), p) for p in 1:nPaths]
raw = rawAutocall(hm, gidx, obs, 0.05, 1.0, nPaths)
println("autocall with curves: DSL ", round(mean(dsl), digits=4), "  raw ", round(mean(raw), digits=4),
    "  max path diff ", maximum(abs.(dsl .- raw)))
