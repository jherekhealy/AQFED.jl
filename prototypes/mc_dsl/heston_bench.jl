# Timing of the DSL autocall against the raw payoff on the same Heston paths (flat curves).
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.TermStructure: ConstantRateCurve

model = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
spot, nPaths = 100.0, 50_000
obs = collect(0.25:0.25:2.0)
prod = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
ds, entries = PL.compileProduct(prod)
hm = hestonMC(model, spot, ds, nPaths)
gidx = [findfirst(==(t), ds) for t in obs]
Zdummy = Array{Float64,3}(undef, 0, 0, 0)
dslPayoffs() = [PL.pathPayoff(PL.Digital(), prod, entries, hm, ds, Zdummy, p) for p in 1:nPaths]
timeit(f) = (f(); median([@elapsed(f()) for _ in 1:5]))
tSim = timeit(() -> hestonMC(model, spot, ds, nPaths))
tDsl = timeit(dslPayoffs)
tRaw = timeit(() -> rawAutocall(hm, gidx, obs, 0.05, 1.0, nPaths))
println("simulation (AQFED Heston paths): ", round(tSim, digits=3), " s")
println("payoff, DSL: ", round(1e9 * tDsl / nPaths, digits=1), " ns per path;  raw: ", round(1e9 * tRaw / nPaths, digits=1),
    " ns per path;  ratio ", round(tDsl / tRaw, digits=1))
