using Distributions
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Statistics
using .PayoffLib
n = 200_000
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
T = obs[end]
mL = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
m0 = PL.HoLee(100.0, 0.2, 0.0, 0.0, 0.0)     # no rates, no correlation: exact checks
σ = 0.2
dt = diff([0.0; obs])

# 1. KIKO type 1, knock-in at first date, no knock-out equals the vanilla call on the same paths
k1 = PL.kiko(obs=obs, K=100.0, kiLevel=1e9, kiDir=:down, koLevel=1e9, koDir=:up, type=1)
# same fixing grid as KIKO, so the paths coincide (the grid sets the Brownian construction)
v1 = PL.Product(state=(;), rules=[
    (@rule on(obs) do st, m
        set()
    end),
    (@rule on(T) do st, m
        pay(m.payDate, max.(m.S .- 100.0, 0.0))
    end)])
a = PL.price(PL.Digital(), k1, mL, n; threaded=false)
b = PL.price(PL.Digital(), v1, mL, n; threaded=false)
println("KIKO (KI always, no KO) vs vanilla call, same paths: max per-path diff ", maximum(abs.(a[3] .- b[3])))
# 2. KIKO type 1, knock-out at first date (always up-and-out at 0): price exactly zero
k0 = PL.kiko(obs=obs, K=100.0, kiLevel=1e9, kiDir=:up, koLevel=0.0, koDir=:up, type=1)
println("KIKO knocked out at once: price ", PL.price(PL.Digital(), k0, mL, 10_000; threaded=false)[1])
# 3. Variance swap, exact mean: annual * sum(sigma^2 dt + (sigma^2 dt/2)^2) - K, here K is the exact strike
ann = 1 / T
Es2 = sum(σ^2 .* dt .+ (σ^2 .* dt ./ 2) .^ 2)
Kv = ann * Es2 * 0.0 + 0.04
vs = PL.varSwap(obs=[0.0; obs], K=Kv, annual=ann)
r = PL.price(PL.Digital(), vs, m0, n; threaded=false)
println("variance swap mean ", round(r[1], digits=6), " exact ", round(ann * Es2 - Kv, digits=6), " se ", round(r[2], digits=6))
# 4. Geometric Asian closed form (lognormal, zero rates), obs as the averaging dates
nA = length(obs)
mu = log(100.0) - σ^2 / (2 * nA) * sum(obs)
vG = σ^2 / nA^2 * sum(min(obs[i], obs[j]) for i in 1:nA, j in 1:nA)
Kg = 100.0
d1 = (mu + vG - log(Kg)) / sqrt(vG)
exactG = exp(mu + vG / 2) * cdf(Normal(), d1) - Kg * cdf(Normal(), d1 - sqrt(vG))
g = PL.price(PL.Digital(), PL.geometricAsian(obs=obs, strike=Kg), m0, n; threaded=false)
println("geometric Asian MC ", round(g[1], digits=5), " +- ", round(g[2], digits=5), "  closed form ", round(exactG, digits=5))
# 5. Volatility swap: E sqrt(S2) <= sqrt(E S2) (Jensen), print both
vol = PL.price(PL.Digital(), PL.volSwap(obs=[0.0; obs], K=0.0, u=1.0), m0, n; threaded=false)
println("vol swap E[sqrt S2] ", round(vol[1], digits=5), "  sqrt(E S2) ", round(sqrt(Es2), digits=5))
# 6. Corridor conditional variance, no knock-out, full corridor: exact expectation of the linear payoff
vega1, K1 = 1000.0, 20.0
cv = PL.corridorVarKO(obs=[0.0; obs], vega1=vega1, K1=K1, vega2=0.0, K2=20.0, lowerPct=0.0, upperPct=1e9, koPct=1e9)
cvEx = vega1 / (2 * K1) * (1.0e4 * 252 * Es2 / length(obs) - K1^2)
cr = PL.price(PL.Digital(), cv, m0, n; threaded=false)
println("corridor var (no KO) MC ", round(cr[1], digits=4), " +- ", round(cr[2], digits=4), "  exact ", round(cvEx, digits=4))
# 7. Block engine against the scalar reference on a small sample, for the new products
for (name, p) in [("kiko", k1), ("varSwap", vs), ("geometricAsian", PL.geometricAsian(obs=obs, strike=100.0)), ("corridorKO", PL.corridorVarKO(obs=[0.0; obs], vega1=1000.0, K1=20.0, vega2=500.0, K2=25.0, koPct=1.1))]
    mm = name == "corridorKO" ? mL : (name == "varSwap" ? m0 : mL)
    x = PL.price(PL.Logistic(0.5), p, mm, 2000; threaded=false)
    y = PL.priceScalar(PL.Logistic(0.5), p, mm, 2000)
    println(rpad(name, 16), "block vs scalar max diff ", maximum(abs.(x[3] .- y[3])))
end
