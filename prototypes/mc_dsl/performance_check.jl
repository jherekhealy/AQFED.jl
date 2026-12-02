# Performance rainbow and Asian against closed forms and against the fixed-strike Asian on the same paths.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Statistics
import AQFED.Black: black

r, σ, n = 0.03, 0.2, 200_000
model = PL.HoLee(100.0, σ, 0.0, r, 0.0)   # one asset, flat rate, Black vol
# 1. Rainbow on one asset: the performance call with strike 1 is the Black call on spot 1
mu, se, _ = PL.priceScalar(PL.Digital(), PL.rainbow(T=1.0, strike=1.0, n=1), model, n)
exact = exp(-r) * black(exp(r), 1.0, σ, 1.0, 1)
println("rainbow performance call: ", round(mu, digits=4), " +- ", round(se, digits=4), "  Black ", round(exact, digits=4),
    "  within 4 se: ", abs(mu - exact) < 4se)
# 2. Performance Asian with strike 1 equals the fixed-strike Asian with strike 100, divided by 100, path by path
obs = collect(0.25:0.25:1.0)
_, _, pPerf = PL.priceScalar(PL.Digital(), PL.asian(obs=obs, strike=1.0, kind=:performance), model, 1000)
_, _, pFix = PL.priceScalar(PL.Digital(), PL.asian(obs=obs, strike=100.0), model, 1000)
println("performance Asian x 100 vs fixed strike Asian, max difference: ", maximum(abs.(100 .* pPerf .- pFix)))
# 3. Floating strike Asian (Asian-in): call and put with ratio 1, call + put = E[S_T - A] discounted
mc, sc, _ = PL.priceScalar(PL.Digital(), PL.asian(obs=obs, strike=0.0, kind=:spot), model, n)
mp, sp, _ = PL.priceScalar(PL.Digital(), PL.asian(obs=obs, strike=0.0, kind=:spot, isCall=false), model, n)
println("floating strike: call ", round(mc, digits=4), " +- ", round(sc, digits=4), "  put ", round(mp, digits=4),
    " +- ", round(sp, digits=4), "  call - put ", round(mc - mp, digits=4))
