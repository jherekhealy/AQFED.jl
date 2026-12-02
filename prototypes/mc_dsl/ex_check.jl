include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using .PayoffLib, Distributions
n = 200_000
m0 = PL.HoLee(100.0, 0.2, 0.0, 0.0, 0.0)          # zero rates, deterministic: exact checks
# 1. Elevator with a single observation at T is a European call on P - 1 at zero rates: S0 (2 N(sigma sqrt(T)/2) - 1)
obsE = [0.0, 1.0]
e = PL.price(PL.Digital(), PL.elevatorNote(obs=obsE, notional=1.0), m0, n; threaded=false)
exactE = 2 * cdf(Normal(), 0.2 / 2) - 1
println("elevator, one period:  ", round(e[1], digits=5), " +- ", round(e[2], digits=5), "  exact ", round(exactE, digits=5))
# 2. Lookback max call dominates the European call on the same paths, and the same grid gives the call price for the max at T
obsL = collect(range(1 / 12, stop=1.0, step=1 / 12))
lb = PL.price(PL.Digital(), PL.lookbackMaxCall(obs=obsL, strike=100.0), m0, n; threaded=false)
eu = PL.price(PL.Digital(), PL.lookbackMaxCall(obs=obsL, strike=1e12), m0, n; threaded=false)
println("lookback max call:      ", round(lb[1], digits=4), " +- ", round(lb[2], digits=4), "  (K=100, zero rates; must exceed the European call ~7.97)")
# 3. Block against scalar reference
for (name, p) in [("elevator", PL.elevatorNote(obs=[0.0, 0.5, 1.0])), ("lookback", PL.lookbackMaxCall(obs=obsL, strike=100.0))]
    x = PL.price(PL.Logistic(0.5), p, PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01), 2000; threaded=false)
    y = PL.priceScalar(PL.Logistic(0.5), p, PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01), 2000)
    println(rpad(name, 12), "block vs scalar max diff ", maximum(abs.(x[3] .- y[3])))
end
