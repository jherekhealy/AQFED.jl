include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using .PayoffLib
n = 200_000
r0 = 0.03
m0r = PL.HoLee(100.0, 0.2, 0.0, r0, 0.0)               # deterministic rates, uncorrelated: exact checks
mL = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)             # stochastic rates and correlation
show(x) = println(x)
# 1. TRS at par is worth zero, also with stochastic rates and correlation
trs0 = PL.totalReturnSwap(T=1.0)
a = PL.price(PL.Digital(), trs0, mL, n; threaded=false)
println("TRS par, stochastic rates: ", round(a[1], digits=5), " +- ", round(a[2], digits=5), "  (exact 0)")
# 2. TRS with spread: exact -N s T P(0,T)
s = 0.01
trs1 = PL.totalReturnSwap(T=1.0, spread=s)
b = PL.price(PL.Digital(), trs1, m0r, n; threaded=false)
println("TRS spread 1%:           ", round(b[1], digits=6), " +- ", round(b[2], digits=6), "  exact ", round(-s * exp(-r0), digits=6))
# 3. Dividend at 0.5 with yield 2%: exact PV = q N (dividend fraction of spot is a martingale)
trs2 = PL.totalReturnSwap(T=1.0, dividends=[(0.5, 0.02)])
c = PL.price(PL.Digital(), trs2, m0r, n; threaded=false)
println("TRS + dividend 2% at 0.5: ", round(c[1], digits=6), " +- ", round(c[2], digits=6), "  exact 0.02")
# 4. Price return swap at par is also zero (no dividends, spread zero)
d = PL.price(PL.Digital(), PL.priceReturnSwap(T=1.0), mL, n; threaded=false)
println("Price return swap par:   ", round(d[1], digits=5), " +- ", round(d[2], digits=5), "  (exact 0)")
# 5. Index TRS, periodic resets, deterministic rates: exact -N s I0 sum tau_i exp(-r0 tau_i)
dates = [0.0, 0.5, 1.0]
e = PL.price(PL.Digital(), PL.indexReturnSwap(dates=dates, spread=s), m0r, n; threaded=false)
exact = -s * 100.0 * sum((dates[k] - dates[k-1]) * exp(-r0 * (dates[k] - dates[k-1])) for k in 2:length(dates))
println("Index TRS spread 1%:     ", round(e[1], digits=6), " +- ", round(e[2], digits=6), "  exact ", round(exact, digits=6))
f = PL.price(PL.Digital(), PL.indexReturnSwap(dates=dates, spread=0.0), mL, n; threaded=false)
println("Index TRS par, stoch.:   ", round(f[1], digits=5), " +- ", round(f[2], digits=5), "  (exact 0)")
# 6. Spread swap, zero rates: exact nA S_A - nB S_B
m2 = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.0, 0.0, [1.0 0.0 0.0; 0.0 1.0 0.4; 0.0 0.4 1.0])
g = PL.price(PL.Digital(), PL.spreadSwap(T=1.0, weights=[2.0, -1.0], constant=0.0), m2, n; threaded=false)
println("Spread swap 2A-1B:       ", round(g[1], digits=5), " +- ", round(g[2], digits=5), "  exact ", 2.0 * 100.0 - 90.0)
# 7. Dividend swap, deterministic rates: exact PV = sum q S0 exp(-r0 (T - t_k)) - K exp(-r0 T)
obs = [0.25, 0.5, 0.75, 1.0]
q = 0.01
K = 4.0
h = PL.price(PL.Digital(), PL.dividendSwap(obs=obs, yields=fill(q, 4), strike=K), m0r, n; threaded=false)
exactD = sum(q * 100.0 * exp(-r0 * (1.0 - t)) for t in obs) - K * exp(-r0)
println("Dividend swap:           ", round(h[1], digits=5), " +- ", round(h[2], digits=5), "  exact ", round(exactD, digits=5))
# 8. Block against scalar reference for each new product (small sample)
for (name, p, mm) in [("TRS", trs1, m0r), ("indexTRS", PL.indexReturnSwap(dates=dates, spread=s), m0r),
    ("dividendSwap", PL.dividendSwap(obs=obs, yields=fill(q, 4), strike=K), m0r), ("spreadSwap", PL.spreadSwap(T=1.0, weights=[2.0, -1.0]), m2)]
    x = PL.price(PL.Logistic(0.5), p, mm, 2000; threaded=false)
    y = PL.priceScalar(PL.Logistic(0.5), p, mm, 2000)
    println(rpad(name, 14), "block vs scalar max diff ", maximum(abs.(x[3] .- y[3])))
end
