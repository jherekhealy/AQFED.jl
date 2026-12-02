include(joinpath(@__DIR__, "payoff_dsl.jl"))     # previous syntax, for the cross check
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
import ForwardDiff
using Statistics

n = 20_000
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
times = collect(range(1 / 12, stop=1.0, step=1 / 12))
oldM = SD.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
newM = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)

function cmp(name, newP, oldP)
    _, _, a = PL.price(PL.Digital(), newP, newM, n)
    _, _, b = price(Digital(), oldP, oldM, n)
    println(rpad(name, 13), " library vs previous syntax, max diff: ", maximum(abs.(a .- b)))
end
cmp("autocall", PL.autocall(obs=obs, coupon=0.05, barrier=1.0), autocall(obs=obs, coupon=0.05, barrier=1.0))
cmp("accumulator", PL.accumulator(times=times, periodic=times[3:3:end], strike=100.0, barrier=110.0, lag=1 / 12),
    accumulator(times=times, periodic=times[3:3:end], strike=100.0, barrier=110.0, lag=1 / 12))
cmp("cliquet", PL.cliquet(obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
    cliquet(obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05))
cmp("corridor", PL.corridorVarSwap(obs=obs, L=95.0, U=110.0, K=0.04), corridorVarSwap(obs=obs, L=95.0, U=110.0, K=0.04))
cmp("asian", PL.asian(obs=obs, strike=100.0), asian(obs=obs, strike=100.0))

# deterministic model: zero vols, flat rate 3%, so every price is known in closed form
z = PL.HoLee(100.0, 0.0, 0.0, 0.03, 0.0)
d(t) = exp(-0.03 * t)
det(p) = PL.price(PL.Digital(), p, z, 4)[1]
check(name, got, exp_) = println(rpad(name, 22), " got ", got, "  expected ", exp_, "  diff ", abs(got - exp_))
check("autocall called", det(PL.autocall(obs=obs, coupon=0.05, barrier=1.0)), -1 + 0.05 * d(1 / 12))
check("autocall not called", det(PL.autocall(obs=obs, coupon=0.05, barrier=1.5)), -1 + d(2.0))
check("tarf hits target", det(PL.tarf(obs=obs, strike=90.0, target=2.0)), 2 * d(1 / 12))
check("tarf no target", det(PL.tarf(obs=obs, strike=90.0, target=Inf)),
    sum((100 * exp(0.03 * t) - 90) * d(t) for t in obs))
oa = [0.25, 0.5, 0.75, 1.0]
pa = [0.5, 1.0]
check("altiplano no breach", det(PL.altiplano(obs=oa, payDates=pa, n=1, L=0.5, Y=0.1, T=1.0, notional=1.0)),
    0.1 * (d(0.5) + d(1.0)) + d(1.0))
check("altiplano breach", det(PL.altiplano(obs=oa, payDates=pa, n=1, L=1.5, Y=0.1, T=1.0, notional=1.0)), d(1.0))

# multi-asset, correlated rate: discounted assets are martingales, so forwards are their spots
mm = PL.assetModel([100.0, 50.0], [0.2, 0.3], 0.03, 0.01, [1.0 0.3 0.2; 0.3 1.0 0.5; 0.2 0.5 1.0])
for (i, s0) in [(1, 100.0), (2, 50.0)]
    mu, se, _ = PL.price(PL.Digital(), PL.forward(T=1.0, asset=i), mm, 100_000)
    println("forward asset $i  mean ", round(mu, digits=3), " se ", round(se, digits=3), "  spot ", s0,
        "  within 4 se: ", abs(mu - s0) < 4se)
end

# AD through the smoothed autocall, against a bump
cfg = PL.Logistic(0.5)
p = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
f(x) = PL.price(cfg, p, PL.HoLee(x, 0.2, 0.6, 0.03, 0.01), 5_000)[1]
ad = ForwardDiff.derivative(f, 100.0)
h = 1e-3
println("autocall dPrice/dSpot  AD: ", ad, "   bump: ", (f(100.0 + h) - f(100.0 - h)) / (2h))
