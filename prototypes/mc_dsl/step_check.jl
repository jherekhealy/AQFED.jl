include(joinpath(@__DIR__, "step_dsl.jl"))
include(joinpath(@__DIR__, "mcdsl.jl"))
using .StepDSL, ForwardDiff
import .MCDSL
m = HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
mv = MCDSL.HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
n = 20_000
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
times = collect(range(1 / 12, stop=1.0, step=1 / 12))
function cmp(name, sp, vec)
    _, _, pv = price(Digital(), sp, m, n)
    vv = MCDSL.simulate(vec, mv, n)
    println(rpad(name, 13), " step vs vector max diff: ", maximum(abs.(pv .- vv)))
end
cmp("autocall", autocall(obs=obs, coupon=0.05, barrier=1.0), MCDSL.autocall(obsTimes=obs, coupon=0.05, barrier=1.0))
cmp("accumulator", accumulator(times=times, strike=100.0, barrier=110.0, lag=1/12, payEvery=3),
    MCDSL.accumulator(times=times, strike=100.0, barrier=110.0, lag=1/12, payEvery=3))
cmp("cliquet", cliquet(obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
    MCDSL.cliquet(obsTimes=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05))
cmp("asian", asian(obs=obs, strike=100.0), MCDSL.asian(obsTimes=obs, strike=100.0))
# AD vs central bump, smoothed payoffs, common random numbers
cfg = Logistic(0.5)
for (name, sp) in [("autocall", autocall(obs=obs, coupon=0.05, barrier=1.0)),
                   ("cliquet", cliquet(obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05))]
    f(x) = price(cfg, sp, HoLee(x, 0.2, 0.6, 0.03, 0.01), 5_000)[1]
    ad = ForwardDiff.derivative(f, 100.0)
    h = 1e-3
    bump = (f(100.0 + h) - f(100.0 - h)) / (2h)
    println(rpad(name, 13), " dPrice/dSpot AD: ", ad, "  bump: ", bump)
end
