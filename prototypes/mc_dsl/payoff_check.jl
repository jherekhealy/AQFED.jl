include(joinpath(@__DIR__, "payoff_dsl.jl"))
include(joinpath(@__DIR__, "mcdsl.jl"))
import ForwardDiff
import .MCDSL
m = SD.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
mv = MCDSL.HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
n = 20_000
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
times = collect(range(1 / 12, stop=1.0, step=1 / 12))
function same(name, newProd, oldProd, vec)
    _, _, pvNew = price(Digital(), newProd, m, n)
    _, _, pvOld = SD.price(SD.Digital(), oldProd, m, n)
    vv = MCDSL.simulate(vec, mv, n)
    println(rpad(name, 13), " new vs old: ", maximum(abs.(pvNew .- pvOld)), "   new vs vector: ", maximum(abs.(pvNew .- vv)))
end
same("autocall", autocall(obs=obs, coupon=0.05, barrier=1.0), SD.autocall(obs=obs, coupon=0.05, barrier=1.0),
    MCDSL.autocall(obsTimes=obs, coupon=0.05, barrier=1.0))
same("accumulator", accumulator(times=times, periodic=times[3:3:end], strike=100.0, barrier=110.0, lag=1/12),
    SD.accumulator(times=times, strike=100.0, barrier=110.0, lag=1/12, payEvery=3),
    MCDSL.accumulator(times=times, strike=100.0, barrier=110.0, lag=1/12, payEvery=3))
same("cliquet", cliquet(obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
    SD.cliquet(obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
    MCDSL.cliquet(obsTimes=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05))
same("asian", asian(obs=obs, strike=100.0), SD.asian(obs=obs, strike=100.0),
    MCDSL.asian(obsTimes=obs, strike=100.0))
# corridor variance swap has no vector reference: compare with the old step version
let cv1 = corridorVarSwap(obs=obs, L=95.0, U=110.0, K=0.04), cv2 = SD.corridorVarSwap(obs=obs, L=95.0, U=110.0, K=0.04)
    _, _, a = price(Digital(), cv1, m, n)
    _, _, b = SD.price(SD.Digital(), cv2, m, n)
    println(rpad("corridor VS", 13), " new vs old: ", maximum(abs.(a .- b)))
end
# AD through the smoothed autocall, against a central bump
cfg = Logistic(0.5)
p = autocall(obs=obs, coupon=0.05, barrier=1.0)
f(x) = price(cfg, p, SD.HoLee(x, 0.2, 0.6, 0.03, 0.01), 5_000)[1]
ad = ForwardDiff.derivative(f, 100.0)
h = 1e-3
println("autocall dPrice/dSpot  AD: ", ad, "   bump: ", (f(100.0 + h) - f(100.0 - h)) / (2h))
