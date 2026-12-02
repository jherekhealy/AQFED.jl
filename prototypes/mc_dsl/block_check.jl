include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Statistics
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
times = collect(range(1 / 12, stop=1.0, step=1 / 12))
m1 = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
m2 = PL.assetModel([100.0, 50.0], [0.2, 0.3], 0.03, 0.01, [1.0 0.3 0.2; 0.3 1.0 0.5; 0.2 0.5 1.0])
m3 = PL.assetModel([100.0, 110.0, 90.0], [0.2, 0.25, 0.3], 0.03, 0.01,
    [1.0 0.2 0.1 0.3; 0.2 1.0 0.4 0.2; 0.1 0.4 1.0 0.1; 0.3 0.2 0.1 1.0])
cases = [
    ("basket 1a", PL.basketCall(T=1.0, weights=[1.0], strike=100.0), m1),
    ("basket 2a", PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=75.0), m2),
    ("forward 2a", PL.forward(T=1.0, asset=2), m2),
    ("rainbow best", PL.rainbow(T=1.0, strike=1.0, kind=:best), m2),
    ("rainbow worst", PL.rainbow(T=1.0, strike=1.0, kind=:worst), m2),
    ("autocall", PL.autocall(obs=obs, coupon=0.05, barrier=1.0), m1),
    ("accumulator", PL.accumulator(times=times, periodic=times[3:3:end], strike=100.0, barrier=110.0, lag=1 / 12), m1),
    ("cliquet", PL.cliquet(obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05), m1),
    ("corridor", PL.corridorVarSwap(obs=obs, L=95.0, U=110.0, K=0.04), m1),
    ("asian", PL.asian(obs=obs, strike=100.0), m1),
    ("tarf", PL.tarf(obs=obs, strike=90.0, target=20.0), m1),
    ("altiplano", PL.altiplano(obs=[0.25, 0.5, 0.75, 1.0], payDates=[0.5, 1.0], n=3, L=0.7, Y=0.1, T=1.0), m3),
]
for (name, prod, model) in cases
    for cfg in [PL.Digital(), PL.Logistic(0.5)]
        _, _, ref = PL.priceScalar(cfg, prod, model, 3000)
        _, _, blk = PL.price(cfg, prod, model, 3000; threaded=false)
        _, _, thr = PL.price(cfg, prod, model, 3000; threaded=true)
        println(rpad(name, 14), rpad(string(typeof(cfg)), 22), " block vs scalar ", maximum(abs.(blk .- ref)),
            "   threaded vs serial ", maximum(abs.(thr .- blk)))
    end
end
