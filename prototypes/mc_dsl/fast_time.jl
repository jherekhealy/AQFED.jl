include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
m = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
prod = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
n = 100_000
for cfg in [PL.Digital(), PL.Logistic(0.5)]
    PL.priceFast(cfg, prod, m, 4096; threaded=false)
    s = @timed PL.priceFast(cfg, prod, m, n; threaded=false)
    println(nameof(typeof(cfg)), " fast engine: ", round(1e9 * s.time / n, digits=0), " ns/path one thread, gc ",
        round(1e9 * s.gctime / n, digits=0), " ns/path, ", round(s.bytes / n, digits=0), " bytes/path")
end
