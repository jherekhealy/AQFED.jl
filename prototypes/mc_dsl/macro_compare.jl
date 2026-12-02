# Compare the @rule library with the pre-macro library on identical paths (same seed), per path.
include("/tmp/claude-1000/PayoffLibOld.jl")
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as NL
import .PayoffLibOld as OL
n = 4096
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
t1 = collect(range(1 / 12, stop=1.0, step=1 / 12))
m1 = (NL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01), OL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01))
m2 = (NL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.0 0.0; 0.0 1.0 0.4; 0.0 0.4 1.0]),
      OL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.0 0.0; 0.0 1.0 0.4; 0.0 0.4 1.0]))
m3 = (NL.assetModel(fill(100.0, 3), fill(0.25, 3), 0.02, 0.01, [i == j ? 1.0 : (i == 1 || j == 1 ? 0.0 : 0.3) for i in 1:4, j in 1:4]),
      OL.assetModel(fill(100.0, 3), fill(0.25, 3), 0.02, 0.01, [i == j ? 1.0 : (i == 1 || j == 1 ? 0.0 : 0.3) for i in 1:4, j in 1:4]))
cases = [
    ("basketCall", (T=1.0, weights=[0.5, 0.5], strike=100.0), m2),
    ("forward", (T=1.0, asset=2), m2),
    ("rainbow best", (T=1.0, strike=100.0, kind=:best), m2),
    ("rainbow worst", (T=1.0, strike=100.0, kind=:worst), m2),
    ("autocall", (obs=obs, coupon=0.05, barrier=1.0), m1),
    ("accumulator", (times=t1, periodic=t1[3:3:end], strike=100.0, barrier=110.0, lag=1 / 12), m1),
    ("cliquet", (obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05), m1),
    ("corridor", (obs=obs, L=95.0, U=110.0, K=0.04), m1),
    ("asian", (obs=obs, strike=100.0), m1),
    ("tarf", (obs=obs, strike=100.0, target=5.0, notional=1.0), m1),
    ("altiplano", (obs=obs, payDates=collect(1.0:1.0:2.0), n=3, L=0.6, Y=0.05, T=2.0), m3),
]
fn = Dict("basketCall" => (NL.basketCall, OL.basketCall), "forward" => (NL.forward, OL.forward),
    "rainbow best" => (NL.rainbow, OL.rainbow), "rainbow worst" => (NL.rainbow, OL.rainbow),
    "autocall" => (NL.autocall, OL.autocall), "accumulator" => (NL.accumulator, OL.accumulator),
    "cliquet" => (NL.cliquet, OL.cliquet), "corridor" => (NL.corridorVarSwap, OL.corridorVarSwap),
    "asian" => (NL.asian, OL.asian), "tarf" => (NL.tarf, OL.tarf), "altiplano" => (NL.altiplano, OL.altiplano))
for (name, kw, (mn, mo)) in cases
    newf, oldf = fn[name]
    kwo = name == "accumulator" || name == "cliquet" ? kw : kw
    pn = newf(; kw...)
    po = oldf(; kw...)
    cfgs = (NL.Digital(), NL.Logistic(0.5))
    cfgo = (OL.Digital(), OL.Logistic(0.5))
    for (cn, co) in zip(cfgs, cfgo)
        a = NL.price(cn, pn, mn, n; threaded=false)
        b = OL.price(co, po, mo, n; threaded=false)
        println(rpad(name, 14), rpad(string(typeof(cn)), 10), "mean new ", round(a[1], digits=10), "  old ", round(b[1], digits=10),
            "  max per-path diff ", maximum(abs.(a[3] .- b[3])))
    end
end
