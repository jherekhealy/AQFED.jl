using BenchmarkTools, Random
include(joinpath(@__DIR__, "mcdsl.jl"))
include(joinpath(@__DIR__, "compare.jl"))
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using .MCDSL
n = 100_000
# accumulator: monthly observations to 1y, settlement every 3 months, knock-out lag one month (prototype payoff)
times = collect(range(1 / 12, stop=1.0, step=1 / 12))
mP = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
mL = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
a1 = accumulator1(times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3)
a2 = accumulator2(times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3)
av = MCDSL.accumulator(times=times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3)
aL = PL.accumulator(times=times, periodic=times[3:3:end], strike=100.0, barrier=110.0, lag=1 / 12)
# Altiplano: 10 assets, monthly observations for 5 years, yearly coupons (library only)
nA = 10
obsA = collect(range(1 / 12, stop=5.0, step=1 / 12))
payA = collect(1.0:1.0:5.0)
mA = PL.assetModel(fill(100.0, nA), fill(0.25, nA), 0.02, 0.01,
    [i == j ? 1.0 : 0.3 for i in 0:nA, j in 0:nA])
alt = PL.altiplano(obs=obsA, payDates=payA, n=nA, L=0.599, Y=0.05, T=5.0)
println("threads = ", Threads.nthreads())
tests = [
    ("accumulator, prototype option 1", 1, () -> price1(a1, mP, n)),
    ("accumulator, prototype option 2", 1, () -> price2(a2, mP, n)),
    ("accumulator, prototype vector engine", 1, () -> MCDSL.simulate(av, mP, n; blockSize=256)),
    ("accumulator, library functional", 1, () -> PL.price(PL.Digital(), aL, mL, n; threaded=false)),
    ("accumulator, library buffered", 1, () -> PL.priceFast(PL.Digital(), aL, mL, n; threaded=false)),
    ("Altiplano 10 assets, 60 obs, library functional", 1, () -> PL.price(PL.Digital(), alt, mA, n; threaded=false)),
    ("Altiplano 10 assets, 60 obs, library buffered", 1, () -> PL.priceFast(PL.Digital(), alt, mA, n; threaded=false)),
]
for (name, _, f) in tests
    f()
    t = @belapsed $f() samples=2 evals=1
    println(rpad(name, 52), round(1e9 * t / n, digits=0), " ns/path")
end
