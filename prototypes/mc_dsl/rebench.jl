# Same payoff (monthly autocall to 2y, coupon 5%, barrier 100%), same Ho-Lee model, 100k paths, one thread.
using BenchmarkTools, Random
include(joinpath(@__DIR__, "mcdsl.jl"))
include(joinpath(@__DIR__, "compare.jl"))          # option 1 and option 2 scalar styles
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using .MCDSL
n = 100_000
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
mP = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
mL = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
println("threads = ", Threads.nthreads(), ", dates = ", length(obs))
p1 = autocall1(obs, coupon=0.05, barrier=1.0)
p2 = autocall2(obs, coupon=0.05, barrier=1.0)
sv = MCDSL.autocall(obsTimes=obs, coupon=0.05, barrier=1.0)
lib = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
tests = [
    ("prototype option 1 (scalar callbacks)", () -> price1(p1, mP, n)),
    ("prototype option 2 (pure steps)", () -> price2(p2, mP, n)),
    ("prototype vector engine", () -> MCDSL.simulate(sv, mP, n; blockSize=256)),
    ("library functional engine", () -> PL.price(PL.Digital(), lib, mL, n; threaded=false)),
    ("library buffered engine", () -> PL.priceFast(PL.Digital(), lib, mL, n; threaded=false)),
]
for (name, f) in tests
    f()
    t = @belapsed $f() samples=3 evals=1
    println(rpad(name, 42), round(1e9 * t / n, digits=0), " ns/path")
end
