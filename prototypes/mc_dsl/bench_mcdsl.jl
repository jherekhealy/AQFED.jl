using BenchmarkTools, Random
include(joinpath(@__DIR__, "mcdsl.jl"))
include(joinpath(@__DIR__, "test_refs_bench.jl"))
using .MCDSL
model = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
s = autocall(obsTimes=obs, coupon=0.05, barrier=1.0)
nP = 200_000
tv = @belapsed MCDSL.simulate($s, $model, $nP) samples=3 evals=1
nRef = 20_000
tr = @belapsed blockwise(refAutocall($model, $obs, 0.05, 1.0), $s, $model, $nRef) samples=3 evals=1
println("threads=", Threads.nthreads())
println("autocall  block engine: ", round(1e6 * tv / nP, digits=3), " us/path   path-wise reference: ", round(1e6 * tr / nRef, digits=3), " us/path")
