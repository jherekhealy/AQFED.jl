include(joinpath(@__DIR__, "mcdsl.jl"))
using .MCDSL
model = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
s = autocall(obsTimes=obs, coupon=0.05, barrier=1.0)
MCDSL.simulate(s, model, 2048)
println("alloc 200k paths: ", @allocated MCDSL.simulate(s, model, 200_000), " bytes")
println("time 200k, 14 threads: ", @elapsed MCDSL.simulate(s, model, 200_000))
