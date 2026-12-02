include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Enzyme, ForwardDiff, Statistics

obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
times = collect(range(1 / 12, stop=1.0, step=1 / 12))
prods = Dict(
    "autocall" => PL.autocall(obs=obs, coupon=0.05, barrier=1.0),
    "accumulator" => PL.accumulator(times=times, periodic=times[3:3:end], strike=100.0, barrier=110.0, lag=1 / 12),
    "cliquet" => PL.cliquet(obs=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
    "corridorVS" => PL.corridorVarSwap(obs=obs, L=95.0, U=110.0, K=0.04),
    "asian" => PL.asian(obs=obs, strike=100.0),
    "tarf" => PL.tarf(obs=obs, strike=90.0, target=20.0),
)
cfg = PL.Logistic(0.5)
nPaths = 2000
θ0 = [100.0, 0.2, 0.6, 0.03, 0.01]
struct Pricer{P}
    prod::P
end
(pr::Pricer)(θ) = PL.price(cfg, pr.prod, PL.HoLee(θ[1], θ[2], θ[3], θ[4], θ[5]), nPaths)[1]

function run(prod)
    f = Pricer(prod)
    gf = ForwardDiff.gradient(f, θ0)
    gb = [begin
        h = 1e-5 * max(1, abs(θ0[i])); up = copy(θ0); dn = copy(θ0); up[i] += h; dn[i] -= h
        (f(up) - f(dn)) / (2h) end for i in eachindex(θ0)]
    dθ = zeros(length(θ0))
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), Enzyme.Active, Enzyme.Duplicated(copy(θ0), dθ))
    ge = dθ
    return gf, gb, ge
end
for name in sort(collect(keys(prods)))
    try
        gf, gb, ge = run(prods[name])
        println(rpad(name, 12), " max|Enzyme-ForwardDiff| = ", maximum(abs.(ge .- gf)),
            "   max|ForwardDiff-bump| = ", maximum(abs.(gf .- gb)), "   |grad| = ", round.(gf, sigdigits=4))
    catch err
        println(rpad(name, 12), " failed: ", first(sprint(showerror, err), 300))
    end
end
