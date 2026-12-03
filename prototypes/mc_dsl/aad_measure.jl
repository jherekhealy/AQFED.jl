# Gradient cost on one pricer: price, central bumps, ForwardDiff (forward mode) and Enzyme (reverse mode).
# Single thread, Ho-Lee basket call (a product Enzyme can differentiate), five parameters. Times are minimum over runs.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
import .PayoffLib: on, set, pay, above, @rule
using Enzyme, ForwardDiff

struct Pricer{P}; prod::P; n::Int; end
(pr::Pricer)(θ) = PL.price(PL.Logistic(0.5), pr.prod, PL.HoLee(θ[1], θ[2], θ[3], θ[4], θ[5]), pr.n; threaded=false)[1]
prod = PL.basketCall(T=1.0, weights=[1.0], strike=100.0)
θ0 = [100.0, 0.2, 0.6, 0.03, 0.01]
n = parse(Int, get(ENV, "AAD_PATHS", "16384"))
pr = Pricer(prod, n)

function enzymeGrad(pr, θ)
    dθ = zeros(length(θ))
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(pr), Enzyme.Active,
        Enzyme.Duplicated(copy(θ), dθ))
    return dθ
end
function bumpGrad(pr, θ)
    g = zeros(length(θ))
    for i in eachindex(θ)
        h = 1e-4 * max(1.0, abs(θ[i]))
        e = zeros(length(θ)); e[i] = h
        g[i] = (pr(θ .+ e) - pr(θ .- e)) / (2h)
    end
    return g
end
minTime(f; reps=3) = (f(); minimum(@elapsed(f()) for _ in 1:reps))

gF = ForwardDiff.gradient(pr, θ0)
gE = enzymeGrad(pr, θ0)
gB = bumpGrad(pr, θ0)
println("max |Enzyme - ForwardDiff| = ", maximum(abs.(gE .- gF)), "   max |bumps - ForwardDiff| = ", maximum(abs.(gB .- gF)))
tp = minTime(() -> pr(θ0))
tb = minTime(() -> bumpGrad(pr, θ0))
tf = minTime(() -> ForwardDiff.gradient(pr, θ0))
te = minTime(() -> enzymeGrad(pr, θ0))
println("paths=$n  price ", round(tp, digits=4), " s   bumps ", round(tb / tp, digits=1), "x   ForwardDiff ",
    round(tf / tp, digits=1), "x   Enzyme reverse ", round(te / tp, digits=1), "x")
