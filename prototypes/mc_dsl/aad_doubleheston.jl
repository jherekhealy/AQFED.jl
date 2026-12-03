# Gradient cost for a double Heston autocall: price, central bumps, ForwardDiff (forward mode) and Enzyme (reverse).
# Ten parameters (two Heston factors), Logistic payoff so the gradient is defined, one thread, common random numbers.
# The price is computed by an AQFED path generator that is generic in the number type (src/mc/hestonpaths.jl).
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
import AQFED
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: ConstantRateCurve, HestonParams, DoubleHestonParams, DoubleHestonModel, Curve, discountFactor
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD
using ForwardDiff, Enzyme

# Generic-typed stored paths: the price is differentiable through the path generator.
struct DualPaths{T} <: PL.MCModel
    spots::Vector{T}
    disc::Curve
    ds::Vector{Float64}
    logS::Array{T,3}
end
PL.scenario(m::DualPaths, ds::AbstractVector{Float64}, Z::Array{Float64,3}, p::Int) =
    ([[m.logS[p, g, 1]] for g in eachindex(ds)], zeros(length(ds)), zeros(length(ds)))
PL.dfTo(m::DualPaths, t::Real, W, IW, T::Real) = discountFactor(m.disc, T)

struct DHPricer{P}; prod::P; ds::Vector{Float64}; n::Int; dt::Float64; end
function (pr::DHPricer)(θ)
    h1 = HestonParams(θ[1], θ[2], θ[3], θ[4], θ[5])
    h2 = HestonParams(θ[6], θ[7], θ[8], θ[9], θ[10])
    model = DoubleHestonModel(DoubleHestonParams(h1, h2), ConstantRateCurve(0.03), ConstantRateCurve(0.03))
    rng = AbstractRNGSeq(Chacha8SIMD(), MC.ndims(model, filter(t -> t > 0, pr.ds), pr.dt))
    S = MC.observedPaths(rng, model, 100.0, pr.ds, pr.dt, 0, pr.n; method=MC.FullTruncation())
    gp = DualPaths([100.0 * one(θ[1])], model.discountCurve, pr.ds, log.(reshape(S, pr.n, length(pr.ds), 1)))
    return PL.priceScalar(PL.Logistic(0.5), pr.prod, gp, pr.n)[1]
end

obs = collect(0.25:0.25:2.0)
prod = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
ds, _ = PL.compileProduct(prod)
n = parse(Int, get(ENV, "AAD_PATHS", "4096"))
pr = DHPricer(prod, Float64.(ds), n, 1 / 200)
θ0 = [0.04, 1.5, 0.04, -0.7, 0.5, 0.02, 0.8, 0.03, -0.3, 0.3]

function enzymeGrad(pr, θ)
    dθ = zeros(length(θ))
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(pr), Enzyme.Active,
        Enzyme.Duplicated(copy(θ), dθ))
    return dθ
end
function bumpGrad(pr, θ)
    g = zeros(length(θ))
    for i in eachindex(θ)
        h = 1e-5 * max(1.0, abs(θ[i]))
        e = zeros(length(θ)); e[i] = h
        g[i] = (pr(θ .+ e) - pr(θ .- e)) / (2h)
    end
    return g
end
minTime(f; reps=3) = (f(); minimum(@elapsed(f()) for _ in 1:reps))

gF = ForwardDiff.gradient(pr, θ0)
gB = bumpGrad(pr, θ0)
println("ForwardDiff: ", round.(gF, sigdigits=4))
println("max |bumps - ForwardDiff| = ", maximum(abs.(gB .- gF)), "   max |gradient| = ", maximum(abs.(gF)))
gE = try enzymeGrad(pr, θ0) catch e; println("Enzyme failed: ", split(sprint(showerror, e), '\n')[1]); nothing end
if gE !== nothing
    println("max |Enzyme - ForwardDiff| = ", maximum(abs.(gE .- gF)))
end
tp = minTime(() -> pr(θ0))
tb = minTime(() -> bumpGrad(pr, θ0))
tf = minTime(() -> ForwardDiff.gradient(pr, θ0))
println("paths=$n  price ", round(tp, digits=4), " s   bumps (20 prices) ", round(tb / tp, digits=1),
    "x   ForwardDiff ", round(tf / tp, digits=1), "x")
if gE !== nothing
    te = minTime(() -> enzymeGrad(pr, θ0))
    println("Enzyme reverse ", round(te / tp, digits=1), "x")
end
