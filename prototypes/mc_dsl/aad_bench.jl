# Gradient cost with BenchmarkTools (minimum time over samples), one thread, 100,000 paths.
# Ho-Lee autocall (monthly, 24 dates, five inputs) and double Heston autocall (quarterly, 8 dates, ten inputs).
# Logistic(0.5) payoff, so the gradients are defined. Central bumps use a relative step of 1e-5.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
import AQFED
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: ConstantRateCurve, HestonParams, DoubleHestonParams, DoubleHestonModel, Curve, discountFactor
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD
using ForwardDiff, Enzyme, BenchmarkTools

n = parse(Int, get(ENV, "AAD_PATHS", "100000"))
samples = parse(Int, get(ENV, "AAD_SAMPLES", "3"))

# ---- Ho-Lee autocall: five inputs (spot, sigma_S, rho, r0, sigma_r)
struct HoLeePricer{P}; prod::P; n::Int; end
(pr::HoLeePricer)(θ) = PL.price(PL.Logistic(0.5), pr.prod, PL.HoLee(θ[1], θ[2], θ[3], θ[4], θ[5]), pr.n; threaded=false)[1]
holeeProd = PL.autocall(obs=collect(range(1 / 12, stop=2.0, step=1 / 12)), coupon=0.05, barrier=1.0)
holeePr = HoLeePricer(holeeProd, n)
θH = [100.0, 0.2, 0.6, 0.03, 0.01]

# ---- double Heston autocall: ten inputs (v0, kappa, theta, rho, sigma for each factor)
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
dhProd = PL.autocall(obs=collect(0.25:0.25:2.0), coupon=0.05, barrier=1.0)
dhDs, _ = PL.compileProduct(dhProd)
dhPr = DHPricer(dhProd, Float64.(dhDs), n, 1 / 200)
θD = [0.04, 1.5, 0.04, -0.7, 0.5, 0.02, 0.8, 0.03, -0.3, 0.3]

# ---- gradient methods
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

function bench(name, pr, θ)
    gF = ForwardDiff.gradient(pr, θ)
    gE = enzymeGrad(pr, θ)
    gB = bumpGrad(pr, θ)
    println(name, ": max |Enzyme - ForwardDiff| = ", maximum(abs.(gE .- gF)),
        "   max |bumps - ForwardDiff| = ", maximum(abs.(gB .- gF)), "   max |gradient| = ", maximum(abs.(gF)))
    flush(stdout)
    tp = @belapsed $pr($θ) samples=samples evals=1
    tb = @belapsed bumpGrad($pr, $θ) samples=samples evals=1
    tf = @belapsed ForwardDiff.gradient($pr, $θ) samples=samples evals=1
    te = @belapsed enzymeGrad($pr, $θ) samples=samples evals=1
    println(name, "  paths=$n  inputs=", length(θ))
    println("  price            ", round(tp, digits=3), " s")
    println("  bumps            ", round(tb, digits=3), " s   ", round(tb / tp, digits=2), "x price")
    println("  ForwardDiff      ", round(tf, digits=3), " s   ", round(tf / tp, digits=2), "x price")
    println("  Enzyme reverse   ", round(te, digits=3), " s   ", round(te / tp, digits=2), "x price")
    flush(stdout)
end

bench("Ho-Lee autocall", holeePr, θH)
bench("Double Heston autocall", dhPr, θD)
