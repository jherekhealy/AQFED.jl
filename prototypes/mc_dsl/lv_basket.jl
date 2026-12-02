# Local volatility basket adapter. The paths come from AQFED's basket local volatility engine (MC.basketLVPaths).
# Each asset has its own LocalVolatilityModel with curves: driftCurve gives the forward and discountCurve the
# discount factors. The discount curve of the first model discounts the payments.
include(joinpath(@__DIR__, "payoff_lib.jl"))
include(joinpath(@__DIR__, "curves.jl"))
import .PayoffLib as PL
import AQFED
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: SVISection, VarianceSurfaceBySection, LocalVolatilityModel, ConstantRateCurve, Curve, discountFactor
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD
import AQFED.Black: black
using Statistics

struct LVBasket <: PL.MCModel
    spots::Vector{Float64}
    disc::Curve
    ds::Vector{Float64}
    logS::Array{Float64,3}          # path, date, asset
end

# Simulated log spots on the dates ds (sorted, may start at 0).
function lvPaths(models::Vector{<:LocalVolatilityModel}, spots, corr, ds, nPaths; dtmax=1 / 200)
    issorted(ds) || error("dates must be sorted")
    rng = AbstractRNGSeq(Chacha8SIMD(), MC.ndims(models, collect(Float64, ds), dtmax))
    obs = MC.basketLVPaths(rng, models, spots, corr, collect(Float64, ds), dtmax, 0, nPaths)
    return LVBasket(Float64.(spots), models[1].discountCurve, collect(Float64, ds), log.(obs))
end

function PL.scenario(m::LVBasket, ds::AbstractVector{Float64}, Z::Array{Float64,3}, p::Int)
    ds == m.ds || error("the product's dates do not match the simulated grid")
    logS = [m.logS[p, g, :] for g in eachindex(ds)]
    return logS, zeros(length(ds)), zeros(length(ds))
end

PL.dfTo(m::LVBasket, t::Real, W, IW, T::Real) = discountFactor(m.disc, T)

# Price of a product under the basket. The product's dates fix the simulated grid.
function lvPrice(prod, models, spots, corr, nPaths; kwargs...)
    ds, _ = PL.compileProduct(prod)
    model = lvPaths(models, spots, corr, ds, nPaths; kwargs...)
    return PL.priceScalar(PL.Digital(), prod, model, nPaths)
end

# Local volatility model from a flat volatility, rate r and dividend yield q (as curves)
flat(σ, r, q, spot) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, spot)], [1.0]),
    ConstantRateCurve(r - q), ConstantRateCurve(r))

n = 200_000
r = 0.03
# 1. One asset, flat vol: basket call equals AQFED's Black value
F = 100.0 * exp(r)
exact = exp(-r) * black(F, 100.0, 0.2, 1.0, 1)
prod1 = PL.basketCall(T=1.0, weights=[1.0], strike=100.0)
mu, se, _ = lvPrice(prod1, [flat(0.2, r, 0.0, 100.0)], [100.0], [1.0;;], n)
println("basket LV, flat, one asset: ", round(mu, digits=4), " +- ", round(se, digits=4), "  Black ", round(exact, digits=4),
    "  within 4 se: ", abs(mu - exact) < 4se)

# 2. Two assets, flat vols and correlation: lognormal basket model
spots = [100.0, 90.0]
corr = [1.0 0.5; 0.5 1.0]
prod2 = PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=95.0)
mu2, se2, _ = lvPrice(prod2, [flat(0.2, r, 0.0, 100.0), flat(0.25, r, 0.0, 90.0)], spots, corr, n)
ref = PL.priceScalar(PL.Digital(), prod2, PL.assetModel(spots, [0.2, 0.25], r, 0.0, [1.0 0.0 0.0; 0.0 1.0 0.5; 0.0 0.5 1.0]), n)
println("basket LV, flat, two assets: ", round(mu2, digits=4), " +- ", round(se2, digits=4),
    "  lognormal ", round(ref[1], digits=4), " +- ", round(ref[2], digits=4),
    "  within 4 se: ", abs(mu2 - ref[1]) < 4 * sqrt(se2^2 + ref[2]^2))

# 3. Skewed SVI surface, one asset, piecewise curves: the discounted spot is a martingale with the forward of the curves
disc = PiecewiseRateCurve([1.0, Inf], [0.03, 0.05])
drift = PiecewiseRateCurve([1.0, Inf], [0.01, 0.02])
skewSurf = VarianceSurfaceBySection([SVISection(0.02, 0.1, -0.5, 0.0, 0.3, 1.0, 100.0)], [1.0])
skewModel = LocalVolatilityModel(skewSurf, drift, disc)
mf, sef, _ = lvPrice(PL.forward(T=1.0, asset=1), [skewModel], [100.0], [1.0;;], n)
exactF = 100.0 * discountFactor(disc, 1.0) / discountFactor(drift, 1.0)
println("basket LV, skewed SVI, piecewise curves, martingale: ", round(mf, digits=3), " +- ", round(sef, digits=3), "  exact ", round(exactF, digits=3))
