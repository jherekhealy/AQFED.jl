# Heston and double Heston adapter for the payoff DSL. The paths come from AQFED (MC.observedPaths).
# The model carries its curves: driftCurve gives the forward, discountCurve the discount factors. Payments are
# discounted with discountCurve, so a flat rate is just ConstantRateCurve.
include(joinpath(@__DIR__, "payoff_lib.jl"))
include(joinpath(@__DIR__, "curves.jl"))
import .PayoffLib as PL
import AQFED
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: HestonModel, DoubleHestonModel, Curve, discountFactor
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD

struct HestonMC <: PL.MCModel
    spots::Vector{Float64}
    disc::Curve
    ds::Vector{Float64}
    logS::Array{Float64,3}     # path, date, asset (one asset)
    vari::Array{Float64,3}     # path, date, 1: the variance (single-asset Heston; zeros for double Heston)
end

# The variance is the auxiliary state of the Heston model for Bermudan regressions.
PL.auxAt(m::HestonMC, p::Int, g::Int) = [m.vari[p, g, 1]]

# Simulated log spots on the dates ds (sorted, may start at 0).
function hestonMC(model::Union{HestonModel,DoubleHestonModel}, spot::Real, ds, nPaths::Integer;
    method::MC.PathGenerator=MC.FullTruncation(), dt=1 / 200)
    dsv = collect(Float64, ds)
    positive = filter(t -> t > 0.0, dsv)
    nd = model isa DoubleHestonModel ? MC.ndims(model, positive, dt) : MC.ndims(model, positive, dt; method=method)
    rng = AbstractRNGSeq(Chacha8SIMD(), nd)
    if model isa HestonModel
        S, V = MC.observedPathsVariance(rng, model, Float64(spot), dsv, dt, 0, nPaths; method=method)
        return HestonMC([Float64(spot)], model.discountCurve, dsv, log.(reshape(S, nPaths, length(dsv), 1)),
            reshape(V, nPaths, length(dsv), 1))
    end
    obs = MC.observedPaths(rng, model, Float64(spot), dsv, dt, 0, nPaths; method=method)
    return HestonMC([Float64(spot)], model.discountCurve, dsv, log.(reshape(obs, nPaths, length(dsv), 1)),
        zeros(nPaths, length(dsv), 1))
end

function PL.scenario(m::HestonMC, ds::AbstractVector{Float64}, Z::Array{Float64,3}, p::Int)
    ds == m.ds || error("the product's dates do not match the simulated grid")
    logS = [[m.logS[p, g, 1]] for g in eachindex(ds)]
    return logS, zeros(length(ds)), zeros(length(ds))
end

# Deterministic rates: the discount factor from time 0 to the payment date.
PL.dfTo(m::HestonMC, t::Real, W, IW, T::Real) = discountFactor(m.disc, T)

# Price of a product under Heston. The product's dates fix the simulated grid.
function hestonPrice(prod, model::Union{HestonModel,DoubleHestonModel}, spot::Real, nPaths::Integer; kwargs...)
    ds, _ = PL.compileProduct(prod)
    hm = hestonMC(model, spot, ds, nPaths; kwargs...)
    return PL.priceScalar(PL.Digital(), prod, hm, nPaths)
end

# Hand-coded autocall on the same paths, with the rules of PL.autocall, for comparison with the DSL.
function rawAutocall(hm::HestonMC, gidx, obs, coupon, barrier, nPaths)
    out = Vector{Float64}(undef, nPaths)
    T = obs[end]
    nk = length(obs) - 1
    for p in 1:nPaths
        S0 = exp(hm.logS[p, 1, 1])
        ko = 0.0
        pv = -1.0
        for k in 1:nk
            S = exp(hm.logS[p, gidx[k], 1])
            live = 1 - ko
            called = live * (S - barrier * S0 >= 0 ? 1.0 : 0.0)
            pv += coupon * called * discountFactor(hm.disc, obs[k])
            ko += called
        end
        out[p] = pv + (1 - ko) * discountFactor(hm.disc, T)
    end
    return out
end
