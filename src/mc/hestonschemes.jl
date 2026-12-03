# More schemes of the step! interface of heston.jl, so that the scheme generator of pathgen.jl covers them:
#   HestonModel                Alfonsi2
#   DoubleHestonModel          FullTruncation, DVSS2X
#   PiecewiseHestonModel       FullTruncation, DVSS2X (time-dependent Heston: HestonTSParams, HaganHestonPiecewiseParams)
#
# Random numbers, without the Brownian bridge (dimension d of a step dim):
#   Alfonsi2         d = 2dim-1 Gaussian of the asset, 2dim uniform of the variance
#   double Heston    FullTruncation: 4(dim-1)+1..4 Gaussians (assets 1, 2, variances 1, 2)
#                    DVSS2X: 4(dim-1)+1, +2 Gaussians of the assets, +3, +4 uniforms of the variances
#   time-dependent   as the HestonModel scheme of the same name
# With the bridge, the Gaussians come from the bridge (one bridge per factor) and the uniforms follow them.

import CharFuncPricing: HestonTSParams
import AQFED.TermStructure: ConstantRateCurve
export Alfonsi2, PiecewiseHestonModel, timeDependentHeston

# ============================================================
# Alfonsi2 (HestonModel)
# ============================================================

struct Alfonsi2State{T,PV}
    logpathValues::Vector{T}
    v::Vector{T}
    obsPath::Matrix{T}
    payoffValues::PV
    w::Vector{Float64}
    u2::Vector{Float64}
    lw::Vector{T}          # likelihood ratio weight of the two point branch
end
scoreWeight(st::Alfonsi2State) = st.lw
init_scheme_state(::Alfonsi2, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} = Alfonsi2State(
    Vector{T}(undef, nSim), Vector{T}(undef, nSim), Matrix{T}(undef, nSim, nObs), _allocate_payoff_values(payoff, nSim),
    Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim), Vector{T}(undef, nSim))
@inline function reset_state!(st::Alfonsi2State, model::HestonModel, lnf0)
    fill!(st.logpathValues, lnf0)
    fill!(st.v, model.v0)
    fill!(st.lw, one(eltype(st.lw)))
    return nothing
end
bbcachetype(::Alfonsi2) = Vector{Float64}

struct Alfonsi2Precalc{T}
    ekdt::Vector{T}
    K2::Vector{T}
end
function precompute_scheme(::Alfonsi2, model::HestonModel{T}, common::CommonSimData{T}) where {T}
    κ, θ, σ = model.κ, model.θ, model.σ
    ekdt = @. exp(-κ * common.h)
    K2 = zeros(T, common.nSteps)
    if σ^2 > 4 * κ * θ
        for i in 1:common.nSteps
            ψ = (1 - sqrt(ekdt[i])) / κ
            ekhalf = sqrt(1 / ekdt[i])
            term = sqrt(ekhalf * (σ^2 / 4 - θ * κ) * ψ) + σ * sqrt(3 * common.h[i]) / 2
            K2[i] = ekhalf * ((σ^2 / 4 - θ * κ) * ψ + term * term)
        end
    end
    return Alfonsi2Precalc(ekdt, K2)
end

# a Gaussian (scaled to the step) and a uniform per step: the layout of DVSS2X
function load_step_variates!(st::Alfonsi2State, ::Alfonsi2, rng, start::Int, dim::Int, common::CommonSimData, withBB::Bool,
    bb, cache)
    _loadGaussianUniform!(st.w, st.u2, rng, start, dim, common, withBB, bb, cache)
end
function _loadGaussianUniform!(z, u, rng, start::Int, dim::Int, common::CommonSimData, withBB::Bool, bb, cache)
    if withBB
        transformByDim!(bb, rng, start, dim, z, cache)
        skipTo!(rng, dim + common.nSteps, start, length(u))
        next!(rng, dim + common.nSteps, u)
    else
        d = 2 * dim - 1
        skipTo!(rng, d, start, length(z))
        nextn!(rng, d, z)
        @. z *= common.sqrth[dim]
        skipTo!(rng, d + 1, start, length(u))
        next!(rng, d + 1, u)
    end
    return nothing
end

function step!(st::Alfonsi2State{T}, ::Alfonsi2, model::HestonModel{T}, common::CommonSimData{T}, pc::Alfonsi2Precalc{T},
    dim::Int) where {T}
    dt = common.h[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    κ, θ, σ, ρ, ρBar = model.κ, model.θ, model.σ, model.ρ, common.ρBar
    ekdt = pc.ekdt[dim]
    sekdt = sqrt(ekdt)
    K2 = pc.K2[dim]
    ψ = (1 - sekdt) / κ
    @inbounds for j in eachindex(st.v)
        vOld = st.v[j]
        uv = st.u2[j]
        vNew = if vOld >= K2
            # second order discretization of the square root process: a three point variable, of fixed probabilities
            sixu = 6 * uv
            y = sixu < 1 ? sqrt(3.0) : (sixu < 2 ? -sqrt(3.0) : 0.0)
            term = sqrt((κ * θ - σ^2 / 4) * ψ + sekdt * vOld) + σ * sqrt(dt) * y / 2
            sekdt * term * term + (κ * θ - σ^2 / 4) * ψ
        else
            # two point variable matching the first two moments
            m = θ + (vOld - θ) * ekdt
            s2 = vOld * σ^2 * ekdt / κ * (1 - ekdt) + (θ * σ^2) / (2 * κ) * (1 - ekdt)^2
            p = (1 - sqrt(1 - m * m / (s2 + m * m))) / 2
            st.lw[j] *= scoreFactor(uv <= p ? p : 1 - p)
            uv <= p ? m / (2 * p) : m / (2 * (1 - p))
        end
        vIntegral = (vNew + vOld) / 2
        st.logpathValues[j] += lndrift + ρ / σ * (vNew - vOld - κ * θ * dt) + (κ * ρ / σ - one(T) / 2) * vIntegral * dt +
                               ρBar * _sqrtpos(vIntegral) * st.w[j]
        st.v[j] = vNew
    end
    return nothing
end

# ============================================================
# Common data of the models without a single correlation
# ============================================================

function _common_sim_data(model::DoubleHestonModel{T}, spot::Float64, payoff, config::GridConfig, ρBar) where {T}
    genTimes = config.genTimes
    h = genTimes[2:end] .- genTimes[1:(end-1)]
    lnspot = log(spot)
    lnf = T[logForward(model, lnspot, t) for t in genTimes]
    return CommonSimData(config.specTimes, genTimes, h, sqrt.(h), lnf, _obs_indices(genTimes, config.specTimes),
        Float64(discountFactor(model, config.specTimes[end])), convert(T, ρBar), length(h), length(config.specTimes))
end

# ============================================================
# Double Heston
# ============================================================

function GridConfig(model::DoubleHestonModel, specTimes::Vector{Float64}, timestepSize::Float64, method::PathGenerator;
    mindt::Float64=timestepSize, tstop::Float64=0.0, maxdt::Float64=timestepSize)
    genTimes = tstop > 0 ? pathgenTimesRamp(specTimes, mindt, tstop, maxdt) : pathgenTimes(model, specTimes, timestepSize)
    return GridConfig(specTimes, mindt, tstop, maxdt, genTimes, method)
end
variatesPerStep(::DoubleHestonModel, ::Union{FullTruncation,DVSS2X}) = 4
_common_sim_data(model::DoubleHestonModel{T}, spot::Float64, payoff, config::GridConfig) where {T} =
    _common_sim_data(model, spot, payoff, config, one(T))

struct DoubleHestonFTState{T,PV}
    logpathValues::Vector{T}
    v1::Vector{T}
    v2::Vector{T}
    obsPath::Matrix{T}
    payoffValues::PV
    u::Matrix{Float64}
    sqrtmv1::Vector{T}
    sqrtmv2::Vector{T}
end
struct DoubleHestonDVSS2XState{T,PV}
    logpathValues::Vector{T}
    v1::Vector{T}
    v2::Vector{T}
    obsPath::Matrix{T}
    payoffValues::PV
    xsi1::Vector{Float64}
    xsi2::Vector{Float64}
    u3::Vector{Float64}
    u4::Vector{Float64}
    vTmp1::Vector{T}
    vTmp2::Vector{T}
    yr1::Vector{T}
    yr2::Vector{T}
    lw::Vector{T}
end
scoreWeight(st::DoubleHestonDVSS2XState) = st.lw
_auxValues(st::Union{DoubleHestonFTState,DoubleHestonDVSS2XState}) = (st.v1, st.v2)

# the state of a scheme depends on the model: init_scheme_state(model, method, ...) defaults to the method alone
init_scheme_state(model, method::PathGenerator, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} =
    init_scheme_state(method, T, payoff, nSim, nObs)
init_scheme_state(::DoubleHestonModel, ::FullTruncation, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} =
    DoubleHestonFTState(Vector{T}(undef, nSim), Vector{T}(undef, nSim), Vector{T}(undef, nSim),
        Matrix{T}(undef, nSim, nObs), _allocate_payoff_values(payoff, nSim), Matrix{Float64}(undef, nSim, 4),
        Vector{T}(undef, nSim), Vector{T}(undef, nSim))
init_scheme_state(::DoubleHestonModel, ::DVSS2X, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} =
    DoubleHestonDVSS2XState(Vector{T}(undef, nSim), Vector{T}(undef, nSim), Vector{T}(undef, nSim),
        Matrix{T}(undef, nSim, nObs), _allocate_payoff_values(payoff, nSim), (Vector{Float64}(undef, nSim) for _ in 1:4)...,
        (Vector{T}(undef, nSim) for _ in 1:5)...)
@inline function reset_state!(st::Union{DoubleHestonFTState,DoubleHestonDVSS2XState}, model::DoubleHestonModel, lnf0)
    fill!(st.logpathValues, lnf0)
    fill!(st.v1, model.params.heston1.v0)
    fill!(st.v2, model.params.heston2.v0)
    st isa DoubleHestonDVSS2XState && fill!(st.lw, one(eltype(st.lw)))
    return nothing
end

# the bridge of the scheme: one per Gaussian factor for DVSS2X (each with its cache)
_make_bb(model, method::PathGenerator, common::CommonSimData, withBB::Bool, cacheSize::Int) =
    _make_bb(method, common, withBB, cacheSize)
function _make_bb(::DoubleHestonModel, method::DVSS2X, common::CommonSimData, withBB::Bool, cacheSize::Int)
    withBB || return nothing, nothing
    cacheSize == 0 && (cacheSize = ceil(Int, log2(common.nSteps)) * 4)
    bb, c1 = _make_bb(method, common, withBB, cacheSize)
    return bb, (c1, _make_bbcache(method, cacheSize))
end

precompute_scheme(::FullTruncation, ::DoubleHestonModel, ::CommonSimData) = FTPrecalc()
struct DoubleHestonDVSS2XPrecalc{T}
    ek1dth::Vector{T}
    ek2dth::Vector{T}
end
precompute_scheme(::DVSS2X, model::DoubleHestonModel, common::CommonSimData) =
    DoubleHestonDVSS2XPrecalc(@.(exp(-model.params.heston1.κ * common.h / 2)), @.(exp(-model.params.heston2.κ * common.h / 2)))

function load_step_variates!(st::DoubleHestonFTState, ::FullTruncation, rng, start::Int, dim::Int, common::CommonSimData,
    withBB::Bool, bb, cache)
    u = st.u
    if withBB
        transformByDim!(bb, rng, start, dim, u, cache)
    else
        d = 4 * (dim - 1)
        for f in 1:4
            uf = view(u, :, f)
            skipTo!(rng, d + f, start, length(uf))
            nextn!(rng, d + f, uf)
            @. uf *= common.sqrth[dim]
        end
    end
    return nothing
end

function load_step_variates!(st::DoubleHestonDVSS2XState, ::DVSS2X, rng, start::Int, dim::Int, common::CommonSimData,
    withBB::Bool, bb, cache)
    n = common.nSteps
    if withBB
        transformByDim!(bb, rng, start, dim, st.xsi1, cache[1])
        transformByDim!(bb, DimOffsetSeq(rng, n), start, dim, st.xsi2, cache[2])
        skipTo!(rng, 2n + dim, start, length(st.u3))
        next!(rng, 2n + dim, st.u3)
        skipTo!(rng, 3n + dim, start, length(st.u4))
        next!(rng, 3n + dim, st.u4)
    else
        d = 4 * (dim - 1) + 1
        skipTo!(rng, d, start, length(st.xsi1))
        nextn!(rng, d, st.xsi1)
        skipTo!(rng, d + 1, start, length(st.xsi2))
        nextn!(rng, d + 1, st.xsi2)
        @. st.xsi1 *= common.sqrth[dim]
        @. st.xsi2 *= common.sqrth[dim]
        skipTo!(rng, d + 2, start, length(st.u3))
        next!(rng, d + 2, st.u3)
        skipTo!(rng, d + 3, start, length(st.u4))
        next!(rng, d + 3, st.u4)
    end
    return nothing
end

function step!(st::DoubleHestonFTState{T}, ::FullTruncation, model::DoubleHestonModel, common::CommonSimData{T}, ::FTPrecalc,
    dim::Int) where {T}
    h = common.h[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    p1, p2 = model.params.heston1, model.params.heston2
    ρ1Bar, ρ2Bar = sqrt(1 - p1.ρ^2), sqrt(1 - p2.ρ^2)
    @views begin
        u1, u2, u3, u4 = st.u[:, 1], st.u[:, 2], st.u[:, 3], st.u[:, 4]
        @. st.sqrtmv1 = _sqrtpos(st.v1)
        @. st.sqrtmv2 = _sqrtpos(st.v2)
        @. st.logpathValues += lndrift - (st.sqrtmv1^2 + st.sqrtmv2^2) * h / 2 + st.sqrtmv1 * (u1 * ρ1Bar + u3 * p1.ρ) +
                               st.sqrtmv2 * (u2 * ρ2Bar + u4 * p2.ρ)
        @. st.v1 += p1.κ * (p1.θ - st.sqrtmv1^2) * h + p1.σ * st.sqrtmv1 * u3
        @. st.v2 += p2.κ * (p2.θ - st.sqrtmv2^2) * h + p2.σ * st.sqrtmv2 * u4
    end
    return nothing
end


function step!(st::DoubleHestonDVSS2XState{T}, ::DVSS2X, model::DoubleHestonModel, common::CommonSimData{T},
    pc::DoubleHestonDVSS2XPrecalc, dim::Int) where {T}
    h = common.h[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    p1, p2 = model.params.heston1, model.params.heston2
    ρ1Bar, ρ2Bar = sqrt(1 - p1.ρ^2), sqrt(1 - p2.ρ^2)
    e1, e2 = pc.ek1dth[dim], pc.ek2dth[dim]
    c10, c11, c12 = p1.θ * h / 4, (e1 - 1) / (p1.κ * 2), p1.θ * (1 - e1)
    c20, c21, c22 = p2.θ * h / 4, (e2 - 1) / (p2.κ * 2), p2.θ * (1 - e2)
    @. st.vTmp1 = (st.v1 * e1 + c12) / p1.σ^2
    @. st.vTmp2 = (st.v2 * e2 + c22) / p2.σ^2
    @inbounds for j in eachindex(st.vTmp1)
        y1, q1 = dvss2p(st.vTmp1[j], st.u3[j], h)
        y2, q2 = dvss2p(st.vTmp2[j], st.u4[j], h)
        st.yr1[j], st.yr2[j] = y1, y2
        st.lw[j] *= scoreFactor(q1) * scoreFactor(q2)
    end
    @. st.logpathValues = lndrift + st.logpathValues - c10 - c20 + c11 * (st.v1 - p1.θ) + c21 * (st.v2 - p2.θ) +
                          p1.σ * (ρ1Bar * st.xsi1 * sqrt((st.vTmp1 + st.yr1) / 2) + p1.ρ * (st.yr1 - st.vTmp1)) +
                          p2.σ * (ρ2Bar * st.xsi2 * sqrt((st.vTmp2 + st.yr2) / 2) + p2.ρ * (st.yr2 - st.vTmp2)) -
                          c10 - c20 + c11 * (p1.σ^2 * st.yr1 - p1.θ) + c21 * (p2.σ^2 * st.yr2 - p2.θ)
    @. st.v1 = p1.σ^2 * st.yr1 * e1 + c12
    @. st.v2 = p2.σ^2 * st.yr2 * e2 + c22
    return nothing
end

# ============================================================
# Time-dependent Heston: piecewise constant parameters
# ============================================================

"""
    PiecewiseHestonModel(v0, κ, θ, ρ, σ, leverage, startTime, driftCurve, discountCurve)

Heston model with parameters constant on [startTime[i], startTime[i+1]) and a leverage l(t) on the asset:

    dS/S = l(t) sqrt(v) dW1,   dv = κ(t) (θ(t) - v) dt + σ(t) sqrt(v) dW2,   d<W1, W2> = ρ(t) dt.

`leverage` is a function of time (the default is 1). The forward is spot / discountFactor(driftCurve, t).
Built from `HestonTSParams` (no leverage) or `HaganHestonPiecewiseParams` (v0 = θ = 1, the leverage of the
parameters) by `timeDependentHeston(params; driftCurve, discountCurve, leverage)`.
"""
struct PiecewiseHestonModel{T,L,C1,C2}
    v0::T
    κ::Vector{T}
    θ::Vector{T}
    ρ::Vector{T}
    σ::Vector{T}
    leverage::L
    startTime::Vector{Float64}
    driftCurve::C1
    discountCurve::C2
end
# piecewise constant function on startTime, for any number type
struct StepFunction{T}
    startTime::Vector{Float64}
    values::Vector{T}
end
(f::StepFunction)(t) = f.values[clamp(searchsortedlast(f.startTime, t), 1, length(f.values))]
struct UnitLeverage end
(::UnitLeverage)(t) = 1

function timeDependentHeston(p::HestonTSParams; driftCurve=ConstantRateCurve(0.0), discountCurve=ConstantRateCurve(0.0),
    leverage=UnitLeverage())
    T = promote_type(typeof(p.v0), eltype(p.κ), eltype(p.θ), eltype(p.ρ), eltype(p.σ))
    return PiecewiseHestonModel(convert(T, p.v0), T.(p.κ), T.(p.θ), T.(p.ρ), T.(p.σ), leverage, Float64.(p.startTime),
        driftCurve, discountCurve)
end
function timeDependentHeston(p::HaganHestonPiecewiseParams{T}; driftCurve=ConstantRateCurve(0.0),
    discountCurve=ConstantRateCurve(0.0)) where {T}
    n = length(p.startTime)
    return PiecewiseHestonModel(one(T), fill(p.κ, n), ones(T, n), copy(p.ρ), copy(p.σ),
        StepFunction(Float64.(p.startTime), p.leverage), Float64.(p.startTime), driftCurve, discountCurve)
end
logForward(model::PiecewiseHestonModel, lnspot, t) = lnspot - log(discountFactor(model.driftCurve, t))
discountFactor(model::PiecewiseHestonModel, t) = discountFactor(model.discountCurve, t)

# the grid of the time-dependent schemes: the change times of the parameters before the last date are steps
function GridConfig(model::PiecewiseHestonModel, specTimes::Vector{Float64}, timestepSize::Float64, method::PathGenerator;
    mindt::Float64=timestepSize, tstop::Float64=0.0, maxdt::Float64=timestepSize)
    iLast = searchsortedfirst(model.startTime, specTimes[end])
    knots = sort(unique(vcat(specTimes, model.startTime[2:(iLast-1)])))
    genTimes = tstop > 0 ? pathgenTimesRamp(knots, mindt, tstop, maxdt) : pathgenTimes(model, knots, timestepSize)
    return GridConfig(specTimes, mindt, tstop, maxdt, genTimes, method)
end
variatesPerStep(::PiecewiseHestonModel, ::Union{FullTruncation,DVSS2X}) = 2
function _common_sim_data(model::PiecewiseHestonModel{T}, spot::Float64, payoff, config::GridConfig) where {T}
    genTimes = config.genTimes
    h = genTimes[2:end] .- genTimes[1:(end-1)]
    lnf = T[logForward(model, log(spot), t) for t in genTimes]
    return CommonSimData(config.specTimes, genTimes, h, sqrt.(h), lnf, _obs_indices(genTimes, config.specTimes),
        Float64(discountFactor(model, config.specTimes[end])), one(T), length(h), length(config.specTimes))
end
@inline function reset_state!(st::Union{FTState,DVSS2XState}, model::PiecewiseHestonModel, lnf0)
    fill!(st.logpathValues, lnf0)
    fill!(st.v, model.v0)
    st isa DVSS2XState && fill!(st.lw, one(eltype(st.lw)))
    return nothing
end

# parameters of each step, taken at its middle
struct PiecewiseHestonPrecalc{T}
    κ::Vector{T}
    θ::Vector{T}
    ρ::Vector{T}
    ρBar::Vector{T}
    σ::Vector{T}
    l::Vector{T}
    ekdth::Vector{T}
end
function precompute_scheme(::Union{FullTruncation,DVSS2X}, model::PiecewiseHestonModel{T}, common::CommonSimData) where {T}
    n = common.nSteps
    mid = [(common.genTimes[i] + common.genTimes[i+1]) / 2 for i in 1:n]
    k = [clamp(searchsortedlast(model.startTime, t), 1, length(model.κ)) for t in mid]
    κ, θ, ρ, σ = model.κ[k], model.θ[k], model.ρ[k], model.σ[k]
    l = T[model.leverage(t) for t in mid]
    return PiecewiseHestonPrecalc(κ, θ, ρ, @.(sqrt(1 - ρ^2)), σ, l, @.(exp(-κ * common.h / 2)))
end

function step!(st::FTState{T}, ::FullTruncation, model::PiecewiseHestonModel, common::CommonSimData{T},
    pc::PiecewiseHestonPrecalc{T}, dim::Int) where {T}
    h = common.h[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    κ, θ, ρ, ρBar, σ, l = pc.κ[dim], pc.θ[dim], pc.ρ[dim], pc.ρBar[dim], pc.σ[dim], pc.l[dim]
    @views begin
        u1 = st.u[:, 1]
        u2 = st.u[:, 2]
        @. st.sqrtmv = _sqrtpos(st.v)
        @. st.logpathValues += lndrift - (l * st.sqrtmv)^2 * h / 2 + l * st.sqrtmv * (u1 * ρBar + u2 * ρ)
        @. st.v += κ * (θ - st.sqrtmv^2) * h + σ * st.sqrtmv * u2
    end
    return nothing
end

# DVSS2X on w = l^2 v, a Heston variance with the long term variance l^2 θ and the volatility of variance l σ on the step
function step!(st::DVSS2XState{T}, ::DVSS2X, model::PiecewiseHestonModel, common::CommonSimData{T},
    pc::PiecewiseHestonPrecalc{T}, dim::Int) where {T}
    h = common.h[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    κ, ρ, ρBar, l = pc.κ[dim], pc.ρ[dim], pc.ρBar[dim], pc.l[dim]
    θ = l^2 * pc.θ[dim]
    σ = l * pc.σ[dim]
    σ2 = σ^2
    ekdth = pc.ekdth[dim]
    c0, c1, c2 = θ * h / 4, (ekdth - 1) / (κ * 2), θ * (1 - ekdth)
    @. st.vTmp = (l^2 * st.v * ekdth + c2) / σ2
    @inbounds for j in eachindex(st.vTmp)
        y, q = dvss2p(st.vTmp[j], st.u2[j], h)
        st.yr[j] = y
        st.lw[j] *= scoreFactor(q)
    end
    @. st.logpathValues = lndrift + st.logpathValues - c0 + c1 * (l^2 * st.v - θ) +
                          σ * (ρBar * st.xsi * sqrt((st.vTmp + st.yr) / 2) + ρ * (st.yr - st.vTmp)) - c0 + c1 * (σ2 * st.yr - θ)
    @. st.v = (σ2 * st.yr * ekdth + c2) / l^2
    return nothing
end
