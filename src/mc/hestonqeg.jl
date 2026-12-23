# QEG: a moment-matched gamma scheme for the Heston model and the piecewise constant (time-dependent) Heston model.
#
# The step from T₁ to T₂ (τ = T₂ - T₁, v = V(T₁), w = V(T₂), y = ∫V) keeps the exact conditional Gaussian log-asset of
# Broadie and Kaya, ln S(T₂) = ln S(T₁) + drift - ln M(v) + (κρ/σ - 1/2) y + ρ/σ (w - v - κθτ) + √((1-ρ²) y) Xₛ, and samples
#   w = m(v) W(Xᵥ; δ, λ),      m(v) = θ + (v - θ)e^{-κτ} = c(δ + λ),  λ = v/v*,  the exact law: W is the quantile of
#                              χ²_δ(λ)/(δ + λ) in a normal variable. It depends on δ = 4κθ/σ² and λ only, not on the step: the
#                              table of δ shared with CJC (columns uniform in log(1 + λ), the normal limit beyond λMax), sliced
#                              in log δ from nodes built once and saved in the depot: about 2 ms for a new δ (hestoncjc.jl).
#   y = μ_y G(Xᵧ; μ_y²/σ_y²),  a gamma law with the exact mean and variance of y | v, w (Glasserman and Kim):
#       μ_y  = s μ₁ + δμ₂ + 4μ₂ E[η],                           s = v + w,  z = 2κ√(vw)/(σ² sinh(κτ/2)),  η ~ Bessel(ν, z),
#       σ_y² = s σ₁² + (δ/2) S₂ + 2 S₂ E[η] + (4μ₂)² Var[η],    S₂ = Σₙ 1/γₙ²,  γₙ = (κ²τ² + 4π²n²)/(2σ²τ²),
#       E[η(η-1)] = (z/2)² I_{ν+2}/I_ν = z²/4 - (ν+1)E[η]  so that  Var[η] = z²/4 - νE[η] - E[η]².
# G(X; k) is the quantile of the unit-mean gamma law of shape k in a standard normal X: one table for all the models, built
# once (monotone cubic in X, exponential tail of rate k, linear in log k between the columns, the normal limit beyond kMax).
# A moment-matched gamma law is not enough for w: for small δ and v ~ v*, the law of w has a near-atom at zero of probability
# e^{-λ/2}, which a gamma law of the same two moments misses, and the scheme is then biased on short steps. For y, the gamma
# law is accurate on steps up to about a year. On longer steps, the rare jumps of the Bessel part of y need its exact shape
# (CJC, hestoncjc.jl). The maps are continuous in the normal variables and in the parameters: there is no switch as in QE.
# The martingale correction ln M(v) = ln E[exp((κρ/σ - ρ²/2) y + ρ/σ (w - v - κθτ)) | v] is computed by quadrature on a grid
# of v. Three standard normal variables per step.
# Time-dependent Heston (PiecewiseHestonModel): the grid contains the change times of the parameters, so that they are
# constant on each step, and the step uses the formulas above with the parameters of the step. With a leverage l on the step,
# the scheme runs on u = l²v, a Heston variance of long-term variance l²θ and volatility of variance lσ.

import Distributions
export QEG

"""
    QEG(; martingale=true)

Scheme for `HestonModel` and `PiecewiseHestonModel`: the variance from its exact noncentral χ² law (a table per δ = 4κθ/σ²),
the integrated variance given the two ends of the variance from a gamma law with its exact conditional mean and variance,
the log-asset by the exact conditional Gaussian step, with a martingale correction. Three normal variables per step,
continuous in the parameters, see hestonqeg.jl. Accurate with steps up to one year on the cases of Andersen, three months
when δ is small and κ large; for longer steps, use `CJC`.

`yLaw` selects the law of the integrated variance given the two ends of the variance, for comparisons: `:gamma` (the scheme),
`:lognormal` (the exact two moments), `:mean` (deterministic, the exact conditional mean), `:meanvar` (the mean, and the variance
in the Gaussian term of the log-asset).
"""
struct QEG <: PathGenerator
    martingale::Bool
    withBB::Bool
    yLaw::Symbol               # :gamma, :mean (y = E[y | v, w]), :meanvar (the mean, and Var[y | v, w] in the Gaussian term)
end
function QEG(; martingale::Bool=true, withBB::Bool=false, yLaw::Symbol=:gamma)
    withBB && throw(ArgumentError("QEG: no Brownian bridge"))
    yLaw in (:gamma, :lognormal, :mean, :meanvar) || throw(ArgumentError("QEG: yLaw $yLaw"))
    return QEG(martingale, false, yLaw)
end
variatesPerStep(::HestonModel, ::QEG) = 3
variatesPerStep(::PiecewiseHestonModel, ::QEG) = 3
bbcachetype(::QEG) = Vector{Float64}

## the universal table of the unit-mean gamma quantile G(X; k)

const _GAMMA_KMIN = 1e-3
const _GAMMA_KMAX = 1e4
const _GAMMA_TABLE = Ref{Any}(nothing)
const _GAMMA_LOCK = ReentrantLock()
function _buildGammaTable(; nC=141, nX=121, xMax=4.5)
    scale = 1e-6 * _GAMMA_KMIN                     # ζ = log(1 + k/scale) ≈ log k + constant
    ζ = range(log1p(_GAMMA_KMIN / scale), log1p(_GAMMA_KMAX / scale), length=nC)
    ks = scale .* expm1.(ζ)
    q(l, ps) = [Distributions.quantile(Distributions.Gamma(ks[l], 1 / ks[l]), p) for p in ps]
    return _ShapeTable(q, ones(nC), collect(ks), scale, ζ, xMax, nX)
end
function _gammaTable()::_ShapeTable
    t = _GAMMA_TABLE[]
    t === nothing || return t
    lock(_GAMMA_LOCK) do
        _GAMMA_TABLE[] === nothing && (_GAMMA_TABLE[] = _buildGammaTable())
    end
    return _GAMMA_TABLE[]
end
# G(X; k): beyond kMax, the last column with its deviation scaled to the standard deviation 1/√k (the normal limit)
@inline function _gammaShape(t::_ShapeTable, k, X)
    if k > _GAMMA_KMAX
        g = _shapeAt(t, Inf, X)
        return max(1 + (g - 1) * sqrt(_GAMMA_KMAX / k), 0.0)
    end
    return _shapeAt(t, _fastLog1p(max(k, zero(k)) / t.scale), X)
end

## moments of the Bessel variable η ~ Bessel(ν, z): q(z) = E[η] - z/2 + ν/2 is smooth and bounded, tabulated in log(1 + z)

struct _BesselEta
    ν::Float64
    h::Float64
    q::Vector{Float64}
end
function _BesselEta(ν, zMax; n=1024)
    h = log1p(zMax) / (n - 1)
    q = map(1:n) do i
        z = expm1((i - 1) * h)
        Eη = z > 0 ? z / 2 * besselix(ν + 1, z) / besselix(ν, z) : 0.0
        Eη - z / 2 + ν / 2
    end
    return _BesselEta(ν, h, q)
end
@inline function _etaQ(b::_BesselEta, z)
    n = length(b.q)
    r = _fastLog1p(z) / b.h
    if r >= n - 1
        return -0.25 + (4b.ν^2 - 1) / (16z)
    end
    i = unsafe_trunc(Int, _pv(r)) + 1
    a = r - (i - 1)
    @inbounds return (1 - a) * b.q[i] + a * b.q[i+1]
end
# the tables at ν and at ν ± hν: with a dual ν (ForwardDiff), the derivative of q in ν by central difference
struct _BesselEtaAD
    b::_BesselEta
    bm::_BesselEta
    bp::_BesselEta
    hν::Float64
end
function _BesselEtaAD(ν::Real, zMax)
    νv = Float64(_pv(ν))
    b = _BesselEta(νv, zMax)
    ν isa ForwardDiff.Dual || return _BesselEtaAD(b, b, b, 0.0)
    hν = 1e-4 * max(1.0, abs(νv))
    return _BesselEtaAD(b, _BesselEta(νv - hν, zMax), _BesselEta(νv + hν, zMax), hν)
end
@inline _etaQ(t::_BesselEtaAD, ν::Real, z) = _etaQ(t.b, z)
@inline function _etaQ(t::_BesselEtaAD, ν::ForwardDiff.Dual, z)
    νv, zv = _pv(ν), _pv(z)
    return _etaQ(t.b, z) + (_etaQ(t.bp, zv) - _etaQ(t.bm, zv)) / (2t.hν) * (ν - νv)
end
# E[η] and Var[η] = -z q - ν r - r², r = E[η] - z/2, without the cancellation of z²/4 - E[η]²
@inline function _etaMoments(t::_BesselEtaAD, ν, z)
    q = _etaQ(t, ν, z)
    ρ = q - ν / 2
    return z / 2 + ρ, max(-z * q - ν * ρ - ρ^2, zero(q))
end

## a step

# in the number type T of the parameters (ForwardDiff): the derivatives in δ and ν of the tables by central differences
struct QEGStep{T}
    τ::Float64
    l2::T                      # the square of the leverage: the scheme runs on u = l² v
    e::T
    θ::T                       # of u: l² θ
    δ::T
    ν::T
    μ1::T
    σ1sq::T
    c0::T                      # δ μ₂
    c1::T                      # 4 μ₂
    vX2::T                     # (δ/2) S₂
    vZ::T                      # 2 S₂
    cz::T
    eta::_BesselEtaAD
    c1y::T                     # κρ/σ - 1/2
    c2::T                      # ρ/σ
    c3::T                      # κθτ
    ρBar::T
    vScale::T
    dζM::Float64
    logM::Vector{T}
    G::_ShapeTable             # the unit-mean gamma law
    W::_ChisqAD                # the shape of χ²_δ(λ)
end

@inline function _qegNextVariance(p::QEGStep, u, ζ, X)              # ζ = log(1 + u/v*)
    m = p.θ + (u - p.θ) * p.e
    return m * _chisqShape(p.W, p.δ, u / p.vScale, ζ, X)
end
@inline _qegNextVariance(p::QEGStep, u, X) = _qegNextVariance(p, u, _fastLog1p(max(u, zero(u)) / p.vScale), X)
@inline function _qegYMoments(p::QEGStep, u, w)
    s = u + w
    z = p.cz * _sqrtAD(u * w)
    Eη, Vη = _etaMoments(p.eta, p.ν, z)
    return s * p.μ1 + p.c0 + p.c1 * Eη, s * p.σ1sq + p.vX2 + p.vZ * Eη + p.c1^2 * Vη
end
@inline function _qegIntegratedVariance(p::QEGStep, u, w, X)
    μ, v = _qegYMoments(p, u, w)
    return μ * _gammaShape(p.G, μ^2 / v, X)
end
@inline function _qegLognormalY(p::QEGStep, u, w, X)
    μ, v = _qegYMoments(p, u, w)
    s2 = log1p(v / μ^2)
    return μ * exp(sqrt(s2) * X - s2 / 2)
end
@inline function _qegLogM(p::QEGStep, ζ)
    n = length(p.logM)
    r = ζ / p.dζM
    r >= n - 1 && return p.logM[n]
    l = unsafe_trunc(Int, _pv(r)) + 1
    a = r - (l - 1)
    @inbounds return (1 - a) * p.logM[l] + a * p.logM[l+1]
end
# ln E[exp(ρ/σ (w - u - κθτ) + a y) | u]: over X_V on the cells of the table of the variance, and over y in closed form for the gamma
# laws, E[exp(a μ G(k))] = (1 - aμ/k)^(-k), with k floored at the first column of the table as in the sampler
@inline _gammaMGF(c, k) = (k = max(k, _GAMMA_KMIN); exp(-k * log1p(-c / k)))
function _qegLogMartingaleFactor(p::QEGStep, κ, σ, ρ, u, yLaw::Symbol; ny=32)
    xv, wv = _NORMAL_CELL_NODES
    xy, wy = gausshermite(ny)
    a = κ * ρ / σ - ρ^2 / 2
    M = zero(p.e)
    for (x, α) in zip(xv, wv)
        w = _qegNextVariance(p, u, x)
        μ, v = _qegYMoments(p, u, w)
        E = yLaw == :gamma ? _gammaMGF(a * μ, μ^2 / v) :
            yLaw == :lognormal ? sum(β * exp(a * _qegLognormalY(p, u, w, sqrt(2) * b)) for (b, β) in zip(xy, wy)) / sqrt(π) :
            yLaw == :mean ? exp(a * μ) : exp(a * μ + p.c1y^2 * v / 2)
        M += α * exp(ρ / σ * (w - u - p.c3)) * E
    end
    return log(M)
end

"the step of length τ with constant parameters, on u = l²v; uMax bounds the grid of the martingale correction"
function _QEGStep(κ, θ0, σ0, ρ, l, τ, uMax, martingale::Bool, yLaw::Symbol=:gamma; nM=32)
    θ, σ = l^2 * θ0, l * σ0
    e = exp(-κ * τ)
    x = κ * τ / 2
    δ = 4κ * θ / σ^2
    ν = δ / 2 - 1
    μ1 = coth(x) / κ - τ / (2 * sinh(x)^2)
    μ2 = σ^2 / (4κ^2) * (κ * τ * coth(x) - 2)
    σ1sq = σ^2 / κ^3 * coth(x) + σ^2 * τ / (2κ^2) * csch(x)^2 - σ^2 * τ^2 / (2κ) * coth(x) * csch(x)^2
    # S₂ = Σ 1/γₙ², with the tail Σ_{n>N} (σ²τ²/(2π²n²))² ≈ (σ²τ²/(2π²))² / (3N³)
    N = 4000
    T = typeof(e)
    S2 = sum(1 / ((κ^2 * τ^2 + 4π^2 * n^2) / (2σ^2 * τ^2))^2 for n in 1:N) + (σ^2 * τ^2 / (2π^2))^2 / (3N^3)
    cz = 2κ / (σ^2 * sinh(x))
    vScale = σ^2 * (1 - e) / (4κ * e)
    dζM = log1p(uMax / _pv(vScale)) / (nM - 1)
    G = _gammaTable()
    p = QEGStep{T}(τ, l^2, e, θ, δ, ν, μ1, σ1sq, δ * μ2, 4μ2, δ / 2 * S2, 2S2, cz,
        _BesselEtaAD(ν, 4_pv(cz) * uMax), κ * ρ / σ - 1 / 2, ρ / σ, κ * θ * τ, sqrt(1 - ρ^2), vScale, dζM, zeros(T, nM), G,
        _chisqAD(δ))
    if martingale
        for j in 1:nM
            lm = _qegLogMartingaleFactor(p, κ, σ, ρ, vScale * expm1((j - 1) * dζM), yLaw)
            isfinite(_pv(lm)) || throw(DomainError(lm, "QEG: infinite martingale factor (ρ > 0 on a long step)"))
            p.logM[j] = lm
        end
    end
    return p
end

# a bound of the variance on the dates: the mean plus 20 standard deviations, by the exact recursion of the two moments
function _qegVarianceBound(params, v0, genTimes)
    m, var, uMax = _pv(v0), 0.0, _pv(v0)
    for i in 1:length(genTimes)-1
        κ, θ, σ, l = map(_pv, params(i))
        τ = genTimes[i+1] - genTimes[i]
        e = exp(-κ * τ)
        var = var * e^2 + σ^2 * e * (1 - e) / κ * m + θ * σ^2 * (1 - e)^2 / (2κ)
        m = θ + (m - θ) * e
        uMax = max(uMax, l^2 * (m + 20 * sqrt(var)))
    end
    return uMax
end

function _qegSteps(method::QEG, common::CommonSimData, v0, params)
    t = common.genTimes
    uMax = _qegVarianceBound(params, v0, t)
    cache = Dict{Any,QEGStep}()
    return map(1:common.nSteps) do i
        κ, θ, σ, l, ρ = params(i)
        τ = t[i+1] - t[i]
        get!(cache, (round(τ, sigdigits=12), map(_pv, (κ, θ, σ, l, ρ))...)) do
            _QEGStep(κ, θ, σ, ρ, l, τ, uMax, method.martingale, method.yLaw)
        end
    end
end
function precompute_scheme(method::QEG, model::HestonModel{T}, common::CommonSimData{T}) where {T}
    κ, θ, σ, ρ = model.κ, model.θ, model.σ, model.ρ
    return _qegSteps(method, common, model.v0, i -> (κ, θ, σ, one(T), ρ))
end
function precompute_scheme(method::QEG, model::PiecewiseHestonModel{T}, common::CommonSimData) where {T}
    t = common.genTimes
    function params(i)
        mid = (t[i] + t[i+1]) / 2
        k = clamp(searchsortedlast(model.startTime, mid), 1, length(model.κ))
        return model.κ[k], model.θ[k], model.σ[k], T(model.leverage(mid)), model.ρ[k]
    end
    return _qegSteps(method, common, model.v0, params)
end

struct QEGState{T,PV}
    logpathValues::Vector{T}
    v::Vector{T}
    obsPath::Matrix{T}
    payoffValues::PV
    zv::Vector{Float64}
    zy::Vector{Float64}
    zx::Vector{Float64}
    μ::Vector{T}               # per path: the conditional mean of y and the shape of its gamma law (two passes per step)
    k::Vector{T}
end
init_scheme_state(::QEG, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} =
    QEGState(Vector{T}(undef, nSim), Vector{T}(undef, nSim), Matrix{T}(undef, nSim, nObs), _allocate_payoff_values(payoff, nSim),
        Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim),
        Vector{T}(undef, nSim), Vector{T}(undef, nSim))
@inline function reset_state!(st::QEGState, model::Union{HestonModel,PiecewiseHestonModel}, lnf0)
    fill!(st.logpathValues, lnf0)
    fill!(st.v, model.v0)
    return nothing
end
function load_step_variates!(st::QEGState, m::QEG, rng, start::Int, dim::Int, common::CommonSimData, withBB::Bool, bb, cache)
    d = 3 * (dim - 1)
    for (k, z) in enumerate((st.zv, st.zy, st.zx))
        skipTo!(rng, d + k, start, length(z))
        nextn!(rng, d + k, z)
    end
    return nothing
end
function step!(st::QEGState{T}, method::QEG, model::Union{HestonModel,PiecewiseHestonModel}, common::CommonSimData,
    steps::Vector{<:QEGStep}, dim::Int) where {T}
    _qegStep!(st, method, steps[dim], common.lnf[dim+1] - common.lnf[dim])     # function barrier: the type of the step is concrete
    return nothing
end
function _qegStep!(st::QEGState{T}, method::QEG, p::QEGStep, lndrift) where {T}
    if method.yLaw == :gamma
        # two passes: the dependent chain of a path (variance, Bessel moments, gamma shape) is split, and the iterations overlap
        @inbounds for n in eachindex(st.v)
            u = p.l2 * max(st.v[n], zero(T))
            ζ = _fastLog1p(u / p.vScale)
            w = _qegNextVariance(p, u, ζ, st.zv[n])
            μ, v = _qegYMoments(p, u, w)
            st.logpathValues[n] += lndrift - _qegLogM(p, ζ) + p.c2 * (w - u - p.c3)
            st.μ[n] = μ
            st.k[n] = μ^2 / v
            st.v[n] = w / p.l2
        end
        @inbounds for n in eachindex(st.v)
            μ = st.μ[n]
            y = μ * _gammaShape(p.G, st.k[n], st.zy[n])
            st.logpathValues[n] += p.c1y * y + p.ρBar * _sqrtAD(y) * st.zx[n]
        end
        return nothing
    end
    @inbounds for n in eachindex(st.v)
        u = p.l2 * max(st.v[n], zero(T))
        ζ = _fastLog1p(u / p.vScale)
        w = _qegNextVariance(p, u, ζ, st.zv[n])
        if method.yLaw == :lognormal
            y = _qegLognormalY(p, u, w, st.zy[n])
            st.logpathValues[n] += lndrift - _qegLogM(p, ζ) + p.c1y * y + p.c2 * (w - u - p.c3) + p.ρBar * _sqrtAD(y) * st.zx[n]
        else
            μ, v = _qegYMoments(p, u, w)
            sd = method.yLaw == :mean ? p.ρBar * _sqrtAD(μ) : _sqrtAD(p.ρBar^2 * μ + p.c1y^2 * v)
            st.logpathValues[n] += lndrift - _qegLogM(p, ζ) + p.c1y * μ + p.c2 * (w - u - p.c3) + sd * st.zx[n]
        end
        st.v[n] = w / p.l2
    end
    return nothing
end
