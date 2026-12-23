# Two variants of the QE scheme of Andersen (2008) without the switch at ψ = ψc. Both keep the log-asset update of QE,
#   ln S(T₂) = ln S(T₁) + drift + K₀* + K₁ v + K₂ w + √(K₃ v + K₄ w) Z,  the trapezoidal rule for ∫V,
# with the martingale correction K₀* = -ln E[e^{A w} | v] - B v + C of QE, and change the sampling of w = V(T₂) given v only.
#
# QTG: w = a max(Xᵥ + b, 0)², the square of a truncated Gaussian, for all ψ = Var[w|v]/E[w|v]². With φ, Φ the normal density
# and distribution,
#   g₁(b) = E[max(X + b, 0)²] = (1 + b²)Φ(b) + bφ(b),   g₂(b) = E[max(X + b, 0)⁴] = (b⁴ + 6b² + 3)Φ(b) + (b³ + 5b)φ(b),
#   ψ(b) = g₂/g₁² - 1 decreasing from ∞ (b → -∞) to 0 (b → ∞),   a = m / g₁(b).
# For large b, the truncation is negligible and the law is the quadratic branch of QE, a(b + X)²; for negative b, it has a mass
# Φ(-b) at zero and a squared Gaussian tail, the role of the exponential branch of QE. b(ψ), 1/g₁ and Φ(-b) come from one table
# in log(1 + ψ/ψ₀), built once, and from the closed form of QE below ψ₀ = 0.05 (b > 8.9, where Φ(-b) < 10⁻¹⁸). On each step,
# b, 1/g₁ and the martingale term are tabulated in log(1 + v/v*) on 1024 points: a path needs one fast logarithm, three linear
# interpolations and a square. The moments
# of w are those of QE, and the martingale correction is in closed form, with k = A a < 1/2,
#   E[e^{A w}] = Φ(-b) + e^{k b²/(1 - 2k)} Φ(b/√(1 - 2k)) / √(1 - 2k),
# capped at k = 0.45: for ρ > 0 on long steps, A a can exceed 1/2 (as in the quadratic branch of QE), where the moment is infinite.
# The map is continuous in Xᵥ and in the parameters. Two normal variables per step.
#
# QEX: w from its exact law, the table of χ²_δ(λ)/(δ + λ) shared with CJC and QEG (hestoncjc.jl), and ln E[e^{A w} | v] =
# A m(v) + ln E[e^{A(w - m(v))} | v], the second term by quadrature on a grid of log(1 + v/v*), interpolated linearly. (The
# linear interpolation of ln E[e^{A w} | v] itself, nearly linear in v, is wrong by a few percent of the forward on short steps.)
# Two normal variables per step.

export QTG, QEX

"""
    QTG(; withMartingale=true)

QE scheme with the variance sampled from the square of a truncated Gaussian matched to its two first moments for all ψ: no
switch, continuous in the random numbers and in the parameters, closed-form martingale correction. See hestonqtg.jl.
"""
struct QTG <: PathGenerator
    withMartingale::Bool
    withBB::Bool
end
QTG(; withMartingale::Bool=true, withBB::Bool=false) = withBB ? throw(ArgumentError("QTG: no Brownian bridge")) : QTG(withMartingale, false)

"""
    QEX(; withMartingale=true)

QE scheme with the variance sampled from its exact noncentral χ² law (a table in a normal variable, shared with `CJC` and `QEG`):
no switch, continuous in the random numbers and in the parameters. See hestonqtg.jl.
"""
struct QEX <: PathGenerator
    withMartingale::Bool
    withBB::Bool
end
QEX(; withMartingale::Bool=true, withBB::Bool=false) = withBB ? throw(ArgumentError("QEX: no Brownian bridge")) : QEX(withMartingale, false)

const _QTGorQEX = Union{QTG,QEX}
variatesPerStep(::Union{HestonModel,PiecewiseHestonModel}, ::_QTGorQEX) = 2
bbcachetype(::_QTGorQEX) = Vector{Float64}

## the table of b(ψ), 1/g₁(b(ψ)), Φ(-b(ψ))

const _QTG_PSI0 = 0.05
const _QTG_PSIMAX = 1e5
struct _QTGTable
    dζ::Float64
    b::Vector{Float64}
    c::Vector{Float64}
    Φm::Vector{Float64}
end
_qtgG1(b) = (1 + b^2) * normcdf(b) + b * exp(-b^2 / 2) / sqrt(2π)
_qtgG2(b) = (b^4 + 6b^2 + 3) * normcdf(b) + (b^3 + 5b) * exp(-b^2 / 2) / sqrt(2π)
_qtgPsi(b) = _qtgG2(b) / _qtgG1(b)^2 - 1
function _buildQTGTable(; n=512)          # with the Newton step of _qtgB, 512 points give the prices of 16384 to 1e-9, in 5 ms
    ζmax = log1p(_QTG_PSIMAX / _QTG_PSI0)
    ζ0 = log(2.0)                                  # ψ = ψ₀
    dζ = (ζmax - ζ0) / (n - 1)
    b, c, Φm = zeros(n), zeros(n), zeros(n)
    lo = -60.0
    for i in n:-1:1                                # from the largest ψ (smallest b)
        ψ = _QTG_PSI0 * expm1(ζ0 + (i - 1) * dζ)
        l, h = lo, 12.0
        for _ in 1:200                             # bisection: ψ(b) is decreasing
            mid = (l + h) / 2
            _qtgPsi(mid) > ψ ? (l = mid) : (h = mid)
        end
        b[i] = (l + h) / 2
        lo = l
        c[i] = 1 / _qtgG1(b[i])
        Φm[i] = normcdf(-b[i])
    end
    return _QTGTable(dζ, b, c, Φm)
end
const _QTG_TABLE = Ref{Any}(nothing)
_qtgTable()::_QTGTable = (t = _QTG_TABLE[]; t === nothing ? (_QTG_TABLE[] = _buildQTGTable()) : t)

# b(ψ) from the table, then one Newton step on ψ(b) = ψ: exact to rounding, so that b, 1/g₁(b), Φ(-b) and the martingale
# term are one smooth function of ψ. (The three interpolated separately are inconsistent by 10⁻⁶, and the martingale term,
# a difference of nearly equal logarithms, then wiggles in the parameters: finite differences in θ off by 25%.) The
# derivative ψ'(b) by a central difference. Only for the set-up: the paths read the per-step tables.
@inline function _qtgB(t::_QTGTable, ψ::Float64)
    n = length(t.b)
    r = (log1p(ψ / _QTG_PSI0) - log(2.0)) / t.dζ
    b = if r >= n - 1
        @inbounds t.b[n]
    else
        i = unsafe_trunc(Int, r) + 1
        s = r - (i - 1)
        @inbounds (1 - s) * t.b[i] + s * t.b[i+1]
    end
    hb = 1e-5 * max(1.0, abs(b))
    dψ = (_qtgPsi(b + hb) - _qtgPsi(b - hb)) / (2hb)
    bn = b - (_qtgPsi(b) - ψ) / dψ
    return (isfinite(bn) ? bn : b), dψ
end
# (b, 1/g₁, Φ(-b)) at ψ, the closed form of QE below ψ₀. With a dual ψ (ForwardDiff), db/dψ = 1/ψ'(b) (implicit function
# theorem), then 1/g₁(b) and Φ(-b) in dual arithmetic: the derivatives of the exact map.
@inline function _qtgParams(t::_QTGTable, ψ::Real)
    ψv = Float64(_pv(ψ))
    if ψv <= _QTG_PSI0
        ψi = 1 / ψ
        b2 = 2ψi - 1 + sqrt(2ψi * (2ψi - 1))
        return sqrt(b2), 1 / (1 + b2), zero(ψ)
    end
    bv, dψ = _qtgB(t, ψv)
    b = ψ isa ForwardDiff.Dual ? bv + (ψ - ψv) / dψ : bv
    return b, 1 / _qtgG1(b), normcdf(-b)
end

## steps

# The fields of the steps are in the number type T of the model: with ForwardDiff, the tables at the grid points carry the
# derivatives in the parameters (the grid is fixed in ζ = log(1 + v/vScale), its points move with vScale). With a
# PiecewiseHestonModel, a step has the parameters of its period and runs on u = l² v, the Heston variance of (κ, l²θ, lσ).
struct QTGStep{T}
    e::T
    a2::T                      # Var[w | v] = a2 v + b2
    b2::T
    A::T
    B::T
    C::T
    h::Float64
    t::_QTGTable
    vScale::T                  # per-step tables of b, 1/g₁ and ln E[e^{A(w - m)} | v] at log(1 + v/vScale) = (j - 1) dζ
    dζ::Float64
    b::Vector{T}
    c::Vector{T}
    l::Vector{T}
    θ::T                       # of u: l² θ
    l2::T
    c1y::T                     # κρ/σ - 1/2
    c2::T                      # ρ/σ
    c3::T                      # κθh
    ρBar::T
end
# b, 1/g₁ and ln E[e^{A(w - m)} | v], from ψ(v)
function _qtgExact(p::QTGStep, θ, v)
    m = θ + (v - θ) * p.e
    ψ = (p.a2 * v + p.b2) / (m * m)
    b, c, Φm = _qtgParams(p.t, ψ)
    k = min(p.A * m * c, 0.45)                     # E[e^{A w}] is infinite for A a ≥ 1/2 (ρ > 0 on long steps): capped, continuous
    q = 1 - 2k
    return b, c, log(Φm + exp(k * b^2 / q) * normcdf(b / sqrt(q)) / sqrt(q)) - p.A * m
end
@inline function _qtgLookup(p::QTGStep, θ, v)
    n = length(p.b)
    r = _fastLog1p(v / p.vScale) / p.dζ
    r >= n - 1 && return _qtgExact(p, θ, v)
    i = unsafe_trunc(Int, _pv(r)) + 1
    s = r - (i - 1)
    @inbounds return (1 - s) * p.b[i] + s * p.b[i+1], (1 - s) * p.c[i] + s * p.c[i+1], (1 - s) * p.l[i] + s * p.l[i+1]
end
struct QEXStep{T}
    e::T
    δ::T
    vScale::T
    W::_ChisqAD
    A::T
    B::T
    C::T
    h::Float64
    dζM::Float64
    logM::Vector{T}            # ln E[e^{A (w - m(v))} | v] at log(1 + v/vScale) = (j - 1) dζM: ln E[e^{A w} | v] = A m(v) + logM
    θ::T
    l2::T
    c1y::T
    c2::T
    c3::T
    ρBar::T
end

function _qeCoefficients(κ, θ, σ, ρ, h)
    A = h / 2 * (κ * ρ / σ - 1 / 2) + ρ / σ + h / 4 * (1 - ρ^2)
    B = h / 2 * (κ * ρ / σ - 1 / 2) - ρ / σ + h / 4 * (1 - ρ^2)
    C = ρ / σ * κ * θ * h
    return A, B, C
end
_qeCoefficients(model::HestonModel, h) = _qeCoefficients(model.κ, model.θ, model.σ, model.ρ, h)

# the step of length h with the parameters (κ, θ₀, σ₀, ρ) and the leverage l, on u = l² v; uMax bounds u for the grids
function _qtgStep(::Type{T}, κ, θ0, σ0, ρ, l, h, uMax, n) where {T}
    θ, σ = l^2 * θ0, l * σ0
    e = exp(-κ * h)
    vScale = σ^2 * (1 - e) / (4κ * e)
    dζ = log1p(uMax / _pv(vScale)) / (n - 1)
    p = QTGStep{T}(e, σ^2 * e * (1 - e) / κ, θ * σ^2 * (1 - e)^2 / (2κ), _qeCoefficients(κ, θ, σ, ρ, h)..., _pv(h), _qtgTable(), vScale, dζ,
        zeros(T, n), zeros(T, n), zeros(T, n), θ, l^2, κ * ρ / σ - 1 / 2, ρ / σ, κ * θ * h, sqrt(1 - ρ^2))
    for j in 1:n
        p.b[j], p.c[j], p.l[j] = _qtgExact(p, θ, vScale * expm1((j - 1) * dζ))
    end
    return p
end
function _qexStep(::Type{T}, κ, θ0, σ0, ρ, l, h, uMax, martingale::Bool, nM, xg, wg) where {T}
    θ, σ = l^2 * θ0, l * σ0
    δ = 4κ * θ / σ^2
    e = exp(-κ * h)
    vScale = σ^2 * (1 - e) / (4κ * e)
    A, B, C = _qeCoefficients(κ, θ, σ, ρ, h)
    dζM = log1p(uMax / _pv(vScale)) / (nM - 1)
    p = QEXStep{T}(e, δ, vScale, _chisqAD(δ), A, B, C, _pv(h), dζM, zeros(T, nM), θ, l^2, κ * ρ / σ - 1 / 2, ρ / σ, κ * θ * h, sqrt(1 - ρ^2))
    if martingale
        for j in 1:nM
            v = vScale * expm1((j - 1) * dζM)
            m = θ + (v - θ) * e
            M = sum(wg[i] * exp(A * (_qexNextVariance(p, θ, v, log1p(v / vScale), xg[i]) - m)) for i in eachindex(xg))
            isfinite(_pv(M)) || throw(DomainError(M, "QEX: infinite martingale factor"))
            p.logM[j] = log(M)
        end
    end
    return p
end

# the parameters of step i, (κ, θ, σ, l, ρ), and a bound of u = l² V for the grids (beyond, QTG evaluates exactly)
_qtgParamsOfStep(model::HestonModel{T}, common) where {T} = i -> (model.κ, model.θ, model.σ, one(T), model.ρ)
function _qtgParamsOfStep(model::PiecewiseHestonModel{T}, common) where {T}
    t = common.genTimes
    return function (i)
        mid = (t[i] + t[i+1]) / 2
        k = clamp(searchsortedlast(model.startTime, mid), 1, length(model.κ))
        return model.κ[k], model.θ[k], model.σ[k], T(model.leverage(mid)), model.ρ[k]
    end
end
function _qtgBound(v0, params, nSteps)
    return maximum(1:nSteps) do i
        κ, θ, σ, l = map(_pv, params(i))
        l^2 * (20 * max(_pv(v0), θ) + 10σ^2 / κ)
    end
end
function precompute_scheme(::QTG, model::Union{HestonModel{T},PiecewiseHestonModel{T}}, common::CommonSimData; n=1024) where {T}
    params = _qtgParamsOfStep(model, common)
    uMax = _qtgBound(model.v0, params, common.nSteps)
    cache = Dict{Any,QTGStep{T}}()
    return map(1:common.nSteps) do i
        κ, θ, σ, l, ρ = params(i)
        h = common.h[i]
        get!(() -> _qtgStep(T, κ, θ, σ, ρ, l, h, uMax, n), cache, (round(_pv(h), sigdigits=12), map(_pv, (κ, θ, σ, l, ρ))...))
    end
end
function precompute_scheme(method::QEX, model::Union{HestonModel{T},PiecewiseHestonModel{T}}, common::CommonSimData; nM=32) where {T}
    params = _qtgParamsOfStep(model, common)
    uMax = _qtgBound(model.v0, params, common.nSteps)
    xg, wg = _NORMAL_CELL_NODES          # the expectation over X_V on the cells of the table of the variance
    cache = Dict{Any,QEXStep{T}}()
    return map(1:common.nSteps) do i
        κ, θ, σ, l, ρ = params(i)
        h = common.h[i]
        get!(() -> _qexStep(T, κ, θ, σ, ρ, l, h, uMax, method.withMartingale, nM, xg, wg), cache,
            (round(_pv(h), sigdigits=12), map(_pv, (κ, θ, σ, l, ρ))...))
    end
end

@inline _qexNextVariance(p::QEXStep, θ, v, ζ, X) = (θ + (v - θ) * p.e) * _chisqShape(p.W, p.δ, v / p.vScale, ζ, X)
@inline function _qexLogM(p::QEXStep, ζ)
    n = length(p.logM)
    r = ζ / p.dζM
    r >= n - 1 && return @inbounds p.logM[n]
    l = unsafe_trunc(Int, _pv(r)) + 1
    a = r - (l - 1)
    @inbounds return (1 - a) * p.logM[l] + a * p.logM[l+1]
end

## state, variates, step

struct QTGState{T,PV}
    logpathValues::Vector{T}
    v::Vector{T}
    obsPath::Matrix{T}
    payoffValues::PV
    zv::Vector{Float64}
    zx::Vector{Float64}
end
init_scheme_state(::_QTGorQEX, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} =
    QTGState(Vector{T}(undef, nSim), Vector{T}(undef, nSim), Matrix{T}(undef, nSim, nObs), _allocate_payoff_values(payoff, nSim),
        Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim))
@inline function reset_state!(st::QTGState, model::Union{HestonModel,PiecewiseHestonModel}, lnf0)
    fill!(st.logpathValues, lnf0)
    fill!(st.v, model.v0)
    return nothing
end
function load_step_variates!(st::QTGState, ::_QTGorQEX, rng, start::Int, dim::Int, common::CommonSimData, withBB::Bool, bb, cache)
    d = 2 * (dim - 1)
    skipTo!(rng, d + 1, start, length(st.zv))
    nextn!(rng, d + 1, st.zv)
    skipTo!(rng, d + 2, start, length(st.zx))
    nextn!(rng, d + 2, st.zx)
    return nothing
end

function step!(st::QTGState{T}, method::QTG, model::Union{HestonModel,PiecewiseHestonModel}, common::CommonSimData,
    steps::Vector{<:QTGStep}, dim::Int) where {T}
    p = steps[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    θ = p.θ
    sqrth = sqrt(p.h)
    @inbounds for j in eachindex(st.v)
        u = p.l2 * st.v[j]
        m = θ + (u - θ) * p.e
        b, c, l = _qtgLookup(p, θ, u)
        w = m * c * max(st.zv[j] + b, zero(T))^2
        mcorr = method.withMartingale ? p.C - p.A * m - l - p.B * u : zero(T)
        vi = (u + w) / 2
        st.logpathValues[j] += lndrift + p.c2 * (w - u - p.c3) + p.c1y * vi * p.h + p.ρBar * _sqrtAD(vi) * sqrth * st.zx[j] + mcorr
        st.v[j] = w / p.l2
    end
    return nothing
end

function step!(st::QTGState{T}, method::QEX, model::Union{HestonModel,PiecewiseHestonModel}, common::CommonSimData,
    steps::Vector{<:QEXStep}, dim::Int) where {T}
    p = steps[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    θ = p.θ
    sqrth = sqrt(p.h)
    @inbounds for j in eachindex(st.v)
        u = p.l2 * max(st.v[j], zero(T))
        ζ = _fastLog1p(u / p.vScale)
        w = _qexNextVariance(p, θ, u, ζ, st.zv[j])
        mcorr = method.withMartingale ? p.C - p.A * (θ + (u - θ) * p.e) - _qexLogM(p, ζ) - p.B * u : zero(T)
        vi = (u + w) / 2
        st.logpathValues[j] += lndrift + p.c2 * (w - u - p.c3) + p.c1y * vi * p.h + p.ρBar * _sqrtAD(vi) * sqrth * st.zx[j] + mcorr
        st.v[j] = w / p.l2
    end
    return nothing
end
