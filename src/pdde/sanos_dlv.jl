# SANOS calibrated by Discrete Local Volatility (Andreasen-Huge implicit Fokker-Planck step
# convolved with a lognormal kernel), following:
#   F. Le Floc'h (2026), "Taming SANOS: Calibration by Discrete Local Volatility".
#
# Key features:
# - Arbitrage-free by construction (M-matrix implicit Fokker-Planck steps + non-decreasing kernel variance)
# - Single fixed graded grid common to all expiries (no regridding bias or price jumps, spacing <= sqrt(w_j))
# - Unconstrained Levenberg-Marquardt with exact analytic Thomas-factorized Jacobian (no LP, no AD overhead)
# - Andreasen-Huge time interpolation with delayed start on (0, T_1] (comb-free, bounded wing local volatility)
# - Cancellation-free out-of-the-money pricing and analytic Dupire local volatility

using LinearAlgebra
using SpecialFunctions: erfc
import AQFED.Black: blackScholesFormula, blackScholesVega, impliedVolatilityThiophene
import AQFED.TermStructure
import AQFED.TermStructure: VarianceSurface

export SANOSDLVSurface, calibrateSANOSDLV, sanosCommonGrid
export sanosPriceNormalized, sanosPutNormalized, sanosOTMPriceNormalized
export sanosDensityNormalized, sanosLocalVolatility, sanosStateAt

const _SANOS_INV_SQRT2 = 1.0 / sqrt(2.0)
const _SANOS_INV_SQRT2PI = 1.0 / sqrt(2.0 * pi)
const _SANOS_SIGMA_MAX = 10.0

@inline _sanosNormCDF(x::Real) = 0.5 * erfc(-x * _SANOS_INV_SQRT2)

"Normalized OTM Black price of forward x, strike k, total variance w (call for k >= 1, put for k < 1)."
@inline function _sanosOTMBlack(x::T, k::T, w::T) where {T<:Real}
    if w <= zero(T)
        return k >= one(T) ? max(x - k, zero(T)) : max(k - x, zero(T))
    end
    s = sqrt(w)
    d1 = (log(x / k) + 0.5 * w) / s
    d2 = d1 - s
    if k >= one(T)
        return max(x * _sanosNormCDF(d1) - k * _sanosNormCDF(d2), zero(T))
    else
        return max(k * _sanosNormCDF(-d2) - x * _sanosNormCDF(-d1), zero(T))
    end
end

@inline function _sanosBlackCall(x::T, k::T, w::T) where {T<:Real}
    w <= zero(T) && return max(x - k, zero(T))
    s = sqrt(w)
    d1 = (log(x / k) + 0.5 * w) / s
    return max(x * _sanosNormCDF(d1) - k * _sanosNormCDF(d1 - s), zero(T))
end

@inline function _sanosBlackPut(x::T, k::T, w::T) where {T<:Real}
    w <= zero(T) && return max(k - x, zero(T))
    s = sqrt(w)
    d1 = (log(x / k) + 0.5 * w) / s
    return max(k * _sanosNormCDF(s - d1) - x * _sanosNormCDF(-d1), zero(T))
end

"Derivative of Black call or put price with respect to total variance w (identical for calls and puts)."
@inline function _sanosDBlackDw(x::T, k::T, w::T) where {T<:Real}
    w <= zero(T) && return zero(T)
    s = sqrt(w)
    d1 = (log(x / k) + 0.5 * w) / s
    return x * _SANOS_INV_SQRT2PI * exp(-0.5 * d1 * d1) / (2 * s)
end

"Normalized strike density ∂²_k Black(x, k, w) of a single lognormal kernel."
@inline function _sanosKernelDensity(x::T, k::T, w::T) where {T<:Real}
    (w <= zero(T) || k <= zero(T)) && return zero(T)
    s = sqrt(w)
    d2 = (log(x / k) - 0.5 * w) / s
    return _SANOS_INV_SQRT2PI * exp(-0.5 * d2 * d2) / (k * s)
end

# Exponential-fitting exact-forward stencil on non-uniform log-grid y:
# Row j of A = I - dt * G has entries (dl[j-1], d[j], du[j]) = (a*cm[j], 1 + a*c0[j], a*cp[j]) with a = σ[j]^2 * dt.
function _sanosBuildStencil(y::Vector{T}) where {T<:AbstractFloat}
    N = length(y)
    cm = zeros(T, N)
    c0 = zeros(T, N)
    cp = zeros(T, N)
    @inbounds for j in 2:N-1
        hm = y[j] - y[j-1]
        hp = y[j+1] - y[j]
        H = hm + hp
        κ = ((exp(hp) - exp(-hm)) / H) / ((2 / H) * (expm1(hp) / hp + expm1(-hm) / hm))
        cm[j] = -T(0.5) * (2κ / (H * hm) + one(T) / H)
        cp[j] = -T(0.5) * (2κ / (H * hp) - one(T) / H)
        c0[j] = (κ / H) * (one(T) / hm + one(T) / hp)
    end
    return cm, c0, cp
end

"Fritsch-Carlson monotone cubic Hermite (PCHIP) tangents for non-decreasing data (ts, vs)."
function _sanosPchipTangents(ts::Vector{T}, vs::Vector{T}) where {T<:AbstractFloat}
    n = length(ts)
    d = zeros(T, n)
    n <= 1 && return d
    if n == 2
        s = (vs[2] - vs[1]) / (ts[2] - ts[1])
        d[1] = s; d[2] = s
        return d
    end
    h = diff(ts)
    δ = diff(vs) ./ h
    for i in 2:n-1
        if δ[i-1] * δ[i] > zero(T)
            w1 = 2h[i] + h[i-1]
            w2 = h[i] + 2h[i-1]
            d[i] = (w1 + w2) / (w1 / δ[i-1] + w2 / δ[i])
        end
    end
    # One-sided shape-preserving endpoints
    d1 = ((2h[1] + h[2]) * δ[1] - h[1] * δ[2]) / (h[1] + h[2])
    d[1] = sign(d1) != sign(δ[1]) ? zero(T) : (sign(δ[1]) != sign(δ[2]) && abs(d1) > 3 * abs(δ[1]) ? 3 * δ[1] : d1)
    dn = ((2h[end] + h[end-1]) * δ[end] - h[end] * δ[end-1]) / (h[end] + h[end-1])
    d[n] = sign(dn) != sign(δ[end]) ? zero(T) : (sign(δ[end]) != sign(δ[end-1]) && abs(dn) > 3 * abs(δ[end]) ? 3 * δ[end] : dn)
    return d
end

"Evaluate PCHIP interpolant and its derivative on [ts[1], ts[end]]."
function _sanosPchipEval(ts::Vector{T}, vs::Vector{T}, ds::Vector{T}, t::T) where {T<:AbstractFloat}
    n = length(ts)
    n == 1 && return vs[1], zero(T)
    if t <= ts[1]
        return vs[1], ds[1]
    elseif t >= ts[end]
        return vs[end], ds[end]
    end
    i = clamp(searchsortedlast(ts, t), 1, n - 1)
    h = ts[i+1] - ts[i]
    u = (t - ts[i]) / h
    u2 = u * u
    u3 = u2 * u
    val = (2u3 - 3u2 + 1) * vs[i] + (u3 - 2u2 + u) * h * ds[i] + (-2u3 + 3u2) * vs[i+1] + (u3 - u2) * h * ds[i+1]
    der = ((6u2 - 6u) * vs[i] + (3u2 - 4u + 1) * h * ds[i] + (-6u2 + 6u) * vs[i+1] + (3u2 - 2u) * h * ds[i+1]) / h
    return val, max(der, zero(T))
end

"""
    sanosCommonGrid(atmVariances, quoteLogBounds, eta; nsd=12.0, growth=1.1, stepFraction=1.0)

Build the single fixed graded grid in forward-normalized strike `x = exp(y)` common to all expiries:
uniform step `stepFraction * sqrt(w_1)` around `y = 0` over `[-12*s_1, +12*s_1]` (and at least `2*s_1`
beyond the quotes), then growing by at most `growth` per interval toward `stepFraction * sqrt(w_j)` of
the first expiry whose `±nsd*s_j` (plus `2*s_j` beyond quotes) domain covers the next node.
"""
function sanosCommonGrid(
    atmVariances::AbstractVector{<:Real},
    quoteLogBounds::AbstractVector{<:Tuple{Real,Real}},
    eta::Real;
    nsd::Real = 12.0,
    growth::Real = 1.1,
    stepFraction::Real = 1.0,
)
    M = length(atmVariances)
    w = accumulate(max, Float64.(eta .* atmVariances))
    lo = zeros(M)
    hi = zeros(M)
    l = 0.0
    u = 0.0
    for j in 1:M
        sd = sqrt(Float64(atmVariances[j]))
        ylo, yhi = Float64(quoteLogBounds[j][1]), Float64(quoteLogBounds[j][2])
        l = min(l, -nsd * sd, ylo - 2 * sd)
        u = max(u, nsd * sd, yhi + 2 * sd)
        lo[j] = l
        hi[j] = u
    end
    h = stepFraction .* sqrt.(w)
    function side(bound, sgn)
        ys = Float64[]
        y = 0.0
        step = h[1]
        while y < bound[end]
            j = findfirst(>=(y + 0.5 * step), bound)
            j === nothing && (j = M)
            step = min(h[j], growth * step)
            y += step
            push!(ys, sgn * y)
        end
        return ys
    end
    yl = side(-lo, -1.0)
    yr = side(hi, 1.0)
    return exp.(vcat(reverse(yl), 0.0, yr))
end

"""
    SANOSDLVSurface{T} <: TermStructure.VarianceSurface

Arbitrage-free SANOS option surface calibrated by discrete local volatility (one implicit
Andreasen-Huge Fokker-Planck step per expiry convolved with a lognormal kernel) on a single
fixed graded grid, with Andreasen-Huge time interpolation and delayed start on `(0, T_1]`.
"""
struct SANOSDLVSurface{T<:AbstractFloat} <: VarianceSurface
    expiries::Vector{T}
    x::Vector{T}
    y::Vector{T}
    i0::Int
    atmVariances::Vector{T}
    kernelVariances::Vector{T}
    kernelTangents::Vector{T}
    weights::Vector{Vector{T}}
    knots::Vector{Vector{T}}
    knotVols::Vector{Vector{T}}
    nodeVols::Vector{Vector{T}}
    cm::Vector{T}
    c0::Vector{T}
    cp::Vector{T}
    eta::T
    tStar::T
    kernelInterp::Symbol
end

# Smooth box map from unbounded parameter p to [lo, hi]
@inline _sanosToSigma(p::T, lo::T, hi::T = T(_SANOS_SIGMA_MAX)) where {T} =
    lo + T(0.5) * (hi - lo) * (one(T) + p / sqrt(one(T) + p * p))
@inline _sanosDToSigma(p::T, lo::T, hi::T = T(_SANOS_SIGMA_MAX)) where {T} =
    T(0.5) * (hi - lo) / ((one(T) + p * p) * sqrt(one(T) + p * p))
@inline function _sanosFromSigma(σ::T, lo::T, hi::T = T(_SANOS_SIGMA_MAX)) where {T}
    u = clamp(2 * (σ - lo) / (hi - lo) - one(T), T(-0.999), T(0.999))
    return u / sqrt(one(T) - u * u)
end

struct _SANOSKnotMap
    idx::Vector{Int}
    wt::Vector{Float64}
    n::Int
end

function _sanosBuildKnotMap(y::Vector{Float64}, knots::Vector{Float64})
    N = length(y)
    n = length(knots)
    idx = ones(Int, N)
    wt = zeros(Float64, N)
    if n > 1
        @inbounds for j in 1:N
            v = y[j]
            if v <= knots[1]
                idx[j] = 1; wt[j] = 0.0
            elseif v >= knots[end]
                idx[j] = n - 1; wt[j] = 1.0
            else
                i = searchsortedlast(knots, v)
                i == n && (i = n - 1)
                idx[j] = i; wt[j] = (v - knots[i]) / (knots[i+1] - knots[i])
            end
        end
    end
    return _SANOSKnotMap(idx, wt, n)
end

function _sanosEvalKnots(y::Vector{Float64}, knots::Vector{Float64}, σk::Vector{Float64})
    n = length(knots)
    n == 1 && return fill(σk[1], length(y))
    out = Vector{Float64}(undef, length(y))
    @inbounds for j in eachindex(y)
        v = y[j]
        if v <= knots[1]
            out[j] = σk[1]
        elseif v >= knots[end]
            out[j] = σk[end]
        else
            i = searchsortedlast(knots, v)
            i == n && (i = n - 1)
            u = (v - knots[i]) / (knots[i+1] - knots[i])
            out[j] = (1.0 - u) * σk[i] + u * σk[i+1]
        end
    end
    return out
end

function _sanosMakeKnots(yq::Vector{Float64}, sd::Float64, spacing::Float64)
    nq = length(yq)
    n = clamp(round(Int, (yq[end] - yq[1]) / (spacing * sd)) + 1, 4, max(4, nq ÷ 2))
    if n >= nq ÷ 2
        return copy(yq) # sparse quotes: one knot at each quote
    end
    return collect(range(yq[1], yq[end], length=n))
end

mutable struct _SANOSLMWorkspace
    cm::Vector{Float64}; c0::Vector{Float64}; cp::Vector{Float64}
    km::_SANOSKnotMap
    σk::Vector{Float64}; dσk::Vector{Float64}; σ::Vector{Float64}
    dl::Vector{Float64}; du::Vector{Float64}; d::Vector{Float64}; wfac::Vector{Float64}
    q::Vector{Float64}; dQ::Matrix{Float64}
    Bq::Vector{Float64}; B2q::Vector{Float64}
    r::Vector{Float64}; J::Matrix{Float64}
end

function _SANOSLMWorkspace(cm, c0, cp, km::_SANOSKnotMap, M1::Int, M2::Int, npen::Int)
    N = length(c0); n = km.n; Mtot = M1 + M2 + npen
    return _SANOSLMWorkspace(cm, c0, cp, km, zeros(n), zeros(n), zeros(N),
        zeros(N - 1), zeros(N - 1), zeros(N), zeros(N - 1),
        zeros(N), zeros(N, n), zeros(M1), zeros(M2), zeros(Mtot), zeros(Mtot, n))
end

function _sanosEvalResJac!(
    ws::_SANOSLMWorkspace, p::Vector{Float64}, qbar::Vector{Float64}, dt::Float64, lo::Float64,
    B::Matrix{Float64}, mkt::Vector{Float64}, w1::Vector{Float64},
    B2::Matrix{Float64}, mkt2::Vector{Float64}, w2::Vector{Float64},
    penScale::Float64, needJac::Bool,
)
    cm, c0, cp, km = ws.cm, ws.c0, ws.cp, ws.km
    N = length(c0); n = km.n
    M1 = length(mkt); M2 = length(mkt2); npen = (penScale > 0 && n > 2) ? (n - 2) : 0
    σk, dσk, σ = ws.σk, ws.dσk, ws.σ
    @inbounds for m in 1:n
        σk[m] = _sanosToSigma(p[m], lo)
        needJac && (dσk[m] = _sanosDToSigma(p[m], lo))
    end
    @inbounds if n == 1
        s1 = σk[1]
        for j in 1:N; σ[j] = s1; end
    else
        for j in 1:N
            i = km.idx[j]; u = km.wt[j]
            σ[j] = (1.0 - u) * σk[i] + u * σk[i+1]
        end
    end

    dl, du, d, wfac, q = ws.dl, ws.du, ws.d, ws.wfac, ws.q
    @inbounds begin
        d[1] = 1.0; du[1] = 0.0; dl[N-1] = 0.0; d[N] = 1.0
        for j in 2:N-1
            a = σ[j] * σ[j] * dt
            dl[j-1] = a * cm[j]
            du[j]   = a * cp[j]
            d[j]    = 1.0 + a * c0[j]
        end
        q[1] = qbar[1]
        for j in 2:N
            w = du[j-1] / d[j-1]
            wfac[j-1] = w
            d[j] -= w * dl[j-1]
            q[j] = qbar[j] - w * q[j-1]
        end
        q[N] /= d[N]
        for j in N-1:-1:1
            q[j] = (q[j] - dl[j] * q[j+1]) / d[j]
        end
    end

    mul!(ws.Bq, B, q)
    r = ws.r
    @inbounds for l in 1:M1
        r[l] = w1[l] * (ws.Bq[l] - mkt[l])
    end
    if M2 > 0
        mul!(ws.B2q, B2, q)
        @inbounds for l in 1:M2
            df = ws.B2q[l] - mkt2[l]
            r[M1 + l] = df > 0.0 ? w2[l] * df : 0.0
        end
    end
    if npen > 0
        @inbounds for m in 2:n-1
            r[M1 + M2 + m - 1] = penScale * (σk[m+1] - 2.0 * σk[m] + σk[m-1])
        end
    end
    needJac || return r

    # Analytic Jacobian: A^T (∂q/∂p_m) = -(∂A^T/∂p_m) q, reusing Thomas factors (wfac, d, dl)
    dQ = ws.dQ
    fill!(dQ, 0.0)
    @inbounds if n == 1
        fac = 2.0 * dt * dσk[1]
        for j in 2:N-1
            s = fac * σ[j] * q[j]
            dQ[j-1, 1] -= cm[j] * s; dQ[j, 1] -= c0[j] * s; dQ[j+1, 1] -= cp[j] * s
        end
    else
        for j in 2:N-1
            i = km.idx[j]; u = km.wt[j]
            bs = 2.0 * dt * σ[j] * q[j]
            sL = bs * (1.0 - u) * dσk[i]
            sR = bs * u * dσk[i+1]
            if sL != 0.0
                dQ[j-1, i] -= cm[j] * sL; dQ[j, i] -= c0[j] * sL; dQ[j+1, i] -= cp[j] * sL
            end
            if sR != 0.0
                dQ[j-1, i+1] -= cm[j] * sR; dQ[j, i+1] -= c0[j] * sR; dQ[j+1, i+1] -= cp[j] * sR
            end
        end
    end
    @inbounds for m in 1:n
        for j in 2:N
            dQ[j, m] -= wfac[j-1] * dQ[j-1, m]
        end
        dQ[N, m] /= d[N]
        for j in N-1:-1:1
            dQ[j, m] = (dQ[j, m] - dl[j] * dQ[j+1, m]) / d[j]
        end
    end

    J = ws.J
    J1 = @view J[1:M1, :]
    mul!(J1, B, dQ)
    @inbounds for m in 1:n, l in 1:M1
        J1[l, m] *= w1[l]
    end
    if M2 > 0
        J2 = @view J[M1+1:M1+M2, :]
        mul!(J2, B2, dQ)
        @inbounds for l in 1:M2
            if ws.B2q[l] > mkt2[l]
                wl = w2[l]
                for m in 1:n; J2[l, m] *= wl; end
            else
                for m in 1:n; J2[l, m] = 0.0; end
            end
        end
    end
    if npen > 0
        J3 = @view J[M1+M2+1:end, :]
        fill!(J3, 0.0)
        @inbounds for m in 2:n-1
            row = m - 1
            J3[row, m-1] = penScale * dσk[m-1]
            J3[row, m]   = -2.0 * penScale * dσk[m]
            J3[row, m+1] = penScale * dσk[m+1]
        end
    end
    return r, J
end

function _sanosLM!(
    ws::_SANOSLMWorkspace, p0::Vector{Float64}, qbar, dt, lo, B, mkt, w1, B2, mkt2, w2, penScale;
    maxIter::Int = 200, tol::Float64 = 1e-12,
)
    p = copy(p0); pn = similar(p); n = length(p)
    r, J = _sanosEvalResJac!(ws, p, qbar, dt, lo, B, mkt, w1, B2, mkt2, w2, penScale, true)
    rCur = copy(r); f = dot(rCur, rCur); λ = 1e-3
    g = zeros(n); H = zeros(n, n); Hreg = zeros(n, n)
    for it in 1:maxIter
        if it > 1
            r, J = _sanosEvalResJac!(ws, p, qbar, dt, lo, B, mkt, w1, B2, mkt2, w2, penScale, true)
            rCur .= r
        end
        mul!(g, transpose(J), rCur)
        mul!(H, transpose(J), J)
        improved = false
        while λ < 1e12
            Hreg .= H
            @inbounds for i in 1:n
                Hreg[i, i] += λ * (H[i, i] + 1e-12)
            end
            δ = -(Hreg \ g)
            @inbounds for i in 1:n
                pn[i] = p[i] + δ[i]
            end
            rn = _sanosEvalResJac!(ws, pn, qbar, dt, lo, B, mkt, w1, B2, mkt2, w2, penScale, false)
            fn = dot(rn, rn)
            if fn < f
                rel = (f - fn) / max(f, eps())
                p .= pn; rCur .= rn; f = fn; λ = max(λ / 3, 1e-12); improved = true
                rel < tol && return p, it
                break
            end
            λ *= 4
        end
        improved || return p, it
    end
    return p, maxIter
end

"Linearly interpolate market implied volatility in log-moneyness y (flat beyond outer quotes)."
function _sanosInterpVol(ys::Vector{Float64}, ivs::Vector{Float64}, y::Float64)
    y <= ys[1] && return ivs[1]
    y >= ys[end] && return ivs[end]
    i = searchsortedlast(ys, y)
    i == length(ys) && return ivs[end]
    u = (y - ys[i]) / (ys[i+1] - ys[i])
    return (1.0 - u) * ivs[i] + u * ivs[i+1]
end

"""
    calibrateSANOSDLV(expiries, forwards, strikes, vols; kwargs...)

Calibrate an arbitrage-free `SANOSDLVSurface` to market implied volatilities `vols[j]` at
strikes `strikes[j]`, forwards `forwards[j]`, and expiries `expiries[j]` (strictly increasing).

Keyword arguments:
- `quoteWeights=nothing`: optional per-expiry vector of quote weights (default uniform `1.0`).
- `eta=0.05`: kernel variance fraction `w_j = eta * w_j^mkt(0)` (made non-decreasing across expiries).
- `maxStdev=3.0`: drop quotes with `|ln(K/F)| > maxStdev * sqrt(w_j^mkt(0))` (keep at least 3 per expiry).
- `gridNsd=12.0`: graded grid core half-width in ATM standard deviations per expiry.
- `gridGrowth=1.1`: maximum ratio between consecutive log-grid steps outside the core.
- `knotSpacing=0.4`: knot spacing in ATM standard deviations (one knot per quote when sparse).
- `penalty=1e-3`: second-difference smoothness penalty on knot local volatilities.
- `lookAhead=true`: one-step-ahead calendar-arbitrage hinge penalty against expiry `j+1` quotes.
- `kernelInterp=:pchip`: `:pchip` (monotone cubic Hermite) or `:linear` interpolation of `w(t)` on `[T_1, T_M]`.
- `maxIter=200`, `tol=1e-12`: Levenberg-Marquardt stopping criteria.
"""
function calibrateSANOSDLV(
    expiries::AbstractVector{<:Real},
    forwards::AbstractVector{<:Real},
    strikes::AbstractVector{<:AbstractVector{<:Real}},
    vols::AbstractVector{<:AbstractVector{<:Real}};
    quoteWeights = nothing,
    eta::Real = 0.05,
    maxStdev::Real = 3.0,
    gridNsd::Real = 12.0,
    gridGrowth::Real = 1.1,
    knotSpacing::Real = 0.4,
    penalty::Real = 1e-3,
    lookAhead::Bool = true,
    kernelInterp::Symbol = :pchip,
    maxIter::Int = 200,
    tol::Real = 1e-12,
)
    M = length(expiries)
    M >= 1 || throw(ArgumentError("Need at least one expiry"))
    taus = Float64.(expiries)
    all(diff(taus) .> 0) || throw(ArgumentError("Expiries must be strictly increasing"))
    taus[1] > 0 || throw(ArgumentError("First expiry must be positive"))

    # Pre-process slices: sort in log-moneyness, apply ±maxStdev cut and resolvable OTM filter
    ksList = Vector{Vector{Float64}}(undef, M)
    ysList = Vector{Vector{Float64}}(undef, M)
    ivsList = Vector{Vector{Float64}}(undef, M)
    qwsList = Vector{Vector{Float64}}(undef, M)
    mktList = Vector{Vector{Float64}}(undef, M)
    vegaList = Vector{Vector{Float64}}(undef, M)
    atmVars = Vector{Float64}(undef, M)
    qBounds = Vector{Tuple{Float64,Float64}}(undef, M)

    for j in 1:M
        T = taus[j]
        F = Float64(forwards[j])
        kj = Float64.(strikes[j]) ./ F
        vj = Float64.(vols[j])
        qwj = quoteWeights === nothing ? ones(length(kj)) : Float64.(quoteWeights[j])
        perm = sortperm(kj)
        kj = kj[perm]; vj = vj[perm]; qwj = qwj[perm]
        yj = log.(kj)
        ivAtm = _sanosInterpVol(yj, vj, 0.0)
        atmVar = ivAtm * ivAtm * T
        atmVars[j] = atmVar
        sd = sqrt(atmVar)

        keep = isfinite.(vj) .& (vj .> 0.0) .& (abs.(yj) .<= maxStdev * sd)
        count(keep) >= 3 || (keep = isfinite.(vj) .& (vj .> 0.0))
        kj = kj[keep]; yj = yj[keep]; vj = vj[keep]; qwj = qwj[keep]
        mkt = [blackScholesFormula(ki >= 1.0, ki, 1.0, v * v * T, 1.0, 1.0) for (ki, v) in zip(kj, vj)]
        res = mkt .>= 1e-8
        if count(res) >= 3
            kj = kj[res]; yj = yj[res]; vj = vj[res]; qwj = qwj[res]; mkt = mkt[res]
        end
        vega = [max(blackScholesVega(ki, 1.0, v * v * T, 1.0, 1.0, T), 1e-10) for (ki, v) in zip(kj, vj)]
        ksList[j] = kj; ysList[j] = yj; ivsList[j] = vj; qwsList[j] = qwj
        mktList[j] = mkt; vegaList[j] = vega
        qBounds[j] = (yj[1], yj[end])
    end

    # Kernel variances (non-decreasing) and single fixed graded grid
    etaF = Float64(eta)
    wsKern = accumulate(max, etaF .* atmVars)
    x = sanosCommonGrid(atmVars, qBounds, etaF; nsd=gridNsd, growth=gridGrowth)
    y = log.(x)
    i0 = argmin(abs.(y))
    cm, c0, cp = _sanosBuildStencil(y)
    N = length(x)

    qs = Vector{Vector{Float64}}(undef, M)
    knList = Vector{Vector{Float64}}(undef, M)
    sigKList = Vector{Vector{Float64}}(undef, M)
    sigNList = Vector{Vector{Float64}}(undef, M)

    qprev = zeros(N); qprev[i0] = 1.0
    tprev = 0.0; wprev = 0.0; vprev = 0.0
    wPrevMkt = _ -> 0.0

    for j in 1:M
        T = taus[j]; dt = T - tprev; w = wsKern[j]
        kj = ksList[j]; yj = ysList[j]; vj = ivsList[j]
        mkt = mktList[j]; w1 = 1e4 .* qwsList[j] ./ vegaList[j]
        B = [_sanosOTMBlack(xi, ki, w) for ki in kj, xi in x]

        if lookAhead && j < M
            k2 = ksList[j+1]; mkt2 = mktList[j+1]; w2 = 1e4 ./ vegaList[j+1]
            B2 = [_sanosOTMBlack(xi, ki, w) for ki in k2, xi in x]
        else
            B2 = zeros(0, N); mkt2 = Float64[]; w2 = Float64[]
        end

        knots = _sanosMakeKnots(yj, sqrt(atmVars[j]), Float64(knotSpacing))
        nP = length(knots)
        lo = 0.01 * sqrt(atmVars[j] / T)
        wMkt(yy) = T * _sanosInterpVol(yj, vj, yy)^2
        fwdVol(yy) = sqrt(max(wMkt(yy) - wPrevMkt(yy) - (w - wprev), 0.2 * (wMkt(yy) - wPrevMkt(yy)), 0.02^2 * dt) / dt)

        km = _sanosBuildKnotMap(y, knots)
        npen = (penalty > 0 && nP > 2) ? (nP - 2) : 0
        penScale = Float64(penalty) * 1e4
        ws = _SANOSLMWorkspace(cm, c0, cp, km, length(mkt), length(mkt2), npen)

        incr = max((atmVars[j] - w) - (vprev - wprev), 0.2 * (atmVars[j] - vprev))
        guesses = [fill(_sanosFromSigma(clamp(sqrt(max(incr, 0.02^2 * dt) / dt), lo * 1.01, _SANOS_SIGMA_MAX * 0.99), lo), nP)]
        if j > 1
            prevσ = _sanosEvalKnots(knots, knList[j-1], sigKList[j-1])
            push!(guesses, _sanosFromSigma.(clamp.(prevσ, lo * 1.01, _SANOS_SIGMA_MAX * 0.99), lo))
        end
        push!(guesses, _sanosFromSigma.(clamp.([fwdVol(v) for v in knots], lo * 1.01, _SANOS_SIGMA_MAX * 0.99), lo))

        best = guesses[1]; bestF = Inf
        for p0 in guesses
            p, _ = _sanosLM!(ws, p0, qprev, dt, lo, B, mkt, w1, B2, mkt2, w2, penScale; maxIter=maxIter, tol=Float64(tol))
            rn = _sanosEvalResJac!(ws, p, qprev, dt, lo, B, mkt, w1, B2, mkt2, w2, penScale, false)
            fv = dot(rn, rn)
            if fv < bestF
                best = copy(p); bestF = fv
            end
        end

        _sanosEvalResJac!(ws, best, qprev, dt, lo, B, mkt, w1, B2, mkt2, w2, penScale, false)
        qj = max.(copy(ws.q), 0.0)
        qs[j] = qj; knList[j] = knots; sigKList[j] = copy(ws.σk); sigNList[j] = copy(ws.σ)
        qprev = qj; tprev = T; wprev = w; vprev = atmVars[j]; wPrevMkt = wMkt
    end

    kTangents = _sanosPchipTangents(taus, wsKern)
    tStar = (wsKern[1] / atmVars[1]) * taus[1]
    return SANOSDLVSurface{Float64}(taus, x, y, i0, atmVars, wsKern, kTangents, qs, knList, sigKList, sigNList,
        cm, c0, cp, etaF, tStar, kernelInterp)
end

# ---------------------------------------------------------------------------------------------------------------
# Evaluation, time interpolation (AH with delayed start), density, and Dupire local volatility

"Kernel variance w(t) and its derivative w'(t) under delayed start on [0, T_1] and PCHIP/linear on [T_1, T_M]."
function _sanosKernelAt(s::SANOSDLVSurface{T}, t::Real) where {T}
    tF = T(t)
    T1 = s.expiries[1]
    if tF <= s.tStar
        return s.kernelVariances[1] * (tF / s.tStar), s.kernelVariances[1] / s.tStar
    elseif tF <= T1
        return s.kernelVariances[1], zero(T)
    elseif length(s.expiries) == 1 || tF >= s.expiries[end]
        return s.kernelVariances[end], zero(T)
    elseif s.kernelInterp == :linear
        j = clamp(searchsortedlast(s.expiries, tF), 1, length(s.expiries) - 1)
        dt = s.expiries[j+1] - s.expiries[j]
        dw = (s.kernelVariances[j+1] - s.kernelVariances[j]) / dt
        return s.kernelVariances[j] + dw * (tF - s.expiries[j]), dw
    else
        return _sanosPchipEval(s.expiries, s.kernelVariances, s.kernelTangents, tF)
    end
end

"Solve (I - τ G_j)^T q = qbar and optionally ∂_τ q = (I - τ G_j)^{-T} G_j^T q using precomputed stencil."
function _sanosAHStep(s::SANOSDLVSurface{T}, qbar::Vector{T}, σ::Vector{T}, τ::T, needDeriv::Bool) where {T}
    N = length(s.x)
    cm, c0, cp = s.cm, s.c0, s.cp
    if τ <= zero(T)
        q = copy(qbar)
        needDeriv || return q, nothing
        # Right limit ∂_τ q(0^+) = G_j^T qbar
        dq = zeros(T, N)
        @inbounds for j in 2:N-1
            a = σ[j] * σ[j] * qbar[j]
            dq[j-1] -= cm[j] * a
            dq[j]   -= c0[j] * a
            dq[j+1] -= cp[j] * a
        end
        return q, dq
    end

    dl = zeros(T, N - 1); du = zeros(T, N - 1); d = ones(T, N); wfac = zeros(T, N - 1)
    q = Vector{T}(undef, N)
    @inbounds begin
        for j in 2:N-1
            a = σ[j] * σ[j] * τ
            dl[j-1] = a * cm[j]
            du[j]   = a * cp[j]
            d[j]    = one(T) + a * c0[j]
        end
        q[1] = qbar[1]
        for j in 2:N
            w = du[j-1] / d[j-1]
            wfac[j-1] = w
            d[j] -= w * dl[j-1]
            q[j] = qbar[j] - w * q[j-1]
        end
        q[N] /= d[N]
        for j in N-1:-1:1
            q[j] = (q[j] - dl[j] * q[j+1]) / d[j]
        end
    end
    needDeriv || return max.(q, zero(T)), nothing

    # ∂_τ q = A(τ)^{-T} (q - qbar) / τ reusing the exact Thomas factorization
    dq = Vector{T}(undef, N)
    invτ = one(T) / τ
    @inbounds begin
        dq[1] = (q[1] - qbar[1]) * invτ
        for j in 2:N
            dq[j] = (q[j] - qbar[j]) * invτ - wfac[j-1] * dq[j-1]
        end
        dq[N] /= d[N]
        for j in N-1:-1:1
            dq[j] = (dq[j] - dl[j] * dq[j+1]) / d[j]
        end
    end
    return max.(q, zero(T)), dq
end

"""
    sanosStateAt(s::SANOSDLVSurface, t; side=:left, needDeriv=false)

Return `(q, dq, w, dw)` at time `t` under Andreasen-Huge time interpolation with delayed start on `(0, T_1]`.
At an expiry `T_j`, `side=:left` uses interval `j` and `side=:right` uses interval `j+1`.
"""
function sanosStateAt(s::SANOSDLVSurface{T}, t::Real; side::Symbol = :left, needDeriv::Bool = false) where {T}
    tF = T(t)
    ts = s.expiries
    M = length(ts)
    w, dw = _sanosKernelAt(s, tF)
    if tF <= s.tStar
        q = zeros(T, length(s.x)); q[s.i0] = one(T)
        return q, (needDeriv ? zeros(T, length(s.x)) : nothing), w, dw
    end
    if tF <= ts[1]
        τ = ts[1] * (tF - s.tStar) / (ts[1] - s.tStar)
        dτ = ts[1] / (ts[1] - s.tStar)
        q0 = zeros(T, length(s.x)); q0[s.i0] = one(T)
        if !needDeriv && abs(tF - ts[1]) <= 1e-14 * ts[1]
            return s.weights[1], nothing, w, dw
        end
        q, dqτ = _sanosAHStep(s, q0, s.nodeVols[1], τ, needDeriv)
        return q, (needDeriv ? dqτ .* dτ : nothing), w, dw
    end
    if tF >= ts[end]
        τ = tF - (M == 1 ? zero(T) : ts[end-1])
        if !needDeriv && abs(tF - ts[end]) <= 1e-14 * ts[end]
            return s.weights[end], nothing, w, dw
        end
        qbar = M == 1 ? (q0 = zeros(T, length(s.x)); q0[s.i0] = one(T); q0) : s.weights[end-1]
        q, dq = _sanosAHStep(s, qbar, s.nodeVols[end], τ, needDeriv)
        return q, dq, w, dw
    end
    j = clamp(side == :left ? searchsortedfirst(ts, tF) : searchsortedlast(ts, tF) + 1, 2, M)
    τ = tF - ts[j-1]
    if !needDeriv && abs(tF - ts[j]) <= 1e-14 * ts[j]
        return s.weights[j], nothing, w, dw
    end
    q, dq = _sanosAHStep(s, s.weights[j-1], s.nodeVols[j], τ, needDeriv)
    return q, dq, w, dw
end

"Forward-normalized call price c(t, k) at strike-to-forward ratio k and time t."
function sanosPriceNormalized(s::SANOSDLVSurface{T}, k::Real, t::Real) where {T}
    kF, tF = T(k), T(t)
    tF <= zero(T) && return max(one(T) - kF, zero(T))
    if tF <= s.tStar
        return _sanosBlackCall(one(T), kF, s.kernelVariances[1] * (tF / s.tStar))
    end
    q, _, w, _ = sanosStateAt(s, tF; needDeriv=false)
    acc = zero(T)
    @inbounds for i in eachindex(q)
        qi = q[i]
        qi > zero(T) && (acc += qi * _sanosBlackCall(s.x[i], kF, w))
    end
    return acc
end

"Forward-normalized put price p(t, k) evaluated directly via puts (cancellation-free)."
function sanosPutNormalized(s::SANOSDLVSurface{T}, k::Real, t::Real) where {T}
    kF, tF = T(k), T(t)
    tF <= zero(T) && return max(kF - one(T), zero(T))
    if tF <= s.tStar
        return _sanosBlackPut(one(T), kF, s.kernelVariances[1] * (tF / s.tStar))
    end
    q, _, w, _ = sanosStateAt(s, tF; needDeriv=false)
    acc = zero(T)
    @inbounds for i in eachindex(q)
        qi = q[i]
        qi > zero(T) && (acc += qi * _sanosBlackPut(s.x[i], kF, w))
    end
    return acc
end

"Forward-normalized out-of-the-money price (call for k >= 1, put for k < 1)."
sanosOTMPriceNormalized(s::SANOSDLVSurface, k::Real, t::Real) =
    k >= 1 ? sanosPriceNormalized(s, k, t) : sanosPutNormalized(s, k, t)

"Risk-neutral strike density ∂²_k c(t, k) at forward-normalized strike k and time t."
function sanosDensityNormalized(s::SANOSDLVSurface{T}, k::Real, t::Real) where {T}
    kF, tF = T(k), T(t)
    tF <= zero(T) && return zero(T)
    if tF <= s.tStar
        return _sanosKernelDensity(one(T), kF, s.kernelVariances[1] * (tF / s.tStar))
    end
    q, _, w, _ = sanosStateAt(s, tF; needDeriv=false)
    acc = zero(T)
    @inbounds for i in eachindex(q)
        qi = q[i]
        qi > zero(T) && (acc += qi * _sanosKernelDensity(s.x[i], kF, w))
    end
    return acc
end

"""
    sanosLocalVolatility(s::SANOSDLVSurface, t, k; side=:left, flatBeyondNsd=nothing)

Exact analytic Dupire local volatility `σ_D(t, k)` computed on out-of-the-money prices (avoiding
deep-wing cancellation). On `[0, t^*]`, returns the flat delayed-start volatility `sqrt(V_1 / T_1)`.
If `flatBeyondNsd` is set (e.g. `4.0`), `k` is clamped to `exp(±flatBeyondNsd * sqrt(V(t)))` for
flat wing extrapolation in PDE/Monte Carlo pricing.
"""
function sanosLocalVolatility(s::SANOSDLVSurface{T}, t::Real, k::Real; side::Symbol = :left, flatBeyondNsd = nothing) where {T}
    tF = T(t)
    if tF <= s.tStar
        return sqrt(s.atmVariances[1] / s.expiries[1])
    end
    kF = T(k)
    if flatBeyondNsd !== nothing
        # Linear ATM variance scale for wing clamp
        j = clamp(searchsortedfirst(s.expiries, tF), 1, length(s.expiries))
        t0 = j == 1 ? zero(T) : s.expiries[j-1]
        v0 = j == 1 ? zero(T) : s.atmVariances[j-1]
        vt = v0 + (s.atmVariances[j] - v0) * clamp((tF - t0) / (s.expiries[j] - t0), zero(T), one(T))
        ylim = T(flatBeyondNsd) * sqrt(max(vt, eps(T)))
        kF = exp(clamp(log(kF), -ylim, ylim))
    end
    q, dq, w, dw = sanosStateAt(s, tF; side=side, needDeriv=true)
    num = zero(T)
    den = zero(T)
    @inbounds for i in eachindex(q)
        xi = s.x[i]
        qi = q[i]
        dqi = dq[i]
        if dqi != zero(T)
            num += dqi * _sanosOTMBlack(xi, kF, w)
        end
        if qi > zero(T)
            dw != zero(T) && (num += qi * dw * _sanosDBlackDw(xi, kF, w))
            den += qi * _sanosKernelDensity(xi, kF, w)
        end
    end
    (den > zero(T) && num > zero(T)) || return T(NaN)
    return sqrt(2 * num / (kF * kF * den))
end

# ---------------------------------------------------------------------------------------------------------------
# AQFED TermStructure & PDDE interface methods

priceNormalized(s::SANOSDLVSurface, k::Real, t::Real) = sanosPriceNormalized(s, k, t)
putNormalized(s::SANOSDLVSurface, k::Real, t::Real) = sanosPutNormalized(s, k, t)
densityNormalized(s::SANOSDLVSurface, k::Real, t::Real) = sanosDensityNormalized(s, k, t)

"Black implied variance σ²(y, t) at log-forward moneyness y = ln(K/F) and time t."
function TermStructure.varianceByLogmoneyness(s::SANOSDLVSurface{T}, y::Real, t::Real) where {T}
    tF = T(t)
    tF <= zero(T) && return s.atmVariances[1] / s.expiries[1]
    if tF <= s.tStar
        return s.atmVariances[1] / s.expiries[1]
    end
    k = exp(T(y))
    isCall = k >= one(T)
    p = isCall ? max(sanosPriceNormalized(s, k, tF), T(1e-64)) : max(sanosPutNormalized(s, k, tF), T(1e-64))
    vol = impliedVolatilityThiophene(isCall, p, one(T), k, tF, one(T))
    return vol * vol
end

function TermStructure.varianceByLogmoneyness(s::SANOSDLVSurface, y::AbstractVector{<:Real}, t::Real)
    return [TermStructure.varianceByLogmoneyness(s, yi, t) for yi in y]
end

varianceByLogmoneyness(s::SANOSDLVSurface, y, t) = TermStructure.varianceByLogmoneyness(s, y, t)

"Dupire local variance σ_D²(y, t) evaluated at the midpoint of [t0, t1]."
function TermStructure.localVarianceByLogmoneyness(s::SANOSDLVSurface, y::Real, t0::Real, t1::Real)
    tm = 0.5 * (t0 + t1)
    lv = sanosLocalVolatility(s, tm, exp(y))
    return isfinite(lv) ? lv * lv : 0.0
end

function TermStructure.localVarianceByLogmoneyness(s::SANOSDLVSurface, y::AbstractVector{<:Real}, t0::Real, t1::Real)
    tm = 0.5 * (t0 + t1)
    return [let lv = sanosLocalVolatility(s, tm, exp(yi)); isfinite(lv) ? lv * lv : 0.0 end for yi in y]
end
