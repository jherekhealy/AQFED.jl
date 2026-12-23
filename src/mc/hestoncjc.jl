# A collocated version of the long-step scheme of Chan and Joshi (2013) for the Heston model.
#
# Given v = V(T₁) and w = V(T₂), the integrated variance y = ∫V splits into two independent parts (Glasserman and Kim 2011):
#   y = X₁(s) + B(z),   s = v + w,   z = 2κ√(vw) / (σ² sinh(κτ/2)),
# X₁ = Σⱼ (1/γⱼ) Σ_{i ≤ Nⱼ} Eᵢ with Nⱼ ~ Poisson(s λ*ⱼ), and B = X₂ + Σ_{i ≤ η} Zᵢ with η ~ Bessel(ν, z). Their characteristic
# functions are, with γ = √(κ² - 2σ²iu), F(u) = γ sinh(κτ/2) / (κ sinh(γτ/2)), ν = 2κθ/σ² - 1:
#   Φ_X₁(u; s) = exp(s (κ coth(κτ/2) - γ coth(γτ/2)) / σ²),   Φ_B(u; z) = F^{ν+1} S_ν((zF)²) / S_ν(z²),   S_ν(x²) = I_ν(x)/(x/2)^ν.
# Chan and Joshi sample the Poisson, Bessel and Gamma variables (with a truncation of the series), which takes a number of
# uniforms per step and is discontinuous in the parameters. Here, each part is sampled from a table of its quantile in a
# standard normal variable, divided by its exact mean, on a grid of its single parameter:
#   X₁ = s μ₁ A(Xₐ; s),   B = (δ μ₂ + 4 μ₂ E[η](z)) R(X_b; E[η]),
# columns uniform in log s for A (its coefficient of variation is ~1/√s) and in log(1 + 4E[η]/δ) for B (its shape moves from
# X₂ to the Bessel mixture when E[η] ~ δ/4). Monotone C² cubic (Hyman filter) in the normal variable, linear between the columns, exponential tail
# of rate s* = (κ² + (2π/τ)²)/(2σ²) beyond the last quantile. The conditional mean of y is exact for all (v, w). The variance
# V(T₂) | v = c χ²_δ(λ) is sampled the same way: the quantile of χ²_δ(λ)/(δ + λ) on a grid of log(1 + λ), λ the noncentrality.
# It depends on δ = 4κθ/σ² and λ only: one table for all the steps and all the models of the same δ, interpolated in log δ
# between nodes that are built once and saved in the depot (_chisqTable, shared with QEG).
# All the quantiles of a column come from one distribution function F(x) = hx/π + 2/π Σⱼ sin(hjx)/j Re Φ(hj), evaluated on a
# fine grid by a sine transform (FFTW), and inverted by interpolation. A martingale correction log M(v) is computed by
# quadrature on a grid of v.
# Four standard normal variables per step. The tables of y depend on the step length only: steps of equal length share them.

import SpecialFunctions: logerfc, loggamma, gamma_inc
import FFTW
import PPInterpolation
export CJC

"""
    CJC(; nX=121, xMax=4.5, nS=32, nZ=32, martingale=true)

Collocated Chan-Joshi scheme for the Heston model: exact conditional means, tables of the quantiles of the two independent parts
of the integrated variance in standard normal variables (`nX` points on [-`xMax`, `xMax`], `nS` and `nZ` columns), and of the
variance from the table of the noncentral χ² law shared with `QEG`, see hestoncjc.jl. The steps are long: use a time-step size larger than the observation periods.
"""
struct CJC <: PathGenerator
    nX::Int
    xMax::Float64
    nS::Int
    nZ::Int
    martingale::Bool
    withBB::Bool
end
CJC(; nX::Int=121, xMax::Real=4.5, nS::Int=32, nZ::Int=32, martingale::Bool=true, withBB::Bool=false) =
    withBB ? throw(ArgumentError("CJC: no Brownian bridge")) : CJC(nX, Float64(xMax), nS, nZ, martingale, false)

variatesPerStep(::HestonModel, ::CJC) = 4
bbcachetype(::CJC) = Vector{Float64}

# Distribution function on [0, U] from a log characteristic function, F(x) = hx/π + 2/π Σⱼ sin(hjx)/j Re Φ(hj), h = π/U,
# evaluated on the whole grid xₖ = kU/M at once by a sine transform (DST-I), with Lanczos σ-factors against the Gibbs
# oscillations of the truncated series. Quantiles by linear interpolation on the grid (made nondecreasing). The relative
# accuracy of the small quantiles is the one of the grid step U/M: in the first cells, the quantile is refined by Newton
# iterations on the series itself when it is not truncated.
struct _GridCDF
    U::Float64
    F::Vector{Float64}         # F(kU/M), k = 0..M
    h::Float64
    c::Vector{Float64}         # the coefficients Re Φ(hj)/j of the series
    truncated::Bool
end
# F(x) and its density by the series, sin(jhx) and cos(jhx) by rotation
function _seriesCDF(G::_GridCDF, x)
    θ = G.h * x
    r = cis(θ)
    e = r
    S, C = 0.0, 0.0
    @inbounds for j in eachindex(G.c)
        S += G.c[j] * imag(e)
        C += G.c[j] * j * real(e)
        e *= r
    end
    return θ / π + 2S / π, G.h / π * (1 + 2C)
end
function _gridCDF(logChf, scale, sStar; tol=1e-10, jmax=1 << 15, M=1 << 17, width=18)
    δ = 1e-3 / scale
    l1 = logChf(δ)
    m = imag(l1) / δ
    var = max(-2 * real(l1) / δ^2, (0.05 * m)^2)
    U = m + width * max(sqrt(var), 1 / sStar)
    h = π / U
    re = Float64[]
    for j in 1:jmax
        φ = exp(logChf(h * j))
        push!(re, real(φ) / j)
        abs(φ) / j < tol * π / 2 && break
    end
    J = length(re)
    truncated = J == jmax
    M = max(M, nextpow(2, 2J))
    c = zeros(M - 1)
    for j in 1:J
        c[j] = truncated ? re[j] * (j < J ? sin(π * j / J) / (π * j / J) : 0.0) : re[j]   # Lanczos σ-factor if truncated
    end
    Y = FFTW.r2r(c, FFTW.RODFT00)          # Y[k] = 2 Σⱼ c[j] sin(π j k / M), k = 1..M-1
    F = Vector{Float64}(undef, M + 1)
    F[1] = 0.0
    for k in 1:M-1
        F[k+1] = k / M + Y[k] / π
    end
    F[M+1] = 1.0
    accumulate!(max, F, F)
    return _GridCDF(U, F, h, re, truncated)
end
function _quantile(G::_GridCDF, p; nRefine=1024)
    F = G.F
    M = length(F) - 1
    k = searchsortedfirst(F, p)            # F[k-1] < p ≤ F[k]
    k <= 1 && return 0.0
    k > M + 1 && return G.U
    a = F[k] > F[k-1] ? (p - F[k-1]) / (F[k] - F[k-1]) : 0.5
    x = G.U * (k - 2 + a) / M
    (G.truncated || k - 2 >= nRefine) && return x
    # safeguarded Newton, the bracket from the series and not from the grid
    lo, hi = 0.0, G.U * (k - 1) / M
    Fhi, _ = _seriesCDF(G, hi)
    while Fhi < p && hi < G.U
        hi = min(2hi, G.U)
        Fhi, _ = _seriesCDF(G, hi)
    end
    for _ in 1:60
        Fx, fx = _seriesCDF(G, x)
        Fx < p ? (lo = x) : (hi = x)
        xn = fx > 0 ? x - (Fx - p) / fx : (lo + hi) / 2
        (xn <= lo || xn >= hi) && (xn = (lo + hi) / 2)
        abs(xn - x) <= 1e-13 * x + 1e-300 && return xn
        x = xn
    end
    return x
end

# quantiles of V(t+τ) | V(t) = v = c χ²_d(λ), from its characteristic function (1 - 2icu)^{-d/2} exp(iλcu / (1 - 2icu)), of
# exponential tail of rate 1/(2c)
function _cirQuantilesFourier(κ, θ, σ, v, τ, ps)
    d = 4κ * θ / σ^2
    λ = _cirNonCentrality(κ, σ, τ, v)
    c = _cirScale(κ, σ, τ)
    logChf(u) = (a = complex(1.0, -2c * u); -d / 2 * log(a) + complex(0.0, λ * c * u) / a)
    G = _gridCDF(logChf, c * (d + λ), 1 / (2c), width=26)
    M = length(G.F) - 1
    # the series of Φ decays like j^(-d/2) and is truncated: the quantiles of the first cells from the Poisson mixture
    return [(q = _quantile(G, p); q < 1024 * G.U / M ? c * _chisqSmallQuantile(d, λ, p, max(q / c, 1e-300)) : q) for p in ps]
end

# a quantile of χ²_d(λ) = Σₖ Poisson(k; λ/2) Gamma(d/2 + k, 2): Newton on log F(x) = log p in log x, where F(x) ~ x^(d/2)
function _chisqSmallQuantile(d, λ, p, x)
    K = ceil(Int, λ / 2 + 10 * sqrt(λ / 2) + 20)
    lλ = log(λ / 2 + 1e-300)
    # F = Σₖ wₖ P(d/2 + k, x/2) with P(a + 1, y) = P(a, y) - gᵃ(y), gᵃ(y) = yᵃe⁻ʸ/Γ(a + 1), and f = Σₖ wₖ gᵃ⁻¹(y)/2:
    # one incomplete gamma function per evaluation, the sum stopped when the remaining Poisson weights and P are negligible
    function Ff(x)
        y = x / 2
        ly = log(y)
        a = d / 2
        P = gamma_inc(a, y, 0)[1]
        lg = (a - 1) * ly - y - loggamma(a)        # log of the gamma density of shape a at y
        lw = -λ / 2                                # log Poisson weight
        F, f, W = 0.0, 0.0, 0.0
        for k in 0:K
            w = exp(lw)
            F += w * P
            f += w * exp(lg) / 2
            W += w
            lg += ly - log(a)                      # density of shape a + 1
            P = max(P - exp(lg), 0.0)              # P(a + 1, y) = P(a, y) - yᵃe⁻ʸ/Γ(a + 1)
            a += 1
            lw += lλ - log(k + 1)
            k > λ / 2 && (P < 1e-17 * F || 1 - W < 1e-17) && break
        end
        return F, f
    end
    t = log(x)
    for _ in 1:50
        F, f = Ff(exp(t))
        (F <= 0 || f <= 0) && break
        Δ = (log(F) - log(p)) / (exp(t) * f / F)
        t -= clamp(Δ, -2.0, 2.0)
        abs(Δ) < 1e-12 && break
    end
    return exp(t)
end

# log Φ_X₁(u; s) and log Φ_B(u; z), continuous in u
function _logChfX1(u, κ, σ, τ, s)
    γ = sqrt(complex(κ^2, -2σ^2 * u))
    return s / σ^2 * (κ * coth(κ * τ / 2) - γ * coth(γ * τ / 2))
end
function _logChfB(u, κ, θ, σ, τ, z)
    ν = 2κ * θ / σ^2 - 1
    γ = sqrt(complex(κ^2, -2σ^2 * u))
    logF = log(γ) - log(κ) - (γ - κ) * τ / 2 + log(-expm1(-κ * τ)) - log(1 - exp(-γ * τ))
    r = (ν + 1) * logF
    z > 0 && (r += _logS(ν, z * exp(logF)) - real(_logS(ν, complex(z))))
    return r
end

# log S_ν(x²), S_ν(x²) = I_ν(x)/(x/2)^ν = Σₖ (x²/4)ᵏ / (k! Γ(k+ν+1)): the power series for |x| < 2, else the Bessel function
function _logS(ν, x::Complex)
    if abs(x) < 2
        q = x^2 / 4
        c = exp(-loggamma(ν + 1))
        t = complex(c)
        S = t
        for k in 1:40
            t *= q / (k * (k + ν))
            S += t
            abs(t) < 1e-17 * abs(S) && break
        end
        return log(S)
    end
    return log(besselix(ν, x)) + abs(real(x)) - ν * log(x / 2)
end

# Columns of quantiles divided by their mean, in the normal variable on [-xMax, xMax] (monotone cubic), on a grid of a parameter p
# uniform in ζ = log(1 + p/scale), from ζ₀: linear in ζ between the columns, the first (last) column below (beyond).
# Beyond xMax, the exponential tail: r(X) = r(xMax) + (log Φ̄(xMax) - log Φ̄(X)) tail[l], tail[l] = 1 / (s* mean_l).
# Below -xMax, linear, at least 0.
struct _ShapeTable
    xMax::Float64
    h::Float64
    scale::Float64
    ζ0::Float64
    dζ::Float64
    q::Matrix{Float64}         # [i, l]
    m::Matrix{Float64}         # slopes of the monotone C² spline
    tail::Vector{Float64}
    lΦ::Float64                # log Φ̄(xMax)
    cf::Array{Float64,3}       # [k, i, l]: the cubic on the cell i of the column l, Σₖ cf[k] sᵏ⁻¹, s ∈ [0, 1]
    invh::Float64
    invdζ::Float64
end
function _cubicCoefficients(q, m, h)
    nx, nl = size(q)
    cf = zeros(4, nx - 1, nl)
    for l in 1:nl, i in 1:nx-1
        q0, q1, m0, m1 = q[i, l], q[i+1, l], h * m[i, l], h * m[i+1, l]
        cf[1, i, l] = q0
        cf[2, i, l] = m0
        cf[3, i, l] = -3q0 + 3q1 - 2m0 - m1
        cf[4, i, l] = 2q0 - 2q1 + m0 + m1
    end
    return cf
end
# The slopes at the nodes of a column: the not-a-knot C² cubic spline, filtered by Hyman (1983) where it is not monotone
# (PPInterpolation). On the quantiles of χ²_δ(λ) on 121 nodes, 10 to 1000 times more accurate than PCHIP (relative error
# 2e-4 against 2e-3 at δ = 0.5, λ = 3; 2e-2 against 1e-1 at δ = 0.1, λ = 3, where the near-atom at zero ends), for the same
# evaluation (the cubic coefficients are stored).
function _monotoneC2Slopes(q::AbstractVector{Float64}, h::Float64)
    x = collect(range(0.0, step=h, length=length(q)))
    pp = PPInterpolation.makeCubicPP(x, collect(q), PPInterpolation.NOT_A_KNOT, 0.0, PPInterpolation.NOT_A_KNOT, 0.0,
        PPInterpolation.C2Hyman89())
    return pp.b
end
# the columns quantile(l, Φ(xᵢ)) / means[l] on the normal grid xᵢ, built in parallel
function _shapeColumns(quantile::Function, means::Vector{Float64}, xMax, nx)
    x = range(-xMax, xMax, length=nx)
    q = Matrix{Float64}(undef, nx, length(means))
    Threads.@threads for l in eachindex(means)
        q[:, l] .= quantile(l, normcdf.(x)) ./ means[l]
    end
    return q
end
function _ShapeTable(quantile::Function, means::Vector{Float64}, sStar, scale, ζ::AbstractRange, xMax, nx; n=128)
    q = _shapeColumns(quantile, means, xMax, nx)
    tail = [1 / ((sStar isa AbstractVector ? sStar[l] : sStar) * means[l]) for l in eachindex(means)]   # sStar: tail rate, or one per column
    return _ShapeTable(q, tail, scale, ζ, xMax; n=n)
end
# the table from its columns q (overwritten) and the tail slopes in -log Φ̄
function _ShapeTable(q::Matrix{Float64}, tail::Vector{Float64}, scale, ζ::AbstractRange, xMax; n=128)
    nx = size(q, 1)
    hx = 2xMax / (nx - 1)
    m = similar(q)
    for l in axes(q, 2)
        m[:, l] .= _monotoneC2Slopes(view(q, :, l), hx)
    end
    dζ = length(ζ) > 1 ? step(ζ) : 1.0
    t = _ShapeTable(xMax, hx, scale, first(ζ), dζ, q, m, tail, logerfc(xMax / sqrt(2)), zeros(4, nx - 1, length(ζ)), 1 / hx, 1 / dζ)
    # unit means, by quadrature of the interpolated columns (tails included): the mean of the part is then exact
    xg, wg = gausshermite(n)
    for l in eachindex(ζ)
        c = sum(wg[i] * _shapeColumn(t, l, sqrt(2) * xg[i]) for i in eachindex(xg)) / sqrt(π)
        q[:, l] ./= c
        m[:, l] ./= c
        tail[l] /= c
    end
    t.cf .= _cubicCoefficients(q, m, hx)
    return t
end
@inline function _shapeColumn(t::_ShapeTable, l::Int, X)
    nx = size(t.q, 1)
    @inbounds if X <= -t.xMax
        return max(t.q[1, l] + (X + t.xMax) * t.m[1, l], 0.0)
    elseif X >= t.xMax
        return t.q[nx, l] + (t.lΦ - logerfc(X / sqrt(2))) * t.tail[l]
    end
    r = (X + t.xMax) / t.h
    i = min(unsafe_trunc(Int, r), nx - 2) + 1
    s = r - (i - 1)
    s1 = 1 - s
    @inbounds return max((1 + 2s) * s1^2 * t.q[i, l] + s^2 * (3 - 2s) * t.q[i+1, l] + t.h * s * s1 * (s1 * t.m[i, l] - s * t.m[i+1, l]), 0.0)
end
# Nodes and weights of the standard normal measure for integrands piecewise smooth on the grid of the shape tables: Gauss-Legendre
# with 3 points on the cells of [-4.5, 4.5] (step 0.075, the cells of the tables) and on cells of 0.25 from 4.5 to 9 on both sides.
# A Gauss-Hermite rule converges slowly on the quantile of a law with a near point mass at zero (small δ), which is flat and then rises.
const _NORMAL_CELL_NODES = let
    gx, gw = (-sqrt(3 / 5), 0.0, sqrt(3 / 5)), (5 / 9, 8 / 9, 5 / 9)
    edges = vcat(collect(-9.0:0.25:-4.75), collect(range(-4.5, 4.5, length=121)), collect(4.75:0.25:9.0))
    x, w = Float64[], Float64[]
    for i in 1:length(edges)-1
        a, b = edges[i], edges[i+1]
        for (t, ω) in zip(gx, gw)
            X = (a + b) / 2 + (b - a) / 2 * t
            push!(x, X)
            push!(w, (b - a) / 2 * ω * exp(-X^2 / 2) / sqrt(2π))
        end
    end
    (x, w)
end

# A fast continuous log(1 + x), x ≥ 0: exponent and mantissa m ∈ [1, 2), log m = 2 atanh((m-1)/(m+1)) by its series, plus a
# correction exact at m = 2 so that the approximation is continuous across the powers of 2 (error below 1e-7). It only
# positions a value on the grids of the tables: the interpolation stays continuous.
const _LOG2_RESIDUAL = let s = 1 / 3
    log(2.0) - 2 * (s + s^3 / 3 + s^5 / 5 + s^7 / 7 + s^9 / 9)
end
# the value of a number, without its derivatives: table indices only
@inline _pv(x::Real) = x
@inline _pv(x::ForwardDiff.Dual) = _pv(ForwardDiff.value(x))
# the fast logarithm of a ForwardDiff number: its value, and the exact derivative 1/(1 + x)
@inline _fastLog1p(x::ForwardDiff.Dual{Tg}) where {Tg} =
    ForwardDiff.Dual{Tg}(_fastLog1p(ForwardDiff.value(x)), ForwardDiff.partials(x) / (1 + ForwardDiff.value(x)))
@inline function _fastLog1p(x::Float64)
    y = 1.0 + x
    b = reinterpret(UInt64, y)
    e = Int((b >> 52) & 0x7ff) - 1023
    m = reinterpret(Float64, (b & 0x000fffffffffffff) | 0x3ff0000000000000)
    s = (m - 1) / (m + 1)
    s2 = s * s
    r = 2 * s * (1 + s2 * (1 / 3 + s2 * (1 / 5 + s2 * (1 / 7 + s2 / 9))))
    t = 3s
    t2 = t * t
    return e * 0.6931471805599453 + r + _LOG2_RESIDUAL * t * t2 * t2 * t2 * t2 * t2
end

# the table at ζ = log(1 + p/scale) (linear between the columns) and at X: the cell in X and its Hermite basis once
@inline function _shapeAt(t::_ShapeTable, ζ, X)
    nl = size(t.q, 2)
    nx = size(t.q, 1)
    l, a = 1, zero(ζ)                  # ζ may carry derivatives (ForwardDiff): through the weight a between the columns
    if nl > 1
        r = (ζ - t.ζ0) * t.invdζ
        if r >= nl - 1
            l = nl
        elseif r > 0
            l = unsafe_trunc(Int, _pv(r)) + 1
            a = r - (l - 1)
        end
    end
    l2 = a > 0 ? l + 1 : l
    @inbounds if X <= -t.xMax
        c1 = t.q[1, l] + (X + t.xMax) * t.m[1, l]
        c2 = t.q[1, l2] + (X + t.xMax) * t.m[1, l2]
        return max((1 - a) * c1 + a * c2, 0.0)
    elseif X >= t.xMax
        Δ = t.lΦ - logerfc(X / sqrt(2))
        return (1 - a) * (t.q[nx, l] + Δ * t.tail[l]) + a * (t.q[nx, l2] + Δ * t.tail[l2])
    end
    r = (X + t.xMax) * t.invh
    i = min(unsafe_trunc(Int, r), nx - 2) + 1
    s = r - (i - 1)
    cf = t.cf
    @inbounds c1 = cf[1, i, l] + s * (cf[2, i, l] + s * (cf[3, i, l] + s * cf[4, i, l]))
    @inbounds c2 = cf[1, i, l2] + s * (cf[2, i, l2] + s * (cf[3, i, l2] + s * cf[4, i, l2]))
    return max((1 - a) * c1 + a * c2, 0.0)
end
@inline _shape(t::_ShapeTable, p, X) = _shapeAt(t, _fastLog1p(max(p, 0.0) / t.scale), X)

## the table of the shape of χ²_δ(λ)/(δ + λ): columns in λ at nodes in δ, interpolated in log δ, cached by δ

const _CHISQ_LMAX = 1e4
const _CHISQ_TABLES = Dict{Float64,_ShapeTable}()
const _CHISQ_LOCK = ReentrantLock()
# quantiles of χ²_δ(λ), from its characteristic function (1 - 2iu)^{-δ/2} exp(iλu/(1 - 2iu)), exponential tail of rate 1/2
function _chisqQuantiles(δ, λ, ps)
    logChf(u) = (a = complex(1.0, -2u); -δ / 2 * log(a) + complex(0.0, λ * u) / a)
    G = _gridCDF(logChf, δ + λ, 0.5, width=26)
    # The grid distribution function of the sine transform has an absolute error of about 5e-9: in the left tail of a column
    # of small λ, where the density is tiny, the quantile is then wrong by up to 2e-4 (relative). For λ ≤ 300, all the
    # quantiles of the column are refined by Newton on the Poisson mixture of gamma laws, exact to 1e-15 (a few ms per
    # column), from the grid quantile. For larger λ, the grid quantiles are accurate to 3e-7 and there is no mass in the
    # first cells. One method per column: no switch within a column.
    λ <= _CHISQ_LSERIES || return [_quantile(G, p) for p in ps]
    return [_chisqSmallQuantile(δ, λ, p, max(_quantile(G, p), 1e-300)) for p in ps]
end
const _CHISQ_LSERIES = 300.0
const _CHISQ_NC, _CHISQ_NX, _CHISQ_XMAX = 192, 121, 4.5   # 96 columns bias case I of Andersen by -0.01 at τ = 1
_chisqζ() = range(0.0, log1p(_CHISQ_LMAX), length=_CHISQ_NC)
function _chisqExactTable(δ)
    λs = expm1.(_chisqζ())
    return _ShapeTable((l, ps) -> _chisqQuantiles(δ, λs[l], ps), δ .+ λs, 0.5, 1.0, _chisqζ(), _CHISQ_XMAX, _CHISQ_NX)
end
# the columns at the nodes δᵢ = 10^(i/8), built once on demand (about 0.8 s on one thread, the columns in parallel)
const _CHISQ_NPD = 8
const _CHISQ_IMIN, _CHISQ_IMAX = -24, 16
const _CHISQ_NODES = Dict{Int,Matrix{Float64}}()
# The nodes do not depend on the model: they are saved in the depot (scratchspaces/AQFED), written to a temporary file and
# renamed, and kept in memory only if the depot is not writable. Change _CHISQ_VERSION with the construction of the columns.
const _CHISQ_VERSION = 2
_chisqNodeFile(i) = joinpath(first(DEPOT_PATH), "scratchspaces", "AQFED",
    "chisq_v$(_CHISQ_VERSION)_$(_CHISQ_NC)x$(_CHISQ_NX)_$(_CHISQ_XMAX)_$(_CHISQ_LMAX)", "node_$(i).bin")
function _chisqNode(i)
    lock(_CHISQ_LOCK) do
        get!(_CHISQ_NODES, i) do
            file = _chisqNodeFile(i)
            q = Matrix{Float64}(undef, _CHISQ_NX, _CHISQ_NC)
            if isfile(file) && filesize(file) == sizeof(q)
                try
                    read!(file, q)
                    return q
                catch
                end
            end
            δ = exp10(i / _CHISQ_NPD)
            λs = expm1.(_chisqζ())
            q = _shapeColumns((l, ps) -> _chisqQuantiles(δ, λs[l], ps), δ .+ λs, _CHISQ_XMAX, _CHISQ_NX)
            try
                mkpath(dirname(file))
                tmp = tempname(dirname(file))
                write(tmp, q)
                mv(tmp, file, force=true)
            catch
            end
            q
        end
    end
end
# the table at δ: cubic Lagrange interpolation in log δ of the columns of the four nearest nodes, in the variable (δ/2) log q:
# near zero it is log p plus a smooth function of δ (the central law has F(x) ∝ x^{δ/2}), so that the near-atom of small δ
# does not move between the nodes, and in the bulk it is δ/2 times the smooth log q. Plain interpolation of q makes Kolmogorov
# distances up to 0.6 for δ < 0.1, and of q^{δ/2} amplifies the errors of the bulk by 2/δ. Exact at the nodes, continuous
# in δ. On the cases of Andersen, the prices move by less than 4e-4 from the exact table of δ, on the same random numbers. Outside the nodes [10^(-2.875), 10^(1.75)], the exact table of δ.
function _chisqSlice(δ)
    t = _CHISQ_NPD * log10(δ)
    i0 = floor(Int, t)
    (i0 - 1 < _CHISQ_IMIN || i0 + 2 > _CHISQ_IMAX) && return _chisqExactTable(δ)
    u = t - i0
    w = (-u * (u - 1) * (u - 2) / 6, (u + 1) * (u - 1) * (u - 2) / 2, -(u + 1) * u * (u - 2) / 2, (u + 1) * u * (u - 1) / 6)
    q = zeros(_CHISQ_NX, _CHISQ_NC)
    for (j, i) in enumerate(i0-1:i0+2)
        Q = _chisqNode(i)
        q .+= w[j] .* (exp10(i / _CHISQ_NPD) / 2) .* log.(max.(Q, 1e-300))
    end
    q .= exp.(q .* (2 / δ))
    for l in axes(q, 2)
        accumulate!(max, view(q, :, l), max.(view(q, :, l), 0.0))
    end
    λs = expm1.(_chisqζ())
    return _ShapeTable(q, [1 / (0.5 * (δ + λ)) for λ in λs], 1.0, _chisqζ(), _CHISQ_XMAX)
end
function _chisqTable(δ)
    key = round(δ, sigdigits=12)
    lock(_CHISQ_LOCK) do
        # about 2 ms per slice once the nodes exist (1.1 MB): a calibration that moves δ starts afresh past 32 slices
        haskey(_CHISQ_TABLES, key) || length(_CHISQ_TABLES) < 32 || empty!(_CHISQ_TABLES)
        get!(() -> _chisqSlice(δ), _CHISQ_TABLES, key)
    end
end
# Algorithmic differentiation (ForwardDiff). The table at δ is exact in λ (through ζ) and in X, and its dependence on δ is
# the central difference of the slices at δ(1 ± ε): with a dual δ, the value comes from W and the derivative in δ from
# (W(δ + h) - W(δ - h))/(2h), added to the derivative carried by λ and ζ. For a Float64 δ, Wm = Wp = W and no extra cost.
const _CHISQ_EPS = 1e-4
struct _ChisqAD
    W::_ShapeTable
    Wm::_ShapeTable
    Wp::_ShapeTable
    hδ::Float64
end
function _chisqAD(δ::Real)
    δv = Float64(_pv(δ))
    W = _chisqTable(δv)
    δ isa ForwardDiff.Dual || return _ChisqAD(W, W, W, 0.0)
    hδ = _CHISQ_EPS * δv
    return _ChisqAD(W, _chisqTable(δv - hδ), _chisqTable(δv + hδ), hδ)
end
@inline _chisqShape(t::_ChisqAD, δ::Real, λ, ζ, X) = _chisqShape(t.W, δ, λ, ζ, X)
@inline function _chisqShape(t::_ChisqAD, δ::ForwardDiff.Dual, λ, ζ, X)
    δv, λv, ζv = _pv(δ), _pv(λ), _pv(ζ)
    s = _chisqShape(t.W, δv, λ, ζ, X)
    d = (_chisqShape(t.Wp, δv + t.hδ, λv, ζv, X) - _chisqShape(t.Wm, δv - t.hδ, λv, ζv, X)) / (2t.hδ)
    return s + d * (δ - δv)
end
# the square root with a zero derivative at zero (√0 has an infinite derivative, multiplied by zero partials: NaN)
@inline _sqrtAD(x) = x > 0 ? sqrt(x) : zero(x)

# W(X; λ): beyond λMax, the last column with its deviation scaled by the coefficient of variation √(2(δ+2λ))/(δ+λ)
@inline function _chisqShape(t::_ShapeTable, δ, λ, ζ, X)     # ζ = log(1 + λ)
    if λ > _CHISQ_LMAX
        g = _shapeAt(t, Inf, X)
        r = sqrt((δ + 2λ) / (δ + 2_CHISQ_LMAX)) * (δ + _CHISQ_LMAX) / (δ + λ)
        return max(1 + (g - 1) * r, 0.0)
    end
    return _shapeAt(t, ζ, X)
end

struct CJCStep
    W::_ShapeTable             # V(T₂) / E[V(T₂)|v] = χ²_δ(λ)/(δ + λ), λ = v/vScale the noncentrality: the table of δ (_chisqTable)
    δ::Float64
    e::Float64                 # E[V(T₂)|v] = θ + (v - θ) e
    θ::Float64
    A::_ShapeTable             # X₁ / (s μ₁) on a grid of s
    B::_ShapeTable             # B / E[B] on a grid of z
    μ1::Float64
    yMean::_IntegratedVarianceMean   # E[B](z) = c0 + c1 E[η](z)
    cz::Float64
    vScale::Float64            # grid of the martingale correction: log(1 + v/vScale) uniform
    dζM::Float64
    logM::Vector{Float64}
    τ::Float64
end

@inline function _meanEta(m::_IntegratedVarianceMean, z)
    r = _fastLog1p(z) / m.h
    n = length(m.g)
    r >= n - 1 && return z / 2 - (2m.ν + 1) / 4 + (4m.ν^2 - 1) / (16z)
    i = unsafe_trunc(Int, r) + 1
    s = r - (i - 1)
    @inbounds return (1 - s) * m.g[i] + s * m.g[i+1]
end
@inline _meanB(m::_IntegratedVarianceMean, z) = m.c0 + m.c1 * _meanEta(m, z)

@inline _nextVarianceCJC(p::CJCStep, v, ζv, X) =
    (p.θ + (max(v, 0.0) - p.θ) * p.e) * _chisqShape(p.W, p.δ, max(v, 0.0) / p.vScale, ζv, X)

@inline function _cjcIntegratedVariance(p::CJCStep, v, w, Xa, Xb)
    s = v + w
    z = p.cz * sqrt(max(v * w, 0.0))
    Eη = _meanEta(p.yMean, z)
    return s * p.μ1 * _shape(p.A, s, Xa) + (p.yMean.c0 + p.yMean.c1 * Eη) * _shape(p.B, Eη, Xb)
end

@inline function _cjcLogM(p::CJCStep, ζv)
    n = length(p.logM)
    n == 1 && return p.logM[1]
    r = ζv / p.dζM
    r >= n - 1 && return p.logM[n]
    l = unsafe_trunc(Int, r) + 1
    a = r - (l - 1)
    @inbounds return (1 - a) * p.logM[l] + a * p.logM[l+1]
end

# log E[exp((κρ/σ - ρ²/2) y + ρ/σ (w - v - κθτ)) | v] under the scheme: Gauss-Hermite in Xᵥ, and in Xₐ, X_b separately
# (X₁ and B are independent given w)
function _cjcLogMartingaleFactor(p::CJCStep, κ, θ, σ, ρ, v; nx=96, ny=48)
    xa, wa = gausshermite(nx)
    xb, wb = gausshermite(ny)
    a = κ * ρ / σ - ρ^2 / 2
    M = 0.0
    for (x, α) in zip(xa, wa)
        w = _nextVarianceCJC(p, v, _fastLog1p(max(v, 0.0) / p.vScale), sqrt(2) * x)
        s = v + w
        z = p.cz * sqrt(max(v * w, 0.0))
        Eη = _meanEta(p.yMean, z)
        mA, mB = s * p.μ1, p.yMean.c0 + p.yMean.c1 * Eη
        EA = sum(β * exp(a * mA * _shape(p.A, s, sqrt(2) * b)) for (b, β) in zip(xb, wb)) / sqrt(π)
        EB = sum(β * exp(a * mB * _shape(p.B, Eη, sqrt(2) * b)) for (b, β) in zip(xb, wb)) / sqrt(π)
        M += α * exp(ρ / σ * (w - v - κ * θ * p.τ)) * EA * EB
    end
    return log(M / sqrt(π))
end

function precompute_scheme(method::CJC, model::HestonModel{T}, common::CommonSimData{T}) where {T}
    κ, θ, σ, ρ, v0 = Float64(model.κ), Float64(model.θ), Float64(model.σ), Float64(model.ρ), Float64(model.v0)
    t = common.genTimes
    vMax = maximum(_cirQuantile(κ, θ, σ, v0, ti, 0.9999) for ti in t[2:end])
    δ = 4κ * θ / σ^2
    # the tables of the integrated variance depend on the step length only: shared by the first step and the others
    yTables = Dict{Float64,Any}()
    function build(t1, t2)
        τ = t2 - t1
        e = exp(-κ * τ)
        x = κ * τ / 2
        sStar = (κ^2 + (2π / τ)^2) / (2σ^2)
        vScale = σ^2 * (1 - e) / (4κ * e)
        # V(T₂) | v: the shape depends on v through the noncentrality λ = v/vScale only, and on δ: the shared table of δ
        W = _chisqTable(δ)
        cz = 2κ / (σ^2 * sinh(x))
        yMean, μ1, A, B = get!(yTables, round(τ, sigdigits=12)) do
            yMean = _IntegratedVarianceMean(κ, θ, σ, τ, cz * 4vMax)
            μ1 = yMean.μ1
            # X₁: its coefficient of variation behaves like 1/√s: columns uniform in log s (log(1 + s/sScale) with a tiny sScale),
            # from s = 10⁻³ s₁ to 4 vMax, s₁ = 1/λ*₁ = σ²τ(κ²τ² + 4π²) / (16π²) where the first term has one jump on average
            sScale = 1e-4 * σ^2 * τ * (κ^2 * τ^2 + 4π^2) / (16π^2)
            ζA = range(log1p(10.0), log1p(4vMax / sScale), length=method.nS)
            sGrid = sScale .* expm1.(ζA)
            qA(l, ps) = (F = _gridCDF(u -> _logChfX1(u, κ, σ, τ, sGrid[l]), sGrid[l] * μ1, sStar); [_quantile(F, p) for p in ps])
            A = _ShapeTable(qA, sGrid .* μ1, sStar, sScale, ζA, method.xMax, method.nX)
            # B: the mixture of B changes with the law of η ~ Bessel(ν, z). E[B] = δμ₂ + 4μ₂ E[η]: the shape moves from X₂ to the
            # mixture at E[η] ~ δ/4. Columns uniform in log(1 + 4E[η]/δ), from 0 to E[η] at z = 4 cz vMax, their z by bisection
            Eη(z) = _meanEta(yMean, z)
            zTop = 4cz * vMax
            scaleB = δ / 4
            ζB = range(0, log1p(Eη(zTop) / scaleB), length=method.nZ)
            zGrid = map(ζB) do ζ
                target = scaleB * expm1(ζ)
                lo, hi = 0.0, zTop
                for _ in 1:100
                    mid = (lo + hi) / 2
                    Eη(mid) < target ? (lo = mid) : (hi = mid)
                end
                (lo + hi) / 2
            end
            mB = [_meanB(yMean, z) for z in zGrid]
            qB(l, ps) = (F = _gridCDF(u -> _logChfB(u, κ, θ, σ, τ, zGrid[l]), mB[l], sStar); [_quantile(F, p) for p in ps])
            B = _ShapeTable(qB, mB, sStar, scaleB, ζB, method.xMax, method.nX)
            (yMean, μ1, A, B)
        end
        nM = t1 == 0 ? 1 : 24
        dζM = log1p(vMax / vScale) / max(nM - 1, 1)
        p = CJCStep(W, δ, e, θ, A, B, μ1, yMean, cz, vScale, dζM, zeros(nM), τ)
        if method.martingale
            vs = t1 == 0 ? [v0] : vScale .* expm1.(dζM .* (0:nM-1))
            for (j, vj) in enumerate(vs)
                lm = _cjcLogMartingaleFactor(p, κ, θ, σ, ρ, vj)
                isfinite(lm) || throw(DomainError(lm, "CJC: infinite martingale factor at v = $vj"))
                p.logM[j] = lm
            end
        end
        return p
    end
    key(dim) = t[dim] == 0 ? (0, dim) : (1, round(t[dim+1] - t[dim], sigdigits=12))
    keys = [key(dim) for dim in 1:common.nSteps]
    first = unique(i -> keys[i], 1:common.nSteps)
    built = [build(t[first[i]], t[first[i]+1]) for i in eachindex(first)]
    index = Dict(keys[d] => i for (i, d) in enumerate(first))
    return [built[index[keys[dim]]] for dim in 1:common.nSteps]
end

struct CJCState{T,PV}
    logpathValues::Vector{T}
    v::Vector{T}
    obsPath::Matrix{T}
    payoffValues::PV
    zv::Vector{Float64}
    za::Vector{Float64}
    zb::Vector{Float64}
    zx::Vector{Float64}
end
init_scheme_state(::CJC, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} =
    CJCState(Vector{T}(undef, nSim), Vector{T}(undef, nSim), Matrix{T}(undef, nSim, nObs), _allocate_payoff_values(payoff, nSim),
        Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim))

@inline function reset_state!(st::CJCState, model::HestonModel, lnf0)
    fill!(st.logpathValues, lnf0)
    fill!(st.v, model.v0)
    return nothing
end

function load_step_variates!(st::CJCState, ::CJC, rng, start::Int, dim::Int, common::CommonSimData, withBB::Bool, bb, cache)
    d = 4 * (dim - 1)
    for (k, z) in enumerate((st.zv, st.za, st.zb, st.zx))
        skipTo!(rng, d + k, start, length(z))
        nextn!(rng, d + k, z)
    end
    return nothing
end

function step!(st::CJCState{T}, method::CJC, model::HestonModel{T}, common::CommonSimData{T}, steps::Vector{CJCStep}, dim::Int) where {T}
    p = steps[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    κ, θ, σ, ρ = model.κ, model.θ, model.σ, model.ρ
    ρBar = common.ρBar
    c1 = κ * ρ / σ - 1 / 2
    c2 = ρ / σ
    c3 = κ * θ * p.τ
    @inbounds for n in eachindex(st.v)
        v = st.v[n]
        ζv = _fastLog1p(max(v, zero(T)) / p.vScale)
        w = _nextVarianceCJC(p, v, ζv, st.zv[n])
        y = _cjcIntegratedVariance(p, v, w, st.za[n], st.zb[n])
        st.logpathValues[n] += lndrift - _cjcLogM(p, ζv) + c1 * y + c2 * (w - v - c3) + ρBar * sqrt(y) * st.zx[n]
        st.v[n] = w
    end
    return nothing
end
