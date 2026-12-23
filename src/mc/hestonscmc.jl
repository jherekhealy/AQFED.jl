# The stochastic collocation Monte Carlo sampler (SCMC) of Grzelak, Witteveen, Suárez-Taboada and Oosterlee (2019) for
# the Heston model: the exact simulation of Broadie and Kaya on long steps, where the expensive inversions of the law of
# the integrated variance are replaced by polynomials in a standard normal variable.
#
# On the step from T₁ to T₂, with τ = T₂ - T₁, the variance v = V(T₁) and Xᵥ, Xᵧ, Xₓ independent standard normal:
#   w = V(T₂) | v    E[w|v] W(Xᵥ, v), W the quantile F⁻¹_{V(T₂)|v}(Φ(x)) divided by its mean, tabulated on a grid of x and
#                    of v uniform in log(1 + λ), λ = v / vScale the noncentrality of the χ² law (whose shape depends on v
#                    through λ only, and changes at v ~ σ²τ/4 on short steps): monotone cubic in x, linear in log(1 + λ).
#                    The mean is exact, w ≥ 0 and nondecreasing in Xᵥ. (A polynomial in x does not converge when
#                    4κθ/σ² ≪ 1: the quantile is almost zero up to the median, then steep.)
#   y = ∫ V | v, w   E[y|v,w] Σⱼ Σₖ ℓⱼ(√v) ℓₖ(√w) exp(Lⱼₖ(Xᵧ)), Lⱼₖ the polynomial Σᵢ ℓᵢ(s Xᵧ) log(F⁻¹_{Y|vⱼ,wₖ}(Φ(xᵢ/s)) / E[y|vⱼ,wₖ])
#                    up to the last node, a monotone cubic through exact log-quantiles in the right tail (the law of
#                    ∫V has an exponential tail which carries a large part of its mean), the exponential tail of rate s*
#                    beyond the last tail point (so that E[exp(c y)] stays finite for c < s*, needed by the martingale
#                    correction when ρ > 0), the tangent in the left tail. Beyond the grids in v and w, the weights of
#                    the last points.
#                    E[y|v,w] is the closed form of Glasserman and Kim (2011), with a tabulated Bessel ratio: the
#                    conditional mean is exact for all v, w, and the polynomials in √v, √w only carry the shape.
#   ln S(T₂) = ln S(T₁) + ln F(T₂)/F(T₁) - log M(v) + (κρ/σ - 1/2) y + ρ/σ (w - v - κθτ) + √((1-ρ²) y) Xₓ
# xᵢ are the Gauss-Hermite nodes of the standard normal law, s ≥ 1 the stretching of the grid (s = xₙ / Φ⁻¹(q) for the
# quantile limit q), vⱼ and wₖ Chebyshev-Lobatto points in √v on [0, √F⁻¹(q)] of the law of the variance at the dates
# (common to all the dates, so that steps of equal length share their tables). The paper interpolates y (not log y)
# in Xᵧ, and w by a polynomial in Xᵥ, on Gauss quadrature points of V(T₁) and V(T₂) (momentGrid=true, wTable=false,
# logY=false). The polynomial in Xᵧ is used where all of them are nondecreasing. log M(v), the martingale correction,
# is the log of E[S(T₂)/S(T₁)] F(T₁)/F(T₂) under the scheme, computed by quadrature at the points vⱼ, interpolated by
# the same polynomial in √v. The law of ∫V | v, w is inverted on [0, U] with U = m + 14 max(sd, 1/s*), where s* is the
# exponential rate of its tail. exactMoments=false is the previous version: a table of w uniform in √v, linear in v,
# scaled to the mean, and no scaling of y, biased on many short steps.
# The number of inversions per step is N_V² N_Y + N_V² nTail, whatever the number of paths. On the first step
# V(T₁) = V(0) is known.

import Distributions: NoncentralChisq, Chisq, quantile
import FastGaussQuadrature: gausshermite
import SpecialFunctions: besselix, logerfc
import AQFED.Math: norminv, normcdf
import LinearAlgebra: cholesky, Symmetric, SymTridiagonal, eigvals

export SCMC

"""
    SCMC(; nV=7, nY=8, qY=0.995, qGrid=0.999, martingale=true)

Stochastic collocation Monte Carlo sampler of Grzelak et al. (2019) for the Heston model, with the changes for its
robustness described in hestonscmc.jl: `nV` points for the variance at each date, `nY` collocation points for the
integrated variance, `qY` the quantile limit of the stretched grid of the normal variable (0: not stretched), `qGrid`
the quantile of the law of the variance at the end of the grid, `martingale` the martingale correction.
The steps are long: use a time-step size larger than the observation periods so that the grid is made of the
observation dates. `momentGrid=true, wTable=false, commonGrid=false, martingale=false, logY=false` (with `qV`) is the
scheme of the paper, biased when 4κθ/σ² ≪ 1 and on several steps. `nTail` exact log-quantiles tabulate the right tail of
∫V, up to the normal quantile `xTail`.
"""
struct SCMC <: PathGenerator
    nV::Int
    nY::Int
    qV::Float64
    qY::Float64
    qGrid::Float64
    momentGrid::Bool
    commonGrid::Bool
    monotone::Bool
    wTable::Bool
    martingale::Bool
    nTail::Int
    xTail::Float64
    logY::Bool
    exactMoments::Bool
    withBB::Bool
end
SCMC(; nV::Int=7, nY::Int=8, qV::Real=0.995, qY::Real=(nY > 5 ? 0.995 : 0.0), qGrid::Real=0.999, momentGrid::Bool=false, commonGrid::Bool=true, monotone::Bool=false,
    wTable::Bool=true, martingale::Bool=true, nTail::Int=8, xTail::Real=4.5, logY::Bool=true, exactMoments::Bool=true, withBB::Bool=false) =
    withBB ? throw(ArgumentError("SCMC: no Brownian bridge")) : SCMC(nV, nY, Float64(qV), Float64(qY), Float64(qGrid), momentGrid, commonGrid, monotone, wTable, martingale, nTail, Float64(xTail), logY, exactMoments, false)

variatesPerStep(::HestonModel, ::SCMC) = 3
bbcachetype(::SCMC) = Vector{Float64}

# ---- collocation points ----

# nodes of the standard normal law (probabilists' Gauss-Hermite) and the stretching factor of the quantile limit q
function _normalNodes(n::Int, q::Float64)
    x = gausshermite(n)[1] .* sqrt(2.0)
    s = (q > 0 && n > 1) ? max(1.0, x[end] / norminv(q)) : 1.0
    return x, s
end

# raw moments E[ξᵏ], k = 0..m, of ξ ~ χ²(d, λ), from the cumulants κₙ = 2ⁿ⁻¹ (n-1)! (d + nλ)
function _ncx2Moments(d, λ, m::Int)
    T = BigFloat
    κ = [T(2)^(n - 1) * factorial(big(n - 1)) * (T(d) + n * T(λ)) for n in 1:m]
    μ = zeros(T, m + 1)
    μ[1] = 1
    for n in 1:m
        μ[n+1] = sum(binomial(big(n - 1), big(k - 1)) * κ[k] * μ[n-k+1] for k in 1:n)
    end
    return μ
end

# Gauss quadrature nodes of a law from its moments μ₀..μ₂ₙ (Golub-Welsch through the Cholesky factor of the Hankel
# matrix, in extended precision: the moments of a law with a heavy tail make it ill-conditioned)
function _nodesFromMoments(μ::Vector{BigFloat}, n::Int)
    M = [μ[i+j-1] for i in 1:n+1, j in 1:n+1]
    R = cholesky(Symmetric(M)).U
    α = zeros(BigFloat, n)
    β = zeros(BigFloat, n - 1)
    for j in 1:n
        α[j] = R[j, j+1] / R[j, j] - (j > 1 ? R[j-1, j] / R[j-1, j-1] : 0)
        j < n && (β[j] = R[j+1, j+1] / R[j, j])
    end
    return sort(Float64.(eigvals(SymTridiagonal(Float64.(α), Float64.(β)))))
end

# V(t) | V(0) = c χ²(d, λ) with c = σ²(1 - e^{-κt})/(4κ), d = 4κθ/σ², λ = 4κ e^{-κt} V(0) / (σ²(1 - e^{-κt}))
_cirScale(κ, σ, t) = σ^2 * (-expm1(-κ * t)) / (4κ)
_cirNonCentrality(κ, σ, t, v) = 4κ * exp(-κ * t) * v / (σ^2 * (-expm1(-κ * t)))

function _varianceNodes(κ, θ, σ, v0, t, n::Int)
    c = _cirScale(κ, σ, t)
    return c .* _nodesFromMoments(_ncx2Moments(4κ * θ / σ^2, _cirNonCentrality(κ, σ, t, v0), 2n), n)
end

function _cirQuantile(κ, θ, σ, v, τ, p)
    d = 4κ * θ / σ^2
    λ = _cirNonCentrality(κ, σ, τ, v)
    law = λ > 0 ? NoncentralChisq(d, λ) : Chisq(d)
    return _cirScale(κ, σ, τ) * quantile(law, p)
end

# ---- integrated variance given the end points (Broadie and Kaya 2006) ----

# log of the characteristic function of ∫_t^{t+τ} V given V(t) = v, V(t+τ) = w, continuous in u:
# Φ(u) = (z/z₀)^{ν+1} exp((v+w)/σ² (κ coth(κτ/2) - γ coth(γτ/2))) S(z²)/S(z₀²), γ = √(κ² - 2σ²iu), ν = 2κθ/σ² - 1,
# z = 4γ√(vw) e^{-γτ/2}/(σ²(1 - e^{-γτ})), z₀ the same with κ, and S(z²) = I_ν(z)/(z/2)^ν entire.
function _logChfIntegratedVariance(u, κ, θ, σ, v, w, τ)
    ν = 2κ * θ / σ^2 - 1
    γ = sqrt(complex(κ^2, -2σ^2 * u))
    logRatio = log(γ) - log(κ) - (γ - κ) * τ / 2 + log(-expm1(-κ * τ)) - log(1 - exp(-γ * τ))
    e = (v + w) / σ^2 * (κ * coth(κ * τ / 2) - γ * coth(γ * τ / 2))
    r = (ν + 1) * logRatio + e
    if v * w > 0
        z = 4γ * sqrt(v * w) * exp(-γ * τ / 2) / (σ^2 * (1 - exp(-γ * τ)))
        z0 = 4κ * sqrt(v * w) * exp(-κ * τ / 2) / (σ^2 * (-expm1(-κ * τ)))
        logS(x) = log(besselix(ν, x)) + abs(real(x)) - ν * log(x / 2)
        r += logS(z) - logS(complex(z0))
    end
    return r
end

# distribution function of the integrated variance on [0, U]: F(x) = hx/π + 2/π Σⱼ sin(hjx)/j Re Φ(hj), h = π/U
struct _IntegratedVarianceCDF
    h::Float64
    U::Float64
    re::Vector{Float64}    # Re Φ(hj) / j
end
function _IntegratedVarianceCDF(κ, θ, σ, v, w, τ; tol=1e-10, jmax=20000)
    # mean and variance from the cumulants: derivatives of log Φ at 0
    # log Φ(δ) ≈ i m δ - var δ²/2 for a small δ, relative to the scale of the integrated variance
    δ = 1e-3 / (max((v + w) / 2, θ) * τ)
    l1 = _logChfIntegratedVariance(δ, κ, θ, σ, v, w, τ)
    m = imag(l1) / δ
    var = max(-2 * real(l1) / δ^2, (0.05 * m)^2)
    # the moment generating function is finite up to s* = (κ² + (2π/τ)²)/(2σ²): exponential tail of rate s*
    sStar = (κ^2 + (2π / τ)^2) / (2σ^2)
    U = m + 14 * max(sqrt(var), 1 / sStar)
    h = π / U
    re = Float64[]
    for j in 1:jmax
        φ = exp(_logChfIntegratedVariance(h * j, κ, θ, σ, v, w, τ))
        push!(re, real(φ) / j)
        abs(φ) / j < tol * π / 2 && break
    end
    return _IntegratedVarianceCDF(h, U, re)
end
function (F::_IntegratedVarianceCDF)(x)
    s = F.h * x / π
    f = F.h / π
    @inbounds for j in eachindex(F.re)
        sj, cj = sincos(F.h * j * x)
        s += 2 / π * sj * F.re[j]
        f += 2 / π * F.h * j * cj * F.re[j]
    end
    return s, f
end
# quantile by Newton steps safeguarded by bisection on [0, U]
function _quantile(F::_IntegratedVarianceCDF, p; tol=1e-12)
    a, b = 0.0, F.U
    x = F.U / 4
    for _ in 1:200
        s, f = F(x)
        s < p ? (a = x) : (b = x)
        xn = f > 0 ? x - (s - p) / f : (a + b) / 2
        (xn <= a || xn >= b) && (xn = (a + b) / 2)
        abs(xn - x) < tol * max(1.0, x) && return xn
        x = xn
    end
    return x
end

# ---- the scheme in the step! interface ----

struct _BarycentricNodes
    x::Vector{Float64}
    λ::Vector{Float64}
end
_BarycentricNodes(x::Vector{Float64}) = _BarycentricNodes(x, [1 / prod((x[i] - x[j] for j in eachindex(x) if j != i); init=1.0) for i in eachindex(x)])

# the Lagrange basis at z in ℓ
@inline function _lagrange!(ℓ, b::_BarycentricNodes, z)
    n = length(b.x)
    n == 1 && (ℓ[1] = 1.0; return ℓ)
    @inbounds for i in 1:n
        if z == b.x[i]
            fill!(ℓ, 0.0)
            ℓ[i] = 1.0
            return ℓ
        end
    end
    L = 1.0
    @inbounds for i in 1:n
        L *= z - b.x[i]
    end
    @inbounds for i in 1:n
        ℓ[i] = L * b.λ[i] / (z - b.x[i])
    end
    return ℓ
end

# derivative of the Lagrange basis at z (precomputation only)
function _lagrangeDerivative(b::_BarycentricNodes, z)
    n = length(b.x)
    d = zeros(n)
    n == 1 && return d
    m = findfirst(==(z), b.x)
    if m === nothing
        ℓ = _lagrange!(zeros(n), b, z)
        for i in 1:n
            d[i] = ℓ[i] * sum(1 / (z - b.x[k]) for k in 1:n if k != i)
        end
    else
        for i in 1:n
            i != m && (d[i] = b.λ[i] / b.λ[m] / (z - b.x[i]))
        end
        d[m] = -sum(d)
    end
    return d
end

# A Lagrange polynomial in the standard normal variable, evaluated at s X: used on the range [zL, zR] of the nodes where
# all the polynomials of the table are nondecreasing, continued by its tangent outside.
struct _NormalBasis
    b::_BarycentricNodes
    s::Float64
    zL::Float64
    zR::Float64
    ℓL::Vector{Float64}
    dL::Vector{Float64}
    ℓR::Vector{Float64}
    dR::Vector{Float64}
end
function _NormalBasis(x::Vector{Float64}, s::Float64, columns::AbstractMatrix; tangent=true, m=200)
    b = _BarycentricNodes(x)
    tangent || return _NormalBasis(b, s, -Inf, Inf, zeros(length(x)), zeros(length(x)), zeros(length(x)), zeros(length(x)))
    # the range of the nodes where all the columns g(z) = Σᵢ cᵢ ℓᵢ(z) are nondecreasing, from the middle outwards
    slope(z) = minimum(_lagrangeDerivative(b, z)' * columns)
    # first point where the slope becomes negative, refined by bisection so that it moves continuously with the tables
    function firstNegative(zEnd)
        zs = range(0, zEnd, length=m)
        for i in 2:m
            if slope(zs[i]) < 0
                lo, hi = zs[i-1], zs[i]
                for _ in 1:40
                    mid = (lo + hi) / 2
                    slope(mid) < 0 ? (hi = mid) : (lo = mid)
                end
                return lo
            end
        end
        return zEnd
    end
    zR, zL = firstNegative(x[end]), firstNegative(x[1])
    return _NormalBasis(b, s, zL, zR, _lagrange!(zeros(length(x)), b, zL), _lagrangeDerivative(b, zL),
        _lagrange!(zeros(length(x)), b, zR), _lagrangeDerivative(b, zR))
end
@inline function _basis!(ℓ, nb::_NormalBasis, X)
    z = nb.s * X
    if z < nb.zL
        @inbounds for i in eachindex(ℓ)
            ℓ[i] = nb.ℓL[i] + (z - nb.zL) * nb.dL[i]
        end
    elseif z > nb.zR
        @inbounds for i in eachindex(ℓ)
            ℓ[i] = nb.ℓR[i] + (z - nb.zR) * nb.dR[i]
        end
    else
        _lagrange!(ℓ, nb.b, z)
    end
    return ℓ
end

# A Lagrange polynomial in √v on a grid of the variance. Beyond the last point, the basis is the one of the last point and
# _basis! returns the excess v - v_N, for a linear continuation in v (with the derivative weights dN).
struct _VarianceBasis
    b::_BarycentricNodes       # points in √v
    v::Vector{Float64}         # the points in v
    dN::Vector{Float64}        # derivative of the basis in v at the last point
end
function _VarianceBasis(v::Vector{Float64})
    u = sqrt.(v)
    b = _BarycentricNodes(u)
    dN = length(v) == 1 ? zeros(1) : _lagrangeDerivative(b, u[end]) ./ (2u[end])
    return _VarianceBasis(b, v, dN)
end
@inline function _basis!(ℓ, vb::_VarianceBasis, v)
    n = length(ℓ)
    n == 1 && (ℓ[1] = 1.0; return 0.0)
    vN = vb.v[end]
    if v > vN
        fill!(ℓ, 0.0)
        ℓ[n] = 1.0
        return v - vN
    end
    _lagrange!(ℓ, vb.b, sqrt(max(v, 0.0)))
    return 0.0
end

# The map Xᵥ, v -> V(T₂): the quantiles F⁻¹_{V(T₂)|v}(Φ(x)) on a uniform grid of x in [-xMax, xMax] and of √v in
# [0, √F⁻¹_{V(T₁)}(q)], monotone cubic (PCHIP) in x, linear in v (the conditional mean is linear in v), linear in x and v
# beyond the grid. The weights in v are nonnegative, so that w is nondecreasing in Xᵥ and nonnegative. The inversions of the noncentral χ² law are cheap.
struct _VarianceTable
    xMax::Float64
    h::Float64
    du::Float64                # 0 when V(T₁) = V(0) is known
    u::Vector{Float64}
    q::Matrix{Float64}         # [i, j] quantile at xᵢ, uⱼ (standardized: (quantile - mean) / standard deviation)
    m::Matrix{Float64}         # PCHIP slopes in x
    standardized::Bool         # w = E[w|v] + sd[w|v] R(x, v), R interpolated linearly in log(1 + v / vScale)
    vScale::Float64            # > 0: columns uniform in log(1 + λ), λ = v / vScale the noncentrality, else uniform in √v
    e::Float64                 # e^{-κτ}
    θ::Float64
    a2::Float64                # Var[w|v] = a2 v + b2
    b2::Float64
end
function _VarianceTable(κ, θ, σ, v::Vector{Float64}, τ; xMax=6.0, nx=49, vScale=0.0)
    x = range(-xMax, xMax, length=nx)
    q = [_cirQuantile(κ, θ, σ, vj, τ, normcdf(xi)) for xi in x, vj in v]
    h = step(x)
    m = similar(q)
    for j in axes(q, 2)
        Δ = diff(q[:, j]) ./ h
        m[1, j], m[end, j] = Δ[1], Δ[end]
        for i in 2:nx-1
            m[i, j] = Δ[i-1] * Δ[i] > 0 ? 2 / (1 / Δ[i-1] + 1 / Δ[i]) : 0.0
        end
    end
    u = vScale > 0 ? log1p.(v ./ vScale) : sqrt.(v)
    e = exp(-κ * τ)
    return _VarianceTable(xMax, h, length(u) > 1 ? u[2] - u[1] : 0.0, u, q, m, false, vScale, e, θ, σ^2 * e * (1 - e) / κ, θ * σ^2 * (1 - e)^2 / (2κ))
end
@inline function _column(t::_VarianceTable, j::Int, X)
    nx = size(t.q, 1)
    @inbounds if X <= -t.xMax
        return t.q[1, j] + (X + t.xMax) * t.m[1, j]
    elseif X >= t.xMax
        return t.q[nx, j] + (X - t.xMax) * t.m[nx, j]
    end
    r = (X + t.xMax) / t.h
    i = min(unsafe_trunc(Int, r), nx - 2) + 1
    s = r - (i - 1)
    s1 = 1 - s
    @inbounds return (1 + 2s) * s1^2 * t.q[i, j] + s^2 * (3 - 2s) * t.q[i+1, j] + t.h * s * s1 * (s1 * t.m[i, j] - s * t.m[i+1, j])
end
@inline function _variance(t::_VarianceTable, v, X)
    nu = length(t.u)
    if t.standardized
        vp = max(v, 0.0)
        mean, sd = t.θ + (vp - t.θ) * t.e, sqrt(t.a2 * vp + t.b2)
        nu == 1 && return mean * _column(t, 1, X)
        u = t.vScale > 0 ? log1p(vp / t.vScale) : sqrt(vp)
        u >= t.u[nu] && return mean * _column(t, nu, X)
        j = min(unsafe_trunc(Int, u / t.du), nu - 2) + 1
        s = (u - t.u[j]) / t.du
        return mean * ((1 - s) * _column(t, j, X) + s * _column(t, j + 1, X))
    end
    nu == 1 && return _column(t, 1, X)
    u = sqrt(max(v, 0.0))
    if u >= t.u[nu]
        a, b = _column(t, nu - 1, X), _column(t, nu, X)
        return b + (v - t.u[nu]^2) * (b - a) / (t.u[nu]^2 - t.u[nu-1]^2)
    end
    j = min(unsafe_trunc(Int, u / t.du), nu - 2) + 1
    s = (v - t.u[j]^2) / (t.u[j+1]^2 - t.u[j]^2)
    return (1 - s) * _column(t, j, X) + s * _column(t, j + 1, X)
end

# The right tail of the map of y: log-quantiles at points of Xᵧ from the last node X₀ (where the polynomial stops) to
# X₀ + (n-1) h, monotone cubic in Xᵧ, the exponential tail of rate s* beyond. The tangent of the polynomial in log y gives a lognormal tail, while the
# law of ∫V has an exponential tail which carries a large part of the mean when the Feller condition is violated.
struct _TailTable
    X0::Float64
    h::Float64
    L::Array{Float64,3}        # [i, j, k] log-quantile at X₀ + (i-1) h, at (vⱼ, wₖ)
    m::Array{Float64,3}        # PCHIP slopes in Xᵧ
    invS::Array{Float64,2}     # [j, k] 1 / (s* E[y|vⱼ,wₖ]) (1 / s* without the scaling by the mean)
end
function _pchipSlopes(y::AbstractVector, h)
    n = length(y)
    Δ = diff(y) ./ h
    m = similar(y)
    m[1], m[n] = Δ[1], Δ[end]
    for i in 2:n-1
        m[i] = Δ[i-1] * Δ[i] > 0 ? 2 / (1 / Δ[i-1] + 1 / Δ[i]) : 0.0
    end
    return m
end

# The exact conditional mean of ∫V given V(T₁) = v, V(T₂) = w (Glasserman and Kim 2011):
# (v + w) μ₁ + δ μ₂ + 4 μ₂ E[η], with E[η] = z I_{ν+1}(z) / (2 I_ν(z)), z = 2κ √(vw) / (σ² sinh(κτ/2)), δ = 4κθ/σ², ν = δ/2 - 1,
# μ₁ = coth(κτ/2)/κ - τ/(2 sinh²(κτ/2)), μ₂ = σ²/(4κ²) (κτ coth(κτ/2) - 2). E[η] tabulated in log(1 + z), asymptotic beyond.
struct _IntegratedVarianceMean
    μ1::Float64
    c0::Float64                # δ μ₂
    c1::Float64                # 4 μ₂
    cz::Float64
    ν::Float64
    h::Float64
    g::Vector{Float64}         # E[η] at log(1 + z) = (i-1) h
end
function _IntegratedVarianceMean(κ, θ, σ, τ, zMax; n=1024)
    δ = 4κ * θ / σ^2
    ν = δ / 2 - 1
    x = κ * τ / 2
    μ1 = coth(x) / κ - τ / (2 * sinh(x)^2)
    μ2 = σ^2 / (4κ^2) * (κ * τ * coth(x) - 2)
    h = log1p(zMax) / (n - 1)
    g = [(z = expm1((i - 1) * h); z > 0 ? z / 2 * besselix(ν + 1, z) / besselix(ν, z) : 0.0) for i in 1:n]
    return _IntegratedVarianceMean(μ1, δ * μ2, 4μ2, 2κ / (σ^2 * sinh(x)), ν, h, g)
end
@inline function (m::_IntegratedVarianceMean)(v, w)
    z = m.cz * sqrt(max(v * w, 0.0))
    r = log1p(z) / m.h
    n = length(m.g)
    Eη = if r >= n - 1
        z / 2 - (2m.ν + 1) / 4 + (4m.ν^2 - 1) / (16z)
    else
        i = unsafe_trunc(Int, r) + 1
        s = r - (i - 1)
        @inbounds (1 - s) * m.g[i] + s * m.g[i+1]
    end
    return (v + w) * m.μ1 + m.c0 + m.c1 * Eη
end

struct SCMCStep
    wTable::_VarianceTable     # the map of V(T₂) (wTable = true)
    xV::_NormalBasis           # the polynomial in Xᵥ (wTable = false: the collocation of the paper)
    xY::_NormalBasis           # the polynomial in Xᵧ
    v::_VarianceBasis          # points of V(T₁) of the polynomials (V(0) on the first step)
    w::_VarianceBasis          # points of V(T₂)
    tabV::Matrix{Float64}      # [i, j]: F⁻¹_{V(T₂)|vⱼ}(Φ(xᵢ/sV))
    tabY::Array{Float64,3}     # [i, j, k]: log F⁻¹_{Y|vⱼ,wₖ}(Φ(xᵢ/sY))
    logM::Vector{Float64}      # martingale correction at the points vⱼ
    tail::_TailTable
    logY::Bool
    yMean::_IntegratedVarianceMean
    scaleY::Bool               # y = E[y|v,w] Σⱼ Σₖ ℓⱼ ℓₖ exp(Lⱼₖ - log E[y|vⱼ,wₖ])
    τ::Float64
end

@inline function _nextVariance(p::SCMCStep, wTable::Bool, ℓx, ℓv, Δv, v, Xv)
    wTable && return max(_variance(p.wTable, v, Xv), 0.0)
    _basis!(ℓx, p.xV, Xv)
    w = 0.0
    @inbounds for j in eachindex(ℓv), i in eachindex(ℓx)
        w += p.tabV[i, j] * ℓx[i] * (ℓv[j] + Δv * p.v.dN[j])
    end
    return max(w, 0.0)
end

# y: for each point (vⱼ, wₖ), the exponential of the polynomial in Xᵧ of the log-quantiles, combined by the polynomial in
# √v and √w, continued linearly in v and w beyond the grids (constant shape with the exact mean, scaleY)
@inline function _integratedVariance(p::SCMCStep, ℓy, ℓv, Δv, v, ℓw, w, Xy)
    Δw = _basis!(ℓw, p.w, w)
    # with the exact conditional mean, the shape is kept constant beyond the grids (the mean carries the growth)
    p.scaleY && (Δw = 0.0; Δv = 0.0)
    t = p.tail
    inTail = Xy > t.X0
    if inTail
        nt = size(t.L, 1)
        r = (Xy - t.X0) / t.h
        it = min(unsafe_trunc(Int, r), nt - 2) + 1
        st = min(r - (it - 1), 1.0)
        # beyond the last point, the exponential tail of rate s*: y = y_N + (log Φ̄(X_N) - log Φ̄(X)) / s*, so that
        # E[exp(c y)] is finite for c < s* as for the exact law (a log-linear continuation would make it infinite)
        XN = t.X0 + (nt - 1) * t.h
        Δtail = Xy > XN ? logerfc(XN / sqrt(2)) - logerfc(Xy / sqrt(2)) : 0.0
        st1 = 1 - st
        h00, h01 = (1 + 2st) * st1^2, st^2 * (3 - 2st)
        h10, h11 = t.h * st * st1^2, -t.h * st^2 * st1
    else
        _basis!(ℓy, p.xY, Xy)
    end
    y = 0.0
    @inbounds for k in eachindex(ℓw)
        ck = ℓw[k] + Δw * p.w.dN[k]
        ck == 0 && continue
        for j in eachindex(ℓv)
            c = (ℓv[j] + Δv * p.v.dN[j]) * ck
            c == 0 && continue
            L = 0.0
            if inTail
                L = h00 * t.L[it, j, k] + h01 * t.L[it+1, j, k] + h10 * t.m[it, j, k] + h11 * t.m[it+1, j, k]
                if Δtail > 0
                    y += c * (exp(L) + Δtail * t.invS[j, k])
                    continue
                end
            else
                for i in eachindex(ℓy)
                    L += p.tabY[i, j, k] * ℓy[i]
                end
            end
            y += c * (p.logY ? exp(L) : L)
        end
    end
    p.scaleY && (y *= p.yMean(v, w))
    return max(y, 0.0)
end

# log E[S(T₂)/S(T₁) F(T₁)/F(T₂) | v] under the scheme, by Gauss-Hermite quadrature in Xᵥ and Xᵧ
function _logMartingaleFactor(p::SCMCStep, wTable::Bool, κ, θ, σ, ρ, v; nx=96, ny=48)
    xa, wa = gausshermite(nx)
    xb, wb = gausshermite(ny)
    ℓx, ℓy, ℓv, ℓw = zeros(length(p.xV.b.x)), zeros(length(p.xY.b.x)), zeros(length(p.v.v)), zeros(length(p.w.v))
    Δv = _basis!(ℓv, p.v, v)
    M = 0.0
    for (a, α) in zip(xa, wa)
        w = _nextVariance(p, wTable, ℓx, ℓv, Δv, v, sqrt(2) * a)
        for (b, β) in zip(xb, wb)
            y = _integratedVariance(p, ℓy, ℓv, Δv, v, ℓw, w, sqrt(2) * b)
            M += α * β * exp((κ * ρ / σ - ρ^2 / 2) * y + ρ / σ * (w - v - κ * θ * p.τ))
        end
    end
    return log(M / π)
end

# exact mean and variance of ∫V given V(T₁) = v, V(T₂) = w, from the characteristic function near 0:
# log Φ(δ) = i m δ - s² δ²/2 + O(δ³)
function _integratedVarianceMoments(κ, θ, σ, v, w, τ)
    δ = 1e-4 / (max((v + w) / 2, θ) * τ)
    l = _logChfIntegratedVariance(δ, κ, θ, σ, v, w, τ)
    return imag(l) / δ, -2 * real(l) / δ^2
end

# the variance table: each column scaled to the exact conditional mean θ + (v - θ) e^{-κτ}
function _matchMean!(t::_VarianceTable, κ, θ, τ; n=128)
    xg, wg = gausshermite(n)
    for j in eachindex(t.u)
        mc = sum(wg[i] * _column(t, j, sqrt(2) * xg[i]) for i in eachindex(xg)) / sqrt(π)
        r = (θ + (t.u[j]^2 - θ) * exp(-κ * τ)) / mc
        t.q[:, j] .*= r
        t.m[:, j] .*= r
    end
    return t
end

# the variance table standardized: each column minus its mean, divided by its standard deviation (by quadrature, the
# interpolated columns), so that w = E[w|v] + sd[w|v] R has the exact conditional mean and variance for all v: the
# combination of quantile functions of laws of unit variance has a unit variance (comonotone)
function _standardize(t::_VarianceTable; n=128)
    xg, wg = gausshermite(n)
    q, m = copy(t.q), copy(t.m)
    for j in eachindex(t.u)
        c = [_column(t, j, sqrt(2) * x) for x in xg]
        mc = sum(wg .* c) / sqrt(π)
        sc = sqrt(sum(wg .* (c .- mc) .^ 2) / sqrt(π))
        q[:, j] ./= mc
        m[:, j] ./= mc
    end
    return _VarianceTable(t.xMax, t.h, t.du, t.u, q, m, true, t.vScale, t.e, t.θ, t.a2, t.b2)
end

function precompute_scheme(method::SCMC, model::HestonModel{T}, common::CommonSimData{T}) where {T}
    κ, θ, σ, ρ, v0 = Float64(model.κ), Float64(model.θ), Float64(model.σ), Float64(model.ρ), Float64(model.v0)
    xV, sV = _normalNodes(method.nV, method.qV)
    xY, sY = _normalNodes(method.nY, method.qY)
    t = common.genTimes
    # the grids of the variance: per date, or common to all the dates (the widest), so that the steps of equal length share
    # their tables
    quantileAt(s, q) = method.commonGrid ? maximum(_cirQuantile(κ, θ, σ, v0, ti, q) for ti in t[2:end]) : _cirQuantile(κ, θ, σ, v0, s, q)
    chebyshev(uMax, n) = [(uMax * (1 - cos(π * (j - 1) / (n - 1))) / 2)^2 for j in 1:n]
    grid(s) = method.momentGrid ? _varianceNodes(κ, θ, σ, v0, s, method.nV) : chebyshev(sqrt(quantileAt(s, method.qGrid)), method.nV)
    function build(t1, t2)
        τ = t2 - t1
        v = t1 == 0 ? [v0] : grid(t1)
        w = grid(t2)
        uMax = t1 == 0 ? 0.0 : sqrt(quantileAt(t1, 0.9999))
        # the law of V(T₂) | v depends on v through the noncentrality λ = v / vScale: columns uniform in log(1 + λ), which
        # resolve the change of shape at v ~ vScale ~ σ²τ/4 on short steps (exactMoments), or uniform in √v
        e = exp(-κ * τ)
        vScale = method.exactMoments ? σ^2 * (1 - e) / (4κ * e) : 0.0
        wTable = if t1 == 0
            _VarianceTable(κ, θ, σ, [v0], τ)
        elseif method.exactMoments
            _VarianceTable(κ, θ, σ, vScale .* expm1.(range(0, log1p(uMax^2 / vScale), length=48)), τ, vScale=vScale)
        else
            _VarianceTable(κ, θ, σ, [(uMax * j / 31)^2 for j in 0:31], τ)
        end
        tabV = [_cirQuantile(κ, θ, σ, v[j], τ, normcdf(xV[i] / sV)) for i in eachindex(xV), j in eachindex(v)]
        tabY = Array{Float64}(undef, length(xY), length(v), length(w))
        Fs = Matrix{_IntegratedVarianceCDF}(undef, length(v), length(w))
        scaleY = method.logY && method.exactMoments
        vTop = max(maximum(v), maximum(w), uMax^2)
        yMean = _IntegratedVarianceMean(κ, θ, σ, τ, 2κ / (σ^2 * sinh(κ * τ / 2)) * 4vTop)
        logm = [scaleY ? log(yMean(v[j], w[k])) : 0.0 for j in eachindex(v), k in eachindex(w)]
        for j in eachindex(v), k in eachindex(w)
            F = _IntegratedVarianceCDF(κ, θ, σ, v[j], w[k], τ)
            Fs[j, k] = F
            for i in eachindex(xY)
                q = _quantile(F, normcdf(xY[i] / sY))
                tabY[i, j, k] = method.logY ? log(max(q, floatmin())) - logm[j, k] : q
            end
        end
        # the polynomial in y of the paper: everywhere, no tail
        nbY = _NormalBasis(xY, sY, reshape(tabY, length(xY), :), tangent=method.logY)
        # the right tail from the end X₀ of the polynomial: continuous at X₀, exact log-quantiles beyond
        X0 = method.logY ? nbY.zR / sY : Inf
        nt = method.nTail
        ht = method.logY ? (max(method.xTail, X0 + 0.5) - X0) / (nt - 1) : 1.0
        tailL = Array{Float64}(undef, nt, length(v), length(w))
        tailM = similar(tailL)
        for j in eachindex(v), k in eachindex(w)
            method.logY || break
            tailL[1, j, k] = sum(nbY.ℓR .* view(tabY, :, j, k))
            for i in 2:nt
                tailL[i, j, k] = log(max(_quantile(Fs[j, k], normcdf(X0 + (i - 1) * ht)), floatmin())) - logm[j, k]
            end
            tailM[:, j, k] .= _pchipSlopes(view(tailL, :, j, k), ht)
        end
        sStar = (κ^2 + (2π / τ)^2) / (2σ^2)
        tail = _TailTable(X0, ht, tailL, tailM, [1 / (sStar * exp(logm[j, k])) for j in eachindex(v), k in eachindex(w)])
        if method.wTable
            wTable = method.exactMoments ? _standardize(wTable) : _matchMean!(wTable, κ, θ, τ)
        end
        p = SCMCStep(wTable, _NormalBasis(xV, sV, tabV, tangent=method.monotone), nbY,
            _VarianceBasis(v), _VarianceBasis(w), tabV, tabY, zeros(length(v)), tail, method.logY, yMean, scaleY, τ)
        if method.martingale
            for j in eachindex(v)
                lm = _logMartingaleFactor(p, method.wTable, κ, θ, σ, ρ, v[j])
                isfinite(lm) || throw(DomainError(lm, "SCMC: infinite martingale factor at v = $(v[j])"))
                p.logM[j] = lm
            end
        end
        return p
    end
    shared = method.commonGrid && !method.momentGrid
    key(dim) = t[dim] == 0 ? (0, dim) : shared ? (1, round(t[dim+1] - t[dim], sigdigits=12)) : (2, dim)
    keys = [key(dim) for dim in 1:common.nSteps]
    first = unique(i -> keys[i], 1:common.nSteps)
    built = Vector{SCMCStep}(undef, length(first))
    Threads.@threads for i in eachindex(first)
        built[i] = build(t[first[i]], t[first[i]+1])
    end
    index = Dict(keys[d] => i for (i, d) in enumerate(first))
    return [built[index[keys[dim]]] for dim in 1:common.nSteps]
end

struct SCMCState{T,PV}
    logpathValues::Vector{T}
    v::Vector{T}
    obsPath::Matrix{T}
    payoffValues::PV
    zv::Vector{Float64}
    zy::Vector{Float64}
    zx::Vector{Float64}
end
init_scheme_state(::SCMC, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} =
    SCMCState(Vector{T}(undef, nSim), Vector{T}(undef, nSim), Matrix{T}(undef, nSim, nObs), _allocate_payoff_values(payoff, nSim),
        Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim))

@inline function reset_state!(st::SCMCState, model::HestonModel, lnf0)
    fill!(st.logpathValues, lnf0)
    fill!(st.v, model.v0)
    return nothing
end

function load_step_variates!(st::SCMCState, ::SCMC, rng, start::Int, dim::Int, common::CommonSimData, withBB::Bool, bb, cache)
    d = 3 * (dim - 1)
    for (k, z) in enumerate((st.zv, st.zy, st.zx))
        skipTo!(rng, d + k, start, length(z))
        nextn!(rng, d + k, z)
    end
    return nothing
end

function step!(st::SCMCState{T}, method::SCMC, model::HestonModel{T}, common::CommonSimData{T}, steps::Vector{SCMCStep}, dim::Int) where {T}
    p = steps[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    κ, θ, σ, ρ = model.κ, model.θ, model.σ, model.ρ
    ρBar = common.ρBar
    ℓx = zeros(length(p.xV.b.x))
    ℓy = zeros(length(p.xY.b.x))
    ℓv = zeros(length(p.v.v))
    ℓw = zeros(length(p.w.v))
    wTable = method.wTable
    @inbounds for n in eachindex(st.v)
        v = st.v[n]
        Δv = _basis!(ℓv, p.v, v)
        w = _nextVariance(p, wTable, ℓx, ℓv, Δv, v, st.zv[n])
        y = _integratedVariance(p, ℓy, ℓv, Δv, v, ℓw, w, st.zy[n])
        logM = zero(T)
        for j in eachindex(ℓv)
            logM += p.logM[j] * ℓv[j]
        end
        st.logpathValues[n] += lndrift - logM + (κ * ρ / σ - 1 / 2) * y + ρ / σ * (w - v - κ * θ * p.τ) + ρBar * sqrt(y) * st.zx[n]
        st.v[n] = w
    end
    return nothing
end
