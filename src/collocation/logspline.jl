#Log-spline collocation: S_T / F(0,T) = A exp(m(Z)), Z ~ N(0,1), with s = m' continuous piecewise linear on the knots
#z_1 < ... < z_M (values s_k > 0), constant beyond (lognormal tails), m(z_1) = 0 and A = 1/E[exp(m(Z))]. The density of
#ln S at the quantile z is φ(z)/s(z). On an interval, m = c0 + c1 z + c2 z² and ∫ e^m φ is closed form.
#It is the exponential B-spline collocation (expbspline.jl) of degree one written with the slopes at the knots as
#parameters: with common knots, s_{j,k} ≥ s_{j-1,k} at every knot makes g_j/g_{j-1} increasing (star order), hence a single
#crossing of the quantiles, and with equal means no calendar arbitrage. The condition is linear in the slopes.
#
#The slices of a surface are fitted on the slopes directly by Levenberg-Marquardt steps that are sparse convex quadratic
#programs (Clarabel): the floor, the cap and the star order are linear inequalities, the Jacobian is block-diagonal.
#A positive transform s = exp(θ) has vanishing derivatives at the active bounds, and is 20 to 90 times slower.
#The surface itself (arbitrage-free targets, knots, stages) is in vol/logspline_surface.jl.
module LogSplineModel
using SpecialFunctions, LeastSquaresOptim, ForwardDiff, LinearAlgebra, SparseArrays
import Clarabel
export LogSpline

normcdf(x) = erfc(-x / sqrt(2)) / 2
normpdf(x) = exp(-x^2 / 2) / sqrt(2π)
"Φ(y) - Φ(x), accurate in both tails"
cdfDiff(x, y) = (x > 0 ? normcdf(-x) - normcdf(-y) : normcdf(y) - normcdf(x))
const SMALL_C = 1e-9
"log Φ(x), accurate in the left tail"
logcdf(x) = x < -5 ? log(erfcx(-x / sqrt(2)) / 2) - x^2 / 2 : log(normcdf(x))
"log(Φ(b) - Φ(a)), a < b, accurate in both tails"
function logCdfDiff(a, b)
    if b <= 0
        la = isinf(a) ? oftype(b, -Inf) : logcdf(a)
        lb = logcdf(b)
        return lb + log1p(-exp(la - lb))
    elseif a >= 0
        return logCdfDiff(-b, -a)
    end
    return log(cdfDiff(a, b))
end
"Gauss-Legendre nodes and weights (40 points) on [-1, 1]"
const GL = let n = 40
    J = SymTridiagonal(zeros(n), [i / sqrt(4i^2 - 1) for i = 1:n-1])
    e = eigen(J)
    (e.values, 2 .* e.vectors[1, :] .^ 2)
end

"∫_l^u e^{c0 + c1 z + c2 z²} φ(z) dz (l, u may be infinite when c2 = 0)"
function gaussQuadInt(c0, c1, c2, l, u)
    β = 1 - 2c2
    if abs(c2) < SMALL_C || β > 0.05
        μ = c1 / β
        sb = sqrt(β)
        #infinite bounds kept out of the arithmetic (∞ × a dual number has NaN partials)
        a = isinf(l) ? oftype(μ, l) : sb * (l - μ)
        b = isinf(u) ? oftype(μ, u) : sb * (u - μ)
        #in log space: e^{c0 + c1²/2β} overflows in the tails where Φ underflows
        return exp(c0 + c1^2 / (2β) + logCdfDiff(a, b)) / sb
    end
    #β ≤ 0.05 (finite l, u): Gauss-Legendre in z, the integrand is smooth and bounded on the interval
    xs, ws = GL
    h = (u - l) / 2
    m = (u + l) / 2
    s = zero(promote_type(typeof(c0), typeof(c1), typeof(c2)))
    for (x, w) in zip(xs, ws)
        z = m + h * x
        s += w * exp(c0 + c1 * z + c2 * z^2 - z^2 / 2)
    end
    s * h / sqrt(2π)
end

"log-spline collocation of one expiry, normalized by the forward"
struct LogSpline{T}
    z::Vector{Float64}
    s::Vector{T} #slopes m' at the knots
    c0::Vector{T}
    c1::Vector{T}
    c2::Vector{T} #m on interval i (1: (-∞, z_1], M+1: (z_M, ∞))
    mk::Vector{T} #m at the knots
    A::T
end
lo(s::LogSpline, i) = i == 1 ? -Inf : s.z[i-1]
hi(s::LogSpline, i) = i == length(s.z) + 1 ? Inf : s.z[i]

function LogSpline(z::AbstractVector, sv::AbstractVector)
    M = length(z)
    T = eltype(sv)
    c0 = Vector{T}(undef, M + 1)
    c1 = similar(c0)
    c2 = similar(c0)
    mk = Vector{T}(undef, M)
    mk[1] = zero(T)
    #left tail: m = s_1 (z - z_1)
    c2[1] = zero(T)
    c1[1] = sv[1]
    c0[1] = -sv[1] * z[1]
    for i = 2:M
        l = z[i-1]
        h = z[i] - l
        d = (sv[i] - sv[i-1]) / h
        #m(z) = mk[i-1] + s_{i-1}(z - l) + d/2 (z - l)²
        c2[i] = d / 2
        c1[i] = sv[i-1] - d * l
        c0[i] = mk[i-1] - sv[i-1] * l + d / 2 * l^2
        mk[i] = mk[i-1] + (sv[i-1] + sv[i]) / 2 * h
    end
    c2[M+1] = zero(T)
    c1[M+1] = sv[M]
    c0[M+1] = mk[M] - sv[M] * z[M]
    E = sum(gaussQuadInt(c0[i], c1[i], c2[i], i == 1 ? -Inf : z[i-1], i == M + 1 ? Inf : z[i]) for i = 1:M+1)
    LogSpline{T}(collect(Float64, z), collect(sv), c0, c1, c2, mk, 1 / E)
end
mAt(s::LogSpline, z) = (i = searchsortedfirst(s.z, z); s.c0[i] + s.c1[i] * z + s.c2[i] * z^2)
"S/F at the quantile z"
value(s::LogSpline, z) = s.A * exp(mAt(s, z))
"slope s(z) = m'(z): piecewise linear, constant beyond the knots"
function slope(s::LogSpline, x)
    zk = s.z
    x <= zk[1] && return s.s[1]
    x >= zk[end] && return s.s[end]
    i = searchsortedlast(zk, x)
    a = (x - zk[i]) / (zk[i+1] - zk[i])
    (1 - a) * s.s[i] + a * s.s[i+1]
end
"interval index and z with A e^{m(z)} = k"
function strikeQuantile(s::LogSpline, k)
    v = log(k / s.A)
    i = searchsortedfirst(s.mk, v)
    a, b, c = s.c0[i] - v, s.c1[i], s.c2[i]
    if abs(c) < SMALL_C * max(1, abs(b))
        return i, -a / b
    end
    #root of c z² + b z + a in [lo, hi] where m is increasing, stable form
    disc = sqrt(max(b^2 - 4a * c, zero(a)))
    return i, (b >= 0 ? -2a / (b + disc) : (-b + disc) / (2c))
end
"out-of-the-money price normalized by the forward (call for k ≥ 1, put for k < 1), k = K/F"
function otmPrice(s::LogSpline, k)
    i, zk = strikeQuantile(s, k)
    M = length(s.z)
    if k >= 1
        p = s.A * gaussQuadInt(s.c0[i], s.c1[i], s.c2[i], zk, hi(s, i))
        for j = i+1:M+1
            p += s.A * gaussQuadInt(s.c0[j], s.c1[j], s.c2[j], lo(s, j), hi(s, j))
        end
        return p - k * normcdf(-zk)
    else
        p = s.A * gaussQuadInt(s.c0[i], s.c1[i], s.c2[i], lo(s, i), zk)
        for j = 1:i-1
            p += s.A * gaussQuadInt(s.c0[j], s.c1[j], s.c2[j], lo(s, j), hi(s, j))
        end
        return k * normcdf(zk) - p
    end
end
"undiscounted call (isCall) or put price normalized by the forward, k = K/F"
normalizedPrice(s::LogSpline, isCall::Bool, k) = (p = otmPrice(s, k); isCall == (k >= 1) ? p : (isCall ? p + 1 - k : p - 1 + k))
"density of S/F at k"
function density(s::LogSpline, k)
    z = strikeQuantile(s, k)[2]
    normpdf(z) / (k * slope(s, z))
end

allFinite(v::ForwardDiff.Dual) = isfinite(ForwardDiff.value(v)) && all(isfinite, ForwardDiff.partials(v))
allFinite(v) = isfinite(v)
"weighted price residuals of a slice into fv[i0+1 : i0+n]"
function priceResiduals!(fv, i0, s, ks, otm, ws)
    for i in eachindex(ks)
        v = try
            ws[i] * (otmPrice(s, ks[i]) - otm[i])
        catch e
            e isa DomainError || rethrow()
            convert(eltype(fv), 1e3)
        end
        fv[i0+i] = allFinite(v) ? v : convert(eltype(fv), 1e3)
    end
    i0 + length(ks)
end
lmRun(f!, θ0, nres; iterations=1000) = (r = LeastSquaresOptim.optimize!(LeastSquaresProblem(x=copy(θ0), f! = f!, output_length=nres, autodiff=:forward), LevenbergMarquardt(); iterations=iterations); (r.minimizer, r.ssr))
"independent fit of a slice, s_k = exp(θ_k)"
function fitLogSlice(z, ks, otm, ws; θ0)
    f!(fv, θ) = (priceResiduals!(fv, 0, LogSpline(z, exp.(θ)), ks, otm, ws); fv)
    lmRun(f!, θ0, length(ks))
end

#Start of an independent slice: an exponential-spline collocation S/F = A ∫_{-∞}^Z e^{r(u)} du, r piecewise linear
#(M = 2..8 knots uniform in the Black quantile), whose g'/g at the common knots gives the slopes.
struct ExpSplineStart{T}
    z::Vector{Float64}
    a::Vector{T} #r = a_i + b_i u on interval i
    b::Vector{T}
    Hk::Vector{T} #H at the knots
    A::T
end
lo(s::ExpSplineStart, i) = i == 1 ? -Inf : s.z[i-1]
hi(s::ExpSplineStart, i) = i == length(s.z) + 1 ? Inf : s.z[i]
const SMALL_B = 1e-6
"∫_l^r e^{a+bu} du"
function expInt(a, b, l, r)
    isinf(l) && return exp(a + b * r) / b
    isinf(r) && return oftype(a, Inf)
    abs(b) < SMALL_B && return exp(a + b * (l + r) / 2) * (r - l)
    return exp(a + b * l) * expm1(b * (r - l)) / b
end
"∫_l^r e^{a+bu} Φ(-u) du"
function upperInt(a, b, l, r)
    if abs(b) < SMALL_B
        F(u) = isinf(u) ? (u > 0 ? zero(a) : oftype(a, NaN)) : u * normcdf(-u) - normpdf(u)
        return exp(a) * (F(r) - F(l))
    end
    t1(u) = isinf(u) ? zero(a) : exp(a + b * u) * normcdf(-u)
    return (t1(r) - t1(l) + exp(a + b^2 / 2) * cdfDiff(l - b, r - b)) / b
end
"∫_l^r e^{a+bu} Φ(u) du"
function lowerInt(a, b, l, r)
    if abs(b) < SMALL_B
        G(u) = u * normcdf(u) + normpdf(u)
        return exp(a) * (G(r) - G(l))
    end
    t1(u) = isinf(u) ? zero(a) : exp(a + b * u) * normcdf(u)
    return (t1(r) - t1(l) - exp(a + b^2 / 2) * cdfDiff(l - b, r - b)) / b
end
function ExpSplineStart(z::AbstractVector, η::AbstractVector, αm, αp)
    M = length(z)
    T = promote_type(eltype(η), typeof(αm), typeof(αp))
    a = Vector{T}(undef, M + 1)
    b = Vector{T}(undef, M + 1)
    b[1] = αm
    a[1] = η[1] - αm * z[1]
    for i = 2:M
        b[i] = (η[i] - η[i-1]) / (z[i] - z[i-1])
        a[i] = η[i-1] - b[i] * z[i-1]
    end
    b[M+1] = αp
    a[M+1] = η[M] - αp * z[M]
    Hk = Vector{T}(undef, M)
    Hk[1] = expInt(a[1], b[1], -Inf, z[1])
    for i = 2:M
        Hk[i] = Hk[i-1] + expInt(a[i], b[i], z[i-1], z[i])
    end
    m = sum(upperInt(a[i], b[i], i == 1 ? -Inf : z[i-1], i == M + 1 ? Inf : z[i]) for i = 1:M+1)
    ExpSplineStart{T}(collect(Float64, z), a, b, Hk, 1 / m)
end
function strikeQuantile(s::ExpSplineStart, k)
    h = k / s.A
    i = searchsortedfirst(s.Hk, h)
    a, b = s.a[i], s.b[i]
    i == 1 && return i, (log(b * h) - a) / b
    l = s.z[i-1]
    d = h - s.Hk[i-1]
    abs(b) < SMALL_B && return i, l + d * exp(-a - b * l)
    return i, l + log1p(b * d * exp(-a - b * l)) / b
end
function otmPrice(s::ExpSplineStart, k)
    i, zk = strikeQuantile(s, k)
    M = length(s.z)
    if k >= 1
        p = upperInt(s.a[i], s.b[i], zk, hi(s, i))
        for j = i+1:M+1
            p += upperInt(s.a[j], s.b[j], lo(s, j), hi(s, j))
        end
    else
        p = lowerInt(s.a[i], s.b[i], lo(s, i), zk)
        for j = 1:i-1
            p += lowerInt(s.a[j], s.b[j], lo(s, j), hi(s, j))
        end
    end
    s.A * p
end
function value(s::ExpSplineStart, z)
    i = searchsortedfirst(s.z, z)
    a, b = s.a[i], s.b[i]
    i == 1 && return s.A * exp(a + b * z) / b
    s.A * (s.Hk[i-1] + expInt(a, b, s.z[i-1], z))
end
rAt(s::ExpSplineStart, z) = (i = searchsortedfirst(s.z, z); s.a[i] + s.b[i] * z)
softplus(x) = x > 30 ? x : log1p(exp(x))
invSoftplus(y) = y > 30 ? y : log(expm1(y))
const ALPHA_MIN = 1e-4
esSplineOf(z, θ) = (M = length(z); ExpSplineStart(z, [zero(eltype(θ)); θ[1:M-1]], softplus(θ[M]) + ALPHA_MIN, softplus(θ[M+1]) + ALPHA_MIN))
function esBlackKnots(T, ys, vols, M)
    σ = vols[argmin(abs.(ys))] * sqrt(T)
    zq(y) = (y + σ^2 / 2) / σ
    collect(range(zq(ys[1]), zq(ys[end]), length=M))
end
function esBlackStart(z, T, ys, vols)
    σ = vols[argmin(abs.(ys))] * sqrt(T)
    η = σ .* (z .- z[1])
    [η[2:end]; invSoftplus(σ - ALPHA_MIN); invSoftplus(σ - ALPHA_MIN)]
end
function esFitSlice(z, ks, otm, ws; θ0, iterations=1000)
    f!(fv, θ) = (priceResiduals!(fv, 0, esSplineOf(z, θ), ks, otm, ws); fv)
    lmRun(f!, θ0, length(ks); iterations=iterations)
end
function esContinuationStart(s::ExpSplineStart, z)
    η = [rAt(s, zz) for zz in z]
    [η[2:end] .- η[1]; invSoftplus(max(s.b[1] - ALPHA_MIN, 1e-8)); invSoftplus(max(s.b[end] - ALPHA_MIN, 1e-8))]
end
"exponential-spline fits with 2..Mmax knots, each from the Black start and from the fit with one knot less: the last one"
function esFitChain(T, ys, vols, ks, otm, ws, Mmax)
    prev = nothing
    for M = 2:Mmax
        z = esBlackKnots(T, ys, vols, M)
        θa, ssra = esFitSlice(z, ks, otm, ws; θ0=esBlackStart(z, T, ys, vols))
        best = (esSplineOf(z, θa), ssra)
        if prev !== nothing
            θb, ssrb = esFitSlice(z, ks, otm, ws; θ0=esContinuationStart(prev, z))
            ssrb < best[2] && (best = (esSplineOf(z, θb), ssrb))
        end
        prev = best[1]
    end
    prev
end
"slopes at the knots z of the start of a slice, from an exponential-spline fit: s = g'/g"
function startSlopes(z, T, y, v, k, otm, w; M=8)
    se = esFitChain(T, y, v, k, otm, w, M)
    [exp(rAt(se, zz)) * se.A / value(se, zz) for zz in z]
end

#Sequential quadratic programming on the slopes
"min ½xᵀPx + qᵀx s.t. G x ≤ h (Clarabel), the tolerance relaxed from 1e-10 if needed; nothing on failure"
function solveQP(P, q, G, h)
    for tol in (1e-10, 1e-8, 1e-6)
        settings = Clarabel.Settings(verbose=false, tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol, max_iter=500)
        model = Clarabel.Solver()
        Clarabel.setup!(model, P, Vector{Float64}(q), G, Vector{Float64}(h), [Clarabel.NonnegativeConeT(length(h))], settings)
        result = Clarabel.solve!(model)
        (result.status == Clarabel.SOLVED || result.status == Clarabel.ALMOST_SOLVED) && return result.x
    end
    nothing
end
function sliceResJac(z, s, K, O, W)
    f(sv) = (fv = zeros(eltype(sv), length(K)); priceResiduals!(fv, 0, LogSpline(z, sv), K, O, W); fv)
    f(s), ForwardDiff.jacobian(f, s)
end
sliceRes(z, s, K, O, W) = (fv = zeros(length(K)); priceResiduals!(fv, 0, LogSpline(z, s), K, O, W); fv)

"""second differences of s in z (scaled by the knot spacing) on each slice, M - 2 rows per slice; the rows of slice j are
divided by scale[j] (σ_j√T_j: the penalty is on the relative slopes, comparable across the expiries)"""
function roughnessMatrix(z, n; scale=ones(n))
    M = length(z)
    I_, J_, V_ = Int[], Int[], Float64[]
    r = 0
    for j = 1:n, k = 2:M-1
        r += 1
        h1 = z[k] - z[k-1]
        h2 = z[k+1] - z[k]
        c = sqrt((h1 + h2) / 2) / scale[j]
        for (col, v) in ((k - 1, 1 / h1), (k, -1 / h1 - 1 / h2), (k + 1, 1 / h2))
            push!(I_, r)
            push!(J_, (j - 1) * M + col)
            push!(V_, v * c)
        end
    end
    sparse(I_, J_, V_, r, n * M)
end
"""first knot at or above the last quote and last knot at or below the first quote of a slice whose quotes span the
quantiles `zq = (zfirst, zlast)`: the monotone tails start there"""
tailKnots(z, zq) = (searchsortedlast(z, zq[1]), searchsortedfirst(z, zq[2]))

"""G d ≤ h: per-knot lower and upper bounds on every slice, star order between consecutive slices, and, with `zq` (quoted
range in z of each slice), monotone tails: s_{k+1} ≥ s_k beyond the first knot past the last quote, s_{k-1} ≥ s_k before the
last knot below the first quote"""
function sqpConstraints(S, lb, ub, n, M; z=nothing, zq=nothing)
    I_, J_, V_ = Int[], Int[], Float64[]
    h = Float64[]
    r = 0
    idx(j, k) = (j - 1) * M + k
    if zq !== nothing
        for j = 1:n
            kl, kr = tailKnots(z, zq[j])
            for k = kr:M-1
                r += 1
                push!(I_, r, r); push!(J_, idx(j, k), idx(j, k + 1)); push!(V_, 1.0, -1.0); push!(h, S[idx(j, k + 1)] - S[idx(j, k)])
            end
            for k = 2:kl
                r += 1
                push!(I_, r, r); push!(J_, idx(j, k), idx(j, k - 1)); push!(V_, 1.0, -1.0); push!(h, S[idx(j, k - 1)] - S[idx(j, k)])
            end
        end
    end
    for j = 1:n, k = 1:M
        i = idx(j, k)
        r += 1
        push!(I_, r); push!(J_, i); push!(V_, -1.0); push!(h, S[i] - lb[i])
        if isfinite(ub[i])
            r += 1
            push!(I_, r); push!(J_, i); push!(V_, 1.0); push!(h, ub[i] - S[i])
        end
        if j > 1
            r += 1
            push!(I_, r, r); push!(J_, idx(j - 1, k), i); push!(V_, 1.0, -1.0); push!(h, S[i] - S[idx(j - 1, k)])
        end
    end
    sparse(I_, J_, V_, r, n * M), h
end
"bounds per knot: a scalar per slice or a vector of length M per slice"
expandBound(b, n, M) = reduce(vcat, [b[j] isa Number ? fill(Float64(b[j]), M) : collect(Float64, b[j]) for j = 1:n])

"""
    jointSQP(z, ss0, K, O, W; floor, cap, scale, λ=0, iterations=100, tol=1e-10)

Joint fit of the slopes at the knots `z` of all the slices, from `ss0` (slopes per slice, made feasible), to the
out-of-the-money prices `O` at the moneyness `K` with the weights `W`. `floor`, `cap`: per-slice bounds on the slopes
(a scalar or a vector per knot). `λ`: roughness penalty on the second differences of s_j / scale_j, or, with `logPenalty`, of
log s_j (zero on s = a e^{bz}, the lognormal slice included; linearized at each iterate, log(s+d) ≈ log s + d/s). `zq`: if given, the range (first, last) of the quotes
of each slice in z, and the slopes are non-decreasing outwards beyond it (monotone tails, from the first knot past the
quotes). Returns (slopes per slice, ssr with the penalty, iterations, residual evaluations).
"""
function jointSQP(z, ss0, K, O, W; floor, cap=fill(Inf, length(K)), scale=ones(length(K)), λ=0.0, iterations=100, tol=1e-10, μ0=1e-3, verbose=false, zq=nothing, logPenalty=false)
    n = length(K)
    M = length(z)
    N = n * M
    lb = expandBound(floor, n, M)
    ub = expandBound(cap, n, M)
    #feasible start: clamped to the bounds, then the running maximum over the expiries (star order)
    S = Float64.(reduce(vcat, ss0))
    S = clamp.(S, lb, max.(ub, lb))
    for j = 2:n, k = 1:M
        S[(j-1)*M+k] = max(S[(j-1)*M+k], S[(j-2)*M+k])
    end
    #monotone tails: a feasible start slice by slice (order, running maximum outwards, cap inwards), else the first
    #quadratic program has to jump and its step is rejected
    if zq !== nothing
        for j = 1:n
            o = (j - 1) * M
            j > 1 && for k = 1:M
                S[o+k] = max(S[o+k], S[o-M+k])
            end
            kl, kr = tailKnots(z, zq[j])
            for k = kr+1:M
                S[o+k] = max(S[o+k], S[o+k-1])
            end
            for k = M:-1:kr
                S[o+k] = min(S[o+k], ub[o+k], k < M ? S[o+k+1] : Inf)
            end
            for k = kl-1:-1:1
                S[o+k] = max(S[o+k], S[o+k+1])
            end
            for k = 1:kl
                S[o+k] = min(S[o+k], ub[o+k], k > 1 ? S[o+k-1] : Inf)
            end
        end
    end
    sl(S, j) = S[(j-1)*M+1:j*M]
    L = λ > 0 ? roughnessMatrix(z, n; scale=logPenalty ? ones(n) : scale) : spzeros(0, N)
    LL = λ .* (L' * L)
    penVec(S) = logPenalty ? L * log.(S) : L * S
    obj(S) = 0.5 * sum(sum(abs2, sliceRes(z, sl(S, j), K[j], O[j], W[j])) for j = 1:n) + (λ > 0 ? 0.5 * λ * sum(abs2, penVec(S)) : 0.0)
    μ = μ0
    ν = 2.0
    nf = 1
    it = 0
    F = obj(S)
    done() = ([sl(S, j) for j = 1:n], 2F, it, nf)
    while it < iterations
        it += 1
        rs = Vector{Vector{Float64}}(undef, n)
        Js = Vector{Matrix{Float64}}(undef, n)
        Threads.@threads for j = 1:n
            rs[j], Js[j] = sliceResJac(z, sl(S, j), K[j], O[j], W[j])
        end
        H = blockdiag([sparse(Symmetric(J' * J)) for J in Js]...)
        if logPenalty && λ > 0 #Gauss-Newton on the penalty residuals L log S, of Jacobian L diag(1/S)
            Lk = L * Diagonal(1 ./ S)
            LL = λ .* (Lk' * Lk)
            g = reduce(vcat, [J' * r for (J, r) in zip(Js, rs)]) .+ λ .* (Lk' * (L * log.(S)))
        else
            g = reduce(vcat, [J' * r for (J, r) in zip(Js, rs)]) .+ LL * S
        end
        D = Diagonal(max.(diag(H), 1e-12 * maximum(diag(H))))
        G, h = sqpConstraints(S, lb, ub, n, M; z=z, zq=zq)
        accepted = false
        while !accepted
            P = H + μ * D + LL
            sc = maximum(abs, nonzeros(P))
            d = solveQP(sparse(triu(P ./ sc)), g ./ sc, G, h)
            if d === nothing #solver failure: a shorter step
                μ *= ν
                ν *= 2
                μ > 1e12 && return done()
                continue
            end
            Sn = S .+ d
            #feasible up to the solver tolerance: clip to the constraints
            for j = 1:n, k = 1:M
                i = (j - 1) * M + k
                Sn[i] = min(max(Sn[i], lb[i], j > 1 ? Sn[i-M] : -Inf), max(ub[i], j > 1 ? Sn[i-M] : -Inf))
            end
            d = Sn .- S
            pred = -(dot(g, d) + 0.5 * dot(d, (H + LL) * d))
            Fn = obj(Sn)
            nf += 1
            ρ = pred > 0 ? (F - Fn) / pred : -1.0
            if ρ > 0
                accepted = true
                verbose && println("it ", it, " F ", F, " → ", Fn, " μ ", μ, " |d| ", norm(d, Inf))
                conv = (F - Fn) <= tol * F || norm(d, Inf) <= 1e-10 * norm(S, Inf)
                S = Sn
                F = Fn
                μ *= max(1 / 3, 1 - (2ρ - 1)^3)
                ν = 2.0
                conv && return done()
            else
                μ *= ν
                ν *= 2
                μ > 1e12 && return done()
            end
        end
    end
    done()
end
"bootstrap by sequential QP, slice by slice: s_1 from its start, then max(s_{j-1}, floor_j) ≤ s_j ≤ cap_j at every knot"
function bootstrapSQP(z, ss0, K, O, W; floor, cap)
    n = length(K)
    out = Vector{Vector{Float64}}(undef, n)
    for j = 1:n
        lb = j == 1 ? fill(floor[1], length(z)) : max.(out[j-1], floor[j])
        out[j] = jointSQP(z, [ss0[j]], K[j:j], O[j:j], W[j:j]; floor=[lb], cap=[max.(cap[j], lb)])[1][1]
    end
    out
end
end
using .LogSplineModel: LogSpline
export LogSpline
