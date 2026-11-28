#Surface of polynomial stochastic collocations S_T/F(0,T) = g_T(X), X ~ N(0,1), free of butterfly and calendar arbitrage
#by construction, for any odd degree.
#
#Calendar condition. For two collocations g1, g2 of mean 1, S1 = g1(X) ≤cx S2 = g2(X) iff
#∫_{-∞}^x (g2-g1)φ ≤ 0 for all x (comparison of the integrated quantiles, both quantiles being g_i∘Φ^{-1}).
#For a polynomial d = g2-g1 of zero Gaussian mean, ∫_{-∞}^x dφ = -r(x)φ(x) with d = x r - r', so the condition is
#exactly r ≥ 0 on ℝ, r of degree N-1. Its leading coefficient is the increase of the leading coefficient of g.
#Parameterization of slice j>1: r_j = s1^2 + s2^2 + λ_j with λ_j = max(0, minSlope - min_x h(x)), h = (g_{j-1} + x(s1^2+s2^2) - (s1^2+s2^2)')'.
#Adding λ to r adds λx to g_j and λ to g_j': it lifts the slope of g_j without breaking r ≥ 0.

using ForwardDiff
import AQFED.Math: normcdf, normpdf
export PolynomialCollocationSurface, calibratePolynomialCollocationSurface, calendarPolynomial, isCalendarArbitrageFree, fitPolynomialCollocationSlice, positiveCutoff, priceEuropeanPositive

struct PolynomialCollocationSurface{T}
    expiries::Vector{T}
    forwards::Vector{T}
    coeffs::Vector{Vector{T}} #coefficients of g_T in increasing powers, normalized forward (mean 1)
    stdevs::Vector{T} #standard deviations of g_T(X)
end
PolynomialCollocationSurface(expiries, forwards, coeffs) = PolynomialCollocationSurface(collect(expiries), collect(forwards), coeffs, [sqrt(max(gaussianMean(polyConv(g, g)) - gaussianMean(g)^2, 0.0)) for g in coeffs])

"options of the parameterization: basis of the squared polynomials (:hermite or :monomial), squares of equal degree or not"
struct SOSOptions
    basis::Symbol
    equalDegree::Bool
end
const DEFAULT_SOS = SOSOptions(:monomial, true) #the Hermite basis converges worse on the SPX corpus
sliceParameters(q::Int, o::SOSOptions) = o.equalDegree ? 2q + 2 : 2q + 1

@inline function horner(a::AbstractVector, x)
    s = a[end] * one(x)
    @inbounds for i = length(a)-1:-1:1
        s = muladd(s, x, a[i])
    end
    s
end
polyDerivative(a::AbstractVector) = [a[i] * (i - 1) for i = 2:length(a)]
function polyConv(a::AbstractVector{S}, b::AbstractVector{V}) where {S,V}
    c = zeros(promote_type(S, V), length(a) + length(b) - 1)
    for i in eachindex(a), j in eachindex(b)
        c[i+j-1] += a[i] * b[j]
    end
    c
end
function polyAdd(a::AbstractVector{S}, b::AbstractVector{V}) where {S,V}
    c = zeros(promote_type(S, V), max(length(a), length(b)))
    c[1:length(a)] .+= a
    c[1:length(b)] .+= b
    c
end
gaussianMean(a::AbstractVector) = sum(a[i+1] * doubleFactorial(i - 1) for i = 0:2:length(a)-1)
doubleFactorial(n::Int) = n <= 0 ? 1 : n * doubleFactorial(n - 2)
"coefficients of x r - r', the increment of g for the calendar polynomial r"
calendarIncrement(r::AbstractVector) = polyAdd([zero(eltype(r)); r], -polyDerivative(r))

"calendar polynomial r with g2 - g1 = x r - r' (exists iff the means agree): g1 ≤cx g2 iff r ≥ 0 on ℝ"
function calendarPolynomial(g1::AbstractVector, g2::AbstractVector)
    d = polyAdd(g2, -g1)
    n = length(d) - 1 #degree
    r = zeros(eltype(d), max(n, 1))
    #d_j = r_{j-1} - (j+1) r_{j+1}
    for j = n:-1:1
        r[j] = d[j+1] + (j + 1 <= n - 1 ? (j + 1) * r[j+2] : 0.0)
    end
    return r
end

"argmin on ℝ of a polynomial of even degree with positive leading coefficient (Float64)"
function realArgmin(h::AbstractVector)
    hv = ForwardDiff.value.(h)
    length(hv) <= 1 && return 0.0
    if length(hv) == 3
        return -hv[2] / (2hv[3])
    end
    rts = Polynomials.roots(Polynomials.Polynomial(polyDerivative(hv)))
    best, bx = Inf, 0.0
    for ri in rts
        if abs(imag(ri)) < 1e-10 * max(1, abs(ri))
            v = horner(hv, real(ri))
            if v < best
                best, bx = v, real(ri)
            end
        end
    end
    return bx
end
minOnReal(h::AbstractVector) = horner(h, realArgmin(h)) #envelope: exact first derivative w.r.t. the coefficients

"minimum on ℝ of the calendar polynomial of g1, g2 (-Inf if its leading coefficient is negative)"
function calendarMinimum(g1::AbstractVector, g2::AbstractVector)
    r = calendarPolynomial(g1, g2)
    while length(r) > 1 && r[end] == 0
        r = r[1:end-1]
    end
    (r[end] < 0 || iseven(length(r))) && return length(r) == 1 ? r[1] : -Inf
    return minOnReal(r)
end
isCalendarArbitrageFree(g1::AbstractVector, g2::AbstractVector; tol=0.0) = calendarMinimum(g1, g2) >= -tol

"monomial coefficients of the normalized Hermite polynomials He_k/√k!, k = 0..n (columns)"
function hermiteBasis(n::Int)
    H = zeros(n + 1, n + 1)
    H[1, 1] = 1
    n >= 1 && (H[2, 2] = 1)
    for k = 1:n-1 #He_{k+1} = x He_k - k He_{k-1}
        H[2:end, k+2] .= H[1:end-1, k+1]
        H[:, k+2] .-= k .* H[:, k]
    end
    for k = 0:n
        H[:, k+1] ./= sqrt(factorial(big(k)))
    end
    H
end
const HERMITE_BASIS = [hermiteBasis(n) for n = 0:12]
toMonomial(c::AbstractVector) = HERMITE_BASIS[length(c)] * c
"""
g' (first slice) or r (next slices) as p1^2 + p2^2. By default the squared polynomials are expressed in the monomial basis
(the normalized Hermite basis, orthonormal for the Gaussian measure, is an option), and are of the same degree q (a rank 2
factor of the Gram matrix, redundant, but a much better behaved minimization than p2 of degree q-1)
"""
function sosSquares(θ::AbstractVector, q::Int, o::SOSOptions=DEFAULT_SOS)
    m = o.equalDegree ? q + 1 : q
    c1, c2 = θ[1:q+1], θ[q+2:q+1+m]
    s1 = o.basis == :hermite ? toMonomial(c1) : c1
    s2 = m == 0 ? zeros(eltype(θ), 1) : (o.basis == :hermite ? toMonomial(c2) : c2)
    return polyAdd(polyConv(s1, s1), polyConv(s2, s2))
end
integrateFromZero(p::AbstractVector) = [zero(eltype(p)); [p[i] / i for i in eachindex(p)]]

"first slice: g' = p1^2 + p2^2 + minSlope, mean 1"
function firstSliceCoefficients(θ::AbstractVector, q::Int, minSlope, o::SOSOptions=DEFAULT_SOS)
    dp = sosSquares(θ, q, o)
    dp[1] += minSlope
    g = integrateFromZero(dp)
    g[1] = 1 - gaussianMean(g)
    return g
end
"next slice from the previous one: g = gprev + x r - r', r = s1^2+s2^2+λ ≥ 0, g' ≥ minSlope"
function nextSliceCoefficients(θ::AbstractVector, gprev::AbstractVector, q::Int, minSlope, o::SOSOptions=DEFAULT_SOS)
    r = sosSquares(θ, q, o)
    g = polyAdd(gprev, calendarIncrement(r))
    λ = max(zero(eltype(g)), minSlope - minOnReal(polyDerivative(g)))
    g[2] += λ
    return g
end
"minimum slope of slice j: `minSlope` is a number (all slices) or a vector (one per slice)"
slopeAt(minSlope, j) = minSlope isa AbstractVector ? minSlope[j] : minSlope
function surfaceCoefficients(θ::AbstractVector, n::Int, q::Int, minSlope; g0=nothing, o::SOSOptions=DEFAULT_SOS)
    np = sliceParameters(q, o)
    gs = Vector{Vector{eltype(θ)}}(undef, n)
    gprev = g0
    for j = 1:n
        θj = @view θ[(j-1)*np+1:j*np]
        gs[j] = gprev === nothing ? firstSliceCoefficients(θj, q, slopeAt(minSlope, j), o) : nextSliceCoefficients(θj, gprev, q, slopeAt(minSlope, j), o)
        gprev = gs[j]
    end
    return gs
end
"number of slices whose monotonicity lift λ is active"
function liftCount(θ::AbstractVector, n::Int, q::Int, minSlope; o::SOSOptions=DEFAULT_SOS)
    np = sliceParameters(q, o)
    gs = surfaceCoefficients(θ, n, q, minSlope; o=o)
    count(j -> minOnReal(polyDerivative(polyAdd(gs[j-1], calendarIncrement(sosSquares(θ[(j-1)*np+1:j*np], q, o))))) < slopeAt(minSlope, j), 2:n)
end

"x such that g(x) = k for an increasing polynomial g (safeguarded Newton)"
function solveMonotone(g::AbstractVector, dg::AbstractVector, k::Real, guess::Real)
    x = guess
    lo, hi = -Inf, Inf
    for _ = 1:200
        v = horner(g, x) - k
        if v > 0
            hi = min(hi, x)
        else
            lo = max(lo, x)
        end
        d = horner(dg, x)
        xn = x - v / d
        if !(lo < xn < hi) || !isfinite(xn)
            xn = isfinite(lo) && isfinite(hi) ? (lo + hi) / 2 : (isfinite(lo) ? lo + max(1.0, abs(lo)) : hi - max(1.0, abs(hi)))
        end
        if abs(xn - x) <= 1e-14 * max(1.0, abs(x))
            return xn
        end
        x = xn
    end
    return x
end
"Gaussian moments ∫ t^i φ over (x,∞) (upper=true) or (-∞,x), i = 0..n"
function truncatedMoments!(m::AbstractVector, x::Real, upper::Bool)
    φ = normpdf(x)
    sgn = upper ? 1 : -1
    m[1] = upper ? normcdf(-x) : normcdf(x)
    length(m) > 1 && (m[2] = sgn * φ)
    xp = 1.0
    for i = 2:length(m)-1
        xp *= x
        m[i+1] = (i - 1) * m[i-1] + sgn * xp * φ
    end
    m
end
"normalized out-of-the-money price (call for k ≥ 1) and its gradient with respect to the coefficients of g"
function otmPriceAndGradient!(grad::AbstractVector, g::AbstractVector, dg::AbstractVector, k::Real, guess::Real)
    x = solveMonotone(g, dg, k, guess)
    isCall = k >= 1
    truncatedMoments!(grad, x, isCall)
    if isCall
        price = sum(g[i] * grad[i] for i in eachindex(g)) - k * grad[1]
    else
        price = k * grad[1] - sum(g[i] * grad[i] for i in eachindex(g))
        grad .*= -1
    end
    return max(price, 0.0), x
end
otmPrice(g::AbstractVector, k::Real) = otmPriceAndGradient!(zeros(length(g)), g, polyDerivative(g), k, 0.0)[1]
"probability that g(X) < 0 (the collocation is a polynomial, unbounded below)"
negativeMass(g::AbstractVector) = normcdf(solveMonotone(g, polyDerivative(g), 0.0, 0.0))
function priceEuropean(s::PolynomialCollocationSurface, isCall::Bool, strike::Real, j::Int)
    f = s.forwards[j]
    k = strike / f
    p = otmPrice(s.coeffs[j], k)
    otmCall = k >= 1
    return f * (isCall == otmCall ? p : (isCall ? p + 1 - k : p - 1 + k))
end
density(s::PolynomialCollocationSurface, strike::Real, j::Int) = (g = s.coeffs[j]; x = solveMonotone(g, polyDerivative(g), strike / s.forwards[j], 0.0); normpdf(x) / horner(polyDerivative(g), x) / s.forwards[j])

"""
    positiveCutoff(g)

Positive version of the collocation S = g(X), X ~ N(0,1), of mean one: S̃ = g(X) 1{X ≥ x₁} with x₁ > g⁻¹(0) the root of
I(x) = ∫_{-∞}^x g φ (unique: I decreases to its minimum at g⁻¹(0), then increases to one). S̃ has the same mean, an atom
Φ(x₁) at zero, no mass on (0, k₁) and the density of g(X) above k₁ = g(x₁). Its calls and puts are those of g(X) for
k ≥ k₁, and C = 1 - k(1 - Φ(x₁)), P = kΦ(x₁) below: the lower convex envelope of the call prices of g(X) and of the point
(0, 1), which keeps the order of the call prices of a surface free of calendar arbitrage.
Returns (x₁, k₁, atom Φ(x₁)).
"""
function positiveCutoff(g::AbstractVector)
    dg = polyDerivative(g)
    x0 = solveMonotone(g, dg, 0.0, 0.0)
    m = zeros(length(g))
    I(x) = (truncatedMoments!(m, x, false); sum(g[i] * m[i] for i in eachindex(g)))
    lo, hi = x0, x0 + 1.0
    while I(hi) <= 0
        lo, hi = hi, hi + 1.0
    end
    for _ = 1:200 #bisection to the resolution of the floating point numbers
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        I(mid) <= 0 ? (lo = mid) : (hi = mid)
    end
    x1 = hi
    return x1, horner(g, x1), normcdf(x1)
end
"undiscounted price of expiry index j for the positive version of the collocation (`positiveCutoff`)"
function priceEuropeanPositive(s::PolynomialCollocationSurface, isCall::Bool, strike::Real, j::Int)
    f = s.forwards[j]
    k = strike / f
    _, k1, atom = positiveCutoff(s.coeffs[j])
    k >= k1 && return priceEuropean(s, isCall, strike, j)
    return isCall ? f * (1 - k * (1 - atom)) : strike * atom
end

"""
    collocationAt(s, t)

Collocation g_t at any time t, free of arbitrage: g_t = g_j + α(t)(g_{j+1} - g_j) on [T_j, T_{j+1}] (g_0 = 1, T_0 = 0) with
α increasing from 0 to 1, chosen such that the variance of g_t(X) is linear in time (exact when g_{j+1} - g_j is a
multiple of g_j - 1, the Bachelier case); beyond the last expiry, g_t = g_n + c(t) x with the variance extrapolated linearly.
Returns g_t, the polynomial r with ∂_t g_t = α'(t)(x r - r'), and α'(t).
"""
function collocationAt(s::PolynomialCollocationSurface, t::Real)
    n = length(s.expiries)
    j = searchsortedfirst(s.expiries, t) #T_{j-1} < t ≤ T_j
    v(i) = i == 0 ? 0.0 : s.stdevs[i]^2
    T(i) = i == 0 ? 0.0 : s.expiries[i]
    g(i) = i == 0 ? [1.0] : s.coeffs[i]
    if j <= n
        a, b = j - 1, j
        vt = v(a) + (t - T(a)) / (T(b) - T(a)) * (v(b) - v(a))
        sa, sb = sqrt(v(a)), sqrt(v(b))
        if sb - sa > 1e-12 * sb
            α = (sqrt(vt) - sa) / (sb - sa)
            dα = (v(b) - v(a)) / (T(b) - T(a)) / (2sqrt(max(vt, 1e-300))) / (sb - sa)
        else
            α = (t - T(a)) / (T(b) - T(a)); dα = 1 / (T(b) - T(a))
        end
        Δ = polyAdd(g(b), -g(a))
        return polyAdd(g(a), α .* Δ), calendarPolynomial(g(a), g(b)), dα
    end
    #beyond the last expiry: g_n + c x, Var = v_n + 2c E[g_n'] + c^2 = v(t)
    slope = n > 1 ? (v(n) - v(n - 1)) / (T(n) - T(n - 1)) : v(n) / T(n)
    vt = v(n) + (t - T(n)) * slope
    m = gaussianMean(polyDerivative(g(n)))
    c = -m + sqrt(m^2 + vt - v(n))
    dc = slope / (2sqrt(m^2 + vt - v(n)))
    return polyAdd(g(n), [0.0, c]), [1.0], dc
end
"normalized out-of-the-money price at forward moneyness k and time t"
priceNormalized(s::PolynomialCollocationSurface, k::Real, t::Real) = otmPrice(collocationAt(s, t)[1], k)
"""
Dupire local volatility at forward moneyness k and time t, in closed form: ∂_t c = α' r(x_k) φ(x_k) and ∂_kk c = φ(x_k)/g_t'(x_k),
so that σ² = 2 α'(t) r(x_k) g_t'(x_k) / k², with g_t(x_k) = k
"""
function localVolatility(s::PolynomialCollocationSurface, k::Real, t::Real)
    g, r, dα = collocationAt(s, t)
    dg = polyDerivative(g)
    x = solveMonotone(g, dg, k, 0.0)
    return sqrt(max(2dα * horner(r, x) * horner(dg, x), 0.0)) / k
end

"residuals w (model - market) on normalized OTM prices of all slices, and the Jacobian with respect to the coefficients"
function surfaceResiduals!(fvec, Jg, gs, ks, otm, ws)
    row = 0
    col = 0
    for j in eachindex(gs)
        g = ForwardDiff.value.(gs[j])
        dg = polyDerivative(g)
        grad = zeros(length(g))
        x = 0.0
        for i in eachindex(ks[j])
            row += 1
            p, x = otmPriceAndGradient!(grad, g, dg, ks[j][i], x)
            fvec[row] = ws[j][i] * (p - otm[j][i])
            if Jg !== nothing
                @views Jg[row, col+1:col+length(g)] .= ws[j][i] .* grad
            end
        end
        col += length(g)
    end
    fvec
end

function lmFit(θ0, n, q, minSlope, ks, otm, ws; g0=nothing, iterations=1000, o::SOSOptions=DEFAULT_SOS)
    nres = sum(length, ks)
    coeffMap(θ) = reduce(vcat, surfaceCoefficients(θ, n, q, minSlope; g0=g0, o=o))
    f!(fvec, θ) = surfaceResiduals!(fvec, nothing, surfaceCoefficients(θ, n, q, minSlope; g0=g0, o=o), ks, otm, ws)
    function g!(J, θ)
        A = ForwardDiff.jacobian(coeffMap, θ)
        Jg = zeros(nres, size(A, 1))
        surfaceResiduals!(zeros(nres), Jg, surfaceCoefficients(θ, n, q, minSlope; g0=g0, o=o), ks, otm, ws)
        J .= Jg * A
        J
    end
    res = LeastSquaresOptim.optimize!(LeastSquaresProblem(x=copy(θ0), f! = f!, g! = g!, output_length=nres), LevenbergMarquardt(); iterations=iterations)
    return res.minimizer, res
end

"sum of squares parameters (degree q of the squares) of a monotone cubic, in the basis of the options"
function cubicSOSParameters(c::AbstractVector, minSlope, o::SOSOptions=DEFAULT_SOS)
    θ = zeros(sliceParameters(1, o))
    a3 = max(c[4], 1e-8)
    θ[1] = c[3] / sqrt(3a3) #He_1 = x: the cubic has the same coefficients in both bases
    θ[2] = sqrt(3a3)
    θ[3] = sqrt(max(c[2] - c[3]^2 / (3a3) - minSlope, 1e-10))
    for i in eachindex(θ)
        θ[i] == 0 && (θ[i] = 1e-6) #zero is a saddle point of the squares
    end
    θ
end
"""
parameters (in the basis of the options, squares of equal degree q) of r + μ = p1^2 + p2^2, with μ ≥ 0 the smallest shift that
makes r strictly positive: p1 + i p2 = √(leading) ∏ (x - z) over the roots z of r + μ in the upper half plane. Nothing if
the leading coefficient of r (of degree 2q) is not positive.
"""
function sosParametersOf(r::AbstractVector, q::Int, o::SOSOptions=DEFAULT_SOS)
    r = [r; zeros(max(0, 2q + 1 - length(r)))]
    lead = r[2q+1]
    (lead <= 0 || any(!isfinite, r)) && return nothing
    m = minOnReal(r)
    scale = max(abs(m), 1e-12, maximum(abs, r) * 1e-10)
    rs = copy(r); rs[1] += max(0.0, 1e-6 * scale - m)
    rts = Polynomials.roots(Polynomials.Polynomial(rs))
    up = sort(filter(z -> imag(z) > 0, rts), by=real)
    length(up) != q && return nothing
    h = ComplexF64[sqrt(lead)]
    for z in up
        h = polyConv(h, ComplexF64[-z, 1.0])
    end
    o.basis == :monomial && return [real.(h); imag.(h)]
    H = HERMITE_BASIS[q+1]
    return [H \ real.(h); H \ imag.(h)]
end
"Bachelier slope s of 1 + s x from the at-the-money price (linear interpolation of the out-of-the-money prices)"
function bachelierSlope(k::AbstractVector, otm::AbstractVector)
    i = clamp(searchsortedfirst(k, 1.0), 2, length(k))
    c = otm[i-1] + (otm[i] - otm[i-1]) * (1 - k[i-1]) / (k[i] - k[i-1])
    return max(c, 1e-8) / normpdf(0.0) #at k = 1, call = put = s φ(0)
end
"parameters of the next odd degree with the same polynomial up to tiny higher coefficients (for the monomial basis, scaled down)"
function elevate(θ::AbstractVector, d::Int, o::SOSOptions=DEFAULT_SOS; steps=1, relative=1e-3, liftSmall=true)
    q = div(d - 1, 2)
    m = o.equalDegree ? q + 1 : q
    s1, s2 = θ[1:q+1], θ[q+2:q+1+m]
    #new and vanishing coefficients at a small relative size: a vanishing leading coefficient of a square (the optimum of
    #the lower degree on the boundary of the increasing polynomials) is a saddle point that the minimization does not leave
    ε = relative * max(maximum(abs, θ), 1e-8)
    lift(v) = liftSmall ? [abs(x) < ε ? (x < 0 ? -ε : ε) : x for x in v] : v
    return [lift(s1); fill(ε, steps); lift(s2); fill(ε, steps)]
end

"""
    fitPolynomialCollocationSlice(strikes, callPrices, weights, forward; deg, minSlope, gprev)

Fit one slice on undiscounted call prices with an analytic Jacobian (∂C/∂a_k = ∫_{x_K}^∞ x^k φ, the solve for x_K does not
enter the derivative), on out-of-the-money prices, raising the degree from 3 to `deg` (each degree starts from the
previous optimum, `continuation=true`). With `gprev` (coefficients of the previous slice, normalized), the slice is
constrained to be calendar arbitrage free against it. `basis` (:hermite or :monomial) and `equalDegree` choose the
parameterization of the squares. Returns normalized coefficients, the parameters and the last LM result.
"""
function fitPolynomialCollocationSlice(strikes::AbstractVector{T}, callPrices::AbstractVector{T}, weights::AbstractVector{T}, forward::T;
    deg=3, minSlope=1e-6, gprev=nothing, guess=nothing, iterations=1000, basis=:monomial, equalDegree=true, continuation=true) where {T}
    o = SOSOptions(basis, equalDegree)
    k = strikes ./ forward
    otm = @. ifelse(k >= 1, callPrices / forward, callPrices / forward - 1 + k)
    w = weights .* forward
    totalIterations = 0
    fitted = false
    res = nothing
    θlow, resLow = nothing, nothing
    if guess === nothing
        if gprev === nothing
            iso = makeIsotonicCollocationGuess(collect(strikes), collect(callPrices), collect(weights), 1.0, forward, 1.0, deg=3)
            c = Polynomials.coeffs(Polynomial(iso)) ./ forward
            c = [c; zeros(4 - length(c))]
            θ = cubicSOSParameters(c, minSlope, o)
            if continuation
                #two starts for the cubic: the guess of LeFloch and Oosterlee (2019), from the estimated quantiles, and the
                #Bachelier collocation 1 + s x with the at-the-money price (more robust on few quotes)
                θ, r1 = lmFit(θ, 1, 1, minSlope, [k], [otm], [w]; iterations=iterations, o=o)
                θb = fill(1e-6, sliceParameters(1, o)); θb[3] = sqrt(bachelierSlope(k, otm))
                θb, r2 = lmFit(θb, 1, 1, minSlope, [k], [otm], [w]; iterations=iterations, o=o)
                totalIterations += r1.iterations + r2.iterations
                θ, res = r2.ssr < r1.ssr ? (θb, r2) : (θ, r1)
                if minSlope > 1e-6
                    #slope continuation: a large minimum slope may trap both starts near the Bachelier collocation; fit
                    #with a tiny minimum slope, and start from that fit with g' - minSlope as a sum of squares (projected)
                    θs, rs = lmFit(r2.ssr < r1.ssr ? θb : θ, 1, 1, 1e-6, [k], [otm], [w]; iterations=iterations, o=o)
                    gs = firstSliceCoefficients(θs, 1, 1e-6, o)
                    dgs = polyDerivative(gs); dgs[1] -= minSlope
                    θc = sosParametersOf(dgs, 1, o)
                    if θc !== nothing
                        θc, r3 = lmFit(θc, 1, 1, minSlope, [k], [otm], [w]; iterations=iterations, o=o)
                        totalIterations += rs.iterations + r3.iterations
                        r3.ssr < res.ssr && ((θ, res) = (θc, r3))
                    end
                end
                fitted = true
            end
        else
            #Bachelier-like increment: r constant, fitted; the constant starts above the slope deficit of the previous slice,
            #so that the monotonicity lift λ is inactive at the start (the lift is not differentiable where it activates)
            θ = fill(1e-6, sliceParameters(1, o))
            θ[1] = sqrt(1e-6 + 1.01 * max(0, minSlope - minOnReal(polyDerivative(gprev))))
            θ, r0 = lmFit(θ, 1, 1, minSlope, [k], [otm], [w]; g0=gprev, iterations=iterations, o=o)
            totalIterations += r0.iterations
        end
        d = 3
    else
        θ = guess
        d = deg
    end
    if !continuation && d < deg
        θ = elevate(θ, d, o; steps=div(deg - d, 2))
        d = deg
    end
    while true
        if fitted && d == 3
            fitted = false
        else
            θ, res = lmFit(θ, 1, div(d - 1, 2), minSlope, [k], [otm], [w]; g0=gprev, iterations=iterations, o=o)
            totalIterations += res.iterations
            if θlow !== nothing && res.ssr > resLow.ssr
                #the start that escapes the saddle points did worse than the lower degree: start from the lower degree itself
                θ2, res2 = lmFit(elevate(θlow, d - 2, o; relative=1e-8, liftSmall=false), 1, div(d - 1, 2), minSlope, [k], [otm], [w]; g0=gprev, iterations=iterations, o=o)
                totalIterations += res2.iterations
                res2.ssr < res.ssr && ((θ, res) = (θ2, res2))
            end
        end
        d >= deg && break
        θlow, resLow = θ, res
        θ = elevate(θ, d, o)
        d += 2
    end
    g = surfaceCoefficients(θ, 1, div(deg - 1, 2), minSlope; g0=gprev, o=o)[1]
    return g, θ, res, totalIterations
end

"""
    calibratePolynomialCollocationSurface(expiries, forwards, strikes, callPrices, weights; deg=3, minSlope=1e-6, joint=true)

Calendar and butterfly arbitrage free surface of polynomial collocations of odd degree `deg`, with g_j' ≥ `minSlope` (a
number, or a vector with one minimum slope per expiry). `strikes[j]`,
`callPrices[j]` (undiscounted) and `weights[j]` are the quotes of expiry j. The slices are first bootstrapped (each slice
fitted given the previous one, from two starts: a constant calendar polynomial raised in degree, and the independent fit of
the slice), and then refined jointly (`joint=true`) with the Levenberg-Marquardt algorithm. `previous`: the parameters of
a surface of degree deg-2, a second start of the joint step (degree continuation).
Returns the surface, the parameters and the joint LM result (nothing without the joint step).
"""
function calibratePolynomialCollocationSurface(expiries::AbstractVector{T}, forwards::AbstractVector{T}, strikes, callPrices, weights;
    deg=3, minSlope=1e-6, joint=true, iterations=1000, previous=nothing) where {T}
    n = length(expiries)
    q = div(deg - 1, 2)
    θs = Vector{Vector{T}}(undef, n)
    gprev = nothing
    for j = 1:n
        #the independent fit of the slice: the first slice, and a start for the next ones
        gi, θi, ri, _ = fitPolynomialCollocationSlice(strikes[j], callPrices[j], weights[j], forwards[j]; deg=deg, minSlope=slopeAt(minSlope, j), iterations=iterations)
        if gprev === nothing
            g, θs[j] = gi, θi
        else
            g, θs[j], r, _ = fitPolynomialCollocationSlice(strikes[j], callPrices[j], weights[j], forwards[j]; deg=deg, minSlope=slopeAt(minSlope, j), gprev=gprev, iterations=iterations)
            θ0 = sosParametersOf(calendarPolynomial(gprev, gi), q)
            if θ0 !== nothing
                g2, θ2, r2, _ = fitPolynomialCollocationSlice(strikes[j], callPrices[j], weights[j], forwards[j]; deg=deg, minSlope=slopeAt(minSlope, j), gprev=gprev, guess=θ0, iterations=iterations)
                if r2.ssr < r.ssr
                    g, θs[j] = g2, θ2
                end
            end
        end
        gprev = g
    end
    θ = reduce(vcat, θs)
    res = nothing
    if joint
        ks = [strikes[j] ./ forwards[j] for j = 1:n]
        otm = [@. ifelse(ks[j] >= 1, callPrices[j] / forwards[j], callPrices[j] / forwards[j] - 1 + ks[j]) for j = 1:n]
        ws = [weights[j] .* forwards[j] for j = 1:n]
        θ, res = lmFit(θ, n, q, minSlope, ks, otm, ws; iterations=iterations)
        if previous !== nothing
            #degree continuation: the surface of degree deg-2, with tiny higher coefficients
            np = 2q
            θp = reduce(vcat, [elevate(previous[(j-1)*np+1:j*np], deg - 2; relative=1e-8, liftSmall=false) for j = 1:n])
            θ2, res2 = lmFit(θp, n, q, minSlope, ks, otm, ws; iterations=iterations)
            if res2.ssr < res.ssr
                θ, res = θ2, res2
            end
        end
    end
    gs = surfaceCoefficients(θ, n, q, minSlope)
    return PolynomialCollocationSurface(expiries, forwards, [collect(T, g) for g in gs]), θ, res
end
