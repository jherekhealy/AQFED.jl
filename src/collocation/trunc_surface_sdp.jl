#Surface of polynomial collocations on a truncated Gaussian reference, for an asset on [0, ∞): X ~ N(0,1) conditioned on
#X ≥ x* (x* common to all the expiries), S_T/F(0,T) = g_T(X), g_T increasing on [x*, ∞), g_T(x*) ≥ 0.
#Joint fit by the Levenberg-Marquardt steps of poly_surface_sdp.jl (conic quadratic programs, Clarabel), on the
#coefficients in X (as the Gaussian surface: well scaled), with the constraints, all linear in the coefficients:
#   E[g_j(X)] = 1                                                       (mean)
#   g_j(x*) ≥ 0                                                         (positive asset)
#   g_j' - ε_j = σ0 + (x - x*) σ1,  σ0, σ1 sums of squares               (g_j' ≥ ε_j on [x*, ∞), exact)
#   g_j - g_{j-1} = x r_j - r_j' - ρ_j λ*,  ρ_j = r_j(x*) ≥ 0            (r_j = T (g_j - g_{j-1}), T of the Gaussian case)
#   (1 + β(x - x*)) r_j - ρ_j = (x - x*) H_j,  H_j = σ0 + (x - x*) σ1    (no calendar arbitrage, sufficient)
#with λ* = φ(x*)/Q(x*) and β = λ* - x*. The convex order of g_{j-1}(X) and g_j(X) holds if
#D(z) = ∫_{x*}^z (g_j - g_{j-1}) φ/Q ≤ 0 for z ≥ x*, that is r_j(z) ≥ ρ_j M(z)/M(x*) with the Mills ratio M = Q/φ. The
#hazard rate λ = 1/M is convex, so M(z)/M(x*) ≤ 1/(1 + β(z - x*)) (tangent at x*): the last condition is sufficient.
#Monotonicity and calendar order are exact by construction of the final surface (Gram matrices projected on the PSD cone,
#the divisibility by 1 + β(x - x*) restored by a nonnegative shift, a lift r_j += κ for the minimum slope); the floor
#g_j(x*) decreases by H_j(x*) ≥ 0 from one expiry to the next; it is made nonnegative by a mixture with the constant one,
#(1 - a) g_j + a, of the order of the solver tolerance.
export TruncatedCollocationSurface, calibrateTruncatedCollocationSurfaceSDP

struct TruncatedCollocationSurface{T}
    expiries::Vector{T}
    forwards::Vector{T}
    xstar::T #truncation of the standard normal reference
    coeffs::Vector{Vector{T}} #coefficients of g_T in increasing powers of X, normalized forward (mean 1 for X ≥ x*)
end

"E[X^i 1{X ≥ z}] / Q(x*), X ~ N(0,1), i = 0..length(m)-1 (z ≥ x*)"
truncatedUpperMoments!(m::AbstractVector, xs::Real, z::Real) = (truncatedMoments!(m, max(z, xs), true); m ./= normcdf(-xs); m)
truncatedMoments(xs::Real, n::Int) = truncatedUpperMoments!(zeros(n + 1), xs, xs)
"minimum of a polynomial on [xs, ∞) (-Inf if unbounded below)"
function minOnHalfLine(h::AbstractVector, xs::Real)
    best = horner(h, xs)
    length(h) == 1 && return best
    h[end] < 0 && return -Inf
    for ri in Polynomials.roots(Polynomials.Polynomial(polyDerivative(h)))
        if abs(imag(ri)) < 1e-10 * max(1, abs(ri)) && real(ri) > xs
            best = min(best, horner(h, real(ri)))
        end
    end
    best
end
"x ≥ xs with g(x) = k for g increasing on [xs, ∞) (xs if k ≤ g(xs)), safeguarded Newton"
function truncatedSolve(g::AbstractVector, dg::AbstractVector, xs::Real, k::Real, guess::Real)
    k <= horner(g, xs) && return float(xs)
    lo, hi = float(xs), max(xs + 1.0, guess)
    while horner(g, hi) < k
        lo, hi = hi, hi + 2(hi - xs)
    end
    x = clamp(guess, lo, hi)
    for _ = 1:200
        v = horner(g, x) - k
        v > 0 ? (hi = min(hi, x)) : (lo = max(lo, x))
        xn = x - v / horner(dg, x)
        (lo < xn < hi && isfinite(xn)) || (xn = (lo + hi) / 2)
        abs(xn - x) <= 1e-14 * max(1.0, abs(x)) && return xn
        x = xn
    end
    x
end
"normalized out-of-the-money price (call for k ≥ 1) and its gradient with respect to the coefficients (envelope)"
function truncatedOtmPriceAndGradient!(grad::AbstractVector, g, dg, xs, total, k, guess)
    z = truncatedSolve(g, dg, xs, k, guess)
    truncatedUpperMoments!(grad, xs, z)
    if k >= 1
        price = dot(g, grad) - k * grad[1]
    else
        grad .= total .- grad #lower moments
        price = k * grad[1] - dot(g, grad)
        grad .*= -1
    end
    return max(price, 0.0), z
end
function truncatedSliceResiduals(g, xs, total, ks, otm, ws)
    dg = polyDerivative(g)
    r = zeros(length(ks))
    J = zeros(length(ks), length(g))
    grad = zeros(length(g))
    z = float(xs)
    for i in eachindex(ks)
        p, z = truncatedOtmPriceAndGradient!(grad, g, dg, xs, total, ks[i], z)
        r[i] = ws[i] * (p - otm[i])
        J[i, :] .= ws[i] .* grad
    end
    r, J
end
"undiscounted price of expiry index j"
function priceEuropean(s::TruncatedCollocationSurface, isCall::Bool, strike::Real, j::Int)
    f = s.forwards[j]
    k = strike / f
    g = s.coeffs[j]
    grad = zeros(length(g))
    p, _ = truncatedOtmPriceAndGradient!(grad, g, polyDerivative(g), s.xstar, truncatedMoments(s.xstar, length(g) - 1), k, s.xstar)
    otmCall = k >= 1
    return f * (isCall == otmCall ? p : (isCall ? p + 1 - k : p - 1 + k))
end
"density of S_T at `strike` for expiry index j (zero below the floor g_j(x*) F)"
function density(s::TruncatedCollocationSurface, strike::Real, j::Int)
    g = s.coeffs[j]
    dg = polyDerivative(g)
    k = strike / s.forwards[j]
    k <= horner(g, s.xstar) && return 0.0
    x = truncatedSolve(g, dg, s.xstar, k, s.xstar)
    return normpdf(x) / normcdf(-s.xstar) / horner(dg, x) / s.forwards[j]
end

"quotient q of p = (x - t) q + p(t) (synthetic division)"
function divideLinear(p::AbstractVector, t::Real)
    N = length(p) - 1
    q = zeros(promote_type(eltype(p), typeof(t)), N)
    q[N] = p[N+1]
    for k = N-1:-1:1
        q[k] = p[k+1] + t * q[k+1]
    end
    q
end
"H = ((1 + β(x - x*)) r - r(x*)) / (x - x*) = B r (r and H of degree N-1)"
function truncatedDivisionMatrix(N::Int, xs::Real, β::Real)
    B = zeros(N, N)
    for k = 1:N
        r = zeros(N)
        r[k] = 1.0
        p = polyAdd((1 - β * xs) .* r, β .* [0.0; r])
        p[1] -= xs^(k - 1)
        B[:, k] .= divideLinear(p, xs)[1:N]
    end
    B
end
"rows of σ0 + (x - x*) σ1 (degree 2m) on the svec variables of the Gram matrices of σ0 (size m+1) and σ1 (size m)"
function truncatedHankelRows(m::Int, xs::Real, c)
    H1 = sdpHankelRows(m - 1; c=c)
    z = zeros(1, size(H1, 2))
    [sdpHankelRows(m; c=c) ([z; H1; z] .- xs .* [H1; z; z])]
end
function truncatedSOS(v, m, xs, c)
    nv0 = (m + 1) * (m + 2) ÷ 2
    Q0 = sdpPSDPart(sdpGramMatrix(v[1:nv0], m))
    Q1 = sdpPSDPart(sdpGramMatrix(v[nv0+1:end], m - 1))
    truncatedHankelRows(m, xs, c) * [[Q0[a, b] for b = 1:m+1 for a = 1:b]; [Q1[a, b] for b = 1:m for a = 1:b]]
end
"g + κ (x - λ*): the lift r += κ (slope κ, same mean, same calendar order, floor lower by βκ)"
truncatedLift(g, κ, λs) = (h = copy(g); h[1] -= κ * λs; h[2] += κ; h)

"exact surface from the Gram matrices: g_1' = σ0 + (x - x*) σ1 + ε_1, mean one; g_j = g_{j-1} + x r_j - r_j' - ρ_j λ*"
function truncatedExactSurface(grams, G, N, ε, xs, c)
    n = length(G)
    m = (N - 1) ÷ 2
    nb = (m + 1) * (m + 2) ÷ 2 + m * (m + 1) ÷ 2
    sos(k) = truncatedSOS(grams[(k-1)*nb+1:k*nb], m, xs, c)
    total = truncatedMoments(xs, N)
    λs = normpdf(xs) / normcdf(-xs)
    β = λs - xs
    T = sdpCalendarMatrix(N)
    dp = sos(1)
    dp[1] += ε[1]
    g = integrateFromZero(dp)
    g[1] = 1 - dot(g[2:end], total[2:end])
    gs = [g]
    t = xs - 1 / β #root of 1 + β(x - x*)
    for j = 2:n
        H = sos(n + j - 1)
        ρ = max(0.0, horner(T * (G[j] - G[j-1]), xs))
        Ht = horner(H, t)
        Ht <= β * ρ ? (H[1] += β * ρ - Ht) : (ρ = Ht / β) #divisibility of ρ + (x - x*) H by 1 + β(x - x*)
        p = polyAdd([-xs .* H; 0.0], [0.0; H])
        p[1] += ρ
        r = divideLinear(p, t) ./ β
        δ = calendarIncrement(r)
        δ[1] -= horner(r, xs) * λs
        g = polyAdd(gs[end], δ)
        κ = ε[j] - minOnHalfLine(polyDerivative(g), xs)
        κ > 0 && (g = truncatedLift(g, κ, λs))
        push!(gs, g)
    end
    #the floors g_j(x*) are nonnegative up to the solver tolerance: mix with the constant one, (1 - a) g_j + a, the same a
    #for all the expiries (same mean, differences scaled by 1 - a: same calendar order; slopes ≥ (1 - a) ε_j)
    a = maximum(max(0.0, -horner(g, xs)) / (1 - horner(g, xs)) for g in gs)
    if a > 0
        for g in gs
            g .*= 1 - a
            g[1] += a
        end
    end
    gs
end

"""
    truncatedJointFit(gs0, xs, ks, otm, ws, ε; iterations=200, tol=1e-10, scale=4.0)

Joint fit of the coefficients of the collocations on the truncated Gaussian reference X | X ≥ `xs`. `gs0`: start (need
not be feasible). Returns (coefficients, ssr, iterations, feasible).
"""
function truncatedJointFit(gs0, xs, ks, otm, ws, ε; iterations=200, tol=1e-10, scale=4.0, exact=true, verbose=false, width=nothing)
    n = length(gs0)
    N = length(gs0[1]) - 1
    m = (N - 1) ÷ 2
    m >= 1 || throw(DomainError(N, "the degree must be odd and at least 3"))
    ng = N + 1
    nb = (m + 1) * (m + 2) ÷ 2 + m * (m + 1) ÷ 2
    npairs = 2n - 1 #monotonicity of each slice, calendar order of each pair of slices
    #optional slope-ratio bound g' ± w g'' ≥ 0 on [x*, ∞): two more half-line sums of squares per slice (after the others)
    lip = width !== nothing
    wj(j) = width isa Number ? Float64(width) : Float64(width[j])
    nblocks = lip ? npairs + 2n : npairs
    nx = n * ng + nblocks * nb
    gi(j) = (j-1)*ng+1:j*ng
    qi(k) = n*ng+(k-1)*nb+1:n*ng+k*nb
    total = truncatedMoments(xs, N)
    λs = normpdf(xs) / normcdf(-xs)
    β = λs - xs
    T = sdpCalendarMatrix(N)
    BT = truncatedDivisionMatrix(N, xs, β) * T
    e = [xs^k for k = 0:N] #evaluation at x*
    ρrow = reshape(e[1:N], 1, :) * T
    Hk = truncatedHankelRows(m, xs, scale)
    D = zeros(N, ng)
    for i = 1:N
        D[i, i+1] = i
    end
    I_, J_, V_ = Int[], Int[], Float64[]
    row = 0
    add!(rr, cols, M) = for i in axes(M, 1), k in axes(M, 2)
        M[i, k] != 0 && (push!(I_, rr + i); push!(J_, cols[k]); push!(V_, M[i, k]))
    end
    for j = 1:n #mean
        add!(row, gi(j), reshape(total, 1, :))
        row += 1
    end
    for j = 1:n #Hankel(σ_j) - D d_j = D g_j - ε_j e_0
        add!(row, qi(j), Hk)
        add!(row, gi(j), -D)
        row += N
    end
    for j = 2:n #Hankel(σ) - BT (d_j - d_{j-1}) = BT (g_j - g_{j-1})
        add!(row, qi(n + j - 1), Hk)
        add!(row, gi(j), -BT)
        add!(row, gi(j - 1), BT)
        row += N
    end
    D2 = zeros(N, ng) #g'' padded to the length of g'
    for i = 1:N-1
        D2[i, i+2] = i * (i + 1)
    end
    if lip #Hankel(σ±_j) - (D ± w D2) d_j = (D ± w D2) g_j
        for (k, sg) in enumerate((1.0, -1.0)), j = 1:n
            add!(row, qi(npairs + (k - 1) * n + j), Hk)
            add!(row, gi(j), -(D .+ sg * wj(j) .* D2))
            row += N
        end
    end
    neq = row
    for j = 1:n #g_j(x*) + d_j(x*) ≥ 0
        add!(row, gi(j), -reshape(e, 1, :))
        row += 1
    end
    for j = 2:n #ρ_j = r_j(x*) ≥ 0
        add!(row, gi(j), -ρrow)
        add!(row, gi(j - 1), ρrow)
        row += 1
    end
    A = sparse(I_, J_, V_, row, nx)
    sizes = reduce(vcat, [[m + 1, m] for _ = 1:nblocks])
    Gc = sdpConeRows(sizes, n * ng, nx)
    function rhs(G)
        b = [1 - dot(total, G[j]) for j = 1:n]
        for j = 1:n
            v = D * G[j]
            v[1] -= ε[j]
            append!(b, v)
        end
        for j = 2:n
            append!(b, BT * (G[j] - G[j-1]))
        end
        if lip
            for sg in (1.0, -1.0), j = 1:n
                append!(b, (D .+ sg * wj(j) .* D2) * G[j])
            end
        end
        append!(b, [dot(e, G[j]) for j = 1:n])
        append!(b, [dot(ρrow, G[j] - G[j-1]) for j = 2:n])
        [b; zeros(size(Gc, 1))]
    end
    cones = [Clarabel.ZeroConeT(neq); Clarabel.NonnegativeConeT(row - neq); [Clarabel.PSDTriangleConeT(s) for s in sizes]]
    res = sdpLevenbergMarquardt([Float64.(g) for g in gs0], (g, j) -> truncatedSliceResiduals(g, xs, total, ks[j], otm[j], ws[j]),
        [A; Gc], rhs, cones; iterations=iterations, tol=tol, verbose=verbose)
    (exact && res.feasible) || return res.G, 2res.F, res.iterations, res.feasible
    Ge = truncatedExactSurface(res.extra, res.G, N, ε, xs, scale)
    Ge, sum(sum(abs2, truncatedSliceResiduals(Ge[j], xs, total, ks[j], otm[j], ws[j])[1]) for j = 1:n), res.iterations, true
end

"""
    calibrateTruncatedCollocationSurfaceSDP(expiries, forwards, strikes, callPrices, weights; deg=3, xstar=-4.0, minSlope=1e-6, start=nothing)

Calendar and butterfly arbitrage free surface of polynomial collocations of odd degree `deg` on the standard normal
reference truncated at `xstar`, common to all the expiries: the asset is positive, with a floor g_j(x*) F_j ≥ 0 (no atom,
no negative values). Arguments as `calibratePolynomialCollocationSurfaceSDP`. `xstar` may also be a collection of values,
the surface of smallest error is returned (the constraints are linear in the coefficients for a given truncation only).
The start is the independent fit of each slice on the full Gaussian reference (or `start`); it need not be feasible.
`width` (optional, as in `calibratePolynomialCollocationSurfaceSDP`): slope-ratio bound g' ± width g'' ≥ 0 on [x*, ∞),
within the solver tolerance.
Returns the surface and (ssr, iterations).
"""
function calibrateTruncatedCollocationSurfaceSDP(expiries::AbstractVector{T}, forwards::AbstractVector{T}, strikes, callPrices, weights;
    deg=3, xstar=-4.0, minSlope=1e-6, start=nothing, iterations=200, tol=1e-10, scale=4.0, width=nothing) where {T}
    n = length(expiries)
    ε = [slopeAt(minSlope, j) for j = 1:n]
    ks = [strikes[j] ./ forwards[j] for j = 1:n]
    otm = [@. ifelse(ks[j] >= 1, callPrices[j] / forwards[j], callPrices[j] / forwards[j] - 1 + ks[j]) for j = 1:n]
    ws = [weights[j] .* forwards[j] for j = 1:n]
    gs0 = if start === nothing
        [fitPolynomialCollocationSlice(strikes[j], callPrices[j], weights[j], forwards[j]; deg=deg, minSlope=ε[j])[1] for j = 1:n]
    else
        [[g; zeros(deg + 1 - length(g))] for g in start]
    end
    best = nothing
    for xs in xstar
        gs, ssr, it, feasible = truncatedJointFit(gs0, Float64(xs), ks, otm, ws, ε; iterations=iterations, tol=tol, scale=scale, width=width)
        feasible || continue
        if best === nothing || ssr < best[2]
            best = (TruncatedCollocationSurface(collect(expiries), collect(forwards), T(xs), [collect(T, g) for g in gs]), ssr, it)
        end
    end
    best === nothing && error("no feasible step for the truncations ", xstar)
    return best[1], (ssr=best[2], iterations=best[3])
end
