#Joint fit of the polynomial collocation surface (poly_surface.jl) on the coefficients of the collocations directly. Each
#Levenberg-Marquardt step is a convex quadratic program with semidefinite constraints, solved by Clarabel:
#   E[g_j(Z)] = 1                                      (linear)
#   g_j' - ε_j = Hankel(Q_j),  Q_j ⪰ 0                  (g_j' ≥ ε_j on ℝ, exact: sum of squares in one variable)
#   r_j = T (g_j - g_{j-1}) = Hankel(R_j), R_j ⪰ 0      (no calendar arbitrage, exact: x r_j - r_j' = g_j - g_{j-1})
#The residuals of slice j depend on g_j only: the Jacobian is block-diagonal (analytic, truncated Gaussian moments).
#The constraints are linear in the coefficients, so a step reaches the active constraints directly, where the
#parameterization of poly_surface.jl has vanishing derivatives (flat squares, active lifts) and needs many iterations.
#Three details matter:
# - Jacobi scaling of the step: the diagonal of JᵀJ spans six orders of magnitude, and without scaling the solver
#   tolerance leaves noise on the weakly weighted coefficients, which rejects every step;
# - the Gram basis (1, x/c, .., (x/c)^m), c = 4: in the monomial basis, a coefficient error e of the solver gives
#   r(x) < 0 by e x^{2m} at large |x|;
# - the final surface is rebuilt exactly from the Gram matrices (projected on the PSD cone) as in poly_surface.jl.
import Clarabel
using LinearAlgebra, SparseArrays
export calibratePolynomialCollocationSurfaceSDP

"r (degree N-1) with x r - r' = δ (degree N, E[δ(Z)] = 0): the matrix T, r = T δ (the column of δ_0 is zero)"
function sdpCalendarMatrix(N::Int)
    T = zeros(N, N + 1)
    #r_{N-1} = δ_N, r_{k-1} = δ_k + (k+1) r_{k+1}
    for k = N:-1:1
        T[k, k+1] = 1.0
        k + 2 <= N && (T[k, :] .+= (k + 1) .* T[k+2, :])
    end
    T
end
"svec index of (a,b), a ≤ b, upper triangle column-major (Clarabel PSDTriangleConeT)"
sdpSvecIndex(a, b) = (b - 1) * b ÷ 2 + a
"coefficient of x^k of v(x)ᵀ Q v(x), v = (1, x/c, .., (x/c)^m), as linear rows on the svec variables (unscaled entries)"
function sdpHankelRows(m::Int; c=1.0)
    H = zeros(2m + 1, (m + 1) * (m + 2) ÷ 2)
    for a = 0:m, b = a:m
        H[a+b+1, sdpSvecIndex(a + 1, b + 1)] += (a == b ? 1.0 : 2.0) / c^(a + b)
    end
    H
end
sdpGramMatrix(v, m) = Symmetric([v[sdpSvecIndex(min(a, b), max(a, b))] for a = 1:m+1, b = 1:m+1])
sdpPSDPart(Q) = (e = eigen(Q); Symmetric(e.vectors * Diagonal(max.(e.values, 0.0)) * e.vectors'))

"""exact surface from the Gram matrices, as the construction of poly_surface.jl: g_1' = SOS + ε_1, g_j = g_{j-1} + x r_j - r_j'
with r_j = SOS, and a lift of the linear coefficient if g_j' < ε_j (within the solver tolerance)"""
function sdpExactSurface(grams, n, N, ε, c)
    m = (N - 1) ÷ 2
    nv = (m + 1) * (m + 2) ÷ 2
    Hk = sdpHankelRows(m; c=c)
    sos(k) = (Q = sdpPSDPart(sdpGramMatrix(grams[(k-1)*nv+1:k*nv], m)); Hk * [Q[a, b] for b = 1:m+1 for a = 1:b])
    dp = sos(1)
    dp[1] += ε[1]
    g = integrateFromZero(dp)
    g[1] = 1 - gaussianMean(g)
    gs = [g]
    for j = 2:n
        g = polyAdd(gs[end], calendarIncrement(sos(n + j - 1)))
        g[2] += max(0.0, ε[j] - minOnReal(polyDerivative(g)))
        push!(gs, g)
    end
    gs
end

"weighted residuals and Jacobian of slice j with respect to its coefficients"
function sdpSliceResiduals(g, ks, otm, ws)
    dg = polyDerivative(g)
    r = zeros(length(ks))
    J = zeros(length(ks), length(g))
    grad = zeros(length(g))
    x = 0.0
    for i in eachindex(ks)
        p, x = otmPriceAndGradient!(grad, g, dg, ks[i], x)
        r[i] = ws[i] * (p - otm[i])
        J[i, :] .= ws[i] .* grad
    end
    r, J
end

"""
    sdpJointFit(gs0, ks, otm, ws, ε; iterations=200, tol=1e-10, μ0=1e-3, scale=4.0, exact=true)

Levenberg-Marquardt on the coefficients `gs0` (one vector per expiry, need not be feasible: the first step projects them
on the constraints), each step a semidefinite quadratic program. `ks`, `otm`, `ws`: forward moneyness, out-of-the-money
prices normalized by the forward, and weights per expiry. `ε`: minimum slope per expiry. Returns (coefficients, ssr, iterations).
"""
function sdpJointFit(gs0, ks, otm, ws, ε; iterations=200, tol=1e-10, μ0=1e-3, scale=4.0, exact=true, verbose=false, width=nothing, calendarWidth=nothing)
    n = length(gs0)
    N = length(gs0[1]) - 1
    m = (N - 1) ÷ 2
    ng = N + 1
    nv = (m + 1) * (m + 2) ÷ 2
    #optional bound on the log-slope of the density ratio: g' ± w g'' ≥ 0, i.e. |(ln g')'| ≤ 1/w (two cones per slice)
    lip = width !== nothing
    wj(j) = width isa Number ? Float64(width) : Float64(width[j])
    ncone = lip ? 4n - 1 : 2n - 1
    #optional ratio bound on the calendar polynomial: r_j ± w r_j' ≥ 0, i.e. |(ln r_j)'| ≤ 1/w (no dip to zero and bounce)
    cw = calendarWidth !== nothing
    cwj(j) = calendarWidth isa Number ? Float64(calendarWidth) : Float64(calendarWidth[j-1])
    ncw = cw ? 2(n - 1) : 0
    nx = n * ng + (ncone + ncw) * nv
    gi(j) = (j-1)*ng+1:j*ng
    qi(k) = n*ng+(k-1)*nv+1:n*ng+k*nv
    a = [iseven(i) ? Float64(doubleFactorial(i - 1)) : 0.0 for i = 0:N] #E[Z^i]
    T = sdpCalendarMatrix(N)
    Hk = sdpHankelRows(m; c=scale)
    D = zeros(N, ng)
    for i = 1:N
        D[i, i+1] = i
    end
    D2 = zeros(N, ng) #coefficients of g'' (degree N-2), padded to the length of g'
    for i = 1:N-1
        D2[i, i+2] = i * (i + 1)
    end
    #equalities on the step d: mean, Hankel(Q_j) - D d_j = D g_j - ε_j e_0, Hankel(R_j) - T (d_j - d_{j-1}) = T (g_j - g_{j-1})
    I_, J_, V_ = Int[], Int[], Float64[]
    row = 0
    add!(rr, cols, M) = for i in axes(M, 1), k in axes(M, 2)
        M[i, k] != 0 && (push!(I_, rr + i); push!(J_, cols[k]); push!(V_, M[i, k]))
    end
    for j = 1:n
        add!(row, gi(j), reshape(a, 1, :))
        row += 1
    end
    for j = 1:n
        add!(row, qi(j), Hk)
        add!(row, gi(j), -D)
        row += N
    end
    for j = 2:n
        add!(row, qi(n + j - 1), Hk)
        add!(row, gi(j), -T)
        add!(row, gi(j - 1), T)
        row += N
    end
    if lip #Hankel(L±_j) - (D ± w D2) d_j = (D ± w D2) g_j
        for (k, sg) in enumerate((1.0, -1.0)), j = 1:n
            add!(row, qi(2n - 1 + (k - 1) * n + j), Hk)
            add!(row, gi(j), -(D .+ sg * wj(j) .* D2))
            row += N
        end
    end
    Dr = zeros(N, N) #derivative of r (degree N-1), padded
    for i = 1:N-1
        Dr[i, i+1] = i
    end
    if cw #Hankel(C±_j) - (I ± w Dr) T (d_j - d_{j-1}) = (I ± w Dr) T (g_j - g_{j-1})
        for (k, sg) in enumerate((1.0, -1.0)), j = 2:n
            M = (I + sg * cwj(j) .* Dr) * T
            add!(row, qi(ncone + (k - 1) * (n - 1) + j - 1), Hk)
            add!(row, gi(j), -M)
            add!(row, gi(j - 1), M)
            row += N
        end
    end
    Aeq = sparse(I_, J_, V_, row, nx)
    function eqRhs(G)
        b = Float64[]
        for j = 1:n
            push!(b, 1 - dot(a, G[j]))
        end
        for j = 1:n
            v = D * G[j]
            v[1] -= ε[j]
            append!(b, v)
        end
        for j = 2:n
            append!(b, T * (G[j] - G[j-1]))
        end
        if lip
            for sg in (1.0, -1.0), j = 1:n
                append!(b, (D .+ sg * wj(j) .* D2) * G[j])
            end
        end
        if cw
            for sg in (1.0, -1.0), j = 2:n
                append!(b, (I + sg * cwj(j) .* Dr) * (T * (G[j] - G[j-1])))
            end
        end
        b
    end
    #PSD cones: svec(Q) = -Gc x, with the √2 scaling of the off-diagonal entries
    Gc = sdpConeRows(fill(m + 1, ncone + ncw), n * ng, nx)
    cones = [Clarabel.ZeroConeT(size(Aeq, 1)); [Clarabel.PSDTriangleConeT(m + 1) for _ = 1:ncone+ncw]]
    res = sdpLevenbergMarquardt([Float64.(g) for g in gs0], (g, j) -> sdpSliceResiduals(g, ks[j], otm[j], ws[j]), [Aeq; Gc],
        G -> [eqRhs(G); zeros(size(Gc, 1))], cones; iterations=iterations, tol=tol, μ0=μ0, verbose=verbose)
    (exact && res.feasible) || return res.G, 2res.F, res.iterations
    Ge = sdpExactSurface(res.extra, n, N, ε, scale)
    obj(G) = sum(sum(abs2, sdpSliceResiduals(G[j], ks[j], otm[j], ws[j])[1]) for j = 1:n)
    Ge, obj(Ge), res.iterations
end

"rows of the PSD cones of the given sizes on the svec variables that follow the first `offset` variables (svec = -Gc x)"
function sdpConeRows(sizes, offset, nx)
    Ic, Jc, Vc = Int[], Int[], Float64[]
    row = 0
    col = offset
    for s in sizes
        for bb = 1:s, aa = 1:bb
            idx = sdpSvecIndex(aa, bb)
            push!(Ic, row + idx)
            push!(Jc, col + idx)
            push!(Vc, aa == bb ? -1.0 : -sqrt(2.0))
        end
        row += s * (s + 1) ÷ 2
        col += s * (s + 1) ÷ 2
    end
    sparse(Ic, Jc, Vc, row, nx)
end

"""
    sdpLevenbergMarquardt(G0, residuals, A, rhs, cones; iterations, tol, μ0, verbose)

Levenberg-Marquardt on the coefficient vectors `G0` (one per expiry), each step a conic quadratic program solved by
Clarabel: minimize the Gauss-Newton model in the step d under A [d; v] + s = rhs(G), s ∈ `cones`, where v are the extra
(Gram) variables that follow the steps of all the slices. `residuals(g, j)` returns the weighted residuals of slice j and
their Jacobian with respect to g (block-diagonal problem). The first step projects G0 on the constraints. Returns
(G, F = ssr/2, iterations, extra = v of the last accepted step, feasible).
"""
function sdpLevenbergMarquardt(G0, residuals, A, rhs, cones; iterations=200, tol=1e-10, μ0=1e-3, verbose=false)
    n = length(G0)
    lens = length.(G0)
    offs = cumsum([0; lens])
    gi(j) = offs[j]+1:offs[j+1]
    ngTotal = offs[end]
    nextra = size(A, 2) - ngTotal
    settings = Clarabel.Settings(verbose=false, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10, max_iter=200)
    G = G0
    obj(G) = 0.5 * sum(sum(abs2, residuals(G[j], j)[1]) for j = 1:n)
    feasible = false
    F = obj(G)
    μ = μ0
    ν = 2.0
    it = 0
    extra = zeros(nextra)
    done() = (G=G, F=F, iterations=it, extra=extra, feasible=feasible)
    while it < iterations
        it += 1
        rs = Vector{Vector{Float64}}(undef, n)
        Js = Vector{Matrix{Float64}}(undef, n)
        Threads.@threads for j = 1:n
            rs[j], Js[j] = residuals(G[j], j)
        end
        Hd = blockdiag([sparse(J' * J) for J in Js]...)
        gr = reduce(vcat, [J' * r for (J, r) in zip(Js, rs)])
        dH = diag(Hd)
        dH = max.(dH, 1e-12 * maximum(dH))
        b = rhs(G)
        Sd = Diagonal(1 ./ sqrt.(dH)) #Jacobi scaling of the step
        Hs = Sd * Hd * Sd
        gs_ = Sd * gr
        As = A * blockdiag(sparse(Sd), sparse(1.0I, nextra, nextra))
        accepted = false
        while !accepted
            P = blockdiag(sparse(Hs + μ * I), sparse(1e-12 * I, nextra, nextra))
            q = Vector{Float64}([gs_; zeros(nextra)])
            solver = Clarabel.Solver()
            Clarabel.setup!(solver, sparse(triu(P)), q, As, b, cones, settings)
            res = Clarabel.solve!(solver)
            if !(res.status == Clarabel.SOLVED || res.status == Clarabel.ALMOST_SOLVED)
                verbose && println("  solver ", res.status, " μ ", μ)
                μ *= ν
                ν *= 2
                μ > 1e14 && return done()
                continue
            end
            d = Sd * res.x[1:ngTotal]
            Gn = [G[j] .+ d[gi(j)] for j = 1:n]
            pred = -(dot(gr, d) + 0.5 * dot(d, Hd * d))
            #converged: the predicted decrease is at the level of the solver noise, or the quotes are fitted exactly
            feasible && (abs(pred) <= 1e-8 * F || F <= 1e-14) && return done()
            Fn = obj(Gn)
            ρ = pred > 0 ? (F - Fn) / pred : -1.0
            if ρ > 0 || !feasible #the first step is the projection on the constraints
                accepted = true
                verbose && println("it ", it, " F ", F, " → ", Fn, " μ ", μ, feasible ? "" : " (projection)")
                conv = feasible && ((F - Fn) <= tol * F || norm(d, Inf) <= 1e-12)
                G = Gn
                F = Fn
                feasible = true
                extra = res.x[ngTotal+1:end]
                μ *= ρ > 0 ? max(1 / 3, 1 - (2ρ - 1)^3) : 1.0
                ν = 2.0
                conv && return done()
            else
                μ *= ν
                ν *= 2
                μ > 1e14 && return done()
            end
        end
    end
    done()
end

"""
    calibratePolynomialCollocationSurfaceSDP(expiries, forwards, strikes, callPrices, weights; deg=3, minSlope=1e-6, start=nothing)

Calendar and butterfly arbitrage free surface of polynomial collocations of odd degree `deg`, with g_j' ≥ `minSlope` (a
number or one per expiry), fitted jointly on the coefficients by Levenberg-Marquardt steps that are semidefinite quadratic
programs (see `calibratePolynomialCollocationSurface` for the arguments). The start is the independent fit of each slice,
or the coefficients `start` (for example a surface of degree deg-2 raised in degree); it need not be arbitrage free.
`width` (a number or one per expiry, in units of the Gaussian quantile): optional bound |(ln g')'| ≤ 1/width, so that the
density ratio (density of S over φ, = 1/g') cannot change by more than a factor e over a width `width`: no spikes.
Imposed as g' ± width g'' sums of squares, within the solver tolerance (not rebuilt exactly as the calendar condition).
`calendarWidth` (w, a number or one per pair): ratio bound r_j ± w r_j' ≥ 0, |(ln r_j)'| ≤ 1/w: the calendar polynomial,
and with it the local variance, changes by at most a factor e over a width w of the quantile (no dip to zero and
bounce). Within the solver tolerance.
Returns the surface and (ssr, iterations).
"""
function calibratePolynomialCollocationSurfaceSDP(expiries::AbstractVector{T}, forwards::AbstractVector{T}, strikes, callPrices, weights;
    deg=3, minSlope=1e-6, start=nothing, iterations=200, tol=1e-10, scale=4.0, width=nothing, calendarWidth=nothing) where {T}
    n = length(expiries)
    ε = [slopeAt(minSlope, j) for j = 1:n]
    gs0 = if start === nothing
        [fitPolynomialCollocationSlice(strikes[j], callPrices[j], weights[j], forwards[j]; deg=deg, minSlope=ε[j])[1] for j = 1:n]
    else
        [[g; zeros(deg + 1 - length(g))] for g in start]
    end
    ks = [strikes[j] ./ forwards[j] for j = 1:n]
    otm = [@. ifelse(ks[j] >= 1, callPrices[j] / forwards[j], callPrices[j] / forwards[j] - 1 + ks[j]) for j = 1:n]
    ws = [weights[j] .* forwards[j] for j = 1:n]
    gs, ssr, it = sdpJointFit(gs0, ks, otm, ws, ε; iterations=iterations, tol=tol, scale=scale, width=width, calendarWidth=calendarWidth)
    return PolynomialCollocationSurface(expiries, forwards, [collect(T, g) for g in gs]), (ssr=ssr, iterations=it)
end
