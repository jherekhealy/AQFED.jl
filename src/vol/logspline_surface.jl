#Surface of log-spline collocations (collocation/logspline.jl) free of static arbitrage, fitted to the quotes:
# 1. targets: the quotes, and wing strikes beyond them that only place the end knots (wingWeight=0 by default: a smooth
#    prior there, least-squares multiquadric on the implied variance extrapolated C¹, bends the far wings of the fit).
#    With targets=:projected (the first version), the quotes are projected on the closest arbitrage-free call prices,
#    piecewise linear in the strike on the union of the strikes (a single sparse QP); it gains nothing on SPX;
# 2. common knots in z: uniform over the Black quantiles of the quotes, and one knot at each end of the targets;
# 3. independent slices from an exponential-spline start, a bootstrap (slice by slice) and a joint fit on the slopes directly
#    by sequential QP: star order s_{j,k} ≥ s_{j-1,k} at the knots (no calendar arbitrage), floor κσ_j√T_j and cap on the
#    slopes, roughness penalty λ on the second differences of log s_j (logPenalty=false: of s_j/σ_j√T_j) and monotone
#    tails, slopes non-decreasing
#    outwards from the first knot beyond the quotes of each expiry (joint stages only);
# 4. knot refinement: midpoints inserted (exact for s piecewise linear), joint fit again.
#Between the expiries, the slopes are interpolated linearly in time: they stay non-decreasing at each knot, and the
#continuum of slices is free of calendar arbitrage.
import AQFED.Collocation.LogSplineModel as LSM
import AQFED.Collocation.LogSplineModel: LogSpline
using SpecialFunctions: erfc
export LogSplineSurface, calibrateLogSplineSurface, arbitrageFreeTargets

"""total variance w(y) extrapolated beyond [yL, yR] with the value and slope at the edge (C¹): linearly if the slope
increases outwards (capped below Lee's bound), otherwise with a slope decaying exponentially to zero"""
function extrapolatedTotalVariance(w, y, yL, yR)
    yL <= y <= yR && return w(y)
    ye = y < yL ? yL : yR
    he = 1e-5
    we = w(ye)
    wp = (w(ye + he) - w(ye - he)) / (2he)
    outward = y < yL ? -wp : wp
    d = abs(y - ye)
    outward >= 0 && return we + min(outward, 1.9) * d
    h = min(0.5, we / (2abs(outward)))
    return we + outward * h * (1 - exp(-d / h))
end
"least-squares multiquadric prior on the implied variance of one expiry (16 centers over the quotes): w(y)"
function priorTotalVariance(T, y, vols; m=16, μ=1e-6)
    p = fitMultiquadricSurface2D([T], [1.0], [y], [vols]; weights=[ones(length(y)) ./ (2 .* vols)], m=min(m, length(y)), bandwidth=:spacing, roughness=μ)
    yL, yR = y[1], y[end]
    yy -> extrapolatedTotalVariance(z -> totalVarianceDerivatives(p, z, T)[1], yy, yL, yR)
end
"""wing log-moneyness of an expiry: `nw` points on each side beyond the quotes, up to `nsd` standard deviations √w of the
edge (at least `nsd0` at-the-money standard deviations from the money), uniform in standard deviations"""
function wingPoints(w, yL, yR; nw=12, nsd=3.0, nsd0=6.0)
    s0 = sqrt(w(0.0))
    lo = min(yL - nsd * sqrt(w(yL)), -nsd0 * s0)
    hi = max(yR + nsd * sqrt(w(yR)), nsd0 * s0)
    left = yL > lo ? collect(range(lo, yL, length=nw + 1)[1:end-1]) : Float64[]
    right = yR < hi ? collect(range(yR, hi, length=nw + 1)[2:end]) : Float64[]
    left, right
end
normcdfq(x) = 0.5 * erfc(-x / sqrt(2))
blackCallNormalized(k, v) = (s = sqrt(v); s <= 0 ? max(1 - k, 0.0) : (d1 = (-log(k) + v / 2) / s; normcdfq(d1) - k * normcdfq(d1 - s)))
"vega of the normalized call per unit of total implied volatility σ√T"
blackVegaNormalized(k, v) = (s = sqrt(v); d1 = (-log(k) + v / 2) / s; exp(-d1^2 / 2) / sqrt(2π))

"""
    arbitrageFreeTargets(ttes, ys, vols; wingWeight=0.0, nw=12, project=true)

Per expiry j: target log-moneyness `ys` (wing points of the prior and the quotes), call prices normalized by the forward,
and weights 1/vega (relative weight `wingWeight` on the wing points), then the closest arbitrage-free call prices on the
common grid. Returns (yt, ct, wt, cqp, isQuote): per expiry the target log-moneyness, target and projected prices,
weights, and the mask of the quotes. The weights are per unit of implied volatility. With `project=false`, the
"projected" prices are the target prices themselves (no quadratic program).
"""
function arbitrageFreeTargets(ttes, ys, vols; wingWeight=0.0, nw=12, project=true)
    n = length(ttes)
    yt = Vector{Vector{Float64}}(undef, n)
    ct = similar(yt)
    wt = similar(yt)
    tv = similar(yt)
    isQ = Vector{BitVector}(undef, n)
    for j = 1:n
        T, y, v = ttes[j], ys[j], vols[j]
        w = priorTotalVariance(T, y, v)
        l, r = wingPoints(w, y[1], y[end]; nw=nw)
        yt[j] = vcat(l, y, r)
        vv = vcat(w.(l), v .^ 2 .* T, w.(r))
        ct[j] = blackCallNormalized.(exp.(yt[j]), vv)
        tv[j] = vv
        wt[j] = [1 / (max(blackVegaNormalized(exp(yy), vi), 1e-3) * sqrt(T)) for (yy, vi) in zip(yt[j], vv)] #vega floor: conditioning of the QP
        isQ[j] = vcat(falses(length(l)), trues(length(y)), falses(length(r)))
        wt[j][.!isQ[j]] .*= wingWeight
    end
    cqp = project ? projectArbitrageFree(yt, ct, wt, tv) : deepcopy(ct)
    yt, ct, wt, cqp, isQ
end

"""closest arbitrage-free prices: min Σ_j Σ_i w_ji² (c_j(k_ji) - ĉ_ji)² over piecewise linear convex slices on the union of
the strikes, increasing in the expiry at every grid strike; returns the projected prices at the targets.
Strikes closer than `rtol` (relative) are merged into one grid strike; the target price is moved to the grid strike with
the Black slope ∂c/∂k = -Φ(d₂) of the target total variance `tv`, and back."""
function projectArbitrageFree(yt, ct, wt, tv; rtol=1e-4)
    n = length(yt)
    ks = sort(exp.(reduce(vcat, yt)))
    k = [ks[1]]
    for x in ks[2:end]
        x > k[end] * (1 + rtol) && push!(k, x)
    end
    m = length(k)
    h = diff(k)
    gridIndex(x) = (i = searchsortedlast(k, x * (1 + 1e-14)); i == 0 ? 1 : i)
    slope(x, v) = -normcdfq((-log(x) - v / 2) / sqrt(v))
    idx(j, i) = (j - 1) * m + i
    N = n * m
    P = spzeros(N, N)
    q = zeros(N)
    for j = 1:n
        for (yy, c, w, v) in zip(yt[j], ct[j], wt[j], tv[j])
            x = exp(yy)
            i = gridIndex(x)
            cg = c + slope(x, v) * (k[i] - x)
            P[idx(j, i), idx(j, i)] += w^2
            q[idx(j, i)] -= w^2 * cg
        end
    end
    #a tiny ridge on the free values only (strikes without a target of that expiry) keeps P positive definite
    s = minimum(P.nzval)
    for t = 1:N
        P[t, t] == 0 && (P[t, t] = 1e-8 * s)
    end
    I_, J_, V_ = Int[], Int[], Float64[]
    hv = Float64[]
    r = 0
    row!(cols, vals, b) = (r += 1; for (cc, vv) in zip(cols, vals); push!(I_, r); push!(J_, cc); push!(V_, vv); end; push!(hv, b))
    for j = 1:n
        #G x ≤ h. 1 - k_1 ≤ c_1 ≤ 1
        row!([idx(j, 1)], [-1.0], -(1 - k[1]))
        row!([idx(j, 1)], [1.0], 1.0)
        #slope from (0, 1) to (k_1, c_1) ≤ slope of the first interval
        row!([idx(j, 1), idx(j, 2)], [1 / k[1] + 1 / h[1], -1 / h[1]], 1 / k[1])
        for i = 2:m-1 #convexity
            row!([idx(j, i - 1), idx(j, i), idx(j, i + 1)], [1 / h[i-1], -1 / h[i-1] - 1 / h[i], 1 / h[i]] .* -1, 0.0)
        end
        row!([idx(j, m - 1), idx(j, m)], [-1.0, 1.0], 0.0) #last slope ≤ 0
        row!([idx(j, m)], [-1.0], 0.0) #c_m ≥ 0
        if j < n #calendar c_j ≤ c_{j+1}
            for i = 1:m
                row!([idx(j, i), idx(j + 1, i)], [1.0, -1.0], 0.0)
            end
        end
    end
    G = sparse(I_, J_, V_, r, N)
    sc = maximum(abs, P.nzval) #objective scaled to O(1)
    x = fenglerClarabel(sparse(triu(P ./ sc)), q ./ sc, G, hv, 0, r)
    [[(xx = exp(yy); i = gridIndex(xx); x[idx(j, i)] + slope(xx, v) * (xx - k[i])) for (yy, v) in zip(yt[j], tv[j])] for j = 1:n]
end

logSplineIV(c, y, T) = (k = exp(y); p = k >= 1 ? c : c - 1 + k; p <= 0 ? NaN : try impliedVolatility(k >= 1, p, 1.0, k, T, 1.0) catch; NaN end)
otmOfTargets(yv, c) = [exp(y) >= 1 ? ci : ci - 1 + exp(y) for (y, ci) in zip(yv, c)]
"targets with a finite implied volatility: moneyness, OTM prices, weights, implied vols, log-moneyness"
function logSplineTargetsData(ttes, yt, cqp, wt)
    n = length(ttes)
    vt = [[logSplineIV(cqp[j][i], yt[j][i], ttes[j]) for i in eachindex(yt[j])] for j in 1:n]
    keep = [isfinite.(v) for v in vt]
    Y = [yt[j][keep[j]] for j in 1:n]
    [exp.(y) for y in Y], [otmOfTargets(Y[j], cqp[j][keep[j]]) for j in 1:n], [wt[j][keep[j]] for j in 1:n], [vt[j][keep[j]] for j in 1:n], Y
end
"knots: M-2 uniform over the Black quantiles of the quotes, and one at each end of the targets (at most `ext` beyond)"
function logSplineKnots(ttes, ys, vols, Y, M; ext=1.0)
    lo, hi, lt, ht = Inf, -Inf, Inf, -Inf
    for j in eachindex(ttes)
        σ = vols[j][argmin(abs.(ys[j]))] * sqrt(ttes[j])
        zq(y) = (y + σ^2 / 2) / σ
        lo = min(lo, zq(ys[j][1]))
        hi = max(hi, zq(ys[j][end]))
        lt = min(lt, zq(Y[j][1]))
        ht = max(ht, zq(Y[j][end]))
    end
    vcat(max(lt, lo - ext), collect(range(lo, hi, length=M - 2)), min(ht, hi + ext))
end
"insert the midpoints of the inner intervals (the end intervals kept): exact for s piecewise linear"
function refineLogSplineKnots(z)
    zn = [z[1], z[2]]
    for i = 2:length(z)-2
        push!(zn, (z[i] + z[i+1]) / 2, z[i+1])
    end
    push!(zn, z[end])
    zn
end
interpolateSlopes(z, s, zn) = [(i = clamp(searchsortedlast(z, x), 1, length(z) - 1); a = (x - z[i]) / (z[i+1] - z[i]); (1 - a) * s[i] + a * s[i+1]) for x in zn]

struct LogSplineSurface{T}
    expiries::Vector{T}
    forwards::Vector{T}
    z::Vector{Float64} #common knots
    slices::Vector{LogSpline{T}} #normalized by the forward
end
"slopes at the knots of the slice of expiry t: linear in t between the expiries, s_1 √(t/T_1) before the first, s_n √(t/T_n) after the last"
function slopesAt(s::LogSplineSurface, t::Real)
    T = s.expiries
    t <= T[1] && return s.slices[1].s .* sqrt(t / T[1])
    t >= T[end] && return s.slices[end].s .* sqrt(t / T[end])
    j = searchsortedlast(T, t)
    a = (t - T[j]) / (T[j+1] - T[j])
    (1 - a) .* s.slices[j].s .+ a .* s.slices[j+1].s
end
"normalized slice (S_t/F(0,t)) at the expiry t"
sliceAt(s::LogSplineSurface, t::Real) = LogSpline(s.z, slopesAt(s, t))
"undiscounted price of the expiry index j"
priceEuropean(s::LogSplineSurface, isCall::Bool, strike::Real, j::Int) = s.forwards[j] * LSM.normalizedPrice(s.slices[j], isCall, strike / s.forwards[j])
"undiscounted price at the expiry t with the forward F(0,t)"
priceEuropean(s::LogSplineSurface, isCall::Bool, strike::Real, forward::Real, t::Real) = forward * LSM.normalizedPrice(sliceAt(s, t), isCall, strike / forward)

"""
    calibrateLogSplineSurface(expiries, forwards, strikes, vols; M0=10, refinements=2, κ=0.2, capRatio=20, λ=1e-6, wingWeight=0.0, tailMono=true, targets=:quotes, logPenalty=true, sqpTol=1e-6)

Log-spline collocation surface free of static arbitrage, fitted to the implied volatilities `vols[j]` at the `strikes[j]`
of each expiry (increasing strikes). The fit is on the quotes (`targets=:projected`: on the closest arbitrage-free prices of
`arbitrageFreeTargets`, the first version), with `M0`
common knots refined `refinements` times (10, 17, 31 knots by default). The slopes are floored at κσ_j√T_j (σ_j the
implied volatility nearest the money: the density is at most 1/κ times the lognormal peak), capped at
capRatio max_{i≤j} σ_i√T_i, and the joint stages (stopping at a relative decrease `sqpTol`) penalize the roughness of
log s (`logPenalty=false`: of s/σ_j√T_j, the first version) with `λ` and, with `tailMono`, keep
the slopes non-decreasing outwards beyond the quotes of each expiry. `wingWeight` is the relative weight of a smooth prior
beyond the quotes (zero by default: the cap holds the tails, and the prior bends the far wings).
Returns the surface, the stages (NamedTuples: stage name, knots z, slopes s, slices ss, cumulative time t) and the
targets (yt, ct, wt, cqp, isQuote).
"""
function calibrateLogSplineSurface(expiries::AbstractVector{T}, forwards::AbstractVector{T}, strikes, vols;
    M0=10, refinements=2, wingWeight=0.0, κ=0.2, capRatio=20.0, λ=1e-6, tailMono=true, targets=:quotes, logPenalty=true, sqpTol=1e-6) where {T}
    t0 = time()
    ttes = expiries
    ys = [log.(strikes[j] ./ forwards[j]) for j in eachindex(expiries)]
    tg = arbitrageFreeTargets(ttes, ys, vols; wingWeight=wingWeight, project=(targets == :projected))
    yt, ct, wt, cqp, isQ = tg
    K, O, W, V, Y = logSplineTargetsData(ttes, yt, cqp, wt)
    n = length(ttes)
    z = logSplineKnots(ttes, ys, vols, Y, M0)
    sind = Vector{Vector{Float64}}(undef, n)
    for j = 1:n
        sc = LSM.startSlopes(z, ttes[j], Y[j], V[j], K[j], O[j], W[j])
        θc = log.(clamp.(sc, 1e-4, 4 * maximum(sc[2:end-1])))
        θ, _ = LSM.fitLogSlice(z, K[j], O[j], W[j]; θ0=θc)
        sind[j] = exp.(θ)
    end
    stage(name, z, sv) = (stage=name, z=z, s=sv, ss=[LogSpline(z, s) for s in sv], t=time() - t0)
    stages = NamedTuple[stage("independent", z, sind)]
    sig = [vols[j][argmin(abs.(ys[j]))] * sqrt(ttes[j]) for j = 1:n]
    fl = [max(κ * σ, 1e-6) for σ in sig]
    cp = capRatio .* accumulate(max, sig) #increasing in the expiry: the star order stays feasible
    sv = LSM.bootstrapSQP(z, sind, K, O, W; floor=fl, cap=cp)
    #quoted range of each expiry in the Black quantile z = (y + σ²T/2)/(σ√T): the monotone tails start beyond it
    zq = tailMono ? [((ys[j][1] + sig[j]^2 / 2) / sig[j], (ys[j][end] + sig[j]^2 / 2) / sig[j]) for j = 1:n] : nothing
    push!(stages, stage("bootstrap", z, sv))
    for r = 0:refinements
        if r > 0
            zn = refineLogSplineKnots(z)
            sv = [interpolateSlopes(z, s, zn) for s in sv]
            z = zn
        end
        sv, _ = LSM.jointSQP(z, sv, K, O, W; floor=fl, cap=cp, scale=sig, λ=λ, zq=zq, logPenalty=logPenalty, tol=sqpTol)
        push!(stages, stage("joint", z, sv))
    end
    surface = LogSplineSurface(collect(T, expiries), collect(T, forwards), z, [LogSpline(z, s) for s in sv])
    return surface, stages, tg
end
