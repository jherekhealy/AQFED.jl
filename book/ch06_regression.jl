# Chapter 6, sections Non-parametric regression and Faster non-parametric regression: the regression of the continuation
# value of a Bermudan put and straddle (S=K=40, vol 40%, r=6%, T=1, 50 exercise dates) on 32,768 training paths.
#   - regression_timing: time of each step of the regression on one exercise date (the second last), one thread.
#     Table tbl:longstaff_schwartz_straddle_time.
#   - regression_prices: Longstaff-Schwartz prices with each regression, 2^15 training paths and 2^20 out-of-sample
#     pricing paths. Checks the text around Table tbl:longstaff_schwartz_straddle_np.
# The nodes of the local regressions are placed at the quantiles of the asset values (equal number of paths per
# cell): from a sort of all the paths (quicksort or flashsort of the (S, value) pairs, or a sort of S alone), or from
# a sort of the first 2048 paths only. The fits themselves need no sorted data: one pass accumulates the sums of each cell.

using LinearAlgebra, Random, Printf, DataFrames

const REG_N = 32768
const REG_K, REG_S0, REG_VOL, REG_R, REG_T, REG_DATES = 40.0, 40.0, 0.4, 0.06, 1.0, 50

## sorting the (key, value) pairs

# quicksort with median of three, insertion sort below 16 elements
function quicksortPairs!(a, v, lo=1, hi=length(a))
    @inbounds while hi - lo > 16
        mid = (lo + hi) >>> 1
        x, y, z = a[lo], a[mid], a[hi]
        p = x < y ? (y < z ? y : (x < z ? z : x)) : (x < z ? x : (y < z ? z : y))
        i, j = lo, hi
        while i <= j
            while a[i] < p
                i += 1
            end
            while a[j] > p
                j -= 1
            end
            if i <= j
                a[i], a[j] = a[j], a[i]
                v[i], v[j] = v[j], v[i]
                i += 1
                j -= 1
            end
        end
        if j - lo < hi - i
            quicksortPairs!(a, v, lo, j)
            lo = i
        else
            quicksortPairs!(a, v, i, hi)
            hi = j
        end
    end
    insertionPairs!(a, v, lo, hi)
end
function insertionPairs!(a, v, lo, hi)
    @inbounds for i in lo+1:hi
        x, y = a[i], v[i]
        q = i - 1
        while q >= lo && a[q] > x
            a[q+1], v[q+1] = a[q], v[q]
            q -= 1
        end
        a[q+1], v[q+1] = x, y
    end
end

# flashsort1 of Neubert (1998): classes of equal width, a permutation in place, recursion on the large classes
function flashsortPairs!(a, v; threshold=75, classSize=75)
    n = length(a)
    n > 1 && _flash!(a, v, 1, n, max(classSize, n ÷ 10), threshold, classSize)
    return a
end
function _flash!(a, v, lo, hi, m, threshold, classSize)
    n = hi - lo + 1
    nmin = nmax = lo
    @inbounds for i in lo:hi
        if a[i] < a[nmin]
            nmin = i
        elseif a[i] > a[nmax]
            nmax = i
        end
    end
    @inbounds a[nmax] == a[nmin] && return
    l = zeros(Int, m)
    @inbounds c1 = (m - 1) / (a[nmax] - a[nmin])
    @inbounds c2 = a[nmin]
    @inbounds for i in lo:hi
        l[floor(Int, c1 * (a[i] - c2))+1] += 1
    end
    @inbounds for k in 2:m
        l[k] += l[k-1]
    end
    @inbounds begin
        a[lo], a[nmax] = a[nmax], a[lo]
        v[lo], v[nmax] = v[nmax], v[lo]
    end
    nmove, j, k = 0, 1, m
    @inbounds while nmove < n
        while j > l[k]
            j += 1
            k = floor(Int, c1 * (a[lo-1+j] - c2)) + 1
        end
        flash, flashv = a[lo-1+j], v[lo-1+j]
        while j <= l[k]
            k = floor(Int, c1 * (flash - c2)) + 1
            p = lo - 1 + l[k]
            hold, holdv = a[p], v[p]
            a[p], v[p] = flash, flashv
            l[k] -= 1
            flash, flashv = hold, holdv
            nmove += 1
        end
    end
    @inbounds for k in 1:m
        s, e = l[k] + 1, k < m ? l[k+1] : n
        if e - s + 1 > threshold
            _flash!(a, v, lo - 1 + s, lo - 1 + e, classSize, threshold, classSize)
        else
            insertionPairs!(a, v, lo - 1 + s, lo - 1 + e)
        end
    end
end

## nodes and fits

# the cell of x: 1 + the number of interior nodes below x
@inline function cellOf(q, x)
    c = 1
    @inbounds for j in eachindex(q)
        c += x > q[j]
    end
    return c
end
# interior nodes at the quantiles c/m of sorted values
quantileNodes(s, m) = [s[c*length(s)÷m] for c in 1:m-1]
# from the first ns paths only (a power-of-two prefix of a Sobol' sequence is well distributed, a stride is not);
# the fit then uses all the paths
function subsampleNodes(x, m; ns=2048)
    n = length(x)
    ns = min(ns, n)
    return quantileNodes(sort!(x[1:ns]), m)
end

# local linear fits a_c x + b_c on the cells of the nodes q: one pass for the sums, a regularized 2x2 Cholesky per cell
function localLinear(q, x, y)
    m = length(q) + 1
    S = zeros(5, m)
    @inbounds for i in eachindex(x)
        c = cellOf(q, x[i])
        xi, yi = x[i], y[i]
        S[1, c] += 1
        S[2, c] += xi
        S[3, c] += xi * xi
        S[4, c] += yi
        S[5, c] += xi * yi
    end
    a, b = zeros(m), zeros(m)
    @inbounds for c in 1:m
        n, sx, sxx, sy, sxy = S[1, c], S[2, c], S[3, c], S[4, c], S[5, c]
        d = 2 * max(n, sxx) * eps()
        l11 = sqrt(n + d)
        l21 = sx / l11
        l22 = sqrt(sxx + d - l21^2)
        z1 = sy / l11
        z2 = (sxy - l21 * z1) / l22
        a[c] = z2 / l22
        b[c] = (z1 - l21 * a[c]) / l11
    end
    return a, b
end
# the same on sorted pairs with a QR decomposition per cell (contiguous ranges)
function localLinearQR(xs, ys, m)
    n = length(xs)
    a, b = zeros(m), zeros(m)
    for c in 1:m
        r = ((c-1)*n÷m+1):(c*n÷m)
        β = qr(hcat(ones(length(r)), view(xs, r))) \ ys[r]
        b[c], a[c] = β[1], β[2]
    end
    return a, b
end

# cubic B-splines on the knots t (triple end knots), the 4 nonzero at x in [t[j], t[j+1]], first index j
function bsplines!(N, t, j, x)
    τ(k) = t[clamp(k - 3, 1, length(t))]
    i = j + 3
    N[1] = 1.0
    @inbounds for d in 1:3
        saved = 0.0
        for r in 1:d
            left, right = τ(i + r - d), τ(i + r)
            tmp = N[r] / (right - left)
            N[r] = saved + (right - x) * tmp
            saved = (x - left) * tmp
        end
        N[d+1] = saved
    end
    return j
end
# least-squares cubic spline: banded normal equations, regularized Cholesky
function lsqSpline(t, x, y)
    nb, nt = length(t) + 2, length(t)
    G, h, N = zeros(nb, nb), zeros(nb), zeros(4)
    inner = view(t, 2:nt-1)
    @inbounds for k in eachindex(x)
        xi = clamp(x[k], t[1], t[end])
        f = bsplines!(N, t, min(cellOf(inner, xi), nt - 1), xi)
        for a in 1:4
            h[f+a-1] += N[a] * y[k]
            for b in 1:a
                G[f+a-1, f+b-1] += N[a] * N[b]
            end
        end
    end
    d = nb * maximum(diag(G)) * eps()
    for a in 1:nb
        G[a, a] += d
    end
    return cholesky(Symmetric(G, :L)) \ h
end
function splineValue(t, β, x, N=zeros(4))
    z = clamp(x, t[1], t[end])
    f = bsplines!(N, t, min(cellOf(view(t, 2:length(t)-1), z), length(t) - 1), z)
    return sum(N[a] * β[f+a-1] for a in 1:4)
end

# global regression on 1, S/K, (S/K)^2, (S/K)^3 and the payoff
regBasis(payoff::F, x) where {F} = (1.0, x / REG_K, (x / REG_K)^2, (x / REG_K)^3, payoff(x) / REG_K)
function globalQR(payoff::F, x, y) where {F}
    X = Matrix{Float64}(undef, length(x), 5)
    @inbounds for i in eachindex(x)
        t = regBasis(payoff, x[i])
        for b in 1:5
            X[i, b] = t[b]
        end
    end
    return qr(X) \ y
end
# normal equations with the regularization d = c M max|(A'A)_ii| eps, c increased by 10 until positive definite
function globalCholesky(payoff::F, x, y) where {F}
    G, h = zeros(5, 5), zeros(5)
    @inbounds for i in eachindex(x)
        t = regBasis(payoff, x[i])
        for a in 1:5
            h[a] += t[a] * y[i]
            for b in 1:a
                G[a, b] += t[a] * t[b]
            end
        end
    end
    d0 = 5 * maximum(diag(G)) * eps()
    for c in (1.0, 10.0, 100.0, 1e3)
        C = cholesky(Symmetric(G + c * d0 * I, :L); check=false)
        issuccess(C) && return C \ h
    end
    return pinv(Symmetric(G, :L)) * h
end

## data

regPut(s) = max(REG_K - s, 0.0)
regStraddle(s) = abs(s - REG_K)

function regPaths(n, seed)
    rng, dt = Xoshiro(seed), REG_T / REG_DATES
    X = Matrix{Float64}(undef, n, REG_DATES)
    for i in 1:n
        s = REG_S0
        for k in 1:REG_DATES
            s *= exp((REG_R - REG_VOL^2 / 2) * dt + REG_VOL * sqrt(dt) * randn(rng))
            X[i, k] = s
        end
    end
    return X
end

function regTime(f; reps=300)
    f()
    best = Inf
    for _ in 1:reps
        best = min(best, @elapsed f())
    end
    return 1e3 * best
end

function regressionTiming()
    BLAS.set_num_threads(1)
    m = 10
    # the second last date of a straddle: S(t_49) and the discounted payoff at T
    rng = Xoshiro(2018)
    t49 = (REG_DATES - 1) / REG_DATES * REG_T
    dt = REG_T - t49
    x = [REG_S0 * exp((REG_R - REG_VOL^2 / 2) * t49 + REG_VOL * sqrt(t49) * randn(rng)) for _ in 1:REG_N]
    y = [exp(-REG_R * dt) * regStraddle(xi * exp((REG_R - REG_VOL^2 / 2) * dt + REG_VOL * sqrt(dt) * randn(rng))) for xi in x]
    xs, ys = similar(x), similar(y)
    sortQuick() = (copyto!(xs, x); copyto!(ys, y); quicksortPairs!(xs, ys))
    sortFlash() = (copyto!(xs, x); copyto!(ys, y); flashsortPairs!(xs, ys))
    sortKeys() = (copyto!(xs, x); sort!(xs))
    sortQuick()
    @assert issorted(xs)
    q = quantileNodes(xs, m)
    t = [xs[1]; q; xs[end]]
    # the fits from the sorted pairs and from the nodes agree
    a1, b1 = localLinearQR(xs, ys, m)
    a2, b2 = localLinear(q, x, y)
    @assert maximum(abs.(a1 .- a2)) < 1e-8 && maximum(abs.(b1 .- b2)) < 1e-6
    sortFlash()
    @assert issorted(xs) && xs[ys.==y[1]][1] == x[1]
    rows = [
        ("global", "cubic plus payoff, QR decomposition", regTime(() -> globalQR(regStraddle, x, y))),
        ("global", "cubic plus payoff, regularized Cholesky", regTime(() -> globalCholesky(regStraddle, x, y))),
        ("nodes", "quicksort of the pairs", regTime(sortQuick)),
        ("nodes", "flashsort1 of the pairs", regTime(sortFlash)),
        ("nodes", "sort of the asset values alone", regTime(sortKeys)),
        ("nodes", "sort of a subsample of 2048 values", regTime(() -> subsampleNodes(x, m))),
        ("fit", "local linear, QR on sorted pairs", regTime(() -> localLinearQR(xs, ys, m))),
        ("fit", "local linear, regularized Cholesky", regTime(() -> localLinear(q, x, y))),
        ("fit", "least-squares spline", regTime(() -> lsqSpline(t, x, y))),
    ]
    return DataFrame(step=first.(rows), method=getindex.(rows, 2), ms=last.(rows))
end

# Longstaff-Schwartz with a regression reg(x, y) -> continuation value function, training paths then pricing paths
function regLSPrice(payoff, reg, itmOnly; nTrain=2^15, nPrice=2^20, seed=1)
    dt = REG_T / REG_DATES
    X = regPaths(nTrain, seed)
    V = [payoff(X[i, REG_DATES]) for i in 1:nTrain]
    rules = Vector{Function}(undef, REG_DATES - 1)
    for k in REG_DATES-1:-1:1
        V .*= exp(-REG_R * dt)
        rows = itmOnly ? findall(i -> payoff(X[i, k]) > 0, 1:nTrain) : collect(1:nTrain)
        c = reg(X[rows, k], V[rows])
        rules[k] = c
        for i in rows
            e = payoff(X[i, k])
            (e > 0 && e >= c(X[i, k])) && (V[i] = e)
        end
    end
    nb = 64
    sums = zeros(nb)
    Threads.@threads for b in 1:nb
        rng = Xoshiro(seed + 1000 + b)
        s1 = 0.0
        for _ in 1:nPrice÷nb
            s = REG_S0
            for k in 1:REG_DATES
                s *= exp((REG_R - REG_VOL^2 / 2) * dt + REG_VOL * sqrt(dt) * randn(rng))
                e = payoff(s)
                if k == REG_DATES || (e > 0 && e >= rules[k](s))
                    s1 += e * exp(-REG_R * k * dt)
                    break
                end
            end
        end
        sums[b] = s1
    end
    return sum(sums) / nPrice
end

function regressionPrices()
    m = 10
    local1(nodes) = (x, y) -> begin
        q = nodes(x)
        a, b = localLinear(q, x, y)
        s -> (c = cellOf(q, s); a[c] * s + b[c])
    end
    spline(x, y) = begin
        s = sort(x)
        t = [s[1]; quantileNodes(s, m); s[end]]
        β = lsqSpline(t, x, y)
        z -> splineValue(t, β, z)
    end
    cubicPayoff(payoff, solve) = (x, y) -> begin
        β = solve(payoff, x, y)
        s -> sum(β .* regBasis(payoff, s))
    end
    widthNodes(x) = ((lo, hi) = extrema(x); [lo + c * (hi - lo) / m for c in 1:m-1])
    df = DataFrame(regression=String[], paths=String[], put=Float64[], straddle=Float64[])
    for (name, itm, reg) in [
        ("cubic plus payoff, QR", "in the money", p -> cubicPayoff(p, globalQR)),
        ("cubic plus payoff, regularized Cholesky", "in the money", p -> cubicPayoff(p, globalCholesky)),
        ("cubic plus payoff, regularized Cholesky", "all", p -> cubicPayoff(p, globalCholesky)),
        ("spline 10 nodes, quantiles", "all", p -> spline),
        ("local linear 10 cells, quantiles", "all", p -> local1(x -> quantileNodes(sort(x), m))),
        ("local linear 10 cells, subsample quantiles", "all", p -> local1(x -> subsampleNodes(x, m))),
        ("local linear 10 cells, equal width", "all", p -> local1(widthNodes)),
    ]
        push!(df, (name, itm, regLSPrice(regPut, reg(regPut), itm != "all"), regLSPrice(regStraddle, reg(regStraddle), itm != "all")))
    end
    return df
end

@compute "regression_timing" begin
    df = regressionTiming()
    show(df; allrows=true)
    writetable("ch06_regression_timing.csv", df)
end
@compute "regression_prices" begin
    df = regressionPrices()
    show(df; allrows=true)
    writetable("ch06_regression_prices.csv", df)
end

# the paths of Figure fig:longstaff_schwartz_straddle_last, the local linear regression on 10 intervals with the same
# number of paths (nodes at the quantiles of S), the nodes as dashed vertical lines
@figure "longstaff_schwartz_straddle_local" begin
    df = readtable("longstaff_schwartz_straddle_last.txt")
    x, y = Float64.(df.S), Float64.(df.Value)
    m = 10
    q = quantileNodes(sort(x), m)
    a, b = localLinear(q, x, y)
    fig = bookFigure(size=(288, 288))
    ax = bookAxis(fig[1, 1], xlabel="S", ylabel="Continuation value")
    scatter!(ax, x, y, color=(C_RIBBON, 0.6), markersize=5, label="Payoff on path")
    vlines!(ax, q, color=C_RING, linestyle=:dash, linewidth=0.8)
    edges = [minimum(x); q; maximum(x)]
    segs = [Point2f(s, a[c] * s + b[c]) for c in 1:m for s in (edges[c], edges[c+1])]
    linesegments!(ax, segs, color=PALETTE[1], linewidth=2, label="Local regression")
    bookLegend!(ax, position=:rb)
    fig
end
