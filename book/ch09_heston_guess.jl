# Chapter 9 (book chapter 11): initial guesses of stochastic volatility models from xSSVI slices exact through the quotes
# of simple delta 25%, 50% and 75% of each expiry: the variance, skewness and kurtosis of S_T/F(0,T) of the slices by static
# replication, matched by the model through φ(-in), with κ scanned and selected on the delta quotes. Heston, Schöbel-Zhu and
# Bates (jumps given) directly; double Heston from the split of the Heston guess. Port of mypapers/heston_essvi
# (hx_essvi_moments.jl, hx_book_moments.jl). The closed-form map of the paper is not in the book.
#   julia --project=book -t1 book/run.jl --compute 'heston_guess'

using Distributions: Normal, quantile
using Statistics: mean, median
import LeastSquaresOptim

const GUESS_DELTAS = (0.25, 0.5, 0.75)

"linear interpolation of the vols in log-moneyness, flat beyond the quotes"
function guessInterpVol(ks, vols, k)
    k <= ks[1] && return vols[1]
    k >= ks[end] && return vols[end]
    j = searchsortedlast(ks, k)
    u = (k - ks[j]) / (ks[j+1] - ks[j])
    return (1 - u) * vols[j] + u * vols[j+1]
end

"least-squares multiquadric of 3 centres spread over the quotes (fewer with few quotes), plus a linear term, h their spacing"
function guessMQ3(ks, ws)
    nc = clamp(length(ks) - 4, 1, 3)
    cs = nc == 1 ? [(ks[1] + ks[end]) / 2] : collect(range(ks[1], ks[end], length=nc))
    h = nc > 1 ? cs[2] - cs[1] : ks[end] - ks[1]
    basis(x) = vcat(1.0, x, [sqrt((x - c)^2 + h^2) for c in cs])
    coef = reduce(vcat, [basis(x)' for x in ks]) \ ws
    return x -> sum(basis(x) .* coef)
end

"""the quotes of expiry T at the simple deltas of Clark, k = σ_atm √T Φ⁻¹(Δ), never extrapolated: on a side where the
outermost one falls beyond the quoted strikes, the nodes of that side are scaled such that it sits on the last quote.
smooth (market quotes): the total variance of the liquid quotes (simple delta in [Δmin, 1-Δmin], at least 4 quotes) is fitted by
a least-squares multiquadric of 3 centres, which filters the noise of the quotes, and the nodes are read on it, within the liquid
quotes. Otherwise, the total variance is interpolated by the parabola through the bracketing quotes and the closer outer one
(as the xSSVI anchor). σ_atm = √(w(0)/T). Returns (ks, vols)."""
function deltaQuotes(T, ks, vols; deltas=GUESS_DELTAS, smooth=true, Δmin=0.1)
    ws = vols .^ 2 .* T
    w = k -> VolatilityModels.interpolateTotalVariance(ks, ws, k)
    if smooth
        sel = abs.(ks) .<= quantile(Normal(), 1 - Δmin) * guessInterpVol(ks, vols, 0.0) * sqrt(T)
        if count(sel) >= 4
            ks = ks[sel]
            w = guessMQ3(ks, ws[sel])
        end
    end
    vol(k) = sqrt(max(w(k), 1e-12) / T)
    σa = vol(0.0)
    kn = [σa * sqrt(T) * quantile(Normal(), Δ) for Δ in deltas]
    fl = minimum(kn) < ks[1] ? ks[1] / minimum(kn) : 1.0
    fr = maximum(kn) > ks[end] ? ks[end] / maximum(kn) : 1.0
    kn = [k < 0 ? fl * k : fr * k for k in kn]
    return kn, [vol(k) for k in kn]
end
deltaNodes(ttes, ks, vols; deltas=GUESS_DELTAS, smooth=true) = [(ttes[i], deltaQuotes(ttes[i], ks[i], vols[i]; deltas=deltas, smooth=smooth)...) for i in eachindex(ttes)]

"""xSSVI invariants θ = w(0), A = w'(0), B = 2θw''(0) of the slice through three points (k, w): every slice satisfies
θ + kA + k²B/(4w) = w, a linear system in (θ, A, B). The slice exists if θ > 0 and B > 0."""
function ssviThroughThree(ks, ws)
    M = [j == 1 ? 1.0 : j == 2 ? ks[i] : ks[i]^2 / (4ws[i]) for i in 1:3, j in 1:3]
    θ, A, B = M \ collect(ws)
    return (θ=θ, A=A, B=B)
end
"""the slices through the nodes of each expiry. cap (market quotes): the right-wing slope of each slice is capped at cap times the
upper quartile of the right-wing slopes of the surface, keeping θ and A: the noise of the quotes spoils the wings of a few long
expiries, and their moments with them (no cap: nothing)."""
function nodeInvariants(nodes; cap=1.5)
    inv = [ssviThroughThree(kn, v .^ 2 .* T) for (T, kn, v) in nodes]
    cap === nothing && return inv
    smax = cap * quantile([ssviWingSlopes(iv)[2] for iv in inv], 0.75)
    return [ssviCapRightSlope(iv, smax) for iv in inv]
end

"total variance of the xSSVI slice of invariants iv"
function ssviTotalVariance(iv, k)
    ψ = sqrt(max(iv.A^2 + iv.B, 1.0001iv.A^2 + 1e-8))
    ρ, φ = iv.A / ψ, ψ / iv.θ
    return iv.θ / 2 * (1 + ρ * φ * k + sqrt((φ * k + ρ)^2 + 1 - ρ^2))
end

const GUESS_LOW = [1e-4, 1e-3, 1e-4, 1e-3, -0.999]
const GUESS_HIGH = [1.5, 20.0, 1.5, 6.0, 0.999]


const GUESS_PRICER = (cf, τ) -> JoshiYangCharFuncPricer(cf, τ; n=128, isScaled=true, contour=:lewis)
guessHestonCF(x) = DefaultCharFunc(HestonParams(x[1], x[2], x[3], x[5], x[4]))

"implied volatility of an undiscounted option of forward 1 and log-moneyness k (NaN when out of bounds)"
function guessVolFromPrice(p, k, T)
    K = exp(k)
    isCall = k >= 0
    intrinsic = max(isCall ? 1 - K : K - 1, 0.0)
    (isfinite(p) && p > intrinsic + 1e-15 && p < (isCall ? 1.0 : K)) || return NaN
    return Black.impliedVolatility(isCall, p, 1.0, K, T, 1.0)
end
function exactNodeVols(cf, T, kn; make=GUESS_PRICER)
    pricer = make(cf, T)
    return [guessVolFromPrice(CharFuncPricing.priceEuropean(pricer, k >= 0, exp(k), 1.0, T, 1.0), k, T) for k in kn]
end

## xSSVI moments: E[(S/F)^n] by static replication of the slice, matched by the model through φ(-in)
const MOMENT_GL = let n = 32
    β = [i / sqrt(4i^2 - 1) for i in 1:n-1]
    E = eigen(SymTridiagonal(zeros(n), β))
    ((E.values .+ 1) ./ 2, E.vectors[1, :] .^ 2)
end
"slopes of the total variance of the slice in the left and right wings, (A ∓ ψ)/2"
ssviWingSlopes(iv) = (ψ = sqrt(max(iv.A^2 + iv.B, 1.0001iv.A^2 + 1e-8)); ((iv.A - ψ) / 2, (iv.A + ψ) / 2)) #ψ floored as in ssviTotalVariance when B ≤ 0
"the slice with the right-wing slope (A + ψ)/2 capped at smax, keeping θ and A: ψ = 2smax - A, B = ψ² - A²"
ssviCapRightSlope(iv, smax) = ssviWingSlopes(iv)[2] <= smax ? iv : (θ=iv.θ, A=iv.A, B=(2smax - iv.A)^2 - iv.A^2)
"""E[(S/F)ⁿ] = 1 + n(n-1)∫K^{n-2} OTM(K) dK of the slice for n = 2, 3, 4, one Gauss-Legendre panel of 32 points in k on each side
of the forward, up to |k| = max(12√θ, d²|s|) with s the slope of the wing: there |k|/√w(k) ≈ d = 8. One price per node."""
function ssviMoments(iv; d=8.0)
    m2 = m3 = m4 = 0.0
    for (side, slope) in zip((-1, 1), ssviWingSlopes(iv))
        h = max(12sqrt(iv.θ), d^2 * abs(slope))
        for (x, w) in zip(MOMENT_GL...)
            k = side * x * h
            K = exp(k)
            q = w * h * K * Black.blackScholesFormula(k >= 0, K, 1.0, ssviTotalVariance(iv, k), 1.0, 1.0)
            m2 += 2q
            m3 += 6K * q
            m4 += 12K^2 * q
        end
    end
    return 1 + m2, 1 + m3, 1 + m4
end
"variance, skewness and excess kurtosis of S/F from its raw moments of order 2, 3, 4"
function momentStatistics(m2, m3, m4)
    v = m2 - 1
    return v, (m3 - 3m2 + 2) / v^1.5, (m4 - 4m3 + 6m2 - 3) / v^2 - 3
end
guessToBox(y, lo, hi) = @. lo + (hi - lo) * (1 + tanh(y)) / 2
guessFromBox(x, lo, hi) = @. atanh(clamp(2(x - lo) / (hi - lo) - 1, -1 + 1e-12, 1 - 1e-12))

"variance, skewness and excess kurtosis of S/F of each slice"
ssviMomentTargets(inv) = [momentStatistics(ssviMoments(iv)...) for iv in inv]

"""least-squares match of the variance, skewness and kurtosis of S/F of the model `build(x)` to those of the slices, over all
expiries, by Levenberg-Marquardt on the free parameters, in units of volatility. No Fourier pricing."""
function ssviMomentFit(build, lo, hi, ts, inv, x0; free=eachindex(x0), targets=ssviMomentTargets(inv))
    xf = float.(copy(x0))
    lof, hif = lo[free], hi[free]
    full(y) = (z = convert(Vector{eltype(y)}, xf); z[free] = guessToBox(y, lof, hif); z)
    function f!(r, y)
        cf = build(full(y))
        for (i, T) in enumerate(ts)
            v, s, k = try
                momentStatistics((real(CharFuncPricing.evaluateCharFunc(cf, -n * im, T)) for n in 2:4)...)
            catch e
                e isa InterruptException && rethrow()
                (NaN, NaN, NaN)
            end
            σ = sqrt(log(1 + targets[i][1]) / T)
            r[3i-2] = σ * log(v / targets[i][1]) / 2
            r[3i-1] = σ * (s - targets[i][2]) / 6
            r[3i] = σ * (k - targets[i][3]) / 24
        end
        for j in eachindex(r)
            isfinite(r[j]) || (r[j] = 1.0)
        end
        return r
    end
    y0 = guessFromBox(clamp.(x0[free], lof .+ 1e-6 .* (hif .- lof), hif .- 1e-6 .* (hif .- lof)), lof, hif)
    result = LeastSquaresOptim.optimize!(LeastSquaresOptim.LeastSquaresProblem(x=y0, f! =f!, output_length=3length(ts), autodiff=:central),
        LeastSquaresOptim.LevenbergMarquardt(); x_tol=1e-10, f_tol=1e-12, g_tol=1e-12, iterations=200)
    return full(result.minimizer)
end
const HESTON_BUILD = x -> guessHestonCF(x)
const HESTON_START = [0.04, 1.0, 0.04, 0.5, -0.7] #v₀, κ, v̄, σ, ρ
hestonMomentGuess(ts, inv) = ssviMomentFit(HESTON_BUILD, GUESS_LOW, GUESS_HIGH, ts, inv, HESTON_START)

## κ scan: the moments determine κ poorly. For each κ of a grid, the moment fit of the other parameters, and the κ of the
## smallest error on the delta quotes, priced by Fourier (3M options per candidate).
const GUESS_KAPPAS = exp.(range(log(0.25), log(16.0), length=13))
"RMSE in volatility of the model on the delta quotes (NaN when a price is out of bounds)"
nodeMisfit(build, x, nodes) = sqrt(mean(abs2, reduce(vcat, [exactNodeVols(build(x), T, kn) .- v for (T, kn, v) in nodes])))
"xSSVI moments with κ = x[2] scanned on `κs`, the other `free` parameters fit to the moments, the best on the delta quotes"
function ssviMomentScan(build, lo, hi, nodes, x0; free=[1, 3, 4, 5], κs=GUESS_KAPPAS, targets=nothing, inv=nodeInvariants(nodes))
    ts = [n[1] for n in nodes]
    targets === nothing && (targets = ssviMomentTargets(inv))
    best = (Inf, clamp.(x0, lo, hi))
    for κ in κs
        z = float.(copy(x0))
        z[2] = κ
        x = try
            ssviMomentFit(build, lo, hi, ts, inv, clamp.(z, lo, hi); free=free, targets=targets)
        catch e
            e isa InterruptException && rethrow()
            continue
        end
        err = nodeMisfit(build, x, nodes)
        isfinite(err) && err < best[1] && (best = (err, x))
    end
    return best[2]
end
hestonMomentScanGuess(nodes; kwargs...) = ssviMomentScan(HESTON_BUILD, GUESS_LOW, GUESS_HIGH, nodes, HESTON_START; kwargs...)

const GUESS_JUMPS = [0.6, -0.05, 0.07] #λ, mean jump k̄, jump volatility δ (Bakshi et al. 1997, equity index)
const GUESS_JUMPS_BATES = [15.0, -0.001, 0.019] #Bates (1996), Deutsche mark options

## surfaces
"the Forde guess of the previous edition on a list of options (log-moneyness 5%, second and last but one expiries)"
function listFordeGuess(list; x0=0.05)
    ts = sort(unique(o.τ for o in list))
    function variance(i, y)
        sel = sort([(log(o.strike / o.forward), o.vol) for o in list if o.τ == ts[i]])
        return guessInterpVol(first.(sel), last.(sel), y)^2
    end
    t1, t2 = 2, length(ts) - 1
    input = VolatilityModels.FordeGuessInput5D(x0, ts[t1], ts[t2], variance(1, 0.0), variance(t1, x0), variance(t1, -x0), variance(t2, x0), variance(t2, -x0))
    x = try
        calAsVector(VolatilityModels.computeHestonFordeGuess(input; kappa_min=0.01, theta_min=0.0))
    catch e
        e isa InterruptException && rethrow()
        [variance(1, 0.0), 1.0, variance(length(ts), 0.0), 0.7, -0.5]
    end
    return [isfinite(x[i]) ? clamp(x[i], CAL_LOW_LM[i] + 1e-6, CAL_HIGH_LM[i] - 1e-6) : [0.04, 1.0, 0.04, 0.7, -0.5][i] for i in eachindex(x)]
end
"slices (expiries, log-moneyness, vols) of a book surface on a strike grid, with the forwards S e^{(r-q)T}"
function surfaceSlices(data, r, q)
    tt = data.expiries
    ks = [log.(data.strikes ./ (data.spot * exp((r - q) * T))) for T in tt]
    return tt, ks, [data.vols[i, :] for i in eachindex(tt)]
end
"the xSSVI guess of a book surface (moments with the κ scan), as HestonParams"
function ssviGuess(data, r, q)
    x = hestonMomentScanGuess(deltaNodes(surfaceSlices(data, r, q)...))
    return HestonParams(x[1], x[2], x[3], x[5], x[4])
end

"the Heston guesses of a surface: (name, x, seconds), the fast ones timed by the minimum over 20 runs"
function hestonGuesses(tt, ks, vs, list; forde=() -> listFordeGuess(list))
    nodes = deltaNodes(tt, ks, vs)
    ts = [n[1] for n in nodes]
    timed(f, n) = (x = f(); (x, minimum(@elapsed(f()) for _ in 1:n)))
    out = Tuple{String,Vector{Float64},Float64}[]
    push!(out, ("Forde", timed(forde, 20)...))
    push!(out, ("LPP2 + DE", timed(() -> calibrateSmallTime(list), 1)...))
    push!(out, ("xSSVI moments", timed(() -> hestonMomentGuess(ts, nodeInvariants(nodes)), 3)...))
    push!(out, ("xSSVI moments + κ scan", timed(() -> hestonMomentScanGuess(deltaNodes(tt, ks, vs)), 3)...))
    return out
end

function corpusSurfaces(file=datapath(joinpath("jy_contour_quotes", "corpus_quotes.csv")))
    d = Dict{String,Dict{Float64,Vector{Tuple{Float64,Float64}}}}()
    for line in Iterators.drop(eachline(file), 1)
        c = split(line, ',')
        c[2] == "raw" || continue
        push!(get!(get!(d, String(c[1]), Dict{Float64,Vector{Tuple{Float64,Float64}}}()), parse(Float64, c[4]), Tuple{Float64,Float64}[]), (parse(Float64, c[5]), parse(Float64, c[6])))
    end
    out = []
    for date in sort(collect(keys(d)))
        tt = sort(collect(keys(d[date])))
        push!(out, (date, tt, [first.(sort(d[date][t])) for t in tt], [last.(sort(d[date][t])) for t in tt]))
    end
    return out
end
"the liquid quotes, of simple delta between 10% and 90%; an expiry with fewer than three is dropped"
function liquidQuotes(tt, ks, vs; Δmin=0.1)
    zc = quantile(Normal(), 1 - Δmin)
    sel = [[abs(k) <= zc * guessInterpVol(ks[i], vs[i], 0.0) * sqrt(tt[i]) for k in ks[i]] for i in eachindex(tt)]
    keep = [i for i in eachindex(tt) if count(sel[i]) >= 3]
    return tt[keep], [ks[i][sel[i]] for i in keep], [vs[i][sel[i]] for i in keep], keep
end

## Table tbl:heston_guess_corpus: the guesses on the SPX500 corpus of 2025 (liquid quotes, forward 1), and Levenberg-Marquardt on
## the liquid quotes from each, with the Joshi-Yang n=128 Lewis pricer and an automatic differentiation Jacobian.
@compute "heston_guess_corpus" begin
    rows = NamedTuple[]
    for (date, tt, ks, vs) in corpusSurfaces()
        lt, lk, lv, keep = liquidQuotes(tt, ks, vs)
        list = [CalOption(T, exp(k), v, 1.0, 0.0, 1.0, 1.0) for (T, kk, vv) in zip(lt, lk, lv) for (k, v) in zip(kk, vv)]
        rmse(x) = calibrationRMSE(calibrationResiduals!(zeros(length(list)), GUESS_PRICER, x, list, true), list)
        #the delta quotes are read on all the quotes of the liquid expiries
        for (name, x, t) in hestonGuesses(tt[keep], ks[keep], vs[keep], list)
            n = Ref(0)
            tLM = @elapsed xl = calibrateLM(GUESS_PRICER, list, HestonParams(x[1], x[2], x[3], x[5], x[4]), true; jacobian=:forwarddiff, iterations=n)
            push!(rows, (Date=date, Guess=name, RMSE=rmse(x), TimeMs=1e3t, LMRMSE=rmse(xl), LMIterations=n[], LMTimeMs=1e3tLM,
                v0=x[1], kappa=x[2], theta=x[3], sigma=x[4], rho=x[5], LMv0=xl[1], LMkappa=xl[2], LMtheta=xl[3], LMsigma=xl[4], LMrho=xl[5]))
        end
    end
    writetable("heston_guess_corpus.csv", DataFrame(rows))
end

## Table tbl:heston_guess_fixed_kappa: κ is poorly determined by vanilla options, and is often fixed, for example to match
## exotic prices. With κ given, the xSSVI moments of the other four parameters, against Levenberg-Marquardt on the four.
const GUESS_FIXED_KAPPAS = (0.5, 1.0, 2.0, 4.0)
@compute "heston_guess_fixed_kappa" begin
    surfaces = corpusSurfaces()
    results = Vector{Vector{NamedTuple}}(undef, length(surfaces))
    Threads.@threads :dynamic for j in eachindex(surfaces)
        date, tt, ks, vs = surfaces[j]
        lt, lk, lv, keep = liquidQuotes(tt, ks, vs)
        list = [CalOption(T, exp(k), v, 1.0, 0.0, 1.0, 1.0) for (T, kk, vv) in zip(lt, lk, lv) for (k, v) in zip(kk, vv)]
        rmse(x) = calibrationRMSE(calibrationResiduals!(zeros(length(list)), GUESS_PRICER, x, list, true), list)
        nodes = deltaNodes(tt[keep], ks[keep], vs[keep])
        ts, inv = [n[1] for n in nodes], nodeInvariants(nodes)
        rows = NamedTuple[]
        for κ in GUESS_FIXED_KAPPAS
            guesses = ["xSSVI moments" => ssviMomentFit(HESTON_BUILD, GUESS_LOW, GUESS_HIGH, ts, inv, [0.04, κ, 0.04, 0.5, -0.7]; free=[1, 3, 4, 5])]
            low, high = copy(CAL_LOW_LM), copy(CAL_HIGH_LM)
            low[2], high[2] = κ * (1 - 1e-10), κ * (1 + 1e-10)
            for (name, x) in guesses
                n = Ref(0)
                xl = calibrateLM(GUESS_PRICER, list, HestonParams(x[1], κ, x[3], x[5], x[4]), true; jacobian=:forwarddiff, iterations=n, low=low, high=high)
                push!(rows, (Date=date, Kappa=κ, Guess=name, RMSE=rmse(x), LMRMSE=rmse(xl), LMIterations=n[],
                    v0=x[1], theta=x[3], sigma=x[4], rho=x[5], LMv0=xl[1], LMtheta=xl[3], LMsigma=xl[4], LMrho=xl[5]))
            end
        end
        results[j] = rows
    end
    writetable("heston_guess_fixed_kappa.csv", DataFrame(reduce(vcat, results)))
end

## other models
struct GuessModel
    build::Function #x -> characteristic function
    lo::Vector{Float64}
    hi::Vector{Float64}
end
const SZ_MODEL = GuessModel(x -> DefaultCharFunc(SchobelZhuParams(x[1], x[2], x[3], x[5], x[4])), #ν₀, κ, θ, σ, ρ
    [1e-3, 1e-3, -0.5, 1e-3, -0.999], [1.5, 20.0, 1.5, 4.0, 0.999])
#mean jump k̄ = E[e^J] - 1 and log-jump volatility δ: mean log-jump log(1 + k̄) - δ²/2
const BATES_MODEL = GuessModel(x -> DefaultCharFunc(BatesParams(HestonParams(x[1], x[2], x[3], x[5], x[4]), promote(x[6], log1p(x[7]) - x[8]^2 / 2, x[8])...)),
    [1e-4, 1e-3, 1e-4, 1e-3, -0.999, 0.0, -0.6, 1e-3], [1.5, 20.0, 1.5, 6.0, 0.999, 20.0, 0.4, 0.6]) #v₀, κ, θ, σ, ρ, λ, k̄, δ
const DH_MODEL = GuessModel(x -> DefaultCharFunc(DoubleHestonParams(HestonParams(x[1], x[2], x[3], x[5], x[4]), HestonParams(x[6], x[7], x[8], x[10], x[9]))),
    [1e-4, 1e-3, 1e-4, 1e-3, -0.999, 1e-4, 1e-3, 1e-4, 1e-3, -0.999], [1.0, 30.0, 1.0, 6.0, 0.999, 1.0, 30.0, 1.0, 6.0, 0.999])

function modelResiduals!(out, m::GuessModel, x, list; make=GUESS_PRICER)
    cf = m.build(x)
    τ, pricer = -1.0, nothing
    for (i, o) in enumerate(list)
        if o.τ != τ
            τ = o.τ
            pricer = try
                make(cf, τ)
            catch e
                e isa InterruptException && rethrow()
                nothing
            end
        end
        vol = 0.0
        if pricer !== nothing
            vol = try
                v = Black.impliedVolatility(calIsCall(o), CharFuncPricing.priceEuropean(pricer, calIsCall(o), o.strike, o.forward, τ, o.df), o.forward, o.strike, τ, o.df)
                isfinite(v) ? v : 0.0
            catch e
                e isa InterruptException && rethrow()
                0.0
            end
        end
        out[i] = o.weight * (vol - o.vol)
    end
    return out
end
modelRMSE(m::GuessModel, x, list) = calibrationRMSE(modelResiduals!(zeros(length(list)), m, x, list), list)
"Levenberg-Marquardt on the tanh-transformed parameters, forward finite differences: (x, iterations, seconds)"
function modelLM(m::GuessModel, list, x0; tol=1e-8, h=1e-6, maxIterations=200)
    n = length(list)
    f!(r, y) = modelResiduals!(r, m, guessToBox(y, m.lo, m.hi), list)
    function g!(J, y)
        r0, r1 = f!(zeros(n), y), zeros(n)
        for j in eachindex(y)
            yh = copy(y)
            yh[j] += h
            J[:, j] .= (f!(r1, yh) .- r0) ./ h
        end
        return J
    end
    y0 = guessFromBox(clamp.(x0, m.lo .+ 1e-9 .* (m.hi .- m.lo), m.hi .- 1e-9 .* (m.hi .- m.lo)), m.lo, m.hi)
    t = @elapsed result = LeastSquaresOptim.optimize!(LeastSquaresOptim.LeastSquaresProblem(x=y0, f! =f!, g! =g!, J=zeros(n, length(y0)), output_length=n),
        LeastSquaresOptim.LevenbergMarquardt(); x_tol=tol, f_tol=tol, g_tol=tol, iterations=maxIterations)
    return guessToBox(result.minimizer, m.lo, m.hi), result.iterations, t
end
function modelDE(m::GuessModel, list; np=30, generations=500)
    residuals = zeros(length(list))
    objective(x) = calibrationRMSE(modelResiduals!(residuals, m, x, list), list)
    problem = GlobalOptimization.Problem(length(m.lo), objective, m.lo, m.hi)
    optim = GlobalOptimization.makeDifferentialEvolutionOptimizer(GlobalOptimization.OptimizerParams(np), problem,
        MT19937(CAL_SEED), GlobalOptimization.Best1Bin(0.9, 0.5))
    GlobalOptimization.optimize(optim, GlobalOptimization.TerminationCriteria(generations, 100, 1e-3, 1e-3))
    return copy(GlobalOptimization.minimizer(optim))
end

"the book's previous Schöbel-Zhu guess from the small-time expansion through IV(0,0), IV(±x₀,t₁), IV(±x₀,t₂)"
function szSmallTimeGuess(tt, ks, vs; x0=0.05)
    iv(i, k) = guessInterpVol(ks[i], vs[i], k)
    t1, t2 = tt[1], tt[2]
    a = iv(1, 0.0)
    p1, m1, p2, m2 = iv(1, x0), iv(1, -x0), iv(2, x0), iv(2, -x0)
    b = (t2 * (p1 - m1) - t1 * (p2 - m2)) / (2x0 * (t2 - t1))
    d = (p1 + m1 - p2 - m2) / (2(t1 - t2))
    c = (p1 + m1 - 2a - 2t1 * d) / (2x0^2)
    e = (p1 - m1 - p2 + m2) / (2x0 * (t1 - t2))
    σ = a * sqrt(max(6a * c + 10b^2, 1e-8))
    ρ = clamp(2a * b / σ, -0.99, 0.99)
    α = 2d - a^2 * b - a * b^2 / 3 - a * (a * c + 5b^2 / 3)
    θ = a * (6a * e + a^2 * b^2 + α * b) / (6a * e + a^2 * b^2 + 3α * b)
    x = [a, α / (θ - a), θ, σ, ρ]
    return [isfinite(x[i]) ? clamp(x[i], SZ_MODEL.lo[i] + 1e-6, SZ_MODEL.hi[i] - 1e-6) : [a, 1.0, a, 0.3, -0.5][i] for i in 1:5]
end
"Heston (v₀, κ, v̄, σ, ρ) to Schöbel-Zhu (ν₀, κ, θ, σ, ρ): ν₀ = √v₀, σ/2, θ from E[ν²] = θ² + σ²/(2κ) = v̄"
hestonToSZ(x) = (s = x[4] / 2; [sqrt(x[1]), x[2], sqrt(max(x[3] - s^2 / (2x[2]), x[3] / 4)), s, x[5]])
"Heston to double Heston: a fast and a slow factor, each with half of the variance"
hestonToDH(x) = [x[1] / 2, 3x[2], x[3] / 2, 1.5x[4], x[5], x[1] / 2, x[2] / 3, x[3] / 2, x[4] / 1.5, x[5]]

## Tables table:sz-smart, tbl:bates and tbl:double_heston_calibration: the guesses and the Levenberg-Marquardt calibrations of
## the Schöbel-Zhu, Bates and double Heston models to the SPX500 options of October 2010 (volatility error measure), with the
## Joshi-Yang n=128 Lewis pricer and a finite difference Jacobian. Schöbel-Zhu: also on the surface of reference parameters.
@compute "heston_guess_models" begin
    data = loadCalibrationSurface("spx500_2010.csv")
    r, q = 0.02, 0.01
    list = calibrationOptions(data, r, q)
    tt, ks, vs = surfaceSlices(data, r, q)
    nodes = deltaNodes(tt, ks, vs)
    ts, inv = [n[1] for n in nodes], nodeInvariants(nodes)
    xhm = hestonMomentGuess(ts, inv)
    xhk = hestonMomentScanGuess(nodes)
    rows = NamedTuple[]
    #compilation, not part of the timings
    warm(f) = (f(); minimum(@elapsed(f()) for _ in 1:5)) #the minimum over 5 runs, robust to the load of the machine
    modelLM(SZ_MODEL, list, hestonToSZ(xhk); maxIterations=2)
    modelLM(BATES_MODEL, list, [xhk; GUESS_JUMPS]; maxIterations=2)
    modelLM(DH_MODEL, list, hestonToDH(xhk); maxIterations=2)
    add(model, method, x, t, n=0) = push!(rows, (Model=model, Method=method, RMSE=modelRMSE(model == "Schobel-Zhu" ? SZ_MODEL : model == "Bates" ? BATES_MODEL : DH_MODEL, x, list),
        TimeSeconds=t, Iterations=n, x=join(round.(x, sigdigits=5), " ")))
    save() = writetable("heston_guess_models.csv", DataFrame(rows))
    szScan(nodes, xh) = ssviMomentScan(SZ_MODEL.build, SZ_MODEL.lo, SZ_MODEL.hi, nodes, hestonToSZ(xh))
    #Schöbel-Zhu: reference surface on the grid of Table spx500_2010, then the market
    ref = [0.26, 0.95, 0.21, 0.25, -0.38]
    pricer(T) = GUESS_PRICER(SZ_MODEL.build(ref), T)
    vsRef = [[guessVolFromPrice(CharFuncPricing.priceEuropean(pricer(T), k >= 0, exp(k), 1.0, T, 1.0), k, T) for k in ks[i]] for (i, T) in enumerate(tt)]
    #model prices, without noise: the slices exact through the delta quotes
    nodesRef = deltaNodes(tt, ks, vsRef; smooth=false)
    invRef = nodeInvariants(nodesRef; cap=nothing)
    push!(rows, (Model="Schobel-Zhu reference", Method="Reference", RMSE=0.0, TimeSeconds=0.0, Iterations=0, x=join(ref, " ")))
    xs = szSmallTimeGuess(tt, ks, vsRef; x0=0.2)
    push!(rows, (Model="Schobel-Zhu reference", Method="Small-time", RMSE=NaN, TimeSeconds=0.0, Iterations=0, x=join(round.(xs, sigdigits=5), " ")))
    xr = ssviMomentFit(SZ_MODEL.build, SZ_MODEL.lo, SZ_MODEL.hi, tt, invRef, hestonToSZ(hestonMomentGuess(tt, invRef)))
    push!(rows, (Model="Schobel-Zhu reference", Method="xSSVI moments", RMSE=NaN, TimeSeconds=0.0, Iterations=0, x=join(round.(xr, sigdigits=5), " ")))
    xr = ssviMomentScan(SZ_MODEL.build, SZ_MODEL.lo, SZ_MODEL.hi, nodesRef, hestonToSZ(hestonMomentScanGuess(nodesRef; inv=invRef)); inv=invRef)
    push!(rows, (Model="Schobel-Zhu reference", Method="xSSVI moments + κ scan", RMSE=NaN, TimeSeconds=0.0, Iterations=0, x=join(round.(xr, sigdigits=5), " ")))
    for (method, guess) in ("Small-time" => () -> szSmallTimeGuess(tt, ks, vs; x0=0.2),
        "xSSVI moments" => () -> ssviMomentFit(SZ_MODEL.build, SZ_MODEL.lo, SZ_MODEL.hi, ts, inv, clamp.(hestonToSZ(xhm), SZ_MODEL.lo, SZ_MODEL.hi)),
        "xSSVI moments + κ scan" => () -> szScan(nodes, hestonMomentScanGuess(nodes)))
        x = guess()
        t = warm(guess)
        add("Schobel-Zhu", method, x, t)
        xl, n, tl = modelLM(SZ_MODEL, list, x)
        add("Schobel-Zhu", method * "-LM", xl, t + tl, n)
        save()
    end
    t = @elapsed x = modelDE(SZ_MODEL, list; np=15)
    add("Schobel-Zhu", "DE", x, t)
    xl, n, tl = modelLM(SZ_MODEL, list, x)
    add("Schobel-Zhu", "DE-LM", xl, t + tl, n)
    #Bates: given jumps, of Bakshi et al. (1997) or Bates (1996)
    for jumps in (GUESS_JUMPS, GUESS_JUMPS_BATES)
        guess = () -> ssviMomentScan(BATES_MODEL.build, BATES_MODEL.lo, BATES_MODEL.hi, nodes, [hestonMomentScanGuess(nodes); jumps])
        x = guess()
        t = warm(guess)
        add("Bates", "Moments λ=$(jumps[1])", x, t)
        xl, n, tl = modelLM(BATES_MODEL, list, x)
        add("Bates", "Moments-LM λ=$(jumps[1])", xl, t + tl, n)
        save()
    end
    t = @elapsed x = modelDE(BATES_MODEL, list; np=30)
    add("Bates", "DE", x, t)
    xl, n, tl = modelLM(BATES_MODEL, list, x)
    add("Bates", "DE-LM", xl, t + tl, n)
    save()
    #double Heston
    for (method, guess) in ("Heston split" => () -> clamp.(hestonToDH(hestonMomentScanGuess(nodes)), DH_MODEL.lo, DH_MODEL.hi),
        "xSSVI moments" => () -> ssviMomentFit(DH_MODEL.build, DH_MODEL.lo, DH_MODEL.hi, ts, inv, clamp.(hestonToDH(hestonMomentScanGuess(nodes)), DH_MODEL.lo, DH_MODEL.hi)))
        x = guess()
        t = warm(guess)
        add("Double Heston", method, x, t)
        xl, n, tl = modelLM(DH_MODEL, list, x)
        add("Double Heston", method * "-LM", xl, t + tl, n)
        save()
    end
    t = @elapsed x = modelDE(DH_MODEL, list; np=40)
    add("Double Heston", "DE", x, t)
    xl, n, tl = modelLM(DH_MODEL, list, x)
    add("Double Heston", "DE-LM", xl, t + tl, n)
    save()
end

## Figures of the xSSVI moment guess: replication on one slice and the moment term structures (2 January 2025), the profile of
## the error in κ with the scan candidates (2 January, 4 and 8 April 2025), and the smiles of the two minima of 4 April 2025.
const GUESS_FIGURE_DATES = ("2025-01-02", "2025-04-04", "2025-04-08")
function guessSurface(date)
    c = first(s for s in corpusSurfaces() if s[1] == date)
    tt, ks, vs = c[2], c[3], c[4]
    lt, lk, lv, keep = liquidQuotes(tt, ks, vs)
    list = [CalOption(T, exp(k), v, 1.0, 0.0, 1.0, 1.0) for (T, kk, vv) in zip(lt, lk, lv) for (k, v) in zip(kk, vv)]
    nodes = deltaNodes(tt[keep], ks[keep], vs[keep])
    return (lt=lt, lk=lk, lv=lv, list=list, nodes=nodes, ts=[n[1] for n in nodes], inv=nodeInvariants(nodes))
end
guessRMSE(s, x) = calibrationRMSE(calibrationResiduals!(zeros(length(s.list)), GUESS_PRICER, x, s.list, true), s.list)
function fixedKappaLM(s, x, κ)
    low, high = copy(CAL_LOW_LM), copy(CAL_HIGH_LM)
    low[2], high[2] = κ * (1 - 1e-10), κ * (1 + 1e-10)
    return calibrateLM(GUESS_PRICER, s.list, HestonParams(x[1], κ, x[3], x[5], x[4]), true; jacobian=:forwarddiff, low=low, high=high)
end
freeLM(s, x) = calibrateLM(GUESS_PRICER, s.list, HestonParams(x[1], x[2], x[3], x[5], x[4]), true; jacobian=:forwarddiff)
modelMomentStatistics(x, T) = momentStatistics((real(CharFuncPricing.evaluateCharFunc(HESTON_BUILD(x), -n * im, T)) for n in 2:4)...)

@compute "heston_guess_figures" begin
    #replication on the expiry closest to six months, 2 January 2025
    s = guessSurface("2025-01-02")
    i = argmin(abs.(s.ts .- 0.5))
    T, iv = s.ts[i], s.inv[i]
    rows = NamedTuple[]
    for (k, v) in zip(s.lk[i], s.lv[i]); push!(rows, (Kind="quote", N=0, k=k, Value=100v, T=T)); end
    for (k, v) in zip(s.nodes[i][2], s.nodes[i][3]); push!(rows, (Kind="delta", N=0, k=k, Value=100v, T=T)); end
    bounds = [max(12sqrt(iv.θ), 64abs(sl)) for sl in ssviWingSlopes(iv)]
    for k in range(-bounds[1], bounds[2], length=401)
        push!(rows, (Kind="slice", N=0, k=k, Value=100sqrt(ssviTotalVariance(iv, k) / T), T=T))
        K = exp(k)
        otm = Black.blackScholesFormula(k >= 0, K, 1.0, ssviTotalVariance(iv, k), 1.0, 1.0)
        for n in 2:4; push!(rows, (Kind="integrand", N=n, k=k, Value=n * (n - 1) * K^(n - 1) * otm, T=T)); end
    end
    for (side, b) in zip((-1, 1), bounds), x in MOMENT_GL[1]; push!(rows, (Kind="node", N=0, k=side * x * b, Value=0.0, T=T)); end
    writetable("heston_guess_replication.csv", DataFrame(rows))
    #moment term structures: slices, free moment fit, κ scan, LM on the liquid quotes
    xf = hestonMomentGuess(s.ts, s.inv)
    xk = hestonMomentScanGuess(s.nodes)
    xl = freeLM(s, xk)
    rows = NamedTuple[]
    for (T, m) in zip(s.ts, ssviMomentTargets(s.inv)); push!(rows, (Curve="slices", T=T, Vol=100sqrt(log(1 + m[1]) / T), Skewness=m[2], Kurtosis=m[3])); end
    for (name, x) in ("moments" => xf, "moments + κ scan" => xk, "LM" => xl), T in exp.(range(log(0.9minimum(s.ts)), log(1.05maximum(s.ts)), length=120))
        m = modelMomentStatistics(x, T)
        push!(rows, (Curve=name, T=T, Vol=100sqrt(log(1 + m[1]) / T), Skewness=m[2], Kurtosis=m[3]))
    end
    writetable("heston_guess_moments.csv", DataFrame(rows))
    #profile in κ: LM on the four other parameters at fixed κ, the scan candidates, the Forde and κ scan starts and their LM
    rows = NamedTuple[]
    smiles = NamedTuple[]
    for date in GUESS_FIGURE_DATES
        s = guessSurface(date)
        targets = ssviMomentTargets(s.inv)
        fit(κ) = ssviMomentFit(HESTON_BUILD, GUESS_LOW, GUESS_HIGH, s.ts, s.inv, [0.04, κ, 0.04, 0.5, -0.7]; free=[1, 3, 4, 5], targets=targets)
        for κ in exp.(range(log(0.1), log(16.0), length=25))
            x = fixedKappaLM(s, fit(κ), κ)
            push!(rows, (Date=date, Kind="LM at fixed κ", kappa=κ, RMSE=1e4guessRMSE(s, x), DeltaRMSE=NaN))
        end
        for κ in GUESS_KAPPAS
            x = fit(κ)
            push!(rows, (Date=date, Kind="scan candidate", kappa=κ, RMSE=1e4guessRMSE(s, x), DeltaRMSE=1e4nodeMisfit(HESTON_BUILD, x, s.nodes)))
        end
        xk = hestonMomentScanGuess(s.nodes)
        xF = listFordeGuess(s.list)
        lk, lF = freeLM(s, xk), freeLM(s, xF)
        for (kind, x) in ("κ scan guess" => xk, "Forde guess" => xF, "LM from κ scan" => lk, "LM from Forde" => lF)
            push!(rows, (Date=date, Kind=kind, kappa=x[2], RMSE=1e4guessRMSE(s, x), DeltaRMSE=NaN))
        end
        if date == "2025-04-04"
            for T in (s.lt[argmin(abs.(s.lt .- t))] for t in (1 / 12, 0.5, 2.0))
                j = findfirst(==(T), s.lt)
                for (k, v) in zip(s.lk[j], s.lv[j]); push!(smiles, (T=T, Curve="quotes", k=k, Vol=100v)); end
                kg = collect(range(minimum(s.lk[j]), maximum(s.lk[j]), length=60))
                for (name, x) in ("LM from Forde" => lF, "LM from κ scan" => lk), (k, v) in zip(kg, exactNodeVols(HESTON_BUILD(x), T, kg))
                    push!(smiles, (T=T, Curve=name, k=k, Vol=100v))
                end
            end
        end
    end
    writetable("heston_guess_kappa_profile.csv", DataFrame(rows))
    writetable("heston_guess_april_smiles.csv", DataFrame(smiles))
end

guessCSV(name) = CSV.read(datapath(name), DataFrame)
@figure "heston_guess_replication" begin
    df = guessCSV("heston_guess_replication.csv")
    sub(kind, n=0) = df[(df.Kind .== kind) .& (df.N .== n), :]
    fig = bookFigure(size=(800, 300))
    ax = bookAxis(fig[1, 1], xlabel="Log-moneyness", ylabel="Implied vol. in %", title="Slice, T = $(round(df.T[1], digits=2))")
    q, d, sl = sub("quote"), sub("delta"), sub("slice")
    w = (sl.k .>= 1.15minimum(q.k)) .& (sl.k .<= 1.15maximum(q.k))
    lines!(ax, sl.k[w], sl.Value[w], color=PALETTE[1], label="xSSVI slice")
    referenceScatter!(ax, q.k, q.Value, label="Liquid quotes", dense=false)
    referenceScatter!(ax, d.k, d.Value, label="25/50/75% delta", marker=:xcross, color=PALETTE[2])
    bookLegend!(ax, position=:rt)
    ax2 = bookAxis(fig[1, 2], xlabel="Log-moneyness", ylabel="Integrand / maximum", title="Replication integrands", yscale=log10,
        yticks=([1e-16, 1e-12, 1e-8, 1e-4, 1], ["10⁻¹⁶", "10⁻¹²", "10⁻⁸", "10⁻⁴", "1"]))
    for n in 2:4
        f = sub("integrand", n)
        v = f.Value ./ maximum(f.Value)
        w = v .> 1e-18
        lines!(ax2, f.k[w], v[w], color=PALETTE[n-1], label="n = $n")
    end
    nodes = sub("node")
    scatter!(ax2, nodes.k, fill(3e-18, nrow(nodes)), marker=:vline, markersize=8, color=C_QUOTE, label="Nodes")
    vlines!(ax2, [0.0], color=C_QUOTE, linestyle=:dash, linewidth=1)
    ylims!(ax2, 1e-18, 10)
    bookLegend!(ax2, position=:lt)
    fig
end
@figure "heston_guess_moments" begin
    df = guessCSV("heston_guess_moments.csv")
    fig = bookFigure(size=(900, 330))
    local ax
    for (j, (col, label)) in enumerate(((:Vol, "Volatility σ̄ in %"), (:Skewness, "Skewness"), (:Kurtosis, "Excess kurtosis")))
        ax = bookAxis(fig[1, j], xlabel="Expiry", ylabel=label, xscale=log10, xticks=([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"]))
        for (c, (name, style)) in enumerate(("moments" => :dot, "moments + κ scan" => :solid, "LM" => :dash))
            g = df[df.Curve .== name, :]
            lines!(ax, g.T, g[!, col], color=PALETTE[c], linestyle=style, label=name)
        end
        g = df[df.Curve .== "slices", :]
        referenceScatter!(ax, g.T, g[!, col], label="xSSVI slices", dense=false)
    end
    Legend(fig[2, 1:3], ax, orientation=:horizontal, framevisible=false)
    fig
end
@figure "heston_guess_kappa_profile" begin
    df = guessCSV("heston_guess_kappa_profile.csv")
    fig = bookFigure(size=(900, 300))
    for (j, date) in enumerate(GUESS_FIGURE_DATES)
        d = df[string.(df.Date) .== date, :]
        ax = bookAxis(fig[1, j], xlabel="κ", ylabel=j == 1 ? "RMSE in bp" : "", title=date, xscale=log10,
            xticks=([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"]))
        p = d[d.Kind .== "LM at fixed κ", :]
        lines!(ax, p.kappa, p.RMSE, color=PALETTE[1], label="LM at fixed κ")
        c = d[d.Kind .== "scan candidate", :]
        scatterlines!(ax, c.kappa, c.RMSE, color=PALETTE[3], markersize=7, linewidth=1.2, label="Scan candidates")
        for (kind, marker, color) in (("κ scan guess", :circle, PALETTE[3]), ("LM from κ scan", :diamond, PALETTE[1]),
            ("Forde guess", :utriangle, PALETTE[2]), ("LM from Forde", :star5, PALETTE[2]))
            r = d[d.Kind .== kind, :]
            r.RMSE[1] < 1.6maximum(p.RMSE) && scatter!(ax, r.kappa, r.RMSE, marker=marker, color=color, markersize=13, label=kind)
        end
        ylims!(ax, 0.8minimum(p.RMSE), 1.6maximum(p.RMSE))
        j == 1 && bookLegend!(ax, position=:ct)
    end
    fig
end
@figure "heston_guess_april_smiles" begin
    df = guessCSV("heston_guess_april_smiles.csv")
    fig = bookFigure(size=(900, 300))
    for (j, T) in enumerate(sort(unique(df.T)))
        d = df[df.T .== T, :]
        ax = bookAxis(fig[1, j], xlabel="Log-moneyness", ylabel=j == 1 ? "Implied vol. in %" : "", title="T = $(round(T, digits=2))",
            xticks=LinearTicks(4))
        for (c, name) in enumerate(("LM from κ scan", "LM from Forde"))
            g = d[d.Curve .== name, :]
            lines!(ax, g.k, g.Vol, color=PALETTE[c], label=name)
        end
        q = d[d.Curve .== "quotes", :]
        referenceScatter!(ax, q.k, q.Vol, label="Liquid quotes", dense=false)
        j == 1 && bookLegend!(ax, position=:rt)
    end
    fig
end
