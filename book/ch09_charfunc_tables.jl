# Chapter 9: accuracy and speed of the Fourier pricers on Heston (tables of the sections on mild and challenging parameters
# and on the Andersen-Lake benchmark). The timings are only meaningful on a single thread:
#   julia --project=book -t1 book/run.jl --compute 'heston_(challenge|mild|al_benchmark)'

using CharFuncPricing, Statistics, AQFED.Black
import AQFED.Math: norminv

const AL_MATURITIES = [0.0025, 0.1, 0.5, 2.0, 10.0, 30.0]
const AL_VARIANCES = [0.0001, 0.0025, 0.04, 0.25, 1.0]
const AL_KAPPAS = [0.01, 0.1, 0.5, 2.0]
const AL_SIGMAS = [0.0001, 0.1, 0.5, 1.0, 3.0]
const AL_RHOS = [-0.95, -0.5, -0.1, 0.0, 0.1, 0.5, 0.95]
const AL_STRIKES = [100.0001, 101.0, 110.0, 200.0, 1000.0, 10000.0]
const AL_ITM = length(AL_STRIKES) #the in-the-money options come first

function alBenchmarkSets()
    sets = NTuple{6,Float64}[]
    for τ in AL_MATURITIES, v0 in AL_VARIANCES, θ in AL_VARIANCES, κ in AL_KAPPAS, σ in AL_SIGMAS, ρ in AL_RHOS
        push!(sets, (τ, v0, θ, κ, σ, ρ))
    end
    return sets
end
#(forward, strike): in-the-money puts, then out-of-the-money puts of strike 100
alBenchmarkOptions() = vcat([(100.0, k) for k in AL_STRIKES], [(f, 100.0) for f in [100.0, AL_STRIKES...]])
alCharFunc((τ, v0, θ, κ, σ, ρ)) = DefaultCharFunc(HestonParams(v0, κ, θ, ρ, σ))

function alBenchmarkPrices(make, sets, options)
    prices = Matrix{Float64}(undef, length(sets), length(options))
    build, itm, otm = 0.0, 0.0, 0.0
    for (i, s) in enumerate(sets)
        τ = s[1]
        t0 = time_ns()
        pricer = make(alCharFunc(s), τ)
        t1 = time_ns()
        for j in 1:AL_ITM
            prices[i, j] = CharFuncPricing.priceEuropean(pricer, false, options[j][2], options[j][1], τ, 1.0)
        end
        t2 = time_ns()
        for j in AL_ITM+1:length(options)
            prices[i, j] = CharFuncPricing.priceEuropean(pricer, false, options[j][2], options[j][1], τ, 1.0)
        end
        t3 = time_ns()
        build += (t1 - t0) * 1e-9
        itm += (t2 - t1) * 1e-9
        otm += (t3 - t2) * 1e-9
    end
    return prices, build, itm, otm
end

function alBenchmarkRows(method, make, sets, options, reference)
    alBenchmarkPrices(make, sets[1:min(end, 100)], options) #compilation, not part of the timing
    prices, build, itm, otm = alBenchmarkPrices(make, sets, options)
    err = abs.(prices .- reference)
    rel = err ./ abs.(reference)
    n = length(sets)
    errItm, relItm = vec(err[:, 1:AL_ITM]), vec(rel[:, 1:AL_ITM])
    relAll = rel[abs.(reference).>1e-90] #some reference out-of-the-money prices are below the double precision threshold
    return [(Method=method, Options="ITM", MAE=maximum(errItm), RMSE=sqrt(mean(abs2, errItm)), MRE=maximum(relItm), RRMSE=sqrt(mean(abs2, relItm)), OptionsPerSec=AL_ITM * n / (build + itm)),
        (Method=method, Options="ALL", MAE=maximum(err), RMSE=sqrt(mean(abs2, err)), MRE=maximum(relAll), RRMSE=sqrt(mean(abs2, relAll)), OptionsPerSec=length(options) * n / (build + itm + otm))]
end

## Table tbl:heston_al_set (in-the-money and all options)
@compute "heston_al_benchmark" begin
    sets, options = alBenchmarkSets(), alBenchmarkOptions()
    reference = Matrix{Float64}(undef, length(sets), length(options))
    Threads.@threads :dynamic for i in eachindex(sets)
        p = ALCharFuncPricer(alCharFunc(sets[i]), n=2000)
        reference[i, :] = [CharFuncPricing.priceEuropean(p, false, k, f, sets[i][1], 1.0) for (f, k) in options]
    end
    methods = [("Flinn-Transf.", (c, τ) -> AdaptiveFlinnCharFuncPricer(c, τ)),
        ("Flinn-Transf. 1e-11", (c, τ) -> AdaptiveFlinnCharFuncPricer(c, τ, qTol=1e-11)),
        ("Flinn 1e-10", (c, τ) -> FlinnCharFuncPricer(c, τ, tTol=1e-10, qTol=1e-10)),
        ("Andersen-Lake", (c, τ) -> ALCharFuncPricer(c, n=200)),
        ("Andersen-Lake n=1000", (c, τ) -> ALCharFuncPricer(c, n=1000)),
        ("Andersen-Lake GL", (c, τ) -> ALCharFuncPricer(c, ModlobQuadrature(1e-8))),
        ("Cos", (c, τ) -> makeCosCharFuncPricer(c, τ, 200, 8)),
        ("Cos-Adaptive", (c, τ) -> makeCosCharFuncPricer(c, τ, 8)),
        ("Gauss-Laguerre n=128", (c, τ) -> JoshiYangCharFuncPricer(c, τ; n=128, isScaled=true, contour=:lewis))]
    rows = NamedTuple[]
    for (method, make) in methods
        append!(rows, alBenchmarkRows(method, make, sets, options, reference))
        writetable("heston_al_benchmark.csv", DataFrame(rows))
    end
end

## Rows of the Flinn quadratures of tables tbl:heston_challenge_2 and tbl:heston_challenge_3. Case 1 has no table anymore, the text quotes its errors.
@compute "heston_challenge" begin
    cases = [(1, HestonParams(1.0, 2.0, 0.0025, 0.5, 0.1), 10.0, 10000.0),
        (2, HestonParams(0.0001, 0.1, 0.25, 0.95, 3.0), 10.0, 100.0),
        (3, HestonParams(0.0001, 2.0, 0.04, -0.5, 3.0), 0.1, 100.0)]
    out = DataFrame(Case=Int[], Method=String[], Strike=Float64[], Error=Float64[], Reference=Float64[])
    for (case, params, τ, forward) in cases
        cf = DefaultCharFunc(params)
        refPricer = ALCharFuncPricer(cf, n=4000)
        for (method, pricer) in (("Flinn", FlinnCharFuncPricer(cf, τ, tTol=1e-8, qTol=1e-8)), ("Flinn-Transf.", AdaptiveFlinnCharFuncPricer(cf, τ)),
            [("Gauss-Laguerre n=$n", JoshiYangCharFuncPricer(cf, τ; n=n, isScaled=true, contour=:lewis)) for n in (64, 128, 256)]...)
            for k in AL_STRIKES
                ref = CharFuncPricing.priceEuropean(refPricer, false, k, forward, τ, 1.0)
                push!(out, (case, method, k, CharFuncPricing.priceEuropean(pricer, false, k, forward, τ, 1.0) - ref, ref))
            end
        end
    end
    writetable("heston_challenge.csv", out)
end

## Table tbl:heston_formulae_accuracy
function heston100Puts(make, strikes, τ)
    best, prices = Inf, zeros(length(strikes))
    for _ in 1:30
        t = @elapsed begin
            pricer = make()
            for (i, k) in enumerate(strikes)
                prices[i] = CharFuncPricing.priceEuropean(pricer, false, k, 1.0, τ, 1.0)
            end
        end
        best = min(best, t)
    end
    return prices, best
end

@compute "heston_mild" begin
    params = [HestonParams(0.1, 1.0, 0.1, -0.9, 1.0), HestonParams(0.073, 1.417, 0.082, -0.384, 0.591)]
    strikes = collect(range(0.4, 1.6, length=100))
    out = DataFrame(Set=Int[], Maturity=Float64[], Method=String[], RMSE=Float64[], TimeMs=Float64[])
    for (set, p) in enumerate(params), τ in (2 / 52, 2 / 12, 2.0)
        cf = DefaultCharFunc(p)
        refPricer = ALCharFuncPricer(cf, n=4000)
        ref = [CharFuncPricing.priceEuropean(refPricer, false, k, 1.0, τ, 1.0) for k in strikes]
        for (method, make) in (("Andersen-Lake", () -> ALCharFuncPricer(cf, n=200)), ("Cos", () -> makeCosCharFuncPricer(cf, τ, 200, 8)),
            ("Cos-Adaptive", () -> makeCosCharFuncPricer(cf, τ, 8)), ("Flinn-Truncated", () -> FlinnCharFuncPricer(cf, τ, tTol=1e-8, qTol=1e-8)),
            ("Flinn-Transformed", () -> AdaptiveFlinnCharFuncPricer(cf, τ)),
            ("Gauss-Laguerre n=64", () -> JoshiYangCharFuncPricer(cf, τ; n=64, isScaled=true, contour=:lewis)),
            ("Gauss-Laguerre n=128", () -> JoshiYangCharFuncPricer(cf, τ; n=128, isScaled=true, contour=:lewis)))
            prices, t = heston100Puts(make, strikes, τ)
            push!(out, (set, τ, method, sqrt(mean(abs2, prices .- ref)), 1e3t))
        end
    end
    writetable("heston_mild.csv", out)
end

## Figure fig:heston_challenge_cos: why the Cos method fails on the examples of Section sec:heston_challenging.
## First example: the terms |ϕ(u_k)| of the Cos series against the decay e^{-C∞u} assumed by the adaptive rule, which cuts at M=32.
## Other examples: density of ln(S_T/F) (accurate Cos series as reference), with the Cos interval for L=8 (shaded)
## and L=16 (dashed): a narrow peak, which the spacing (b-a)/M of the Cos series must resolve, and fat tails outside the interval.
#reference density: number of terms and truncation level such that |ϕ| is negligible at the last term and the tails are inside
const CHALLENGE_COS_CASES = [("Second", HestonParams(0.0001, 0.1, 0.25, 0.95, 3.0), 10.0, 220.0, 2^19, 16),
    ("Third", HestonParams(0.0001, 2.0, 0.04, -0.5, 3.0), 0.1, 1.4, 2^17, 32),
    ("Fourth", HestonParams(0.0001, 0.01, 0.0001, -0.95, 3.0), 0.0025, 0.046, 2^17, 32)]
cosDensity(p, x) = (2 / (p.b - p.a)) * (p.phi[1] / 2 + sum(p.phi[k+1] * cos(k * π * (x - p.a) / (p.b - p.a)) for k in 1:length(p.phi)-1))
function fwhm(p, x)
    d = [cosDensity(p, xi) for xi in x]
    m, i = findmax(d)
    return x[i-1+findfirst(d[i:end] .< m / 2)] - x[findlast(d[1:i] .< m / 2)]
end
@figure "heston_challenge_cos" begin
    fig = bookFigure(size=(800, 470), figure_padding=TIGHT_PADDING)
    italic(x) = rich(x, font=:italic)
    sci(v) = (e = floor(Int, log10(v)); m = v / 10.0^e; rich(string(round(m, digits=1), "×10"), rich(string(e), offset=(0, 0.5), fontsize=11)))
    #first example
    p1, τ1 = HestonParams(1.0, 2.0, 0.0025, 0.5, 0.1), 10.0
    cf1 = DefaultCharFunc(p1)
    adaptive = makeCosCharFuncPricer(cf1, τ1, 8)
    m1 = length(adaptive.phi) - 1
    uk = (0:80) .* π ./ (adaptive.b - adaptive.a)
    cinf = CharFuncPricing.cinf(p1, τ1)
    ax = bookAxis(fig[1, 1], xlabel=italic("u"), ylabel="Modulus", yscale=log10, title="First example", titlealign=:left,
        yticks=(10.0 .^ (-30:10:0), ["10⁻³⁰", "10⁻²⁰", "10⁻¹⁰", "1"]))
    phi1 = abs.([evaluateCharFunc(cf1, u, τ1) for u in uk])
    lines!(ax, uk, phi1, color=PALETTE[1])
    scatter!(ax, uk[1:m1+1], phi1[1:m1+1], color=PALETTE[1], markersize=5)
    lines!(ax, uk[uk.<=9], exp.(-cinf .* uk[uk.<=9]), color=PALETTE[2], linestyle=:dash)
    ucut = uk[m1+1]
    vlines!(ax, [ucut], color=(:black, 0.45), linewidth=1.0, linestyle=:dot)
    text!(ax, 12.5, abs(evaluateCharFunc(cf1, 12.5, τ1)), text=rich("|", italic("ϕ"), "(", italic("u"), ")|"), align=(:left, :bottom), offset=(4, 4), fontsize=14, color=PALETTE[1])
    text!(ax, 0.2, 1e-33, text=rich("exp(−", italic("C"), "∞", italic("u"), ")"), align=(:left, :center), fontsize=13, color=PALETTE[2])
    text!(ax, ucut, 1e-23, text=rich("adaptive cut,\n", italic("M"), " = $m1"), align=(:left, :center), offset=(4, 0), fontsize=13)
    text!(ax, ucut, phi1[m1+1], text=sci(phi1[m1+1]), align=(:left, :bottom), offset=(4, 2), fontsize=13)
    text!(ax, ucut, exp(-cinf * ucut), text=sci(exp(-cinf * ucut)), align=(:left, :center), offset=(6, 0), fontsize=13)
    ylims!(ax, 1e-36, 10)
    xlims!(ax, 0, uk[end])
    #densities
    for (i, (title, p, τ, xmax, mref, lref)) in enumerate(CHALLENGE_COS_CASES)
        cf = DefaultCharFunc(p)
        ref = makeCosCharFuncPricer(cf, τ, mref, lref)
        p8, p16 = makeCosCharFuncPricer(cf, τ, 200, 8), makeCosCharFuncPricer(cf, τ, 200, 16)
        x = sort(unique(vcat(range(-xmax, xmax, length=600), range(-xmax / 100, xmax / 100, length=400))))
        d = max.(1e-12, [cosDensity(ref, xi) for xi in x])
        r, c = ((1, 2), (2, 1), (2, 2))[i]
        ax = bookAxis(fig[r, c], xlabel=r == 2 ? rich("Log-moneyness ", italic("x")) : "", ylabel=c == 1 || r == 1 ? "Density" : "", yscale=log10,
            title=title * " example", titlealign=:left, yticks=(10.0 .^ (-8:4:4), ["10⁻⁸", "10⁻⁴", "1", "10⁴"]))
        vspan!(ax, [p8.a], [p8.b], color=(C_GRID, 0.6), label=rich("Cos interval ", italic("L"), " = 8"))
        vlines!(ax, [p16.a, p16.b], color=(:black, 0.6), linewidth=1.0, linestyle=:dash, label=rich(italic("L"), " = 16"))
        lines!(ax, x, d, color=PALETTE[1], label="Density")
        w = fwhm(ref, range(-xmax / 50, xmax / 50, length=8001))
        text!(ax, 0.02, 0.97, space=:relative, align=(:left, :top), fontsize=13,
            text=rich("peak width ", sci(w), "\n", italic("b"), "−", italic("a"), " = ", sci(p8.b - p8.a)))
        ylims!(ax, 1e-9, 1e5)
        xlims!(ax, -xmax, xmax)
        i == 3 && Legend(fig[3, 1:2], ax, orientation=:horizontal, tellwidth=false, tellheight=true, padding=(0, 0, 0, 0), margin=(0, 0, 0, 0))
    end
    rowgap!(fig.layout, 6)
    colgap!(fig.layout, 12)
    fig
end

## Table tbl:heston_al_delta. Andersen-Lake parameter set with the strikes chosen by the simple call delta Δ = Φ(ln(F/K)/(σ_atm√T)), σ_atm the at-the-money
## implied volatility of the reference price, out-of-the-money options (calls for Δ ≤ 50%, puts above), F=100.
## The implied volatility errors are measured on the options of reference price above 1e-8 F, where the volatility is well defined.
const AL_DELTAS = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
function alDeltaOptions(sets)
    options = Matrix{Tuple{Bool,Float64}}(undef, length(sets), length(AL_DELTAS))
    reference = Matrix{Float64}(undef, length(sets), length(AL_DELTAS))
    Threads.@threads :dynamic for i in eachindex(sets)
        τ = sets[i][1]
        p = ALCharFuncPricer(alCharFunc(sets[i]), n=2000)
        atm = CharFuncPricing.priceEuropean(p, false, 100.0, 100.0, τ, 1.0)
        σ = Black.impliedVolatility(false, atm, 100.0, 100.0, τ, 1.0)
        for (j, Δ) in enumerate(AL_DELTAS)
            k = 100.0 * exp(-σ * sqrt(τ) * norminv(Δ))
            options[i, j] = (Δ <= 0.5, k)
            reference[i, j] = CharFuncPricing.priceEuropean(p, Δ <= 0.5, k, 100.0, τ, 1.0)
        end
    end
    return options, reference
end
function safeVol(isCall, k, price, τ)
    intrinsic = max(isCall ? 100.0 - k : k - 100.0, 0.0)
    (isfinite(price) && price > intrinsic && price > 1e-300) || return NaN
    v = try Black.impliedVolatility(isCall, price, 100.0, k, τ, 1.0) catch; NaN end
    return v
end
@compute "heston_al_delta" begin
    sets = alBenchmarkSets()
    options, reference = alDeltaOptions(sets)
    refVols = [safeVol(options[i, j]..., reference[i, j], sets[i][1]) for i in eachindex(sets), j in eachindex(AL_DELTAS)]
    methods = [("Flinn-Transf.", (c, τ) -> AdaptiveFlinnCharFuncPricer(c, τ)),
        ("Flinn 1e-10", (c, τ) -> FlinnCharFuncPricer(c, τ, tTol=1e-10, qTol=1e-10)),
        ("Filon-Boole 1e-10", (c, τ) -> FilonCharFuncPricer(c, τ, tTol=1e-10, qTol=1e-10, boole=true)),
        ("Andersen-Lake", (c, τ) -> ALCharFuncPricer(c, n=200)),
        ("Cos", (c, τ) -> makeCosCharFuncPricer(c, τ, 200, 8)),
        ("Cos-Adaptive", (c, τ) -> makeCosCharFuncPricer(c, τ, 8)),
        ("Gauss-Laguerre n=128", (c, τ) -> JoshiYangCharFuncPricer(c, τ; n=128, isScaled=true, contour=:lewis)),
        ("FCC 1e-10", (c, τ) -> FCCCharFuncPricer(c, τ; qTol=1e-10))]
    rows = NamedTuple[]
    for (method, make) in methods
        prices = similar(reference)
        run(range) = for i in range
            τ = sets[i][1]
            pricer = make(alCharFunc(sets[i]), τ)
            for j in eachindex(AL_DELTAS)
                prices[i, j] = CharFuncPricing.priceEuropean(pricer, options[i, j][1], options[i, j][2], 100.0, τ, 1.0)
            end
        end
        run(1:100)
        t = @elapsed run(eachindex(sets))
        for (wing, cols) in (("10-90", 2:6), ("1-99", eachindex(AL_DELTAS)))
            err = abs.(prices[:, cols] .- reference[:, cols])
            ok = reference[:, cols] .> 1e-90
            rel = err[ok] ./ reference[:, cols][ok]
            vols = [safeVol(options[i, j]..., prices[i, j], sets[i][1]) for i in eachindex(sets), j in cols]
            dv = abs.(vols .- refVols[:, cols])
            valid = isfinite.(refVols[:, cols]) .& (reference[:, cols] .> 1e-6)
            dvv = dv[valid]
            failed = count(isnan, dvv)
            dvf = filter(isfinite, dvv)
            push!(rows, (Method=method, Options=wing, MAE=maximum(err), RMSE=sqrt(mean(abs2, err)), MRE=maximum(rel), RRMSE=sqrt(mean(abs2, rel)),
                MaxVolErrorBp=1e4maximum(dvf), RMSVolErrorBp=1e4sqrt(mean(abs2, dvf)), Above1bp=count(>(1e-4), dvf) + failed, VolFailures=failed,
                Count=length(dvv), OptionsPerSec=length(AL_DELTAS) * length(sets) / t))
        end
        @info method rows[end]
        writetable("heston_al_delta.csv", DataFrame(rows))
    end
end
