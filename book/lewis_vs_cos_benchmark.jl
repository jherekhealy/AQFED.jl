# Is the scaled Lewis-Laguerre pricer (JoshiYangCharFuncPricer, contour=:lewis) a serious contender for Cos?
#   A. work-precision on the SPX quote corpus (raw surfaces), at the fitted parameters and at the Forde starting guesses:
#      implied-vol error on quotes of absolute Black delta >= 0.1% against FCC (qTol=1e-13), pricing time per surface.
#   B. Levenberg-Marquardt calibrations with the ForwardDiff Jacobian on the same surfaces, scored with the reference pricer.
#   C. stress: 600 parameter sets of the Andersen-Lake benchmark ranges, strikes within ±4 standard deviations.
# Run from the AQFED checkout: julia --project=book -t1 book/lewis_vs_cos_benchmark.jl [A] [B] [C]

include(joinpath(@__DIR__, "jy_contour_corpus_benchmark.jl"))
include(joinpath(@__DIR__, "ch09_charfunc_tables.jl"))
using Random

lewis(n; scaled=true) = (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=n, isScaled=scaled, contour=:lewis)
cosML(M, L) = (cf, t) -> makeCosCharFuncPricer(cf, t, M, L)
cosAdaptive(L) = (cf, t) -> makeCosCharFuncPricer(cf, t, L)

const LC_METHODS = vcat(
    ["Lewis n=$n" => lewis(n) for n in (16, 24, 32, 48, 64, 96, 128)],
    ["Lewis unscaled n=$n" => lewis(n; scaled=false) for n in (64, 128)],
    ["Cos L=8 M=$M" => cosML(M, 8) for M in (64, 128, 200, 256, 512)],
    ["Cos L=10 M=$M" => cosML(M, 10) for M in (128, 200, 256, 512)],
    ["Cos L=12 M=$M" => cosML(M, 12) for M in (128, 200, 256, 512, 1024)],
    ["Cos adaptive L=10" => cosAdaptive(10), "Cos adaptive L=12" => cosAdaptive(12),
        "Cos Junike 1e-6" => ((cf, t) -> makeCosCharFuncPricer(cf, t; tol=1e-6, maxM=1 << 16)),
        "FCC 1e-8" => ((cf, t) -> FCCCharFuncPricer(cf, t; qTol=1e-8))])
const LC_REFERENCE = (cf, t) -> FCCCharFuncPricer(cf, t; qTol=1e-13)
const LC_CHECK = (cf, t) -> ALCharFuncPricer(cf; n=400)

#prices of the options with the pricers of `make`, one pricer per expiry
function lcPrices(make, x, options, groups)
    cf = DefaultCharFunc(HestonParams(x[1], x[2], x[3], x[5], x[4]))
    prices = zeros(length(options))
    for (τ, ix) in groups
        p = try
            make(cf, τ)
        catch e
            e isa InterruptException && rethrow()
            fill!(view(prices, ix), NaN)
            continue
        end
        for i in ix
            o = options[i]
            prices[i] = try
                CharFuncPricing.priceEuropean(p, calIsCall(o), o.strike, o.forward, τ, o.df)
            catch e
                e isa InterruptException && rethrow()
                NaN
            end
        end
    end
    return prices
end

function lcVols(prices, options)
    map(prices, options) do p, o
        isfinite(p) && p > 0 || return NaN
        try
            Black.impliedVolatility(calIsCall(o), p, o.forward, o.strike, o.τ, o.df)
        catch e
            e isa InterruptException && rethrow()
            NaN
        end
    end
end
lcGroups(options) = [τ => findall(o -> o.τ == τ, options) for τ in sort(unique(o.τ for o in options))]
lcMaxErr(v, ref) = any(!isfinite, v) ? Inf : maximum(abs, v .- ref)

function lcTime(make, x, options, groups; repeats=3)
    lcPrices(make, x, options, groups)
    minimum(@elapsed(lcPrices(make, x, options, groups)) for _ in 1:repeats)
end

lcSurfaces() = (s = lcAllSurfaces(); n = parse(Int, get(ENV, "LC_LIMIT", "0")); n > 0 ? first(s, n) : s)
lcAllSurfaces() = filter(s -> s[3] == "raw", vcat(
    readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "corpus_quotes.csv"), "corpus", "date"),
    readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "quotes_proj.csv"), "quotes_proj", "case")))

function lcFitted()
    fitted = Dict{Tuple{String,String,String},Vector{Float64}}()
    for line in Iterators.drop(readlines(joinpath(@__DIR__, "jy_contour_corpus_results.csv")), 1)
        row = split(line, ',')
        row[4] == "lewis" && row[end] == "ok" && (fitted[(row[1], row[2], row[3])] = parse.(Float64, row[17:21]))
    end
    return fitted
end

function runPartA()
    surfaces, fitted = lcSurfaces(), lcFitted()
    open(joinpath(@__DIR__, "lewis_vs_cos_pricing.csv"), "w") do io
        println(io, "source,case,point,method,nliquid,nexpiries,seconds,max_iv_err,max_iv_err_delta_ge1pct,rmse_iv_err,refcheck_AL400")
        for (k, (source, case, variant, options)) in enumerate(surfaces)
            liquid = filter(o -> marketDelta(o) >= 0.001, options)
            groups = lcGroups(liquid)
            ge1 = findall(o -> marketDelta(o) >= 0.01, liquid)
            points = ["start" => calAsVector(corpusSmartGuess(options))]
            haskey(fitted, (source, case, variant)) && push!(points, "fit" => fitted[(source, case, variant)])
            for (point, x) in points
                ref = lcVols(lcPrices(LC_REFERENCE, x, liquid, groups), liquid)
                check = lcMaxErr(lcVols(lcPrices(LC_CHECK, x, liquid, groups), liquid), ref)
                for (method, make) in LC_METHODS
                    v = lcVols(lcPrices(make, x, liquid, groups), liquid)
                    e = v .- ref
                    t = lcTime(make, x, liquid, groups)
                    println(io, join((source, case, point, method, length(liquid), length(groups), t, lcMaxErr(v, ref),
                        lcMaxErr(v[ge1], ref[ge1]), any(!isfinite, e) ? Inf : sqrt(mean(abs2, e)), check), ','))
                end
                flush(io)
            end
            println(stderr, "A: $k / $(length(surfaces)) $source $case")
        end
    end
end

const LC_CALIBRATION = ["Lewis n=64" => lewis(64), "Lewis n=128" => lewis(128), "Cos L=8 M=200" => cosML(200, 8),
    "Cos L=12 M=256" => cosML(256, 12), "Cos adaptive L=12" => cosAdaptive(12), "FCC 1e-8" => ((cf, t) -> FCCCharFuncPricer(cf, t; qTol=1e-8))]

function runPartB(; methods=LC_CALIBRATION, file="lewis_vs_cos_calibration.csv")
    surfaces = lcSurfaces()
    referenceCal = (cf, t) -> FCCCharFuncPricer(cf, t; qTol=1e-12)
    warm = filter(o -> marketDelta(o) >= 0.001, surfaces[1][4])
    for (_, make) in methods
        calibrateLM(make, warm, corpusSmartGuess(surfaces[1][4]), true; jacobian=:forwarddiff)
    end
    open(joinpath(@__DIR__, file), "w") do io
        println(io, "source,case,method,noptions,seconds,iterations,rmse_ref,rmse_ref_best,maxrel_dx,v0,kappa,theta,sigma,rho")
        for (k, (source, case, variant, options)) in enumerate(surfaces)
            liquid = filter(o -> marketDelta(o) >= 0.001, options)
            guess = corpusSmartGuess(options)
            rmseRef(x) = calibrationRMSE(calibrationResiduals!(zeros(length(liquid)), referenceCal, x, liquid, true), liquid)
            n = Ref(0)
            xRef = try
                calibrateLM(referenceCal, liquid, guess, true; jacobian=:forwarddiff, tol=1e-10)
            catch e
                e isa InterruptException && rethrow()
                fill(NaN, 5)
            end
            results = Tuple[]
            for (method, make) in methods
                local x, t
                try
                    t = @elapsed x = calibrateLM(make, liquid, guess, true; jacobian=:forwarddiff, iterations=n)
                catch e
                    e isa InterruptException && rethrow()
                    x, t = fill(NaN, 5), NaN
                end
                push!(results, (method, t, n[], x, all(isfinite, x) ? rmseRef(x) : NaN))
            end
            best = minimum(filter(isfinite, vcat([r[5] for r in results], all(isfinite, xRef) ? rmseRef(xRef) : Inf)))
            for (method, t, it, x, r) in results
                println(io, join((source, case, method, length(liquid), t, it, r, best, maximum(abs.(x .- xRef) ./ abs.(xRef)), x...), ','))
            end
            flush(io)
            println(stderr, "B: $k / $(length(surfaces)) $source $case")
        end
    end
end

function runPartC()
    Random.seed!(5489)
    all = alBenchmarkSets()
    sets = vcat([(s = filter(x -> x[1] == τ, all); s[sort(randperm(length(s))[1:100])]) for τ in AL_MATURITIES]...)
    n = parse(Int, get(ENV, "LC_LIMIT", "0")); n > 0 && (sets = sets[1:100:end][1:min(n, 6)])
    open(joinpath(@__DIR__, "lewis_vs_cos_stress.csv"), "w") do io
        println(io, "tau,v0,theta,kappa,sigma,rho,method,nliquid,seconds,max_iv_err,refcheck_AL1000")
        for (k, (τ, v0, θ, κ, σ, ρ)) in enumerate(sets)
            x = [v0, κ, θ, σ, ρ]
            cf = DefaultCharFunc(HestonParams(v0, κ, θ, ρ, σ))
            w = max(CharFuncPricing.computeControlVariance(cf, τ, CharFuncPricing.FullControlVariance()) * τ, 1e-8)
            grid = [CalOption(τ, exp(z * sqrt(w)), 0.0, 1.0, 0.0, 1.0, 1.0) for z in range(-4, 4, length=33)]
            refAll = lcVols(lcPrices(LC_REFERENCE, x, grid, lcGroups(grid)), grid)
            keep = [isfinite(v) && marketDelta(CalOption(o.τ, o.strike, v, 1.0, 0.0, 1.0, 1.0)) >= 0.001 for (o, v) in zip(grid, refAll)]
            options, ref = grid[keep], refAll[keep]
            isempty(options) && continue
            groups = lcGroups(options)
            check = lcMaxErr(lcVols(lcPrices((c, t) -> ALCharFuncPricer(c; n=1000), x, options, groups), options), ref)
            for (method, make) in LC_METHODS
                v = lcVols(lcPrices(make, x, options, groups), options)
                t = lcTime(make, x, options, groups; repeats=1)
                println(io, join((τ, v0, θ, κ, σ, ρ, method, length(options), t, lcMaxErr(v, ref), check), ','))
            end
            flush(io)
            k % 50 == 0 && println(stderr, "C: $k / $(length(sets))")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    parts = isempty(ARGS) ? ["A", "B", "C"] : ARGS
    "A" in parts && runPartA()
    "B" in parts && runPartB()
    "C" in parts && runPartC()
end
