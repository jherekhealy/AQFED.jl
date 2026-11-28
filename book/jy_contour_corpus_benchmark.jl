# Broad JY contour calibration comparison on the copied Sanos SPX quote corpus.
# Run from the AQFED checkout: julia --project=book -t1 book/jy_contour_corpus_benchmark.jl

using AQFED, AQFED.Black, CharFuncPricing, LinearAlgebra, Statistics, ForwardDiff
include(joinpath(@__DIR__, "BookTools.jl"))
using .BookTools: @compute
include(joinpath(@__DIR__, "ch09_heston_calibration.jl"))

const SANOS_COMPARE_DATA = joinpath(@__DIR__, "data", "jy_contour_quotes")

function readQuoteSurfaces(path, source, caseColumn)
    lines = readlines(path)
    header = split(first(lines), ',')
    index = Dict(name => i for (i, name) in enumerate(header))
    surfaces = Dict{Tuple{String,String},Vector{CalOption}}()
    for line in Iterators.drop(lines, 1)
        isempty(strip(line)) && continue
        row = split(line, ',')
        case = row[index[caseColumn]]
        variant = row[index["variant"]]
        key = (case, variant)
        options = get!(surfaces, key, CalOption[])
        τ = parse(Float64, row[index["tte"]])
        y = parse(Float64, row[index["y"]])
        vol = parse(Float64, row[index["iv"]])
        strike = exp(y)
        push!(options, CalOption(τ, strike, vol, 1.0, 0.0, 1.0, 1.0))
    end
    return [(source, case, variant, options) for ((case, variant), options) in sort!(collect(surfaces), by=first)]
end

function interpQuoteVol(options, τ, y)
    rows = sort(filter(o -> o.τ == τ, options), by=o -> log(o.strike / o.forward))
    ys = log.(getfield.(rows, :strike) ./ getfield.(rows, :forward))
    i = clamp(searchsortedlast(ys, y), 1, length(ys) - 1)
    return rows[i].vol + (y - ys[i]) * (rows[i+1].vol - rows[i].vol) / (ys[i+1] - ys[i])
end

function corpusSmartGuess(options)
    ts = sort(unique(o.τ for o in options))
    length(ts) >= 4 || return HestonParams(0.04, 1.0, 0.04, -0.5, 0.7)
    t1, t2 = 2, length(ts) - 1
    variance(i, y) = interpQuoteVol(options, ts[i], y)^2
    input = VolatilityModels.FordeGuessInput5D(0.05, ts[t1], ts[t2], variance(1, 0.0),
        variance(t1, 0.05), variance(t1, -0.05), variance(t2, 0.05), variance(t2, -0.05))
    guess = try
        VolatilityModels.computeHestonFordeGuess(input; kappa_min=0.01, theta_min=0.0)
    catch
        HestonParams(variance(1, 0.0), 1.0, variance(length(ts), 0.0), -0.5, 0.7)
    end
    x = calAsVector(guess)
    for i in eachindex(x)
        x[i] = isfinite(x[i]) ? clamp(x[i], CAL_LOW_LM[i] + 1e-6, CAL_HIGH_LM[i] - 1e-6) : [0.04, 1.0, 0.04, 0.7, -0.5][i]
    end
    return HestonParams(x[1], x[2], x[3], x[5], x[4])
end

const CORPUS_CONTOURS = [
    "joshi" => ((cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:joshi)),
    "lewis" => ((cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:lewis)),
    "attari" => ((cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:attari)),
]
const DELTA_BUCKETS = ((0.0, 0.001), (0.001, 0.01), (0.01, 0.1), (0.1, 0.9), (0.9, 0.99), (0.99, 0.999), (0.999, 1.0000001))

function marketDelta(o::CalOption)
    s = o.vol * sqrt(o.τ)
    d1 = -log(o.strike / o.forward) / s + s / 2
    return calIsCall(o) ? CharFuncPricing.normcdf(d1) : CharFuncPricing.normcdf(-d1)
end

function runCorpusContourBenchmark()
    surfaces = vcat(
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "corpus_quotes.csv"), "corpus", "date"),
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "quotes_proj.csv"), "quotes_proj", "case"),
    )
    limit = parse(Int, get(ENV, "JY_CONTOUR_SURFACE_LIMIT", "0"))
    limit > 0 && (surfaces = first(surfaces, min(limit, length(surfaces))))
    if limit == 0
        warmOptions = surfaces[1][4]
        warmGuess = corpusSmartGuess(warmOptions)
        for (_, make) in CORPUS_CONTOURS
            calibrateLM(make, warmOptions, warmGuess, true; jacobian=:forwarddiff)
        end
    end
    resultPath = joinpath(@__DIR__, "jy_contour_corpus_results.csv")
    open(resultPath, "w") do io
        buckets = join(["rmse_delta_$(lo)_$(hi)" for (lo, hi) in DELTA_BUCKETS], ",")
        println(io, "source,case,variant,contour,noptions,nexpiries,iterations,seconds,vol_rmse,", buckets, ",v0,kappa,theta,sigma,rho,status")
        progressStep = max(1, length(surfaces) ÷ 20)
        for (caseIndex, (source, case, variant, options)) in enumerate(surfaces)
            guess = corpusSmartGuess(options)
            for (contour, make) in CORPUS_CONTOURS
                try
                    iterations = Ref(0)
                    seconds = @elapsed params = calibrateLM(make, options, guess, true; jacobian=:forwarddiff, iterations=iterations)
                    residuals = calibrationResiduals!(zeros(length(options)), make, params, options, true)
                    rmse = calibrationRMSE(residuals, options)
                    errors = abs.(residuals)
                    bucketRmse = map(DELTA_BUCKETS) do (lo, hi)
                        ix = findall(o -> lo <= marketDelta(o) < hi, options)
                        isempty(ix) ? NaN : sqrt(mean(abs2, errors[ix]))
                    end
                    status = !isfinite(rmse) ? "nonfinite_rmse" : iterations[] == 200 ? "iteration_cap" : "ok"
                    vals = (source, case, variant, contour, length(options), length(unique(o.τ for o in options)), iterations[], seconds, rmse, bucketRmse..., params..., status)
                    println(io, join(vals, ','))
                catch e
                    e isa InterruptException && rethrow()
                    println(io, join((source, case, variant, contour, length(options), length(unique(o.τ for o in options)), 0, NaN, Inf,
                        fill(NaN, length(DELTA_BUCKETS))..., fill(NaN, 5)..., replace(sprint(showerror, e), ',' => ';')), ','))
                end
            end
            caseIndex % progressStep == 0 && println(stderr, "calibrated $caseIndex / $(length(surfaces)) surfaces")
        end
    end
    println("wrote ", resultPath, " with ", length(surfaces), " surfaces and $(3length(surfaces)) contour fits")
end

if abspath(PROGRAM_FILE) == @__FILE__
    runCorpusContourBenchmark()
end
