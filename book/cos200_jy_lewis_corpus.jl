# Paired corpus calibrations: scaled JY/Lewis 128 and COS-200, L=8.
# Same Forde guesses, bounds, implied-vol objective, and ForwardDiff Jacobian.
# COS uses an interval fixed from the initial guess per maturity, so its AD
# differentiates the characteristic-function expansion on a fixed domain.
# Each surface/method is warmed once, then calibrated repeatedly; CSV time is median.
# Run: julia --project=book -t1 book/cos200_jy_lewis_corpus.jl

include(joinpath(@__DIR__, "jy_contour_corpus_benchmark.jl"))

const COS200_JY_LEWIS_METHODS = [
    ("JY128", (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:joshi)),
    ("Lewis128", (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:lewis)),
    ("COS200_L8", (cf, t) -> makeCosCharFuncPricer(cf, t, 200, 8)),
]
const COS200_BUCKETS = ((0.001, 0.01), (0.01, 0.05), (0.05, 0.1),
    (0.1, 0.25), (0.25, 0.4), (0.4, 0.5000001))
const COS200_REPEATS = 3

function corpusFixedCosMake(options, guess)
    x = calAsVector(guess)
    cf = DefaultCharFunc(HestonParams(x[1], x[2], x[3], x[5], x[4]))
    bounds = Dict{Float64,Tuple{Float64,Float64}}()
    for τ in unique(o.τ for o in options)
        c1, c2, c4 = computeCumulants(cf, τ)
        c2 = abs(c2) + sqrt(abs(c4))
        width = 8 * sqrt(abs(c2))
        bounds[τ] = (c1 - width, c1 + width)
    end
    return (cf, τ) -> begin
        a, b = bounds[τ]
        makeCosCharFuncPricer(cf, τ, 200, a, b)
    end
end

function runCOS200CorpusBenchmark()
    surfaces = vcat(
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "corpus_quotes.csv"), "corpus", "date"),
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "quotes_proj.csv"), "quotes_proj", "case"),
    )
    output = joinpath(@__DIR__, "cos200_jy_lewis_corpus.csv")
    open(output, "w") do io
        println(io, "source,case,variant,method,noptions,nexpiries,iterations,seconds,vol_rmse,rmse_delta_0.1_1pct,rmse_delta_1_5pct,rmse_delta_5_10pct,rmse_delta_10_25pct,rmse_delta_25_40pct,rmse_delta_40_50pct,v0,kappa,theta,sigma,rho,status")
        firstOptions = surfaces[1][4]
        firstGuess = corpusSmartGuess(firstOptions)
        for (method, baseMake) in COS200_JY_LEWIS_METHODS
            make = method == "COS200_L8" ? corpusFixedCosMake(firstOptions, firstGuess) : baseMake
            calibrateLM(make, firstOptions, firstGuess, true; jacobian=:forwarddiff)
        end
        for (index, (source, case, variant, options)) in enumerate(surfaces)
            guess = corpusSmartGuess(options)
            fixedCosMake = corpusFixedCosMake(options, guess)
            deltas = marketDelta.(options)
            for (method, baseMake) in COS200_JY_LEWIS_METHODS
                make = method == "COS200_L8" ? fixedCosMake : baseMake
                try
                    calibrateLM(make, options, guess, true; jacobian=:forwarddiff)
                    times = Float64[]
                    params = Float64[]
                    iterations = Ref(0)
                    for _ in 1:COS200_REPEATS
                        elapsed = @elapsed params = calibrateLM(make, options, guess, true;
                            jacobian=:forwarddiff, iterations=iterations)
                        push!(times, elapsed)
                    end
                    elapsed = median(times)
                    residuals = calibrationResiduals!(zeros(length(options)), make, params, options, true)
                    bucketErrors = map(COS200_BUCKETS) do (lo, hi)
                        ix = findall(d -> lo <= d < hi, deltas)
                        isempty(ix) ? NaN : sqrt(mean(abs2, residuals[ix]))
                    end
                    status = !all(isfinite, params) ? "nonfinite_params" : iterations[] >= 200 ? "iteration_cap" : "ok"
                    println(io, join((source, case, variant, method, length(options), length(unique(o.τ for o in options)),
                        iterations[], elapsed, calibrationRMSE(residuals, options), bucketErrors...,
                        params..., status), ','))
                catch e
                    e isa InterruptException && rethrow()
                    println(io, join((source, case, variant, method, length(options), length(unique(o.τ for o in options)),
                        0, NaN, Inf, fill(NaN, length(COS200_BUCKETS))..., fill(NaN, 5)...,
                        replace(sprint(showerror, e), ',' => ';')), ','))
                end
            end
            index % max(1, length(surfaces) ÷ 20) == 0 && println(stderr, "calibrated $index / $(length(surfaces)) surfaces")
        end
    end
    println("wrote ", output, " for ", length(surfaces), " surfaces × 3 methods")
end

if abspath(PROGRAM_FILE) == @__FILE__
    runCOS200CorpusBenchmark()
end
