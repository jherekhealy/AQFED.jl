# Paired full-surface calibration comparison: scaled JY-128 and COS-256 (L=8).
# Both use the same Forde guess, bounds, implied-vol residuals, and forward-FD Jacobian.
# Run: julia --project=book -t1 book/cos256_vs_jy_corpus.jl

include(joinpath(@__DIR__, "jy_contour_corpus_benchmark.jl"))

const COS256_CONTOUR_METHODS = [
    ("JY128", (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:joshi)),
    ("COS256_L8", (cf, t) -> makeCosCharFuncPricer(cf, t, 256, 8)),
]
const COS256_DELTA_BUCKETS = ((0.001, 0.01), (0.01, 0.05), (0.05, 0.1),
    (0.1, 0.25), (0.25, 0.4), (0.4, 0.5000001))

function runCOS256CorpusBenchmark()
    surfaces = vcat(
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "corpus_quotes.csv"), "corpus", "date"),
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "quotes_proj.csv"), "quotes_proj", "case"),
    )
    output = joinpath(@__DIR__, "cos256_vs_jy_corpus.csv")
    open(output, "w") do io
        println(io, "source,case,variant,method,noptions,nexpiries,iterations,seconds,vol_rmse,rmse_delta_0.1_1pct,rmse_delta_1_5pct,rmse_delta_5_10pct,rmse_delta_10_25pct,rmse_delta_25_40pct,rmse_delta_40_50pct,v0,kappa,theta,sigma,rho,status")
        firstOptions = surfaces[1][4]
        firstGuess = corpusSmartGuess(firstOptions)
        for (_, make) in COS256_CONTOUR_METHODS
            calibrateLM(make, firstOptions, firstGuess, true; jacobian=:finite)
        end
        for (index, (source, case, variant, options)) in enumerate(surfaces)
            guess = corpusSmartGuess(options)
            deltas = marketDelta.(options)
            for (method, make) in COS256_CONTOUR_METHODS
                try
                    iterations = Ref(0)
                    elapsed = @elapsed params = calibrateLM(make, options, guess, true;
                        jacobian=:finite, iterations=iterations)
                    residuals = calibrationResiduals!(zeros(length(options)), make, params, options, true)
                    deltaErrors = map(COS256_DELTA_BUCKETS) do (lo, hi)
                        ix = findall(d -> lo <= d < hi, deltas)
                        isempty(ix) ? NaN : sqrt(mean(abs2, residuals[ix]))
                    end
                    status = !all(isfinite, params) ? "nonfinite_params" : iterations[] >= 200 ? "iteration_cap" : "ok"
                    println(io, join((source, case, variant, method, length(options), length(unique(o.τ for o in options)),
                        iterations[], elapsed, calibrationRMSE(residuals, options), deltaErrors...,
                        params..., status), ','))
                catch e
                    e isa InterruptException && rethrow()
                    println(io, join((source, case, variant, method, length(options), length(unique(o.τ for o in options)),
                        0, NaN, Inf, fill(NaN, length(COS256_DELTA_BUCKETS))..., fill(NaN, 5)...,
                        replace(sprint(showerror, e), ',' => ';')), ','))
                end
            end
            index % max(1, length(surfaces) ÷ 20) == 0 && println(stderr, "calibrated $index / $(length(surfaces)) surfaces")
        end
    end
    println("wrote ", output, " for ", length(surfaces), " surfaces × 2 methods")
end

if abspath(PROGRAM_FILE) == @__FILE__
    runCOS256CorpusBenchmark()
end
