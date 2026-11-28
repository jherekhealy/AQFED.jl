# Compare contour quadrature at the actual Forde-style initial guesses used by
# the corpus LM calibrations. Errors are relative to scaled Lewis-512 prices.
# Run: LD_LIBRARY_PATH=/tmp/libgsfix julia --project=book -t1 book/jy_initial_guess_liquid_benchmark.jl

include(joinpath(@__DIR__, "jy_low_node_liquid_benchmark.jl"))

function runInitialGuessLiquidBenchmark()
    surfaces = vcat(
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "corpus_quotes.csv"), "corpus", "date"),
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "quotes_proj.csv"), "quotes_proj", "case"),
    )
    resultPath = joinpath(@__DIR__, "jy_initial_guess_liquid_results.csv")
    open(resultPath, "w") do io
        println(io, "source,case,variant,contour,n,noptions,nliquid,n_delta_ge1pct,n_delta_ge5pct,rmse_iv,rmse_delta_0.1_1pct,rmse_delta_ge1pct,rmse_delta_ge5pct,rmse_delta_10_25pct,rmse_delta_25_40pct,rmse_delta_40_50pct,reference_check_256Lewis,v0,kappa,theta,sigma,rho")
        for (i, (source, case, variant, options)) in enumerate(surfaces)
            guess = corpusSmartGuess(options)
            x = calAsVector(guess)
            liquid = filter(o -> marketDelta(o) >= 0.001, options)
            isempty(liquid) && continue
            reference = calibrationResiduals!(zeros(length(liquid)), LIQUID_REFERENCE, x, liquid, true)
            ref256 = calibrationResiduals!(zeros(length(liquid)),
                (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=256, isScaled=true, contour=:lewis), x, liquid, true)
            refcheck = sqrt(mean(abs2, reference .- ref256))
            ge1 = findall(o -> marketDelta(o) >= 0.01, liquid)
            ge5 = findall(o -> marketDelta(o) >= 0.05, liquid)
            low = findall(o -> 0.001 <= marketDelta(o) < 0.01, liquid)
            nearAtmBuckets = ((0.1, 0.25), (0.25, 0.4), (0.4, 0.5000001))
            for (contour, n, make) in LOWNODE_METHODS
                r = calibrationResiduals!(zeros(length(liquid)), make, x, liquid, true) .- reference
                rmse(ix) = isempty(ix) ? NaN : sqrt(mean(abs2, r[ix]))
                nearAtmErrors = map(nearAtmBuckets) do (lo, hi)
                    ix = findall(o -> lo <= marketDelta(o) < hi, liquid)
                    rmse(ix)
                end
                println(io, join((source, case, variant, contour, n, length(options), length(liquid), length(ge1), length(ge5),
                    sqrt(mean(abs2, r)), rmse(low), rmse(ge1), rmse(ge5), nearAtmErrors..., refcheck, x...), ','))
            end
            i % max(1, length(surfaces) ÷ 20) == 0 && println(stderr, "priced initial guesses $i / $(length(surfaces))")
        end
    end
    println("wrote ", resultPath)
end

if abspath(PROGRAM_FILE) == @__FILE__
    runInitialGuessLiquidBenchmark()
end
