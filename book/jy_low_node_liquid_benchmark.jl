# Low-node JY contour pricing errors on corpus calibrations, restricted to
# realistically liquid quotes (absolute Black delta >= 0.1%).
# Reference: scaled 512-node Lewis contour, all methods share JY-128 fitted params.
# Run with: LD_LIBRARY_PATH=/tmp/libgsfix julia --project=book -t1 book/jy_low_node_liquid_benchmark.jl

include(joinpath(@__DIR__, "jy_contour_corpus_benchmark.jl"))

const LOWNODE_METHODS = Tuple{String,Int,Function}[]
for (contour, n) in (("joshi", 32), ("joshi", 64), ("lewis", 32), ("lewis", 64), ("attari", 32), ("attari", 64))
    push!(LOWNODE_METHODS, (contour, n, (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=n, isScaled=true, contour=Symbol(contour))))
end
const LIQUID_REFERENCE = (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=512, isScaled=true, contour=:lewis)

function runLowNodeLiquidBenchmark()
    surfaces = vcat(
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "corpus_quotes.csv"), "corpus", "date"),
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "quotes_proj.csv"), "quotes_proj", "case"),
    )
    resultPath = joinpath(@__DIR__, "jy_low_node_liquid_results.csv")
    fitted = Dict{Tuple{String,String,String},Vector{Float64}}()
    for line in Iterators.drop(readlines(joinpath(@__DIR__, "jy_contour_corpus_results.csv")), 1)
        row = split(line, ',')
        row[4] == "joshi" || continue
        fitted[(row[1], row[2], row[3])] = parse.(Float64, row[17:21])
    end
    open(resultPath, "w") do io
        println(io, "source,case,variant,contour,n,noptions,nliquid,n_delta_0.1_1pct,n_delta_ge1pct,n_delta_ge5pct,rmse_iv,max_abs_iv,rmse_delta_0.1_1pct,rmse_delta_1_10pct,rmse_delta_10_90pct,rmse_delta_ge1pct,rmse_delta_ge5pct,rmse_delta_1_5pct,rmse_delta_5_10pct,rmse_delta_10_25pct,rmse_delta_25_40pct,rmse_delta_40_50pct,reference_check_256Lewis")
        for (i, (source, case, variant, options)) in enumerate(surfaces)
            x = get(fitted, (source, case, variant), nothing)
            x === nothing && continue
            liquid = filter(o -> marketDelta(o) >= 0.001, options)
            isempty(liquid) && continue
            reference = calibrationResiduals!(zeros(length(liquid)), LIQUID_REFERENCE, x, liquid, true)
            # Confirm that the 512-node reference is converged relative to 256 nodes.
            ref256 = calibrationResiduals!(zeros(length(liquid)),
                (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=256, isScaled=true, contour=:lewis), x, liquid, true)
            refcheck = sqrt(mean(abs2, reference .- ref256))
            buckets = ((0.001, 0.01), (0.01, 0.1), (0.1, 0.9))
            for (contour, n, make) in LOWNODE_METHODS
                residuals = calibrationResiduals!(zeros(length(liquid)), make, x, liquid, true)
                err = residuals .- reference
                bucketErrors = map(buckets) do (lo, hi)
                    ix = findall(o -> lo <= marketDelta(o) < hi, liquid)
                    isempty(ix) ? NaN : sqrt(mean(abs2, err[ix]))
                end
                ge1 = findall(o -> marketDelta(o) >= 0.01, liquid)
                ge5 = findall(o -> marketDelta(o) >= 0.05, liquid)
                ge1rmse = isempty(ge1) ? NaN : sqrt(mean(abs2, err[ge1]))
                ge5rmse = isempty(ge5) ? NaN : sqrt(mean(abs2, err[ge5]))
                n01 = count(o -> 0.001 <= marketDelta(o) < 0.01, liquid)
                fineBuckets = ((0.01, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 0.4), (0.4, 0.5000001))
                fineErrors = map(fineBuckets) do (lo, hi)
                    ix = findall(o -> lo <= marketDelta(o) < hi, liquid)
                    isempty(ix) ? NaN : sqrt(mean(abs2, err[ix]))
                end
                println(io, join((source, case, variant, contour, n, length(options), length(liquid), n01, length(ge1), length(ge5),
                    sqrt(mean(abs2, err)), maximum(abs, err), bucketErrors..., ge1rmse, ge5rmse, fineErrors..., refcheck), ','))
            end
            i % max(1, length(surfaces) ÷ 20) == 0 && println(stderr, "priced $i / $(length(surfaces)) surfaces")
        end
    end
    println("wrote ", resultPath)
end

if abspath(PROGRAM_FILE) == @__FILE__
    runLowNodeLiquidBenchmark()
end
