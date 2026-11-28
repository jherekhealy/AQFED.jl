# Polish each contour's best DE/PSO endpoint with one common Lewis-128 LM, then
# score it using Lewis-512. This isolates the global endpoint as an LM start.
include(joinpath(@__DIR__, "jy_low_node_liquid_benchmark.jl"))

function runGlobalLMPolish()
    sourcePath = joinpath(@__DIR__, "jy_global_optimizer_contours_large.csv")
    lines = readlines(sourcePath)
    header = split(first(lines), ',')
    ix = Dict(k => i for (i, k) in enumerate(header))
    records = [Dict(k => row[ix[k]] for k in header) for row in (split(line, ',') for line in Iterators.drop(lines, 1))]
    surfaces = readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "corpus_quotes.csv"), "corpus", "date")
    optsByKey = Dict((r[1], r[2], r[3]) => r[4] for r in surfaces)
    selected = filter(r -> r["case"] in ("2025-01-02", "2025-02-13", "2025-04-08") && r["source"] == "corpus", records)
    groups = Dict{Tuple{String,String,String,String,String},Dict{String,String}}()
    for row in selected
        key = (row["source"], row["case"], row["variant"], row["optimizer"], row["contour"] * "_" * row["n"])
        fullkey = (row["source"], row["case"], row["variant"], row["optimizer"], row["contour"] * "_" * row["n"])
        if !haskey(groups, fullkey) || parse(Float64, row["objective_n"]) < parse(Float64, groups[fullkey]["objective_n"])
            groups[fullkey] = row
        end
    end
    path = joinpath(@__DIR__, "jy_global_lm_polish.csv")
    open(path, "w") do io
        println(io, "source,case,variant,optimizer,seed,contour,n,global_objective,global_rmse_512,global_time,polish_iterations,polish_capped,polish_time,polished_rmse_128Lewis,polished_rmse_512,v0,kappa,theta,sigma,rho")
        make = (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:lewis)
        for row in values(groups)
            k = (row["source"], row["case"], row["variant"])
            options = optsByKey[k]
            x = parse.(Float64, [row["v0"], row["kappa"], row["theta"], row["sigma"], row["rho"]])
            guess = HestonParams(x[1], x[2], x[3], x[5], x[4])
            it = Ref(0)
            seconds = @elapsed polished = calibrateLM(make, options, guess, true; jacobian=:forwarddiff, iterations=it)
            residual128 = calibrationResiduals!(zeros(length(options)), make, polished, options, true)
            residual512 = calibrationResiduals!(zeros(length(options)), LIQUID_REFERENCE, polished, options, true)
            objective = parse(Float64, row["objective_n"])
            global512 = parse(Float64, row["rmse_iv_lewis512"])
            println(io, join((row["source"], row["case"], row["variant"], row["optimizer"], row["seed"], row["contour"], row["n"],
                objective, global512, row["seconds"], it[], it[] >= 200, seconds,
                calibrationRMSE(residual128, options), calibrationRMSE(residual512, options), polished...), ','))
        end
    end
    println("wrote ", path, " with ", length(groups), " best-seed starts")
end

if abspath(PROGRAM_FILE) == @__FILE__
    runGlobalLMPolish()
end
