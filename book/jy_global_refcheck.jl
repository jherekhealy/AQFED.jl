# Check whether the high-node validation is itself converged for the no-cut global fits.
include(joinpath(@__DIR__, "jy_low_node_liquid_benchmark.jl"))

function runGlobalReferenceCheck()
    surfaces = readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "quotes_proj.csv"), "quotes_proj", "case")
    options = only([x[4] for x in surfaces if x[2] == "20250409_nocut" && x[3] == "raw"])
    input = joinpath(@__DIR__, "jy_global_optimizer_contours_large.csv")
    output = joinpath(@__DIR__, "jy_global_refcheck.csv")
    open(output, "w") do io
        println(io, "optimizer,seed,contour,n,objective_n,rmse_lewis256,rmse_lewis512,rmse_256_vs512,v0,kappa,theta,sigma,rho")
        for line in Iterators.drop(readlines(input), 1)
            r = split(line, ',')
            r[2] == "20250409_nocut" || continue
            x = parse.(Float64, r[14:18])
            r256 = calibrationResiduals!(zeros(length(options)),
                (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=256, isScaled=true, contour=:lewis), x, options, true)
            r512 = calibrationResiduals!(zeros(length(options)), LIQUID_REFERENCE, x, options, true)
            rm256 = calibrationRMSE(r256, options)
            rm512 = calibrationRMSE(r512, options)
            diff = sqrt(mean(abs2, r256 .- r512))
            println(io, join((r[4], r[5], r[6], r[7], r[12], rm256, rm512, diff, x...), ','))
        end
    end
    println("wrote ", output)
end

if abspath(PROGRAM_FILE) == @__FILE__
    runGlobalReferenceCheck()
end
