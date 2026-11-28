# Compare ForwardDiff price Jacobians with forward finite differences on the
# historical SPX calibration surfaces. Run from the AQFED checkout:
#   julia --project=book -t1 book/joshi_yang_autodiff_calibration.jl

using Statistics
include(joinpath(@__DIR__, "BookTools.jl"))
using .BookTools: datapath, @compute
include(joinpath(@__DIR__, "ch09_heston_calibration.jl"))

const JAC_CALIBRATION_METHODS = [
    "JY-Joshi-128-scaled" => ((c, t) -> JoshiYangCharFuncPricer(c, t; n=128, isScaled=true, contour=:joshi)),
    "JY-Lewis-128-scaled" => ((c, t) -> JoshiYangCharFuncPricer(c, t; n=128, isScaled=true, contour=:lewis)),
    "JY-Attari-128-scaled" => ((c, t) -> JoshiYangCharFuncPricer(c, t; n=128, isScaled=true, contour=:attari)),
    "FCC-1e-8" => ((c, t) -> FCCCharFuncPricer(c, t; qTol=1e-8)),
]

println("surface,pricer,jacobian,noptions,median_seconds,lm_iterations,vol_rmse,v0,kappa,theta,sigma,rho")
for file in ("spx500_1995.csv", "spx500_2010.csv")
    data = loadCalibrationSurface(file)
    r, q = file == "spx500_1995.csv" ? (0.06, 0.0262) : (0.02, 0.01)
    list = calibrationOptions(data, r, q; useVol=true)
    guess = smartGuess(data)
    for (name, make) in JAC_CALIBRATION_METHODS, jacobian in (:finite, :forwarddiff)
        calibrateLM(make, list, guess, true; jacobian=jacobian) # warm compilation
        times = Float64[]
        best = nothing
        bestError = Inf
        for _ in 1:3
            iterations = Ref(0)
            elapsed = @elapsed params = calibrateLM(make, list, guess, true; jacobian=jacobian, iterations=iterations)
            residuals = calibrationResiduals!(zeros(length(list)), make, params, list, true)
            error = calibrationRMSE(residuals, list)
            push!(times, elapsed)
            if error < bestError
                best = (params=params, iterations=iterations[], error=error)
                bestError = error
            end
        end
        println(join((file, name, jacobian, length(list), median(times), best.iterations, best.error, best.params...), ","))
    end
end
