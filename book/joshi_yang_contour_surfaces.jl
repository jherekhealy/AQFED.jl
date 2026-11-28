# Compare contour calibration on all quote-level surfaces bundled with AQFED.
# Run from the repository root with: julia --project=book -t1 book/joshi_yang_contour_surfaces.jl

using AQFED, AQFED.Black, CharFuncPricing, LinearAlgebra, Statistics, ForwardDiff
include(joinpath(@__DIR__, "BookTools.jl"))
using .BookTools: @compute
include(joinpath(@__DIR__, "ch09_heston_calibration.jl"))

function loadContourSurface(path)
    lines = readlines(path)
    header = split(first(lines), ',')
    index = Dict(name => i for (i, name) in enumerate(header))
    getvalue(row, name, default=nothing) = haskey(index, name) ? parse(Float64, row[index[name]]) : default
    options = CalOption[]
    for line in Iterators.drop(lines, 1)
        isempty(strip(line)) && continue
        row = split(line, ',')
        τ = getvalue(row, "Expiry")
        strike = getvalue(row, "Strike")
        vol = getvalue(row, "Vol")
        weight = getvalue(row, "Weight", 1.0)
        if haskey(index, "Spot")
            spot = getvalue(row, "Spot")
            rate = getvalue(row, "Rate")
            dividend = getvalue(row, "Dividend")
            forward, df = spot * exp((rate - dividend) * τ), exp(-rate * τ)
        else
            forward, df = getvalue(row, "Forward"), 1.0
        end
        price = Black.blackScholesFormula(forward <= strike, strike, forward, vol^2 * τ, 1.0, df)
        push!(options, CalOption(τ, strike, vol, weight, price, forward, df))
    end
    return options
end

function contourGuess(options)
    expiries = sort(unique(o.τ for o in options))
    atmVol(t) = begin
        rows = filter(o -> o.τ == t, options)
        rows[argmin([abs(log(o.strike / o.forward)) for o in rows])].vol
    end
    v0 = clamp(atmVol(first(expiries))^2, CAL_LOW_LM[1], CAL_HIGH_LM[1])
    theta = clamp(atmVol(last(expiries))^2, CAL_LOW_LM[3], CAL_HIGH_LM[3])
    return HestonParams(v0, 1.5, theta, -0.5, 0.7)
end

const CONTOUR_SURFACES = [
    "kahale" => joinpath(@__DIR__, "..", "test", "data", "smiles", "kahale.csv"),
    "spx_20241008" => joinpath(@__DIR__, "..", "test", "data", "smiles", "spx500_20241008_surface.csv"),
    "spx_1995_weekly" => joinpath(@__DIR__, "..", "test", "data", "smiles", "spxw170324_170316.csv"),
    "spx_2018_1m" => joinpath(@__DIR__, "..", "test", "data", "smiles", "spx500_20180205_1m.csv"),
    "aapl_4d" => joinpath(@__DIR__, "..", "test", "data", "smiles", "aapl_20131028_4d.csv"),
    "tsla_1m" => joinpath(@__DIR__, "..", "test", "data", "smiles", "tsla_20180615_1m.csv"),
    "audnzd_1w" => joinpath(@__DIR__, "..", "test", "data", "smiles", "audnzd_20140702_1w.csv"),
    "jaeckel_i" => joinpath(@__DIR__, "..", "test", "data", "smiles", "jaeckel_case_i.csv"),
    "jaeckel_ii" => joinpath(@__DIR__, "..", "test", "data", "smiles", "jaeckel_case_ii.csv"),
]

const CONTOUR_MAKERS = [
    "joshi" => ((cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:joshi)),
    "lewis" => ((cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:lewis)),
    "attari" => ((cf, t) -> JoshiYangCharFuncPricer(cf, t; n=128, isScaled=true, contour=:attari)),
]

println("surface,noptions,nexpiries,jacobian,contour,seconds,lm_iterations,vol_rmse,v0,kappa,theta,sigma,rho")
for (name, path) in CONTOUR_SURFACES
    options = loadContourSurface(path)
    guess = contourGuess(options)
    for (contour, make) in CONTOUR_MAKERS, jacobian in (:finite, :forwarddiff)
        calibrateLM(make, options, guess, true; jacobian=jacobian) # warm compilation
        times = Float64[]
        best, bestError = nothing, Inf
        for _ in 1:3
            iterations = Ref(0)
            elapsed = @elapsed params = calibrateLM(make, options, guess, true; jacobian=jacobian, iterations=iterations)
            residuals = calibrationResiduals!(zeros(length(options)), make, params, options, true)
            error = calibrationRMSE(residuals, options)
            push!(times, elapsed)
            if error < bestError
                best = (params=params, iterations=iterations[], error=error)
                bestError = error
            end
        end
        fields = (name, length(options), length(unique(o.τ for o in options)), jacobian, contour, median(times), best.iterations, best.error, best.params...)
        println(join(fields, ','))
    end
end
