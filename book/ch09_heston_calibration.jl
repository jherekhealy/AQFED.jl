# Chapter 9: Heston calibration by Levenberg-Marquardt from the xSSVI moment guess (ch09_heston_guess.jl), differential evolution, simulated annealing
# and particle swarm optimization. The timings are only meaningful on a single thread:
#   julia --project=book -t1 book/run.jl --compute 'heston_calibration'

using AQFED, AQFED.Black, CharFuncPricing, Random, LinearAlgebra, ForwardDiff
import AQFED.GlobalOptimization, AQFED.VolatilityModels
import LeastSquaresOptim
import RandomNumbers.MersenneTwisters: MT19937

const CAL_LOW_GLOBAL = [1e-4, 0.0, 1e-4, 1e-4, -0.9999] #v0, κ, θ, σ, ρ
const CAL_HIGH_GLOBAL = [1.0, 16.0, 1.0, 4.0, 0.9999]
const CAL_LOW_LM = [0.001, 0.0, 0.0, 1e-4, -0.99]
const CAL_HIGH_LM = [1.0, 16.0, 1.0, 4.0, 0.99]
const CAL_SEED = 5489

struct CalOption
    τ::Float64
    strike::Float64
    vol::Float64
    weight::Float64
    price::Float64
    forward::Float64
    df::Float64
end
calIsCall(o::CalOption) = o.forward <= o.strike

function loadCalibrationSurface(name)
    lines = [split(l, ",") for l in readlines(datapath(name)) if !isempty(strip(l))]
    spot = parse(Float64, lines[1][4])
    isRelative = strip(lines[1][6]) == "true"
    strikes = parse.(Float64, lines[2][2:end]) .* (isRelative ? spot : 1.0)
    expiries = [parse(Float64, l[1]) for l in lines[3:end]]
    vols = [parse(Float64, l[j+1]) for l in lines[3:end], j in eachindex(strikes)]
    return (spot=spot, strikes=strikes, expiries=expiries, vols=vols)
end

#the out-of-the-money options, without the ones of price below minRelPrice × spot, weighted equally or by the capped inverse vega.
#With liquid=true, only the quotes of simple delta in [10%, 90%] (with the at-the-money volatility) are kept.
function calibrationOptions(data, r, q; useVol=true, minRelPrice=1e-6, liquid=false)
    list = CalOption[]
    zc = 1.2815515655446004 #Φ⁻¹(0.9)
    for (i, τ) in enumerate(data.expiries)
        forward, df = data.spot * exp((r - q) * τ), exp(-r * τ)
        σatm = sqrt(interpolateVariance(data.vols[i, :], data.strikes, forward))
        for (j, strike) in enumerate(data.strikes)
            vol = data.vols[i, j]
            liquid && abs(log(strike / forward)) > zc * σatm * sqrt(τ) && continue
            price = Black.blackScholesFormula(forward <= strike, strike, forward, vol^2 * τ, 1.0, df)
            price >= minRelPrice * data.spot && push!(list, CalOption(τ, strike, vol, 1.0, price, forward, df))
        end
    end
    if !useVol
        weights = map(list) do o
            min(1000 / o.forward, 1 / Black.blackScholesVega(o.strike, o.forward, o.vol^2 * o.τ, 1.0, o.df, o.τ))
        end
        weights ./= norm(weights)
        list = [CalOption(o.τ, o.strike, o.vol, w, o.price, o.forward, o.df) for (o, w) in zip(list, weights)]
    end
    return list
end

#variance at the given strike, interpolated linearly in total variance per unit of strike
function interpolateVariance(vols, strikes, k)
    i = clamp(searchsortedlast(strikes, k), 1, length(strikes) - 1)
    return (vols[i]^2 * (strikes[i+1] - k) + vols[i+1]^2 * (k - strikes[i])) / (strikes[i+1] - strikes[i])
end

function smartGuess(data; x0=0.05)
    t1, t2 = 2, length(data.expiries) - 1
    variance(i, k) = interpolateVariance(data.vols[i, :], data.strikes, k)
    input = VolatilityModels.FordeGuessInput5D(x0, data.expiries[t1], data.expiries[t2], variance(1, data.spot),
        variance(t1, data.spot * exp(x0)), variance(t1, data.spot * exp(-x0)), variance(t2, data.spot * exp(x0)), variance(t2, data.spot * exp(-x0)))
    return VolatilityModels.computeHestonFordeGuess(input, kappa_min=0.01, theta_min=0.0)
end

calAsVector(p) = [p.v0, p.κ, p.θ, p.σ, p.ρ]

#fills the weighted differences. As an extreme parameter set may not be priced, an error results in a zero price or volatility.
function calibrationResiduals!(out, make, x, list, useVol)
    cf = DefaultCharFunc(HestonParams(x[1], x[2], x[3], x[5], x[4]))
    pricer, τ = nothing, -1.0
    for (i, o) in enumerate(list)
        if o.τ != τ
            τ = o.τ
            pricer = try
                make(cf, τ)
            catch e
                e isa InterruptException && rethrow()
                nothing
            end
        end
        price = 0.0
        if pricer !== nothing
            price = try
                CharFuncPricing.priceEuropean(pricer, calIsCall(o), o.strike, o.forward, τ, o.df)
            catch e
                e isa InterruptException && rethrow()
                0.0
            end
        end
        if useVol
            vol = try
                Black.impliedVolatility(calIsCall(o), price, o.forward, o.strike, τ, o.df)
            catch e
                e isa InterruptException && rethrow()
                0.0
            end
            out[i] = o.weight * ((isnan(vol) ? 0.0 : vol) - o.vol)
        else
            out[i] = o.weight * ((isnan(price) || price < 0 ? 0.0 : price) - o.price)
        end
    end
    return out
end

calibrationRMSE(residuals, list) = sqrt(sum(abs2, residuals) / sum(o -> o.weight^2, list))

function rmseObjective(make, list, useVol)
    residuals = zeros(length(list))
    return x -> calibrationRMSE(calibrationResiduals!(residuals, make, x, list, useVol), list)
end

## Levenberg-Marquardt on transformed parameters. `jacobian=:forwarddiff` differentiates prices
## and obtains implied-volatility derivatives from dσ = dP / BlackVega.
## Box transformations x = h(y) of Appendix sec:box_transform, from y in R to x in [low, high]. :box is the identity with the
## step clipped to the bounds by LeastSquaresOptim.
function boxTransform(kind, low, high)
    m, r = (low .+ high) ./ 2, (high .- low) ./ 2
    u(x) = clamp.((clamp.(x, low, high) .- m) ./ r, -1 + 1e-6, 1 - 1e-6) #in (-1, 1), strictly inside for the open maps
    if kind == :cos #the cosine has a null derivative at the bounds
        return (y -> @. m - r * cos(y)), (x -> clamp.(acos.(-u(x)), 1e-4, π - 1e-4))
    elseif kind == :logistic
        return (y -> @. m + r * tanh(y / 2)), (x -> 2atanh.(u(x)))
    elseif kind == :algebraic
        return (y -> @. m + r * y / sqrt(1 + y^2)), (x -> u(x) ./ sqrt.(1 .- u(x) .^ 2))
    elseif kind == :atan
        return (y -> @. m + r * 2 / π * atan(π / 2 * y)), (x -> 2 / π .* tan.(π / 2 .* u(x)))
    elseif kind == :box
        return identity, (x -> clamp.(x, low, high))
    end
    throw(ArgumentError("unknown transform $kind"))
end

function calibrateLM(make, list, guess, useVol; tol=1e-8, step=sqrt(eps()), jacobian=:finite, iterations=Ref(0), maxIterations=200,
    low=CAL_LOW_LM, high=CAL_HIGH_LM, transform=:cos, trace=nothing)
    toX, toY = boxTransform(transform, low, high)
    y0 = toY(calAsVector(guess))
    function f!(out, y)
        calibrationResiduals!(out, make, toX(y), list, useVol)
        trace === nothing || push!(trace, (copy(toX(y)), calibrationRMSE(out, list)))
        return out
    end
    function modelPrices(x)
        cf = DefaultCharFunc(HestonParams(x[1], x[2], x[3], x[5], x[4]))
        out = similar(x, length(list))
        pricer, τ = nothing, -1.0
        for (i, o) in enumerate(list)
            if o.τ != τ
                τ = o.τ
                pricer = try
                    make(cf, τ)
                catch e
                    e isa InterruptException && rethrow()
                    nothing
                end
            end
            out[i] = if pricer === nothing
                zero(eltype(out))
            else
                try
                    CharFuncPricing.priceEuropean(pricer, calIsCall(o), o.strike, o.forward, τ, o.df)
                catch e
                    e isa InterruptException && rethrow()
                    zero(eltype(out))
                end
            end
        end
        return out
    end
    function g!(J, y)
        if jacobian == :forwarddiff
            x = toX(y)
            priceJac = ForwardDiff.jacobian(y -> modelPrices(toX(y)), y)
            prices = modelPrices(x)
            for (i, o) in enumerate(list)
                if useVol
                    try
                        modelVol = Black.impliedVolatility(calIsCall(o), prices[i], o.forward, o.strike, o.τ, o.df)
                        vega = Black.blackScholesVega(o.strike, o.forward, modelVol^2 * o.τ, 1.0, o.df, o.τ)
                        J[i, :] .= o.weight .* (priceJac[i, :] ./ vega)
                    catch e
                        e isa InterruptException && rethrow()
                        J[i, :] .= 0.0
                    end
                else
                    J[i, :] .= o.weight .* priceJac[i, :]
                end
            end
            return J
        elseif jacobian != :finite
            throw(ArgumentError("jacobian must be :finite or :forwarddiff"))
        end
        r0, r1 = zeros(length(list)), zeros(length(list))
        calibrationResiduals!(r0, make, toX(y), list, useVol)
        for j in eachindex(y)
            h = step * max(abs(y[j]), 1e-3)
            yh = copy(y)
            #a forward step past an upper bound is taken backward
            transform == :box && yh[j] + h > high[j] && (h = -h)
            yh[j] += h
            J[:, j] .= (calibrationResiduals!(r1, make, toX(yh), list, useVol) .- r0) ./ h
        end
        return J
    end
    problem = LeastSquaresOptim.LeastSquaresProblem(x=y0, f! =f!, g! =g!, J=zeros(length(list), 5), output_length=length(list))
    bounds = transform == :box ? (lower=collect(float.(low)), upper=collect(float.(high))) : NamedTuple()
    result = LeastSquaresOptim.optimize!(problem, LeastSquaresOptim.LevenbergMarquardt(), x_tol=tol, f_tol=tol, g_tol=tol, iterations=maxIterations; bounds...)
    iterations[] = result.iterations
    return toX(result.minimizer)
end

function calibrateDE(make, list, useVol; np=10, seed=CAL_SEED)
    problem = GlobalOptimization.Problem(5, rmseObjective(make, list, useVol), CAL_LOW_GLOBAL, CAL_HIGH_GLOBAL)
    optim = GlobalOptimization.makeDifferentialEvolutionOptimizer(GlobalOptimization.OptimizerParams(np), problem,
        MT19937(seed), GlobalOptimization.Best1Bin(0.9, 0.5))
    GlobalOptimization.optimize(optim, GlobalOptimization.TerminationCriteria(500, 100, 1e-3, 1e-3))
    return copy(GlobalOptimization.minimizer(optim))
end

#differential evolution on the second order small-time expansion, on volatilities
function calibrateSmallTime(list; tol=1e-6)
    residuals = zeros(length(list))
    function objective(x)
        p = HestonParams(x[1], x[2], x[3], x[5], x[4])
        τ, expansion = -1.0, nothing
        for (i, o) in enumerate(list)
            if o.τ != τ
                τ = o.τ
                expansion = VolatilityModels.LPPHestonExpansion(p, τ, order=2)
            end
            residuals[i] = o.weight * (VolatilityModels.impliedVolatility(expansion, o.strike, o.forward) - o.vol)
        end
        return calibrationRMSE(residuals, list)
    end
    problem = GlobalOptimization.Problem(5, objective, CAL_LOW_GLOBAL, CAL_HIGH_GLOBAL)
    optim = GlobalOptimization.makeDifferentialEvolutionOptimizer(GlobalOptimization.OptimizerParams(15), problem,
        MT19937(CAL_SEED), GlobalOptimization.Best1Bin(0.9, 0.5))
    GlobalOptimization.optimize(optim, GlobalOptimization.TerminationCriteria(1000, 100, tol, tol * 1e-2))
    return copy(GlobalOptimization.minimizer(optim))
end

function calibrateSA(make, list, useVol; seed=CAL_SEED)
    rng = MT19937(seed)
    problem = GlobalOptimization.Problem(5, rmseObjective(make, list, useVol), CAL_LOW_GLOBAL, CAL_HIGH_GLOBAL)
    x0 = CAL_LOW_GLOBAL .+ (CAL_HIGH_GLOBAL .- CAL_LOW_GLOBAL) .* rand(rng, 5)
    optim = GlobalOptimization.SimulatedAnnealing(problem, rng)
    GlobalOptimization.optimize(optim, x0, rt=0.25, eps=1e-4, ns=5, nt=5, neps=4, maxevl=3000, t=1.0)
    return copy(GlobalOptimization.minimizer(optim))
end

#particle swarm with constriction factor and von Neumann topology: the neighbors of a particle are at ±1 and ±√S
#(topology=:global: all the particles). A particle out of bounds is handled according to `boundary`:
#:nearestExcluded put on the boundary with a null speed, and does not update the best positions,
#:nearest put on the boundary with a null speed (Nearest-Z),
#:infinity left outside, not evaluated (Standard PSO 2007),
#:reflect reflected inside with a null speed (Reflect-Z).
function particleSwarm(f, low, high; swarmSize=16, maxIterations=100, c=2.1, tol=1e-4, relTol=1e-6, rng=MT19937(CAL_SEED),
    boundary=:nearestExcluded, topology=:vonNeumann)
    S, D = swarmSize, length(low)
    sqrtS = round(Int, sqrt(S))
    χ = 2 / abs(2 - 2c - sqrt((2c)^2 - 8c))
    vMax = abs.(high .- low) ./ 2
    x = [low .+ (high .- low) .* rand(rng, D) for _ in 1:S]
    v = [-vMax .+ 2 .* vMax .* rand(rng, D) for _ in 1:S]
    p = deepcopy(x)
    fp = [f(xi) for xi in x]
    iBest = argmin(fp)
    g, fg = copy(p[iBest]), fp[iBest]
    neighbors(i) = (mod1(i - 1, S), mod1(i + 1, S), mod1(i - sqrtS, S), mod1(i + sqrtS, S))
    nSame, maxSame = 0, max(10, maxIterations ÷ 20)
    for _ in 0:maxIterations
        previous = fg
        for i in 1:S
            local gl = topology == :global ? g : p[argmin(n -> fp[n], neighbors(i))]
            inBounds = true
            for j in 1:D
                v[i][j] = χ * (v[i][j] + c * rand(rng) * (p[i][j] - x[i][j]) + c * rand(rng) * (gl[j] - x[i][j]))
                x[i][j] += v[i][j]
                if x[i][j] < low[j] || x[i][j] > high[j]
                    inBounds = false
                    if boundary == :reflect
                        x[i][j] = x[i][j] < low[j] ? 2low[j] - x[i][j] : 2high[j] - x[i][j]
                        x[i][j] = clamp(x[i][j], low[j], high[j])
                        v[i][j] = 0.0
                    elseif boundary != :infinity
                        x[i][j] = clamp(x[i][j], low[j], high[j])
                        v[i][j] = 0.0
                    end
                end
            end
            if inBounds || boundary == :nearest || boundary == :reflect
                fx = f(x[i])
                if fx < fp[i]
                    p[i] .= x[i]
                    fp[i] = fx
                    if fx < fg
                        g .= x[i]
                        fg = fx
                    end
                end
            end
        end
        fg < tol && break
        nSame = abs(previous - fg) <= relTol * fg ? nSame + 1 : 0
        nSame >= maxSame && break
    end
    return g
end

calibratePSO(make, list, useVol; kwargs...) = particleSwarm(rmseObjective(make, list, useVol), CAL_LOW_GLOBAL, CAL_HIGH_GLOBAL; kwargs...)

function calibrationRow(table, method, calibrate, make, list, useVol; n=1)
    objective = rmseObjective(make, list, useVol)
    objective([0.07, 1.4, 0.08, 0.57, -0.37]) #compilation, not part of the timing
    x, t = [0.0], Inf
    for _ in 1:n
        s = @elapsed x = calibrate()
        t = min(t, s)
    end
    return (Table=table, Method=method, v0=x[1], kappa=x[2], theta=x[3], sigma=x[4], rho=x[5], RMSE=objective(x), TimeSeconds=t)
end

const CAL_COS200 = (c, τ) -> makeCosCharFuncPricer(c, τ, 200, 8)
const CAL_COS128 = (c, τ) -> makeCosCharFuncPricer(c, τ, 128, 8)
const CAL_COS_ADAPTIVE = (c, τ) -> makeCosCharFuncPricer(c, τ, 8)
const CAL_AL = (c, τ) -> ALCharFuncPricer(c, n=200)
const CAL_FLINN_8 = (c, τ) -> FlinnCharFuncPricer(c, τ, tTol=1e-8, qTol=1e-8)
#Gauss-Laguerre rule on the Lewis contour with the control variate (Equation eqn:lewis_cv)
const CAL_GL64 = (c, τ) -> JoshiYangCharFuncPricer(c, τ; n=64, isScaled=true, contour=:lewis)
const CAL_GL128 = (c, τ) -> JoshiYangCharFuncPricer(c, τ; n=128, isScaled=true, contour=:lewis)

function localCalibrationRows(table, data, r, q, useVol, methods)
    list = calibrationOptions(data, r, q, useVol=useVol)
    tGuess = minimum(@elapsed(ssviGuess(data, r, q)) for _ in 1:100)
    guess = ssviGuess(data, r, q)
    x = calAsVector(guess)
    rows = NamedTuple[(Table=table, Method="xSSVI guess", v0=x[1], kappa=x[2], theta=x[3], sigma=x[4], rho=x[5],
        RMSE=rmseObjective(CAL_AL, list, useVol)(x), TimeSeconds=tGuess)]
    for (method, make) in methods
        push!(rows, calibrationRow(table, method, () -> calibrateLM(make, list, guess, useVol), make, list, useVol, n=5))
    end
    return rows
end

## Tables tbl:spx500_2010_heston_vol_de, tbl:spx500_2010_heston_vol_sa, tbl:spx500_2010_heston_vol_pso, tbl:kahale_heston_vol,
## tbl:kahale_heston_price, tbl:spx500_2010_heston_vol and tbl:spx500_2010_heston_price
@compute "heston_calibration" begin
    data1995, data2010 = loadCalibrationSurface("spx500_1995.csv"), loadCalibrationSurface("spx500_2010.csv")
    r1995, q1995, r2010, q2010 = 0.06, 0.0262, 0.02, 0.01
    rows = NamedTuple[]
    save() = writetable("heston_calibration.csv", DataFrame(rows))
    append!(rows, localCalibrationRows("kahale_vol", data1995, r1995, q1995, true, ["Cos M=200" => CAL_COS200, "Andersen-Lake" => CAL_AL, "Flinn" => CAL_FLINN_8, "Gauss-Laguerre n=64" => CAL_GL64, "Gauss-Laguerre n=128" => CAL_GL128]))
    append!(rows, localCalibrationRows("kahale_price", data1995, r1995, q1995, false, ["Cos M=200" => CAL_COS200, "Andersen-Lake" => CAL_AL, "Flinn" => CAL_FLINN_8, "Gauss-Laguerre n=64" => CAL_GL64, "Gauss-Laguerre n=128" => CAL_GL128]))
    append!(rows, localCalibrationRows("spx2010_vol", data2010, r2010, q2010, true, ["Andersen-Lake" => CAL_AL, "Flinn" => CAL_FLINN_8, "Gauss-Laguerre n=64" => CAL_GL64, "Gauss-Laguerre n=128" => CAL_GL128]))
    append!(rows, localCalibrationRows("spx2010_price", data2010, r2010, q2010, false, ["Andersen-Lake" => CAL_AL, "Flinn" => CAL_FLINN_8, "Gauss-Laguerre n=64" => CAL_GL64, "Gauss-Laguerre n=128" => CAL_GL128]))
    save()
    list = calibrationOptions(data2010, r2010, q2010)
    guess2010 = ssviGuess(data2010, r2010, q2010)
    push!(rows, calibrationRow("de", "LM", () -> calibrateLM(CAL_FLINN_8, list, guess2010, true), CAL_FLINN_8, list, true, n=5))
    for (method, make) in ("Cos M=128" => CAL_COS128, "Cos-Adaptive" => CAL_COS_ADAPTIVE, "Andersen-Lake" => CAL_AL, "Flinn" => CAL_FLINN_8, "Gauss-Laguerre n=128" => CAL_GL128)
        push!(rows, calibrationRow("de", method, () -> calibrateDE(make, list, true), make, list, true))
        save()
    end
    for (method, make) in ("Cos M=200" => CAL_COS200, "Andersen-Lake" => CAL_AL, "Flinn" => CAL_FLINN_8, "Gauss-Laguerre n=128" => CAL_GL128)
        push!(rows, calibrationRow("sa", method, () -> calibrateSA(make, list, true), make, list, true))
        save()
    end
    for (table, settings) in (("pso_50", (swarmSize=50, maxIterations=100, c=2.2)), ("pso_16", (swarmSize=16, maxIterations=200, c=2.1)))
        for (method, make) in ("Andersen-Lake" => CAL_AL, "Flinn" => CAL_FLINN_8, "Gauss-Laguerre n=128" => CAL_GL128)
            push!(rows, calibrationRow(table, method, () -> calibratePSO(make, list, true; settings...), make, list, true))
            save()
        end
    end
end

## Table tbl:heston_parameters: all the methods, on Flinn with a tolerance of 1e-8. The RMSE is measured with Andersen-Lake.
## The time of a method followed by LM includes both.
@compute "heston_calibration_methods" begin
    data = loadCalibrationSurface("spx500_2010.csv")
    list = calibrationOptions(data, 0.02, 0.01)
    rmse = rmseObjective(CAL_AL, list, true)
    rmse([0.07, 1.4, 0.08, 0.57, -0.37]) #compilation, not part of the timing
    rmseObjective(CAL_FLINN_8, list, true)([0.07, 1.4, 0.08, 0.57, -0.37])
    asParams(x) = HestonParams(x[1], x[2], x[3], x[5], x[4])
    rows = NamedTuple[]
    add(method, x, t, iterations=0) = push!(rows, (Method=method, RMSE=rmse(x), v0=x[1], kappa=x[2], theta=x[3], sigma=x[4], rho=x[5], TimeMs=1e3t, LMIterations=iterations))
    timed(f) = (s = @elapsed x = f(); (x, s))
    best(f) = first(sort([timed(f) for _ in 1:5], by=last))
    tt, ks, vs = surfaceSlices(data, 0.02, 0.01)
    hestonGuesses(tt, ks, vs, list; forde=() -> calAsVector(smartGuess(data))) #compilation, not part of the timing
    n = Ref(0)
    for (name, g, tg) in hestonGuesses(tt, ks, vs, list; forde=() -> calAsVector(smartGuess(data)))
        add(name, g, tg)
        x, t = best(() -> calibrateLM(CAL_FLINN_8, list, asParams(g), true, iterations=n))
        add(name * "-LM", x, tg + t, n[])
    end
    de, tDE = timed(() -> calibrateDE(CAL_FLINN_8, list, true))
    add("DE", de, tDE)
    x, t = timed(() -> calibrateSA(CAL_FLINN_8, list, true))
    add("SA", x, t)
    x, t = timed(() -> calibratePSO(CAL_FLINN_8, list, true))
    add("PSO", x, t)
    x, t = best(() -> calibrateLM(CAL_FLINN_8, list, asParams(de), true, iterations=n))
    add("DE-LM", x, tDE + t, n[])
    writetable("heston_calibration_methods.csv", DataFrame(rows))
end

## Table tbl:heston_jacobian: Levenberg-Marquardt from the xSSVI guess (moments with the κ scan) with the forward finite difference Jacobian (step √ε on the
## transformed parameters) or forward automatic differentiation of the prices. The distance is the largest relative difference to the
## parameters of a reference calibration (FCC with a tolerance of 1e-14, automatic differentiation, LM tolerance 1e-14).
@compute "heston_jacobian" begin
    methods = ["Cos M=200" => CAL_COS200, "Andersen-Lake" => CAL_AL, "Flinn" => CAL_FLINN_8,
        "Flinn-Transformed" => ((c, τ) -> AdaptiveFlinnCharFuncPricer(c, τ; qTol=1e-8)),
        "FCC" => ((c, τ) -> FCCCharFuncPricer(c, τ; qTol=1e-8)),
        "Lewis n=128" => ((c, τ) -> JoshiYangCharFuncPricer(c, τ; n=128, isScaled=true, contour=:lewis))]
    reference = (c, τ) -> FCCCharFuncPricer(c, τ; qTol=1e-14)
    rows = NamedTuple[]
    for (table, file, r, q) in (("spx1995", "spx500_1995.csv", 0.06, 0.0262), ("spx2010", "spx500_2010.csv", 0.02, 0.01)), useVol in (true, false)
        data = loadCalibrationSurface(file)
        list = calibrationOptions(data, r, q; useVol=useVol)
        guess = ssviGuess(data, r, q)
        xRef = calibrateLM(reference, list, guess, useVol; jacobian=:forwarddiff, tol=1e-14)
        for (method, make) in methods, jacobian in (:finite, :forwarddiff)
            calibrateLM(make, list, guess, useVol; jacobian=jacobian) #compilation, not part of the timing
            n = Ref(0)
            x, t = [0.0], Inf
            for _ in 1:5
                s = @elapsed x = calibrateLM(make, list, guess, useVol; jacobian=jacobian, iterations=n)
                t = min(t, s)
            end
            rmse = calibrationRMSE(calibrationResiduals!(zeros(length(list)), reference, x, list, useVol), list)
            push!(rows, (Table=table * (useVol ? "_vol" : "_price"), Method=method, Jacobian=String(jacobian), v0=x[1], kappa=x[2], theta=x[3],
                sigma=x[4], rho=x[5], RMSE=rmse, Distance=maximum(abs.(x .- xRef) ./ abs.(xRef)), LMIterations=n[], TimeMs=1e3t))
        end
        push!(rows, (Table=table * (useVol ? "_vol" : "_price"), Method="Reference", Jacobian="forwarddiff", v0=xRef[1], kappa=xRef[2], theta=xRef[3],
            sigma=xRef[4], rho=xRef[5], RMSE=calibrationRMSE(calibrationResiduals!(zeros(length(list)), reference, xRef, list, useVol), list),
            Distance=0.0, LMIterations=0, TimeMs=NaN))
    end
    writetable("heston_jacobian.csv", DataFrame(rows))
end

## Box transformations (text after tbl:heston_jacobian, fig:heston_box_transforms): Levenberg-Marquardt under the inverse vega
## weighted price measure from the legacy guess of the previous edition, the guess of tbl:heston_price_calib_unconstrained and
## 100 random guesses, log-uniform in v0, κ, θ, σ and uniform in ρ, with each box transformation of Appendix sec:box_transform.
const BOX_TRANSFORMS = (:cos, :logistic, :algebraic, :atan, :box)
const BOX_LEGACY_GUESS = [0.98, 0.088, 0.34, 0.88, -0.82]

function boxStarts(; n=100, seed=11)
    rng = MersenneTwister(seed)
    lo, hi = [0.001, 0.05, 0.001, 0.05, -0.95], [1.0, 10.0, 1.0, 2.0, 0.95]
    s = Any[("legacy", BOX_LEGACY_GUESS), ("unconstrained", [0.5655, 3.8982, 0.7010, 0.9823, 0.8414])]
    for i in 1:n
        u = rand(rng, 5)
        push!(s, ("random$i", [exp.(log.(lo[1:4]) .+ u[1:4] .* (log.(hi[1:4]) .- log.(lo[1:4]))); lo[5] + u[5] * (hi[5] - lo[5])]))
    end
    return s
end

boxParams(x) = (v0=x[1], κ=x[2], θ=x[3], σ=x[4], ρ=x[5])

@compute "heston_box_transforms" begin
    rows, traces = NamedTuple[], NamedTuple[]
    for (table, file, r, q) in (("spx1995", "spx500_1995.csv", 0.06, 0.0262), ("spx2010", "spx500_2010.csv", 0.02, 0.01))
        list = calibrationOptions(loadCalibrationSurface(file), r, q; useVol=false)
        starts = boxStarts()
        calibrateLM(CAL_GL128, list, boxParams(BOX_LEGACY_GUESS), false) #compilation
        res = Vector{Any}(undef, length(starts) * length(BOX_TRANSFORMS))
        Threads.@threads for idx in eachindex(res)
            i, k = divrem(idx - 1, length(BOX_TRANSFORMS)) .+ (1, 1)
            n, tr = Ref(0), Any[]
            t = @elapsed x = try
                calibrateLM(CAL_GL128, list, boxParams(starts[i][2]), false; transform=BOX_TRANSFORMS[k], iterations=n, maxIterations=500, trace=tr)
            catch e
                e isa InterruptException && rethrow()
                fill(NaN, 5)
            end
            rmse = calibrationRMSE(calibrationResiduals!(zeros(length(list)), CAL_GL128, x, list, false), list)
            res[idx] = ((Table=table, Start=starts[i][1], Transform=String(BOX_TRANSFORMS[k]), v0=x[1], kappa=x[2], theta=x[3], sigma=x[4], rho=x[5],
                RMSE=rmse, Iterations=n[], TimeMs=1e3t), starts[i][1] == "legacy" ? tr : nothing)
        end
        for (row, tr) in res
            push!(rows, row)
            tr === nothing && continue
            for (j, (x, rmse)) in enumerate(tr)
                push!(traces, (Table=table, Transform=row.Transform, Evaluation=j, v0=x[1], kappa=x[2], theta=x[3], sigma=x[4], rho=x[5], RMSE=rmse))
            end
        end
    end
    writetable("heston_box_transforms.csv", DataFrame(rows))
    writetable("heston_box_transforms_trace.csv", DataFrame(traces))
end

const BOX_LABELS = Dict("cos" => "Cosine", "logistic" => "Logistic", "algebraic" => "Algebraic", "atan" => "Arctangent", "box" => "Clipped steps")


## fig:kahale_closed_8: Levenberg-Marquardt from the legacy guess, under the inverse vega weighted price measure on the SPX500
## options of 1995, priced by the Cos method (M=200, L=8), with each box transformation.
## The iterate at each Levenberg-Marquardt iteration. The error is recomputed with the Gauss-Laguerre rule.
@compute "heston_legacy_guess_paths" begin
    list = calibrationOptions(loadCalibrationSurface("spx500_1995.csv"), 0.06, 0.0262; useVol=false)
    rows = NamedTuple[]
    for transform in BOX_TRANSFORMS
        tr, n = Any[], Ref(0)
        calibrateLM(CAL_COS200, list, boxParams(BOX_LEGACY_GUESS), false; transform=transform, iterations=n, maxIterations=1000, trace=tr)
        #the trace holds the guess and one trial point per iteration: the iterate is the last trial point which decreased the error
        bestRMSE, xb = Inf, tr[1][1]
        for (j, (x, rmse)) in enumerate(tr)
            rmse < bestRMSE && ((bestRMSE, xb) = (rmse, x))
            push!(rows, (Transform=BOX_LABELS[String(transform)], Iteration=j - 1, v0=xb[1], kappa=xb[2], theta=xb[3], sigma=xb[4], rho=xb[5],
                RMSE=calibrationRMSE(calibrationResiduals!(zeros(length(list)), CAL_GL128, xb, list, false), list), Iterations=n[]))
        end
    end
    writetable("heston_legacy_guess_paths.csv", DataFrame(rows))
end

## Section "Volatility vs. price error measure": Levenberg-Marquardt from the xSSVI guess under the volatility measure on all the quotes,
## on the liquid quotes (simple delta in [10%, 90%]) and under the capped inverse vega weighted price measure on all the quotes,
## with each pricer and the finite difference or automatic differentiation Jacobian. The reference is FCC with a tolerance of 1e-14.
## The fits are measured by the root mean square volatility error on the liquid and on all the quotes.
@compute "heston_error_measures" begin
    methods = ["Cos M=200" => CAL_COS200, "Andersen-Lake" => CAL_AL, "Flinn 1e-8" => CAL_FLINN_8,
        "Flinn 1e-6" => ((c, τ) -> FlinnCharFuncPricer(c, τ, tTol=1e-6, qTol=1e-6)), "Gauss-Laguerre n=64" => CAL_GL64, "Gauss-Laguerre n=128" => CAL_GL128]
    reference = (c, τ) -> FCCCharFuncPricer(c, τ; qTol=1e-14)
    rows = NamedTuple[]
    for (table, file, r, q) in (("spx1995", "spx500_1995.csv", 0.06, 0.0262), ("spx2010", "spx500_2010.csv", 0.02, 0.01))
        data = loadCalibrationSurface(file)
        allVol, liquidVol = calibrationOptions(data, r, q), calibrationOptions(data, r, q; liquid=true)
        volRMSE(x, list) = calibrationRMSE(calibrationResiduals!(zeros(length(list)), reference, x, list, true), list)
        guess = ssviGuess(data, r, q)
        for (measure, list, useVol) in (("vol", allVol, true), ("vol liquid", liquidVol, true), ("price", calibrationOptions(data, r, q; useVol=false), false))
            xRef = calibrateLM(reference, list, guess, useVol; jacobian=:forwarddiff, tol=1e-14)
            push!(rows, (Table=table, Measure=measure, Method="Reference", Jacobian="forwarddiff", Quotes=length(list), v0=xRef[1], kappa=xRef[2],
                theta=xRef[3], sigma=xRef[4], rho=xRef[5], LiquidRMSE=volRMSE(xRef, liquidVol), AllRMSE=volRMSE(xRef, allVol), Distance=0.0, LMIterations=0, TimeMs=NaN))
            for (method, make) in methods, jacobian in (:finite, :forwarddiff)
                calibrateLM(make, list, guess, useVol; jacobian=jacobian) #compilation, not part of the timing
                n, x, t = Ref(0), [0.0], Inf
                for _ in 1:3
                    s = @elapsed x = calibrateLM(make, list, guess, useVol; jacobian=jacobian, iterations=n)
                    t = min(t, s)
                end
                push!(rows, (Table=table, Measure=measure, Method=method, Jacobian=String(jacobian), Quotes=length(list), v0=x[1], kappa=x[2], theta=x[3],
                    sigma=x[4], rho=x[5], LiquidRMSE=volRMSE(x, liquidVol), AllRMSE=volRMSE(x, allVol),
                    Distance=maximum(abs.(x .- xRef) ./ abs.(xRef)), LMIterations=n[], TimeMs=1e3t))
            end
        end
    end
    writetable("heston_error_measures.csv", DataFrame(rows))
end
