# Beyond Heston: Lewis-Laguerre, Cos, FCC, Filon and Flinn on Bates, Heston-Kou, CGMY and rough Heston (Padé), with Heston as baseline.
#   A. pricing: per model 120 random parameter sets (20 per maturity, 1 week to 10 years), 33 strikes within ±4 standard deviations,
#      quotes of absolute Black delta >= 0.1%, implied-vol error against FCC (qTol=1e-13), cross-checked by the transformed Flinn (1e-12).
#   B. synthetic calibrations: per model 24 surfaces (5 expiries × 9 strikes, priced with the reference, plus 25bp noise),
#      Levenberg-Marquardt from a perturbed guess with the ForwardDiff and the finite difference Jacobians, scored with the reference.
#   C. Heston on the SPX quote corpus: the calibrations of lewis_vs_cos_benchmark.jl (part B) with the Filon and Flinn quadratures.
# Run from the AQFED checkout, one model per process: julia --project=book -t1 book/altmodels_benchmark.jl A|B model... ; ... C
# Summary: python3 book/altmodels_summary.py

using CharFuncPricing, ForwardDiff, Random, Statistics, Printf, Logging
import AQFED.Black, LeastSquaresOptim, SpecialFunctions

Logging.disable_logging(Logging.Warn) #FCC warns when it truncates a characteristic function that is not finite far out

## models: builder from the parameter vector (any number type), calibration bounds, sampler of benchmark parameters
heston(x) = HestonParams(promote(x[1], x[2], x[3], x[5], x[4])...) #v0, κ, θ, σ, ρ
const HESTON_LOW, HESTON_HIGH = [1e-3, 0.0, 1e-3, 1e-2, -0.99], [1.0, 16.0, 1.0, 4.0, 0.99]
sampleHeston(rng) = [0.01 + 0.24rand(rng), 0.2 + 4.8rand(rng), 0.01 + 0.24rand(rng), 0.1 + 1.4rand(rng), -0.95 + 0.95rand(rng)]

function sampleCGMY(rng)
    G, M, Y = 1 + 14rand(rng), 2 + 23rand(rng), 0.1 + 1.5rand(rng)
    v = 0.01 + 0.11rand(rng) #variance per unit of time, of which the diffusion is at most a quarter
    σ = sqrt(v * rand(rng) / 4)
    C = (v - σ^2) / (SpecialFunctions.gamma(2 - Y) * (M^(Y - 2) + G^(Y - 2)))
    return [C, G, M, Y, σ]
end

const ALT_MODELS = Dict(
    "heston" => (x -> DefaultCharFunc(heston(x)), HESTON_LOW, HESTON_HIGH, sampleHeston),
    #v0, κ, θ, σ, ρ, λ, mean jump E[e^J] - 1, log-jump volatility δ (mean log-jump log(1 + x[7]) - δ²/2)
    "bates" => (x -> DefaultCharFunc(BatesParams(heston(x), promote(x[6], log1p(x[7]) - x[8]^2 / 2, x[8])...)),
        vcat(HESTON_LOW, [0.0, -0.5, 1e-3]), vcat(HESTON_HIGH, [5.0, 0.3, 0.5]),
        rng -> vcat(sampleHeston(rng), [2rand(rng), -0.25 + 0.3rand(rng), 0.02 + 0.28rand(rng)])),
    #v0, κ, θ, σ, ρ, λ, probability of an up jump, η₁ (up), η₂ (down)
    "hestonkou" => (x -> DefaultCharFunc(HestonKouParams(heston(x), promote(x[6], x[7], x[8], x[9])...)),
        vcat(HESTON_LOW, [0.0, 0.01, 1.5, 1.0]), vcat(HESTON_HIGH, [5.0, 0.99, 60.0, 60.0]),
        rng -> vcat(sampleHeston(rng), [3rand(rng), 0.1 + 0.5rand(rng), 3 + 27rand(rng), 2 + 23rand(rng)])),
    #Heston with a term structure of the long-run variance: v0, κ, θ₁, σ, ρ, θ₂, θ₃, θ₄ on [0, 0.25), [0.25, 1), [1, 3), [3, ∞)
    "hestontd" => (x -> DefaultCharFunc(HestonTSParams(x[1], fill(x[2], 4), [x[3], x[6], x[7], x[8]], fill(x[5], 4), fill(x[4], 4), [0.0, 0.25, 1.0, 3.0])),
        vcat(HESTON_LOW, fill(1e-3, 3)), vcat(HESTON_HIGH, fill(1.0, 3)),
        rng -> vcat(sampleHeston(rng), [0.01 + 0.24rand(rng) for _ in 1:3])),
    #C, G, M, Y, σ
    "cgmy" => (x -> DefaultCharFunc(CGMYParams(promote(x...)...)), [1e-4, 0.1, 1.1, 0.01, 0.0], [50.0, 50.0, 50.0, 1.95, 1.0], sampleCGMY),
    #H, ρ, ν, flat forward variance ξ
    "rough" => (x -> PadeCharFunc(RoughHestonParams(promote(x[1], x[2], x[3])..., let ξ = x[4]; t -> ξ end)),
        [0.01, -0.99, 0.01, 1e-3], [0.49, 0.99, 2.0, 1.0],
        rng -> [0.02 + 0.18rand(rng), -0.95 + 0.65rand(rng), 0.1 + 0.5rand(rng), 0.01 + 0.09rand(rng)]))
const ALT_MODEL_ORDER = ["heston", "hestontd", "bates", "hestonkou", "cgmy", "rough"]

## pricers
primal(x) = ForwardDiff.value(x)
#Black variance (total) of the same half moment E[F^(1/2)]: one evaluation of the characteristic function, any model
halfMomentVariance(cf, τ) = τ * CharFuncPricing.jyControlVariance(cf, τ, CharFuncPricing.LewisContour())
#Cos without cumulants: interval of L standard deviations of the half-moment Black variance around -w/2. L must be large
#(24 to 32) for jumps at short maturities, whose tails extend far beyond the diffusive standard deviation.
function cosSD(M, L)
    return (cf, τ) -> begin
        w = primal(halfMomentVariance(cf, τ))
        makeCosCharFuncPricer(cf, τ, M, -w / 2 - L * sqrt(w), -w / 2 + L * sqrt(w))
    end
end
lewis(n) = (cf, τ) -> JoshiYangCharFuncPricer(cf, τ; n=n, contour=:lewis)
cosML(M, L) = (cf, τ) -> makeCosCharFuncPricer(cf, τ, M, L)
fcc(tol) = (cf, τ) -> FCCCharFuncPricer(cf, τ; qTol=tol)
filon(tol) = (cf, τ) -> FilonCharFuncPricer(cf, τ; tTol=tol, qTol=tol, boole=false) #the 3-point rule of the earlier runs
filonT(tol) = (cf, τ) -> AdaptiveFilonCharFuncPricer(cf, τ; qTol=tol)
flinn(tol) = (cf, τ) -> FlinnCharFuncPricer(cf, τ; tTol=tol, qTol=tol)
flinnT(tol) = (cf, τ) -> AdaptiveFlinnCharFuncPricer(cf, τ; qTol=tol)
#transformed quadratures with u = s(1+z)/(1-z), s = 1/√w for the total half-moment Black variance w: the middle of the map
#follows the width of the Lewis integrand. Lewis-Laguerre stretches by 1/(4√w) capped at 1 instead; on the adaptive quadratures that rule is no better.
atmScale(cf, τ) = 1 / sqrt(max(primal(halfMomentVariance(cf, τ)), 1e-8))
filonTS(tol) = (cf, τ) -> AdaptiveFilonCharFuncPricer(cf, τ; qTol=tol, myTrans=CharFuncPricing.ScaledALTransformation(atmScale(cf, τ)))
flinnTS(tol) = (cf, τ) -> AdaptiveFlinnCharFuncPricer(cf, τ; qTol=tol, scale=atmScale(cf, τ))

const ALT_METHODS = ["Lewis n=64" => lewis(64), "Lewis n=128" => lewis(128),
    "Cos L=8 M=200" => cosML(200, 8), "Cos L=12 M=256" => cosML(256, 12), "Cos adaptive L=12" => ((cf, τ) -> makeCosCharFuncPricer(cf, τ, 12)),
    "Cos sd L=24 M=512" => cosSD(512, 24), "Cos sd L=32 M=1024" => cosSD(1024, 32),
    "FCC 1e-8" => fcc(1e-8), "Filon 1e-8" => filon(1e-8), "Filon-T 1e-8" => filonT(1e-8), "Filon-TS 1e-8" => filonTS(1e-8),
    "Flinn 1e-8" => flinn(1e-8), "Flinn-T 1e-8" => flinnT(1e-8), "Flinn-TS 1e-8" => flinnTS(1e-8)]
const ALT_REFERENCE = fcc(1e-13)
const ALT_CHECK = flinnT(1e-12) #an independent quadrature

struct AltOption
    τ::Float64
    strike::Float64
    vol::Float64 #market volatility, for the calibration
end
isCallOption(o) = o.strike >= 1.0 #forward 1, discount factor 1

#prices of the options with the pricers of `make`, one pricer per expiry; an error gives NaN prices
function altPrices(make, cf, options)
    out = Vector{Any}(undef, length(options))
    pricer, τ = nothing, -1.0
    for (i, o) in enumerate(options)
        if o.τ != τ
            τ = o.τ
            pricer = try
                make(cf, τ)
            catch e
                e isa InterruptException && rethrow()
                nothing
            end
        end
        out[i] = pricer === nothing ? NaN : try
            CharFuncPricing.priceEuropean(pricer, isCallOption(o), o.strike, 1.0, τ, 1.0)
        catch e
            e isa InterruptException && rethrow()
            NaN
        end
    end
    return [x for x in out]
end

function altVol(o, p)
    isfinite(p) && p > 0 || return NaN
    try
        Black.impliedVolatility(isCallOption(o), p, 1.0, o.strike, o.τ, 1.0)
    catch e
        e isa InterruptException && rethrow()
        NaN
    end
end
altVols(prices, options) = [altVol(o, p) for (o, p) in zip(options, prices)]
maxErr(v, ref) = any(!isfinite, v) ? Inf : maximum(abs, v .- ref)
absDelta(o, vol) = (d = log(1 / o.strike) / (vol * sqrt(o.τ)) + vol * sqrt(o.τ) / 2; p = Black.normcdf(d); isCallOption(o) ? p : 1 - p)

const ALT_MATURITIES = [1 / 52, 0.1, 0.5, 1.0, 3.0, 10.0]

function altPartA(model; perMaturity=20)
    build, _, _, sample = ALT_MODELS[model]
    rng = MersenneTwister(5489)
    open(joinpath(@__DIR__, "altmodels_pricing_$model.csv"), "w") do io
        println(io, "model,set,tau,method,nliquid,seconds,max_iv_err,refcheck,params")
        k = 0
        for τ in ALT_MATURITIES, _ in 1:perMaturity
            x = sample(rng)
            k += 1
            cf = build(x)
            w = try
                halfMomentVariance(cf, τ)
            catch
                NaN
            end
            isfinite(w) && w > 0 || continue
            grid = [AltOption(τ, exp(-w / 2 + z * sqrt(w)), 0.0) for z in range(-4, 4, length=33)]
            refAll = altVols(altPrices(ALT_REFERENCE, cf, grid), grid)
            keep = [isfinite(v) && absDelta(o, v) >= 0.001 for (o, v) in zip(grid, refAll)]
            options, ref = grid[keep], refAll[keep]
            isempty(options) && continue
            check = maxErr(altVols(altPrices(ALT_CHECK, cf, options), options), ref)
            for (method, make) in ALT_METHODS
                v = altVols(altPrices(make, cf, options), options)
                t = minimum(@elapsed(altPrices(make, cf, options)) for _ in 1:2)
                println(io, join((model, k, τ, method, length(options), t, maxErr(v, ref), check, join(x, ' ')), ','))
            end
            flush(io)
        end
    end
end

## calibration: Levenberg-Marquardt on the cosine transform of the box, residuals in implied volatility
function modelPrices(make, build, x, options)
    cf = build(x)
    out = similar(x, length(options))
    pricer, τ = nothing, -1.0
    for (i, o) in enumerate(options)
        if o.τ != τ
            τ = o.τ
            pricer = try
                make(cf, τ)
            catch e
                e isa InterruptException && rethrow()
                nothing
            end
        end
        out[i] = pricer === nothing ? zero(eltype(out)) : try
            p = CharFuncPricing.priceEuropean(pricer, isCallOption(o), o.strike, 1.0, τ, 1.0)
            isfinite(primal(p)) ? p : zero(eltype(out))
        catch e
            e isa InterruptException && rethrow()
            zero(eltype(out))
        end
    end
    return out
end

function volResiduals!(out, make, build, x, options)
    prices = modelPrices(make, build, x, options)
    for (i, o) in enumerate(options)
        v = altVol(o, prices[i])
        out[i] = (isfinite(v) ? v : 0.0) - o.vol
    end
    return out
end

function calibrateAlt(make, build, low, high, options, guess; jacobian=:forwarddiff, tol=1e-8, maxIterations=200, iterations=Ref(0))
    toX(y) = @. (low + high) / 2 + (low - high) / 2 * cos(y)
    y0 = clamp.(@.(acos(clamp((clamp(guess, low, high) - (low + high) / 2) / ((low - high) / 2), -1.0, 1.0))), 1e-4, π - 1e-4)
    f!(out, y) = volResiduals!(out, make, build, toX(y), options)
    function g!(J, y)
        if jacobian == :forwarddiff
            priceJac = ForwardDiff.jacobian(y -> modelPrices(make, build, toX(y), options), y)
            prices = modelPrices(make, build, toX(y), options)
            for (i, o) in enumerate(options)
                v = altVol(o, prices[i])
                if isfinite(v)
                    J[i, :] .= priceJac[i, :] ./ Black.blackScholesVega(o.strike, 1.0, v^2 * o.τ, 1.0, 1.0, o.τ)
                else
                    J[i, :] .= 0.0
                end
            end
        else
            r0, r1 = zeros(length(options)), zeros(length(options))
            f!(r0, y)
            for j in eachindex(y)
                h = sqrt(eps()) * max(abs(y[j]), 1e-3)
                yh = copy(y)
                yh[j] += h
                J[:, j] .= (f!(r1, yh) .- r0) ./ h
            end
        end
        return J
    end
    problem = LeastSquaresOptim.LeastSquaresProblem(x=y0, f! =f!, g! =g!, J=zeros(length(options), length(y0)), output_length=length(options))
    result = LeastSquaresOptim.optimize!(problem, LeastSquaresOptim.LevenbergMarquardt(), x_tol=tol, f_tol=tol, g_tol=tol, iterations=maxIterations)
    iterations[] = result.iterations
    return toX(result.minimizer)
end

const ALT_CALIBRATION = ["Lewis n=64" => lewis(64), "Lewis n=128" => lewis(128),
    "Cos L=8 M=200" => cosML(200, 8), "Cos L=12 M=256" => cosML(256, 12), "Cos sd L=24 M=512" => cosSD(512, 24),
    "FCC 1e-8" => fcc(1e-8), "Filon 1e-8" => filon(1e-8), "Filon-T 1e-8" => filonT(1e-8), "Flinn 1e-8" => flinn(1e-8), "Flinn-T 1e-8" => flinnT(1e-8)]
#quadratures on the Black control variate of the half-moment variance (as Lewis-Laguerre), truncated where the Black characteristic
#function of that variance is below tol (extended while the last panel matters); the Filon leaves use the Boole-Filon rule
cvOf(cf, τ) = CharFuncPricing.makeCVCharFunc(cf, primal(CharFuncPricing.jyControlVariance(cf, τ, CharFuncPricing.LewisContour())))
atmB(cf, τ, tol) = sqrt(2log(1 / tol) / max(primal(halfMomentVariance(cf, τ)), 1e-12)) + 1
filonBCV(tol) = (cf, τ) -> FilonCharFuncPricer(cvOf(cf, τ), τ; tTol=tol, qTol=tol, b=atmB(cf, τ, tol), boole=true)
flinnCV(tol) = (cf, τ) -> FlinnCharFuncPricer(cvOf(cf, τ), τ; tTol=tol, qTol=tol, b=atmB(cf, τ, tol))
fccCV(tol) = (cf, τ) -> FCCCharFuncPricer(cvOf(cf, τ), τ; qTol=tol)
const ALT_CALIBRATION_CV = ["Lewis n=64" => lewis(64), "Lewis n=128" => lewis(128), "FCC 1e-8" => fcc(1e-8),
    "FCC CV 1e-8" => fccCV(1e-8), "Filon-B CV 1e-9" => filonBCV(1e-9), "Flinn CV 1e-8" => flinnCV(1e-8)]
const ALT_CAL_EXPIRIES = [0.1, 0.25, 0.5, 1.0, 2.0]

#a surface priced with the reference, with 25bp of noise; the guess perturbs the parameters by about 30%
function syntheticSurface(build, low, high, x, rng)
    cf = build(x)
    options = AltOption[]
    for τ in ALT_CAL_EXPIRIES
        w = halfMomentVariance(cf, τ)
        grid = [AltOption(τ, exp(-w / 2 + z * sqrt(w)), 0.0) for z in range(-2.5, 2.5, length=9)]
        vols = altVols(altPrices(ALT_REFERENCE, cf, grid), grid)
        append!(options, [AltOption(o.τ, o.strike, v + 0.0025randn(rng)) for (o, v) in zip(grid, vols) if isfinite(v)])
    end
    guess = clamp.([l < 0 ? xi + 0.2randn(rng) : xi * exp(0.3randn(rng)) for (xi, l) in zip(x, low)], low .+ 1e-3 .* (high .- low), high .- 1e-3 .* (high .- low))
    return options, guess
end

function altPartB(model; nSurfaces=24, methods=ALT_CALIBRATION, file="altmodels_calibration_$model.csv")
    build, low, high, sample = ALT_MODELS[model]
    rng = MersenneTwister(1234)
    o0, g0 = syntheticSurface(build, low, high, sample(MersenneTwister(1)), MersenneTwister(2))
    for (_, make) in methods, jac in (:forwarddiff, :finite) #compilation
        calibrateAlt(make, build, low, high, o0, g0; jacobian=jac, maxIterations=2)
    end
    open(joinpath(@__DIR__, file), "w") do io
        println(io, "model,surface,method,jacobian,noptions,seconds,iterations,rmse_ref,rmse_ref_best,params")
        for k in 1:nSurfaces
            x = sample(rng)
            options, guess = syntheticSurface(build, low, high, x, rng)
            rmseRef(y) = sqrt(mean(abs2, volResiduals!(zeros(length(options)), fcc(1e-12), build, y, options)))
            xRef = try
                calibrateAlt(fcc(1e-12), build, low, high, options, guess; tol=1e-10)
            catch e
                e isa InterruptException && rethrow()
                fill(NaN, length(x))
            end
            results = Tuple[]
            for (method, make) in methods, jac in (:forwarddiff, :finite)
                n = Ref(0)
                local y, t
                try
                    t = @elapsed y = calibrateAlt(make, build, low, high, options, guess; jacobian=jac, iterations=n)
                catch e
                    e isa InterruptException && rethrow()
                    y, t = fill(NaN, length(x)), NaN
                end
                push!(results, (method, jac == :forwarddiff ? "AD" : "FD", t, n[], all(isfinite, y) ? rmseRef(y) : NaN, y))
            end
            best = minimum(filter(isfinite, vcat([r[5] for r in results], all(isfinite, xRef) ? rmseRef(xRef) : Inf)))
            for (method, jac, t, it, r, y) in results
                println(io, join((model, k, method, jac, length(options), t, it, r, best, join(y, ' ')), ','))
            end
            flush(io)
            println(stderr, "B $model: $k / $nSurfaces")
        end
    end
end

## H. specific hard cases: name, characteristic function, maturity
function altHardCases()
    vg(θ, σ, ν) = DefaultCharFunc(VarianceGammaParams(θ, σ, ν))
    bates(x) = ALT_MODELS["bates"][1](x)
    hk(x) = ALT_MODELS["hestonkou"][1](x)
    return [
        #the hard cases of the FCC paper: tiny v0, σ = 3, ρ = ±0.95
        ("Heston A: v0=1e-4 κ=0.1 θ=0.25 ρ=0.95 σ=3", DefaultCharFunc(HestonParams(0.0001, 0.1, 0.25, 0.95, 3.0)), 10.0),
        ("Heston B: v0=1e-4 κ=2 θ=0.04 ρ=-0.5 σ=3", DefaultCharFunc(HestonParams(0.0001, 2.0, 0.04, -0.5, 3.0)), 0.1),
        ("Heston C: v0=1e-4 κ=0.01 θ=1e-4 ρ=-0.95 σ=3, 1 day", DefaultCharFunc(HestonParams(0.0001, 0.01, 0.0001, -0.95, 3.0)), 1 / 365),
        ("Heston D: v0=1e-4 κ=0.01 θ=1e-4 ρ=0.95 σ=3", DefaultCharFunc(HestonParams(0.0001, 0.01, 0.0001, 0.95, 3.0)), 10.0),
        #one-day options: the wings are made by the jumps
        ("Bates 1 day, λ=1 jumps -10% ± 15%", bates([0.04, 2.0, 0.04, 0.5, -0.7, 1.0, -0.1, 0.15]), 1 / 365),
        ("Heston-Kou 1 day, λ=2 η=(25,10)", hk([0.04, 2.0, 0.04, 0.5, -0.7, 2.0, 0.3, 25.0, 10.0]), 1 / 365),
        ("Bates 1 hour (0DTE), λ=1", bates([0.04, 2.0, 0.04, 0.5, -0.7, 1.0, -0.1, 0.15]), 1 / (365 * 24)),
        #pure jumps: |φ(u)| ~ exp(-c u^Y) decays slowly for small Y
        ("CGMY Y=0.1 no diffusion, 1 week", DefaultCharFunc(CGMYParams(5.0, 5.0, 10.0, 0.1, 0.0)), 1 / 52),
        ("CGMY Y=0.5 no diffusion, 1 week", DefaultCharFunc(CGMYParams(1.0, 5.0, 10.0, 0.5, 0.0)), 1 / 52),
        ("CGMY Y=1 exactly, 1 month", DefaultCharFunc(CGMYParams(0.5, 5.0, 10.0, 1.0, 0.0)), 1 / 12),
        ("CGMY Y=1.9 (near-diffusive), 1 month", DefaultCharFunc(CGMYParams(0.02, 5.0, 10.0, 1.9, 0.0)), 1 / 12),
        #variance gamma: |φ(u)| ~ u^(-2τ/ν), a density singular at the origin for τ < ν/2
        ("VG θ=-0.14 σ=0.12 ν=0.2, 1 week", vg(-0.14, 0.12, 0.2), 1 / 52),
        ("VG θ=-0.14 σ=0.12 ν=0.2, 1 year", vg(-0.14, 0.12, 0.2), 1.0),
        #rough Heston with a very low H at short maturity
        ("rough Padé H=0.02 ν=0.6 ρ=-0.9, 1 week", PadeCharFunc(RoughHestonParams(0.02, -0.9, 0.6, t -> 0.04)), 1 / 52)]
end

function altPartH()
    methods = vcat(ALT_METHODS, ["Lewis n=256" => lewis(256), "Cos sd L=48 M=4096" => cosSD(4096, 48), "FCC 1e-10" => fcc(1e-10)])
    open(joinpath(@__DIR__, "altmodels_hard.csv"), "w") do io
        println(io, "case,tau,method,nliquid,seconds,max_iv_err,refcheck")
        for (name, cf, τ) in altHardCases()
            w = halfMomentVariance(cf, τ)
            grid = [AltOption(τ, exp(-w / 2 + z * sqrt(w)), 0.0) for z in range(-4, 4, length=33)]
            refAll = altVols(altPrices(ALT_REFERENCE, cf, grid), grid)
            keep = [isfinite(v) && absDelta(o, v) >= 0.001 for (o, v) in zip(grid, refAll)]
            options, ref = grid[keep], refAll[keep]
            check = maxErr(altVols(altPrices(ALT_CHECK, cf, options), options), ref)
            for (method, make) in methods
                v = altVols(altPrices(make, cf, options), options)
                t = minimum(@elapsed(altPrices(make, cf, options)) for _ in 1:2)
                println(io, join((repr(name), τ, method, length(options), t, maxErr(v, ref), check), ','))
            end
            flush(io)
            println(stderr, "H: ", name)
        end
    end
end

function altPartC(; cv=false)
    include(joinpath(@__DIR__, "lewis_vs_cos_benchmark.jl"))
    methods = cv ? ALT_CALIBRATION_CV : ["Lewis n=64" => lewis(64), "Cos L=12 M=256" => cosML(256, 12), "FCC 1e-8" => fcc(1e-8),
        "Filon 1e-8" => filon(1e-8), "Filon-T 1e-8" => filonT(1e-8), "Flinn 1e-8" => flinn(1e-8), "Flinn-T 1e-8" => flinnT(1e-8)]
    Base.invokelatest(Main.runPartB; methods=methods, file=cv ? "altmodels_spx_calibration_cv.csv" : "altmodels_spx_calibration.csv")
end

if abspath(PROGRAM_FILE) == @__FILE__
    part, models = ARGS[1], length(ARGS) > 1 ? ARGS[2:end] : ALT_MODEL_ORDER
    if part == "C"
        altPartC()
    elseif part == "CV"
        altPartC(cv=true)
    elseif part == "BV" #part B with the control variate pricers
        for m in models
            altPartB(m; methods=ALT_CALIBRATION_CV, file="altmodels_calibration_cv_$m.csv")
        end
    elseif part == "H"
        altPartH()
    else
        for m in models
            part == "A" ? altPartA(m) : altPartB(m)
        end
    end
end
