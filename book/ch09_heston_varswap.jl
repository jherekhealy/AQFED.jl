# Chapter 9: calibration of the Heston model to variance swap prices, SPX500 as of October 8, 2024.

isdefined(@__MODULE__, :SmileData) || include(joinpath(@__DIR__, "..", "test", "smile_data.jl"))

isdefined(@__MODULE__, :makeMarketData20260512) || include(joinpath(@__DIR__, "..", "test", "market_data.jl"))

#the vanilla quotes kept in the Heston fits to vanillas: simple delta of Clark in [25%, 75%] or [5%, 95%]
const VARSWAP_DELTA_FITS = ["Vanillas 25-75Δ" => 0.25, "Vanillas 5-95Δ" => 0.05]

#Heston fits: 3D, 1D and explicit reductions to variance swaps, and to the vanillas of simple delta in a range
function hestonVarswapFits(name, ts, forwards, strikes, vols; explicitTte=1.0, explicitLinear=true)
    strikesM = ones(length(ts)) * strikes'
    replication(linear) = [VolatilityModels.priceVarianceSwap(VolatilityModels.FukasawaVarianceSwapReplication(linear), t, log.(strikes ./ forwards[i]), vols[i, :] .^ 2, 1.0)
                           for (i, t) in enumerate(ts)]
    writetable("heston_varswap_$(name)_replication.csv", DataFrame(Expiry=ts, Flat=sqrt.(replication(false)), Linear=sqrt.(replication(true))))
    vanillaFit(Δ) = begin
        prices, isCall, weights = VolatilityModels.convertVolsToPricesOTMWeights(ts, forwards, strikesM, vols, vegaFloor=1e-2, simpleDelta=Δ)
        first(VolatilityModels.calibrateHestonFromPrices(ts, forwards, strikesM, prices, isCall, weights))
    end
    fits = [
        "3D LS" => VolatilityModels.makeVarianceSwapReduction(ts, forwards, strikes, vols, isLinearExtrapolation=true),
        "1D LS" => VolatilityModels.makeVarianceSwapReduction1D(ts, forwards, strikes, vols, isLinearExtrapolation=true),
        "Explicit" => VolatilityModels.makeVarianceSwapReductionExplicit(ts, forwards, strikesM, vols, isLinearExtrapolation=explicitLinear, tte=explicitTte),
        [label => vanillaFit(Δ) for (label, Δ) in VARSWAP_DELTA_FITS]...]
    tdense = range(0.0, ts[end], length=100)
    curves = DataFrame(Fit=String[], Expiry=Float64[], Vol=Float64[], v0=Float64[], kappa=Float64[], theta=Float64[])
    for (label, p) in fits
        y = [sqrt(10000 * VolatilityModels.integratedVarianceExpectation(p.v0, p.κ, p.θ; dt=t)) for t in tdense]
        append!(curves, DataFrame(Fit=label, Expiry=collect(tdense), Vol=y, v0=p.v0, kappa=p.κ, theta=p.θ))
    end
    writetable("heston_varswap_$(name)_fits.csv", curves)
end

## Figure fig:heston_varswap_oct2024 and Table tbl:heston_varswap_params: SPX500 as of October 8, 2024
@compute "heston_varswap_oct2024" begin
    s = loadSurface("spx500_20241008_surface")
    #the explicit reduction at T_{n-3}: most other expiries give no a ∈ (0, 1)
    hestonVarswapFits("oct2024", s.expiries, s.forwards, s.strikes, s.vols; explicitTte=s.expiries[end-3])
end
## Figure fig:heston_varswap_12may2026 and Table tbl:heston_varswap_params: SPX500 as of May 12, 2026 (provider quotes)
@compute "heston_varswap_12may2026" begin
    _, ts, _, forwards, strikes, vols = makeMarketData20260512()
    hestonVarswapFits("12may2026", ts, forwards, strikes[1, :], vols)
end

function hestonVarswapFigure(name)
    points = readcsv("heston_varswap_$(name)_replication.csv")
    curves = readcsv("heston_varswap_$(name)_fits.csv")
    fig = bookFigure(size=(860, 420))
    ax = bookAxis(fig[1, 1], xlabel="Expiry", ylabel="Price in volatility %", title="Variance swap prices: replication vs Heston fits")
    scatter!(ax, points.Expiry, points.Flat, color=:black, marker=:circle, markersize=11, strokecolor=:white, strokewidth=0.8, label="Flat extrapolation")
    scatter!(ax, points.Expiry, points.Linear, color=:black, marker=:utriangle, markersize=12, strokecolor=:white, strokewidth=0.8, label="Linear extrapolation")
    styles = Dict("3D LS" => :solid, "1D LS" => :dash, "Explicit" => :dot, (label => :dashdot for (label, _) in VARSWAP_DELTA_FITS)...)
    for (i, fit) in enumerate(unique(curves.Fit))
        c = curves[curves.Fit.==fit, :]
        lines!(ax, c.Expiry, c.Vol, linewidth=2.5, linestyle=styles[fit], color=PALETTE[i], label=fit)
    end
    bookLegend!(ax, position=:rb)
    fig
end
@figure "heston_varswap_oct2024" hestonVarswapFigure("oct2024")
@figure "heston_varswap_12may2026" hestonVarswapFigure("12may2026")

## time-dependent Heston, SPX500 as of October 8, 2024 (commented study of test/hestonts_test.jl, book/legacy/test_plots.jl):
## full calibration (σ̃, ρ, α̃) against the reduced calibration (ρ, α̃ with σ̃ fixed from the variance swap replication on the
## full strike range or on the liquid range only), on 101 quotes interpolated for Δ_simple ∈ [10%, 90%]

const HESTONTD_LABELS = ["Reduced calibration on full range", "Reduced calibration Δ ∈ [10%, 90%]", "Full calibration"]
const HESTONTD_DELTAS = collect(range(0.1, 0.9, length=101))

#Hagan's piecewise-constant parameterization with κ̃ = 0.5, calibrated by bootstrap; its forward variance is ξ0(t) = σ̃(t)²
@compute "hestontd_varcurve" begin
    s = loadSurface("spx500_20241008_surface")
    ts, forwards, strikes, vols = s.expiries, s.forwards, s.strikes, s.vols
    strikesM = ones(length(ts)) * strikes'
    volsF, strikesF = VolatilityModels.filterVolsBySimpleDelta(ts, forwards, strikesM, vols, deltas=HESTONTD_DELTAS)
    pricesF, isCallF, weightsF = VolatilityModels.convertVolsToPricesOTMWeights(ts, forwards, strikesF, volsF, vegaFloor=1e-4, truncationDev=10.0)
    swapCurve = VolatilityModels.makeSwapCurveReplication(ts, forwards, strikesM, vols)
    swapCurveF = VolatilityModels.makeSwapCurveReplication(ts, forwards, strikesF, volsF)
    settings = (κ=0.5, lower=[1e-2, -0.99, 0.05], upper=[2.0, 0.5, 20.0], minimizer="BFGS", method="Cos", isGlobal=false)
    reduced(curve) = first(VolatilityModels.calibrateHestonHaganFromPricesVS(ts, forwards, strikesF, pricesF, isCallF, weightsF; swapCurve=curve, settings...))
    models = [reduced(swapCurve), reduced(swapCurveF),
        first(VolatilityModels.calibrateHestonHaganFromPrices(ts, forwards, strikesF, pricesF, isCallF, weightsF; swapCurve=swapCurveF, settings...))]
    #forward variance of the replications, piecewise constant between expiries
    replication = DataFrame(Start=vcat(0.0, ts[1:end-1]), Full=VolatilityModels.computeForwardVariance(swapCurve, ts),
        Liquid=VolatilityModels.computeForwardVariance(swapCurveF, ts))
    params = DataFrame(Calibration=String[], Start=Float64[], Leverage=Float64[], Rho=Float64[], Alpha=Float64[], RMSEVol=Float64[])
    smiles = DataFrame(Calibration=String[], Expiry=Float64[], Strike=Float64[], Vol=Float64[])
    for (label, p) in zip(HESTONTD_LABELS, models)
        volError, _ = VolatilityModels.estimateVolError(p, ts, forwards, strikesF, volsF)
        rmseVol = [sqrt(sum(abs2, volError[i, :]) / size(volError, 2)) for i in eachindex(ts)]
        append!(params, DataFrame(Calibration=label, Start=p.startTime, Leverage=p.leverage, Rho=p.ρ, Alpha=p.σ, RMSEVol=rmseVol))
        for (i, t) in enumerate(ts)
            tsParams, τ = AQFED.TermStructure.makeHestonTSParams(p, tte=t)
            pricer = CharFuncPricing.makeCosCharFuncPricer(DefaultCharFunc(tsParams), τ, 256, 8)
            for k in range(strikes[1], strikes[end], length=201)
                price = CharFuncPricing.priceEuropean(pricer, true, k / forwards[i], 1.0, τ, 1.0)
                vol = try Black.impliedVolatility(true, max(price, 1e-32), 1.0, k / forwards[i], t, 1.0) catch; NaN end
                push!(smiles, (label, t, k, vol))
            end
        end
    end
    writetable("hestontd_varcurve_replication.csv", replication)
    writetable("hestontd_varcurve_params.csv", params)
    writetable("hestontd_varcurve_smiles.csv", smiles)
end

const HESTONTD_COLORS = Dict(zip(HESTONTD_LABELS, PALETTE[1:3]))

#forward variance curves and the smiles of three expiries in one figure with a shared legend; the market quotes within the
#calibration range Δ_simple ∈ [10%, 90%] as a grey ribbon under the curves, the others as rings
@figure "hestontd_full_reduced" begin
    s = loadSurface("spx500_20241008_surface")
    params = readcsv("hestontd_varcurve_params.csv")
    smiles = readcsv("hestontd_varcurve_smiles.csv")
    _, strikesF = VolatilityModels.filterVolsBySimpleDelta(s.expiries, s.forwards, ones(length(s.expiries)) * s.strikes', s.vols, deltas=[0.1, 0.9])
    fig = bookFigure(size=(767, 620))
    italic(x) = rich(x, font=:italic)
    ax = bookAxis(fig[1, 1], xlabel=rich("Time ", italic("t"), " in years"), ylabel="Forward variance",
        title=rich("Forward variance ", italic("ξ"), rich("0", offset=(0, -0.3), fontsize=13), "(", italic("t"), ")"), titlealign=:left)
    for label in HESTONTD_LABELS
        c = params[params.Calibration.==label, :]
        stairs!(ax, vcat(c.Start, s.expiries[end]), vcat(c.Leverage, c.Leverage[end]) .^ 2, step=:post, color=HESTONTD_COLORS[label], linewidth=2.0)
    end
    for (k, tte) in enumerate((0.4767, 1.6931, s.expiries[end]))
        i = argmin(abs.(s.expiries .- tte))
        t = s.expiries[i]
        used = minimum(strikesF[i, :]) .<= s.strikes .<= maximum(strikesF[i, :])
        ax = bookAxis(fig[fld(k, 2)+1, mod(k, 2)+1], xlabel=k == 1 ? "" : "Strike (relative to spot)", ylabel=k < 3 ? "Implied volatility in %" : "",
            title=rich(italic("T"), " = $(round(t, digits=2)) years"), titlealign=:left)
        referenceScatter!(ax, s.strikes[used], 100 .* s.vols[i, used], label="Market, Δ ∈ [10%, 90%]", dense=true)
        referenceScatter!(ax, s.strikes[.!used], 100 .* s.vols[i, .!used], label="Market", dense=false, markersize=7)
        for label in HESTONTD_LABELS
            c = smiles[(smiles.Calibration.==label).&(abs.(smiles.Expiry .- t).<1e-8), :]
            lines!(ax, c.Strike, 100 .* c.Vol, color=HESTONTD_COLORS[label], label=label)
        end
        k == 1 && Legend(fig[3, 1:2], ax, orientation=:horizontal, nbanks=2, tellwidth=false, tellheight=true)
    end
    fig
end

## time-dependent Heston calibrations of the section on bootstrap or global calibration, on the quotes interpolated at Δ_simple ∈ {25%, 50%, 75%}
## (Exact) or on the market quotes (commented study of test/hestonts_test.jl and book/legacy/test_plots.jl). The global calibrations reproduce
## the published curves. The bootstrap uses Nelder-Mead and Gauss-Newton, which reproduces the table for κ̃ = 2.

const HESTONTD_BOUNDS = (lower=[1e-2, -0.99, 0.05], upper=[2.0, 0.5, 20.0])

function hestonTDBootstrap(ts, forwards, strikes, vols, prices, isCall, weights, κ)
    swapCurve = VolatilityModels.makeSwapCurveReplication(ts, forwards, strikes, vols)
    return first(VolatilityModels.calibrateHestonHaganFromPrices(ts, forwards, strikes, prices, isCall, weights; κ=κ, minimizer="NM", method="Cos",
        isGlobal=false, swapCurve=swapCurve, HESTONTD_BOUNDS...))
end

function hestonTDGlobal(ts, forwards, strikes, vols, prices, isCall, weights, κ; knots=fill(length(ts), 3))
    swapCurve = VolatilityModels.makeSwapCurveReplication(ts, forwards, strikes, vols)
    return first(VolatilityModels.calibrateHestonHaganFromPricesParam(ts, forwards, strikes, prices, isCall, weights; κ=κ, numberOfKnots=knots,
        minimizer="User", method="Cos", swapCurve=swapCurve, HESTONTD_BOUNDS...))
end

## xSSVI moments of the time-dependent Heston model (Hagan parameterization: E[v] = 1, speed κ̃, leverage σ̃, correlation ρ,
## vol-of-vol α̃ per period): log E[(S/F)^p] at Tᵢ by the closed form Riccati solution on each period, backward from Tᵢ.
function hestonTDLogMoment(lev, rho, alpha, κ, ts, i, p)
    D = zero(Complex{promote_type(eltype(lev), eltype(rho), eltype(alpha))})
    C = zero(D)
    for j in i:-1:1
        Δ = ts[j] - (j == 1 ? 0.0 : ts[j-1])
        a, b, c = alpha[j]^2 / 2, p * rho[j] * lev[j] * alpha[j] - κ, lev[j]^2 * (p^2 - p) / 2
        d = sqrt(b^2 - 4a * c)
        real(d) < 0 && (d = -d)
        r1, r2 = (-b - d) / (2a), (-b + d) / (2a)
        y0 = (D - r1) / (D - r2)
        y1 = y0 * exp(-d * Δ)
        C += κ * (r1 * Δ - log((1 - y1) / (1 - y0)) / a)
        D = (r1 - r2 * y1) / (1 - y1)
    end
    return real(C + D)
end
hestonTDMoments(lev, rho, alpha, κ, ts, i) = momentStatistics((exp(hestonTDLogMoment(lev, rho, alpha, κ, ts, i, n)) for n in 2:4)...)

"""Joint xSSVI moment guess of the time-dependent Heston model: Levenberg-Marquardt on the 3M moment residuals and the 3(M-1)
Tikhonov penalties λσ̄ᵢ(ln α̃ᵢ/α̃ᵢ₋₁, ρᵢ - ρᵢ₋₁, ln σ̃ᵢ/σ̃ᵢ₋₁), from σ̃ de-averaged from the at-the-money total variances, ρ = -0.7, α̃ = 2."""
function hestonTDMomentGuess(ts, inv, κ; λ=0.03, lo=HESTONTD_BOUNDS.lower, hi=HESTONTD_BOUNDS.upper)
    M = length(ts)
    targets = ssviMomentTargets(inv)
    σs = [sqrt(log(1 + t[1]) / T) for (t, T) in zip(targets, ts)]
    lev, ωp = zeros(M), 0.0
    for i in 1:M
        Δ = ts[i] - (i == 1 ? 0.0 : ts[i-1])
        lev[i] = sqrt(clamp((inv[i].θ - ωp) / Δ, lo[1]^2, hi[1]^2))
        ωp += lev[i]^2 * Δ
    end
    lov, hiv = repeat(lo, M), repeat(hi, M)
    toX(y) = @. lov + (hiv - lov) * (1 + tanh(y)) / 2
    x0 = clamp.(vcat([[lev[i], -0.7, 2.0] for i in 1:M]...), lov .+ 1e-6, hiv .- 1e-6)
    y0 = @. atanh(2(x0 - lov) / (hiv - lov) - 1)
    function f!(r, y)
        x = toX(y)
        l, ρ, α = x[1:3:end], x[2:3:end], x[3:3:end]
        for i in 1:M
            v, g1, g2 = try
                hestonTDMoments(l, ρ, α, κ, ts, i)
            catch
                (NaN, NaN, NaN)
            end
            t = targets[i]
            r[3i-2], r[3i-1], r[3i] = σs[i] * log(abs(v) / t[1]) / 2, σs[i] * (g1 - t[2]) / 6, σs[i] * (g2 - t[3]) / 24
        end
        for i in 2:M
            j = 3M + 3(i - 2)
            r[j+1], r[j+2], r[j+3] = λ * σs[i] * log(α[i] / α[i-1]), λ * σs[i] * (ρ[i] - ρ[i-1]), λ * σs[i] * log(l[i] / l[i-1])
        end
        for j in eachindex(r)
            isfinite(r[j]) || (r[j] = one(r[j]))
        end
        return r
    end
    res = LeastSquaresOptim.optimize!(LeastSquaresOptim.LeastSquaresProblem(x=y0, f! =f!, output_length=6M - 3, autodiff=:forward),
        LeastSquaresOptim.LevenbergMarquardt(); x_tol=1e-10, f_tol=1e-12, g_tol=1e-12, iterations=100)
    x = toX(res.minimizer)
    return (leverage=x[1:3:end], ρ=x[2:3:end], σ=x[3:3:end])
end

"implied volatilities of the time-dependent Heston model p at the strikes K of the expiry index i, with the Cos method"
function hestonTDVols(p, κ, ts, i, forward, strikes)
    hp = AQFED.TermStructure.HaganHestonPiecewiseParams(p.leverage, κ, p.ρ, p.σ, vcat(0.0, ts[1:end-1]))
    tsp, τ = AQFED.TermStructure.makeHestonTSParams(hp, tte=ts[i])
    pricer = CharFuncPricing.makeCosCharFuncPricer(DefaultCharFunc(tsp), τ, 256, 16)
    return [Black.impliedVolatility(K >= forward, CharFuncPricing.priceEuropean(pricer, K >= forward, K / forward, 1.0, τ, 1.0) * forward,
        forward, K, ts[i], 1.0) for K in strikes]
end

hestonTDRows(figure, label, ts, p) = DataFrame(Figure=figure, Calibration=label, Maturity=ts, Leverage=p.leverage, Rho=p.ρ, Alpha=p.σ)

@compute "hestontd_spx500_oct2024_25Delta" begin
    s = loadSurface("spx500_20241008_surface")
    ts, forwards, vols = s.expiries, s.forwards, s.vols
    strikes = ones(length(ts)) * s.strikes'
    volsE, strikesE = VolatilityModels.filterVolsBySimpleDelta(ts, forwards, strikes, vols, deltas=[0.25, 0.5, 0.75])
    exact = (strikesE, volsE, VolatilityModels.convertVolsToPricesOTMWeights(ts, forwards, strikesE, volsE, vegaFloor=1e-4, truncationDev=10.0)...)
    #the quotes with Δ_simple ∈ [25%, 75%]
    range25 = (strikes, vols, VolatilityModels.convertVolsToPricesOTMWeights(ts, forwards, strikes, vols, vegaFloor=1e-4, simpleDelta=0.25)...)
    all = (strikes, vols, VolatilityModels.convertVolsToPricesOTMWeights(ts, forwards, strikes, vols, vegaFloor=1e-2, truncationDev=10.0)...)
    bootstrap(q, κ) = hestonTDBootstrap(ts, forwards, q..., κ)
    calibrate(q, κ; kwargs...) = hestonTDGlobal(ts, forwards, q..., κ; kwargs...)
    globalExact = calibrate(exact, 0.5)
    #xSSVI moments: slices through the quotes of simple delta 25%, 50% and 75%
    ks = [log.(s.strikes ./ forwards[i]) for i in eachindex(ts)]
    nodes = deltaNodes(ts, ks, [vols[i, :] for i in eachindex(ts)])
    inv = nodeInvariants(nodes)
    moments = Dict(κ => hestonTDMomentGuess(ts, inv, κ) for κ in (2.0, 0.5))
    rmse = NamedTuple[]
    for κ in (2.0, 0.5), i in eachindex(ts)
        v = hestonTDVols(moments[κ], κ, ts, i, forwards[i], strikesE[i, :])
        push!(rmse, (Kappa=κ, Maturity=ts[i], RMSE=sqrt(sum(abs2, v .- volsE[i, :]) / length(v))))
    end
    writetable("hestontd_spx500_oct2024_moments_rmse.csv", DataFrame(rmse))
    params = vcat(hestonTDRows("kappa2", "Moments", ts, moments[2.0]), hestonTDRows("kappa05", "Moments", ts, moments[0.5]),
        hestonTDRows("kappa2", "Bootstrap", ts, bootstrap(range25, 2.0)), hestonTDRows("kappa2", "Global", ts, calibrate(range25, 2.0)),
        hestonTDRows("kappa2", "Bootstrap Exact", ts, bootstrap(exact, 2.0)), hestonTDRows("kappa2", "Global Exact", ts, calibrate(exact, 2.0)),
        hestonTDRows("kappa05", "Bootstrap", ts, bootstrap(all, 0.5)), hestonTDRows("kappa05", "Global", ts, calibrate(all, 0.5)),
        hestonTDRows("kappa05", "Bootstrap Exact", ts, bootstrap(exact, 0.5)), hestonTDRows("kappa05", "Global Exact", ts, globalExact),
        hestonTDRows("kappa05_smooth", "Global Exact", ts, globalExact),
        #M knots for σ̃, 5 for ρ and 5 for α̃
        hestonTDRows("kappa05_smooth", "Global Spline", ts, calibrate(exact, 0.5, knots=[length(ts), 5, 5])))
    writetable("hestontd_spx500_oct2024_25Delta.csv", params)
end

function hestonTDParamsFigure(figure, styles)
    df = readcsv("hestontd_spx500_oct2024_25Delta.csv")
    df = df[df.Figure.==figure, :]
    fig = bookFigure(size=(800, 300), figure_padding=TIGHT_PADDING)
    local ax
    for (position, (column, scale, label)) in enumerate(((:Leverage, 100.0, L"\tilde{\sigma}\ (\%)"), (:Alpha, 1.0, L"\tilde{\alpha}"), (:Rho, 1.0, L"\rho")))
        ax = bookAxis(fig[1, position], xlabel="Maturity in years", ylabel=label)
        #piecewise constant parameters, on the periods (Tᵢ₋₁, Tᵢ]
        for (i, (name, label, style)) in enumerate(styles)
            c = df[df.Calibration.==name, :]
            y = scale .* c[!, column]
            color, width = name == "Moments" ? (:black, 1.2) : (PALETTE[i], 1.5)
            stairs!(ax, vcat(0.0, c.Maturity), vcat(y[1], y), step=:pre, color=color, linestyle=style, linewidth=width, label=label)
        end
    end
    Legend(fig[2, 1:3], ax, orientation=:horizontal, nbanks=length(styles) > 3 ? 2 : 1, framevisible=false, padding=(0, 0, 0, 0), margin=(0, 0, 0, 0))
    rowgap!(fig.layout, 4)
    colgap!(fig.layout, 10)
    fig
end

#(calibration in the data, label, line style): the fits to three quotes per maturity are the default, without suffix
hestonTDStyles(suffix) = [("Bootstrap Exact", "Bootstrap", :solid), ("Global Exact", "Global", :solid), ("Bootstrap", "Bootstrap " * suffix, :dash),
    ("Global", "Global " * suffix, :dash), ("Moments", "Moments", :dot)]
@figure "hestontd_spx500_oct2024_25Delta_kappa2" hestonTDParamsFigure("kappa2", hestonTDStyles("[25%, 75%]"))
@figure "hestontd_spx500_oct2024_25Delta_kappa05" hestonTDParamsFigure("kappa05", hestonTDStyles("all quotes"))
@figure "hestontd_spx500_oct2024_25Delta_kappa05_smooth" hestonTDParamsFigure("kappa05_smooth", [("Global Exact", "Global", :solid), ("Global Spline", "Global Spline", :solid)])

## smiles of the Fourier, Benhamou-Gobet-Miri and Hagan approximations on calibrated parameters, κ̃ = 5: DJIA options of Rouah (table tbl:djia_rouah)
## and SPX500 options in 2010

const DJIA_ROUAH = (spot=129.14, r=0.0010, q=0.0068, days=[37.0, 72.0, 135.0, 226.0], strikes=collect(124.0:136.0),
    vols=[19.62 19.1 18.6 18.1 17.61 17.18 16.71 16.44 16.45 16.61 17.01 17.55 17.96
        19.47 19.05 18.61 18.12 17.74 17.43 17.06 16.71 16.41 16.25 16.02 16.1 16.57
        20.19 19.8 19.43 19.07 18.71 18.42 18.13 17.83 17.6 17.43 17.26 17.16 17.24
        21.15 20.82 20.57 20.21 20.0 19.74 19.5 19.27 18.99 18.84 18.62 18.46 18.42] ./ 100)

function hestonTDSmileRows(panel, p, tte, forward, strikes)
    tsParams, τ = AQFED.TermStructure.makeHestonTSParams(p, tte=tte)
    pricer = CharFuncPricing.makeCosCharFuncPricer(DefaultCharFunc(tsParams), τ, 256, 10)
    bgm, hagan = VolatilityModels.BGMApprox(tsParams), VolatilityModels.HaganHestonTSApprox(p, tte)
    vol(price, k) = try Black.impliedVolatility(true, max(price, 1e-16), forward, k, tte, 1.0) catch; NaN end
    return DataFrame(Panel=panel, Strike=collect(strikes),
        Fourier=[100 * vol(CharFuncPricing.priceEuropean(pricer, true, k, forward, τ, 1.0), k) for k in strikes],
        BGM=[100 * vol(VolatilityModels.priceEuropean(bgm, true, k, forward, τ, 1.0), k) for k in strikes],
        Hagan=[100 * vol(VolatilityModels.priceEuropean(hagan, true, k, forward, tte, 1.0), k) for k in strikes])
end

@compute "hestontd_spx500_djia_iv" begin
    fit(ts, forwards, strikes, vols) = hestonTDGlobal(ts, forwards, strikes, vols,
        VolatilityModels.convertVolsToPricesOTMWeights(ts, forwards, strikes, vols, vegaFloor=1e-2, truncationDev=10.0)..., 5.0)
    d = DJIA_ROUAH
    ts = d.days ./ 365
    forwards = d.spot .* exp.((d.r - d.q) .* ts)
    djia = fit(ts, forwards, ones(length(ts)) * d.strikes', d.vols)
    s = loadCalibrationSurface("spx500_2010.csv")
    forwards2010 = s.spot .* exp.((0.02 - 0.01) .* s.expiries)
    spx = fit(s.expiries, forwards2010, ones(length(s.expiries)) * s.strikes', s.vols)
    i = argmin(abs.(s.expiries .- 175 / 365))
    writetable("hestontd_spx500_djia_iv.csv", vcat(hestonTDSmileRows("DJIA - maturity 135 days", djia, ts[3], forwards[3], range(124.0, 136.0, length=61)),
        hestonTDSmileRows("SPX500 in 2010 - maturity 175 days", spx, s.expiries[i], forwards2010[i], range(s.strikes[1], s.strikes[end], length=101))))
end

@figure "hestontd_spx500_djia_iv" begin
    df = readcsv("hestontd_spx500_djia_iv.csv")
    fig = bookFigure(size=(800, 400), figure_padding=TIGHT_PADDING)
    local ax
    for (position, panel) in enumerate(unique(df.Panel))
        c = df[df.Panel.==panel, :]
        ax = bookAxis(fig[1, position], xlabel="Strike", ylabel=position == 1 ? "Implied volatility in %" : "", title=panel)
        for (i, (column, label)) in enumerate(((:Fourier, "Fourier"), (:BGM, "Benhamou, Gobet, Miri"), (:Hagan, "Hagan")))
            lines!(ax, c.Strike, c[!, column], color=PALETTE[i], label=label)
        end
    end
    Legend(fig[2, 1:2], ax, orientation=:horizontal, framevisible=false, padding=(0, 0, 0, 0), margin=(0, 0, 0, 0))
    rowgap!(fig.layout, 4)
    fig
end
