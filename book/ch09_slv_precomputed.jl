# Chapter 11 (stochastic local volatility): vanilla options of the Van der Stoep SVI surface repriced by the Heston-local-volatility model,
# with the leverage of the library (particle method, local variance evaluated during the simulation) and with the leverage precomputed on a
# grid of log-moneyness (slv_precomputed.jl). Same Sobol' numbers for both.

include("slv_precomputed.jl")

function slvPrecomputedErrors(; n=2^16, dt=1.0 / 100, ttes=(2.0, 5.0), deviations=-2.0:0.5:2.0)
    surface = slvVdsModel().lv.surface
    heston = AQFED.TermStructure.HestonModel(0.031328999999999996, 0.11192673972631374, 0.06276225235639056, -0.7559289460184544, 0.1267434853943588, 0.0, 0.0)
    lv = LocalVolatilityModel(surface, 0.0, 0.0)
    model = MC.HestonLVModel(heston, lv)
    df = DataFrame(Method=String[], T=Float64[], LogMoneyness=Float64[], RefVol=Float64[], Vol=Float64[], VolStdErr=Float64[])
    for tte in ttes
        atm = sqrt(AQFED.TermStructure.varianceByLogmoneyness(surface, 0.0, tte) * tte)
        ys = deviations .* atm
        payoffs = [MC.VanillaOption(y >= 0, exp(y), MC.BulletCashFlow(tte, tte, false, 0.0), 0.0) for y in ys]
        config = MC.GridConfig(model, [tte], dt, MC.QE(withBB=true, withMartingale=false))
        nd = MC.ndims(model, config)
        sobol(key...) = ScrambledSobolSeq(nd, n, Owen(30, ScramblingRngAdapter(Blabla8(key...))))
        calibrationSeq() = sobol(UInt64[1, 2, 3, 4])
        leverage = MC.calibrateLeverage(calibrationSeq(), model, 1.0, config, n; calculator=MC.CompactSupportCalculator(maxGridSize=32))
        particle = [MC.simulateScheme(sobol(), model, 1.0, p, 0, n, config; leverage=leverage) for p in payoffs]
        prepared = SLVPrecomputed.prepareSLV(AQFED.Random.AbstractRNGSeq(AQFED.Random.Chacha8SIMD(), nd), heston, lv, 1.0, config.genTimes;
            config=SLVPrecomputed.SLVConfig(nSimExpectation=n), withMartingale=false)
        prices, errors = SLVPrecomputed.simulateIterSLV(sobol(), heston, lv, 1.0, MC.ListPayoff(payoffs), 0, n, config; prepared=prepared)
        for (method, results) in ("Particle" => particle, "Precomputed" => zip(prices, errors)), (y, p, (price, stderr)) in zip(ys, payoffs, results)
            vol = AQFED.Black.impliedVolatility(p.isCall, price, 1.0, exp(y), tte, 1.0)
            vega = AQFED.Math.normpdf(-y / (vol * sqrt(tte)) + vol * sqrt(tte) / 2) * sqrt(tte)
            ref = sqrt(AQFED.TermStructure.varianceByLogmoneyness(surface, y, tte))
            push!(df, (method, tte, y, 100ref, 100vol, 100stderr / vega))
        end
    end
    return df
end

@compute "slv_precomputed_errors" begin
    df = slvPrecomputedErrors()
    show(df; allrows=true)
    writetable("ch11_slv_precomputed_errors.csv", df)
end

@figure "slv_precomputed_errors" begin
    df = readcsv("ch11_slv_precomputed_errors.csv")
    fig = bookFigure()
    ttes = sort(unique(df.T))
    axes = map(enumerate(ttes)) do (i, tte)
        ax = bookAxis(fig[1, i], title="T = $(tte)", xlabel="Log-moneyness", ylabel=i == 1 ? "Volatility error (%)" : "")
        for (k, method) in enumerate(["Particle", "Precomputed"])
            d = df[(df.T .== tte) .& (df.Method .== method), :]
            error = d.Vol .- d.RefVol
            band!(ax, d.LogMoneyness, error .- d.VolStdErr, error .+ d.VolStdErr, color=(PALETTE[k], 0.15))
            scatterlines!(ax, d.LogMoneyness, error, label=method, color=PALETTE[k], markersize=7)
        end
        hlines!(ax, [0.0], color=:black, linestyle=:dash)
        ax
    end
    linkyaxes!(axes...)
    Legend(fig[2, 1:length(ttes)], axes[1], orientation=:horizontal, tellwidth=false, tellheight=true)
    fig
end
