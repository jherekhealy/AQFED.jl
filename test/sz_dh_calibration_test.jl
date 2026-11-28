using Test, AQFED, AQFED.VolatilityModels, CharFuncPricing
import AQFED.Black

#ForwardDiff Jacobians of the Schöbel-Zhu and double Heston calibrations, on surfaces priced with the model
@testset "SZ-DH-calibration-forwarddiff" begin
    ts = [0.1, 0.25, 0.5, 1.0, 2.0]
    forwards = ones(length(ts))
    strikes = [exp(z * 0.2 * sqrt(t)) for t in ts, z in range(-2, 2, length=9)]
    isCall = strikes .> 1.0
    price(cf, t, k, c) = CharFuncPricing.priceEuropean(FCCCharFuncPricer(cf, t; qTol=1e-12), c, k, 1.0, t, 1.0)

    sz = SchobelZhuParams(0.2, 1.5, 0.25, -0.6, 0.3)
    P = [price(DefaultCharFunc(sz), ts[i], strikes[i, j], isCall[i, j]) for i in eachindex(ts), j in axes(strikes, 2)]
    p, _ = calibrateSchobelZhuFromPrices(ts, forwards, strikes, P, isCall, ones(size(P)); method="Joshi-Yang", autodiff=:forwarddiff)
    @test isapprox([p.v0, p.κ, p.θ, p.ρ, p.σ], [sz.v0, sz.κ, sz.θ, sz.ρ, sz.σ], rtol=1e-5)

    dh = DoubleHestonParams(HestonParams(0.02, 2.0, 0.03, -0.5, 0.4), HestonParams(0.015, 0.5, 0.02, -0.3, 0.3))
    V = [Black.impliedVolatility(isCall[i, j], price(DefaultCharFunc(dh), ts[i], strikes[i, j], isCall[i, j]), 1.0, strikes[i, j], ts[i], 1.0)
         for i in eachindex(ts), j in axes(strikes, 2)]
    guess = DoubleHestonParams(HestonParams(0.015, 1.5, 0.025, -0.4, 0.5), HestonParams(0.02, 0.8, 0.02, -0.2, 0.2))
    rmse = map((:single, :forwarddiff)) do ad
        _, r = VolatilityModels.calibrateDoubleHestonFromVolsFixed(ts, forwards, strikes, V; method=:JoshiYang, minimizer="none",
            autodiff=ad, initialGuess=guess)
        first(r)
    end
    @test rmse[2] < 1e-10
    @test rmse[2] <= 10 * rmse[1] + 1e-12

    #from prices on a strike vector: global search then Gauss-Newton on the logistic transform of the bounds
    ks = strikes[3, :]
    ic = repeat(permutedims(ks .> 1.0), length(ts))
    PD = [price(DefaultCharFunc(dh), ts[i], ks[j], ic[i, j]) for i in eachindex(ts), j in eachindex(ks)]
    for ad in (:single, :forwarddiff)
        p, r = VolatilityModels.calibrateDoubleHestonFromPrices(ts, forwards, ks, PD, ic, ones(size(PD)); method=:JoshiYang, autodiff=ad)
        @test r < 1e-5
        @test 1.0 < p.heston1.κ < 4.0 && 0.2 < p.heston2.κ < 1.0
    end
end
